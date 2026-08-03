"""Batch pipeline for biomechanical time-series export.

Computes COM/xCOM, MOS/BOS, joint angles/velocities, and per-plate forceplate
raw signals (FP{n}_*). Lower-limb internal joint moments (*_ref_*_Nm) are
computed only in multi-plate inverse dynamics mode. Single-plate strict mode
preserves Trunk/Neck moments but masks lower-limb moments to NaN.
Exports a single CSV (all_trials_timeseries.csv).
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

import _bootstrap

_bootstrap.ensure_src_on_path()
_REPO_ROOT = _bootstrap.REPO_ROOT

logger = logging.getLogger(__name__)

class InverseDynamicsError(RuntimeError):
    """Non-skippable inverse dynamics failure (always abort the batch)."""


class XCOMConfigError(ValueError):
    """Raised when the xcom config block is missing or malformed."""

from replace_v3d.io.c3d_reader import read_c3d_points
from replace_v3d.cli.batch_utils import append_rows_to_csv, build_trial_key, iter_c3d_files
from replace_v3d.com import (
    COMModelParams,
    build_platform_com_velocity_series,
    compute_static_xcom_params,
    compute_whole_body_com,
    derivative,
)
from replace_v3d.signal import butter_lowpass_filter_finite_segments
from replace_v3d.io.events_excel import (
    load_subject_body_mass_kg,
    load_trial_events,
    is_static_trial_filename,
    is_perturb_trial_filename,
    parse_subject_from_static_filename,
    parse_subject_velocity_trial_from_filename,
    resolve_subject_from_token,
)
from replace_v3d.io.export_schema import (
    add_dominance_alias_columns,
    align_public_cop_ap_x_to_marker,
    apply_public_joint_sign_convention,
)
from replace_v3d.joint_angles.v3d_joint_angles import (
    UpperBodyStaticNormalizedAngles3D,
    UpperBodyStaticReference,
    compute_upper_body_static_normalized_angles,
    compute_upper_body_static_reference,
    compute_v3d_joint_angles_with_frames,
)
from replace_v3d.joint_angles.postprocess import postprocess_joint_angles
from replace_v3d.joint_dynamics import (
    compute_joint_angular_kinematics_columns,
    compute_joint_moment_columns,
    compute_joint_moment_columns_multi,
)
from replace_v3d.joint_dynamics.inverse_dynamics import (
    ForceAssignmentConfig,
    ForceplateWrenchSeries,
    _mask_lower_limb_joint_moment_payload,
)
from replace_v3d.mos import compute_mos_timeseries
from replace_v3d.torque.cop import compute_cop_stage01_xy
from replace_v3d.torque.forceplate import (
    apply_force_platform_corner_overrides,
    read_force_platforms,
    select_force_platforms,
)
from replace_v3d.torque.forceplate_inertial import (
    apply_forceplate_inertial_subtract,
    apply_forceplate_inertial_subtract_raw,
    filter_force_moment_native_to_mocap,
    load_forceplate_inertial_templates,
)
from replace_v3d.torque.platform_motion import (
    PlatformMotionConfig,
    PlatformMotionLibrary,
    PlatformMotionSeries,
    align_platform_motion_to_trial,
    load_platform_motion_library,
    select_platform_motion_for_trial,
    zero_platform_motion_series,
)
from replace_v3d.torque.stage01_axis import transform_force_moment_to_stage01


def _load_meta_with_age_group(event_xlsm: Path) -> pl.DataFrame:
    meta_wide = pl.read_excel(str(event_xlsm), sheet_name="meta")
    if "subject" not in meta_wide.columns:
        raise ValueError("meta sheet is missing required column: subject")

    items = [name if name is not None else f"unknown_{i}" for i, name in enumerate(meta_wide["subject"].to_list())]
    subject_cols = [c for c in meta_wide.columns if c != "subject"]
    if not subject_cols:
        raise ValueError("meta sheet has no subject columns.")

    transposed = meta_wide.select(subject_cols).transpose(include_header=False)
    transposed.columns = items
    if "나이" not in transposed.columns or "주손 or 주발" not in transposed.columns:
        raise ValueError("meta transpose is missing one of required columns: 나이, 주손 or 주발")

    return (
        transposed.with_columns(pl.Series("subject", subject_cols))
        .with_columns(
            pl.col("subject").cast(pl.Utf8).str.strip_chars(),
            pl.col("나이").cast(pl.Int32, strict=False).alias("나이"),
            pl.col("주손 or 주발").cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase().alias("주손 or 주발"),
        )
        .with_columns(
            pl.when(pl.col("나이") < 30)
            .then(pl.lit("young"))
            .otherwise(pl.lit("old"))
            .alias("age_group")
        )
        .select(["subject", "age_group", "주손 or 주발"])
    )


def _load_platform_trial_meta(event_xlsm: Path) -> pl.DataFrame:
    platform = pl.read_excel(str(event_xlsm), sheet_name="platform")
    required = {"subject", "velocity", "trial", "step_TF", "state", "filter_pass"}
    missing = [c for c in required if c not in platform.columns]
    if missing:
        raise ValueError(f"platform sheet missing required columns: {missing}")

    return (
        platform.select(["subject", "velocity", "trial", "step_TF", "state", "filter_pass"])
        .with_columns(
            pl.col("subject").cast(pl.Utf8).str.strip_chars(),
            pl.col("velocity").cast(pl.Float64, strict=False),
            pl.col("trial").cast(pl.Int64, strict=False),
            pl.col("step_TF").cast(pl.Utf8, strict=False).str.strip_chars(),
            pl.col("state").cast(pl.Utf8, strict=False).str.strip_chars(),
            _normalize_filter_pass_expr("filter_pass").alias("filter_pass"),
        )
    )


def _normalize_filter_pass_expr(column: str) -> pl.Expr:
    text = pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars().str.to_lowercase()
    return (
        pl.when(text.is_in(["true", "1", "yes", "y"]))
        .then(pl.lit(True))
        .when(text.is_in(["false", "0", "no", "n"]))
        .then(pl.lit(False))
        .otherwise(pl.lit(None).cast(pl.Boolean))
    )


def _build_trial_meta_table(event_xlsm: Path) -> pl.DataFrame:
    platform = _load_platform_trial_meta(event_xlsm)
    meta = _load_meta_with_age_group(event_xlsm)
    trial_meta = (
        platform.join(meta, on="subject", how="left")
        .select(["subject", "velocity", "trial", "age_group", "주손 or 주발", "step_TF", "state", "filter_pass"])
        .drop_nulls(["subject", "velocity", "trial"])
        .unique()
        .sort(["subject", "velocity", "trial"])
    )
    return add_dominance_alias_columns(trial_meta)


def _split_c3d_files_for_batch(paths: list[Path]) -> tuple[list[Path], dict[str, Path]]:
    dynamic_files: list[Path] = []
    static_by_subject: dict[str, Path] = {}

    for path in paths:
        name = path.name
        if is_static_trial_filename(name):
            subject = parse_subject_from_static_filename(name)
            if subject in static_by_subject:
                raise ValueError(
                    f"Duplicate static file for subject {subject!r}: "
                    f"{static_by_subject[subject]} and {path}"
                )
            static_by_subject[subject] = path
            continue

        if is_perturb_trial_filename(name):
            dynamic_files.append(path)
            continue

        raise ValueError(f"Unrecognized C3D filename for batch export: {path}")

    return dynamic_files, static_by_subject


def _validate_static_lookup_for_dynamic_subjects(
    dynamic_files: list[Path],
    static_by_subject: dict[str, Path],
    event_xlsm: Path,
) -> set[str]:
    missing_subjects: set[str] = set()
    for c3d_file in dynamic_files:
        try:
            subject_token, velocity, trial = parse_subject_velocity_trial_from_filename(c3d_file.name)
            subject = resolve_subject_from_token(event_xlsm, subject_token)
        except Exception:
            # The main loop already decides whether unmatched files are skipped
            # or treated as fatal via `--skip_unmatched`.
            continue
        if subject not in static_by_subject:
            missing_subjects.add(f"{subject} ({c3d_file.name}, velocity={velocity}, trial={trial})")
    return missing_subjects


def _parse_corner_triplet(raw: Any, *, fp_key: str, corner_key: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{fp_key}.{corner_key} must be a 3-item list [x,y,z].")
    try:
        x, y, z = float(raw[0]), float(raw[1]), float(raw[2])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{fp_key}.{corner_key} must contain numeric values.") from exc
    return (x, y, z)


def _parse_axis_map_token(raw: Any, *, fp_key: str) -> tuple[float, int]:
    text = str(raw).strip().upper()
    sign = -1.0 if text.startswith("-") else 1.0
    axis = text[1:] if text.startswith("-") else text
    axis_to_idx = {"X": 0, "Y": 1, "Z": 2}
    if axis not in axis_to_idx:
        raise ValueError(
            f"{fp_key}.axis_map tokens must be one of: X, Y, Z, -X, -Y, -Z. Got: {raw!r}"
        )
    return (sign, axis_to_idx[axis])


def _apply_axis_map(corners: np.ndarray, axis_map: Any, *, fp_key: str) -> np.ndarray:
    """Apply an axis swap/sign flip mapping to a (N,3) corner array."""
    if not isinstance(axis_map, (list, tuple)) or len(axis_map) != 3:
        raise ValueError(
            f"{fp_key}.axis_map must be a 3-item list like ['X','Y','Z'] or ['-X','Z','Y']. Got: {axis_map!r}"
        )

    mapped = np.empty_like(corners, dtype=float)
    used: set[int] = set()
    for out_axis_idx, tok in enumerate(axis_map):
        sign, in_axis_idx = _parse_axis_map_token(tok, fp_key=fp_key)
        if in_axis_idx in used:
            raise ValueError(f"{fp_key}.axis_map must not repeat axes. Got: {axis_map!r}")
        used.add(in_axis_idx)
        mapped[:, out_axis_idx] = float(sign) * corners[:, in_axis_idx]

    return mapped


def _load_forceplate_corner_overrides(config_path: Path) -> dict[int, np.ndarray]:
    """Load forceplate corner overrides from config.yaml.

    Supports per-plate `units` conversion (mm -> m) so corner values can be
    specified in the same units as Visual3D exports while keeping the pipeline
    in meters.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        return {}

    forceplate_cfg = raw.get("forceplate")
    if not isinstance(forceplate_cfg, dict):
        return {}

    coordination_cfg = forceplate_cfg.get("coordination")
    if not isinstance(coordination_cfg, dict):
        return {}

    overrides: dict[int, np.ndarray] = {}
    for fp_key, fp_cfg in coordination_cfg.items():
        if not isinstance(fp_cfg, dict):
            continue
        if not bool(fp_cfg.get("enabled", False)):
            continue

        key_text = str(fp_key).strip().lower()
        if not key_text.startswith("fp") or (not key_text[2:].isdigit()):
            raise ValueError(
                f"forceplate.coordination key must look like fp1/fp2/fp3. Got: {fp_key!r}"
            )
        fp_idx = int(key_text[2:])

        units_text = str(fp_cfg.get("units", "m")).strip().lower()
        if units_text in ("m", "meter", "meters"):
            unit_scale = 1.0
        elif units_text in ("mm", "millimeter", "millimeters"):
            unit_scale = 0.001
        else:
            raise ValueError(f"{fp_key}.units must be one of: m, mm. Got: {fp_cfg.get('units')!r}")

        corners_cfg = fp_cfg.get("corners")
        if not isinstance(corners_cfg, dict):
            raise ValueError(f"{fp_key}.corners must be a mapping with corner0..corner3")

        corners = np.asarray(
            [
                _parse_corner_triplet(corners_cfg.get("corner0"), fp_key=str(fp_key), corner_key="corner0"),
                _parse_corner_triplet(corners_cfg.get("corner1"), fp_key=str(fp_key), corner_key="corner1"),
                _parse_corner_triplet(corners_cfg.get("corner2"), fp_key=str(fp_key), corner_key="corner2"),
                _parse_corner_triplet(corners_cfg.get("corner3"), fp_key=str(fp_key), corner_key="corner3"),
            ],
            dtype=float,
        )
        corners = corners * float(unit_scale)
        if "axis_map" in fp_cfg:
            corners = _apply_axis_map(corners, fp_cfg.get("axis_map"), fp_key=str(fp_key))
        overrides[int(fp_idx)] = corners

    return overrides


def _parse_forceplate_key(raw: Any, *, field_name: str) -> int:
    text = str(raw).strip().lower()
    if not text.startswith("fp") or (not text[2:].isdigit()):
        raise ValueError(f"{field_name} entries must look like fp1/fp2/fp3. Got: {raw!r}")
    return int(text[2:])


def _load_inverse_dynamics_forceplate_selection(config_path: Path) -> list[int]:
    """Load the config-defined inverse dynamics forceplate subset."""

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    forceplate_cfg = raw.get("forceplate")
    if not isinstance(forceplate_cfg, dict):
        raise ValueError("config.forceplate must be a mapping.")

    analysis_cfg = forceplate_cfg.get("analysis")
    if not isinstance(analysis_cfg, dict):
        raise ValueError("config.forceplate.analysis must be a mapping.")

    selected_raw = analysis_cfg.get("use_for_inverse_dynamics")
    if not isinstance(selected_raw, list):
        raise ValueError("forceplate.analysis.use_for_inverse_dynamics must be a non-empty list.")
    if not selected_raw:
        raise ValueError("forceplate.analysis.use_for_inverse_dynamics must not be empty.")

    selected_ids: list[int] = []
    seen: set[int] = set()
    for item in selected_raw:
        idx = _parse_forceplate_key(item, field_name="forceplate.analysis.use_for_inverse_dynamics")
        if idx in seen:
            raise ValueError(f"Duplicate inverse-dynamics forceplate selection is not allowed: fp{idx}")
        seen.add(idx)
        selected_ids.append(idx)
    return selected_ids


def _parse_bool(raw: Any, *, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in {"true", "1", "yes", "y"}:
            return True
        if text in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"{field_name} must be a boolean.")


def _load_force_assignment_config(config_path: Path) -> ForceAssignmentConfig:
    """Load force assignment and inertia-model config for multi-plate moments."""

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    forceplate_cfg = raw.get("forceplate")
    if not isinstance(forceplate_cfg, dict):
        raise ValueError("config.forceplate must be a mapping.")

    analysis_cfg = forceplate_cfg.get("analysis")
    if not isinstance(analysis_cfg, dict):
        raise ValueError("config.forceplate.analysis must be a mapping.")

    assignment_cfg = analysis_cfg.get("force_assignment", {})
    if not isinstance(assignment_cfg, dict):
        raise ValueError("config.forceplate.analysis.force_assignment must be a mapping.")

    threshold_raw = assignment_cfg.get("cop_distance_threshold_m", 0.2)
    try:
        threshold_m = float(threshold_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("force_assignment.cop_distance_threshold_m must be numeric.") from exc
    if threshold_m <= 0:
        raise ValueError("force_assignment.cop_distance_threshold_m must be > 0.")

    remove_incomplete = _parse_bool(
        assignment_cfg.get("remove_incomplete_assignments", True),
        field_name="force_assignment.remove_incomplete_assignments",
    )
    require_projection = _parse_bool(
        assignment_cfg.get("require_segment_projection_on_plate", True),
        field_name="force_assignment.require_segment_projection_on_plate",
    )
    log_summary = _parse_bool(
        assignment_cfg.get("log_assignment_summary", True),
        field_name="force_assignment.log_assignment_summary",
    )

    inertia_cfg = analysis_cfg.get("inertia", {})
    if not isinstance(inertia_cfg, dict):
        raise ValueError("config.forceplate.analysis.inertia must be a mapping.")
    inertia_model = str(inertia_cfg.get("model", "per_segment_rog_v1")).strip()
    if inertia_model != "per_segment_rog_v1":
        raise ValueError(
            "config.forceplate.analysis.inertia.model must be 'per_segment_rog_v1' for this pipeline."
        )

    return ForceAssignmentConfig(
        cop_distance_threshold_m=threshold_m,
        remove_incomplete_assignments=remove_incomplete,
        require_segment_projection_on_plate=require_projection,
        log_assignment_summary=log_summary,
    )


def _load_platform_motion_config(config_path: Path, *, default_event_xlsm: Path) -> PlatformMotionConfig:
    """Load platform motion correction config for COP export alignment."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    forceplate_cfg = raw.get("forceplate", {})
    if not isinstance(forceplate_cfg, dict):
        raise ValueError("config.forceplate must be a mapping.")

    motion_cfg = forceplate_cfg.get("platform_motion", {})
    if not isinstance(motion_cfg, dict):
        raise ValueError("config.forceplate.platform_motion must be a mapping.")

    enabled = bool(motion_cfg.get("enabled", False))
    marker_velocity_dir_raw = motion_cfg.get("marker_velocity_dir", "data/find_marker_velocity")
    marker_velocity_dir = Path(str(marker_velocity_dir_raw))
    if not marker_velocity_dir.is_absolute():
        marker_velocity_dir = (_REPO_ROOT / marker_velocity_dir).resolve()

    event_xlsm_raw = motion_cfg.get("event_xlsm_source", str(default_event_xlsm))
    event_xlsm_source = Path(str(event_xlsm_raw))
    if not event_xlsm_source.is_absolute():
        event_xlsm_source = (_REPO_ROOT / event_xlsm_source).resolve()
    cli_event_xlsm = Path(default_event_xlsm).resolve()
    if event_xlsm_source != cli_event_xlsm:
        raise ValueError(
            "forceplate.platform_motion.event_xlsm_source must match --event_xlsm. "
            f"Got config={event_xlsm_source}, cli={cli_event_xlsm}."
        )

    travel_distance_raw = motion_cfg.get("travel_distance_m", 0.10)
    try:
        travel_distance_m = float(travel_distance_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("forceplate.platform_motion.travel_distance_m must be numeric.") from exc
    if travel_distance_m <= 0:
        raise ValueError("forceplate.platform_motion.travel_distance_m must be > 0.")

    selection_policy = str(motion_cfg.get("selection_policy", "exact_then_velocity_template")).strip().lower()
    strict_missing_template = _parse_bool(
        motion_cfg.get("strict_missing_template", True),
        field_name="forceplate.platform_motion.strict_missing_template",
    )
    export_debug_columns = _parse_bool(
        motion_cfg.get("export_debug_columns", False),
        field_name="forceplate.platform_motion.export_debug_columns",
    )
    display_rotation_is_plot_only = _parse_bool(
        motion_cfg.get("display_rotation_is_plot_only", True),
        field_name="forceplate.platform_motion.display_rotation_is_plot_only",
    )
    normalize_to_travel_distance = _parse_bool(
        motion_cfg.get("normalize_to_travel_distance", True),
        field_name="forceplate.platform_motion.normalize_to_travel_distance",
    )

    return PlatformMotionConfig(
        enabled=enabled,
        marker_velocity_dir=marker_velocity_dir,
        event_xlsm_source=event_xlsm_source,
        travel_distance_m=travel_distance_m,
        selection_policy=selection_policy,
        strict_missing_template=strict_missing_template,
        export_debug_columns=export_debug_columns,
        display_rotation_is_plot_only=display_rotation_is_plot_only,
        normalize_to_travel_distance=normalize_to_travel_distance,
    )


def _load_xcom_config(config_path: Path) -> dict[str, Any]:
    """Load the platform-corrected xCOM config block."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise XCOMConfigError("Config root must be a mapping.")

    cfg = raw.get("xcom")
    if not isinstance(cfg, dict):
        raise XCOMConfigError("config.xcom must be a mapping.")

    required_fields = {
        "static_window_frames",
        "include_onset_frame",
    }
    missing = sorted(required_fields - set(cfg))
    if missing:
        raise XCOMConfigError(f"config.xcom missing required fields: {missing}")

    try:
        static_window_frames = int(cfg["static_window_frames"])
    except (TypeError, ValueError) as exc:
        raise XCOMConfigError("xcom.static_window_frames must be an integer.") from exc
    if static_window_frames <= 0:
        raise XCOMConfigError("xcom.static_window_frames must be > 0.")

    include_onset_frame = cfg["include_onset_frame"]
    if not isinstance(include_onset_frame, bool):
        raise XCOMConfigError("xcom.include_onset_frame must be a boolean.")

    return {
        "static_window_frames": static_window_frames,
        "include_onset_frame": include_onset_frame,
    }


def _load_joint_angular_kinematics_config(config_path: Path) -> dict[str, Any]:
    """Load angular kinematics smoothing config for velocity/acceleration/jerk."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    signal_cfg = raw.get("signal_processing", {})
    if not isinstance(signal_cfg, dict):
        raise ValueError("config.signal_processing must be a mapping.")

    cfg = signal_cfg.get("joint_angular_kinematics", {})
    if not isinstance(cfg, dict):
        raise ValueError("config.signal_processing.joint_angular_kinematics must be a mapping.")

    enabled = _parse_bool(
        cfg.get("enabled", True),
        field_name="signal_processing.joint_angular_kinematics.enabled",
    )
    try:
        cutoff_hz = float(cfg.get("cutoff_hz", 6.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("signal_processing.joint_angular_kinematics.cutoff_hz must be numeric.") from exc
    if cutoff_hz <= 0:
        raise ValueError("signal_processing.joint_angular_kinematics.cutoff_hz must be > 0.")

    try:
        order = int(cfg.get("order", 4))
    except (TypeError, ValueError) as exc:
        raise ValueError("signal_processing.joint_angular_kinematics.order must be an integer.") from exc
    if order <= 0:
        raise ValueError("signal_processing.joint_angular_kinematics.order must be > 0.")

    sequence = str(cfg.get("sequence", "smooth_each_stage")).strip().lower()
    if sequence != "smooth_each_stage":
        raise ValueError(
            "signal_processing.joint_angular_kinematics.sequence must be 'smooth_each_stage'."
        )

    return {
        "enabled": enabled,
        "cutoff_hz": cutoff_hz,
        "order": order,
        "sequence": sequence,
    }


def _load_upper_body_static_reference_config(config_path: Path) -> dict[str, Any]:
    """Load static-C3D requirement for Trunk/Neck reference angles."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    joint_cfg = raw.get("joint_angles", {})
    if joint_cfg is None:
        joint_cfg = {}
    if not isinstance(joint_cfg, dict):
        raise ValueError("config.joint_angles must be a mapping.")

    static_ref_cfg = joint_cfg.get("upper_body_static_reference", {})
    if static_ref_cfg is None:
        static_ref_cfg = {}
    if not isinstance(static_ref_cfg, dict):
        raise ValueError("config.joint_angles.upper_body_static_reference must be a mapping.")

    require_static_c3d = _parse_bool(
        static_ref_cfg.get("require_static_c3d", True),
        field_name="joint_angles.upper_body_static_reference.require_static_c3d",
    )
    return {"require_static_c3d": require_static_c3d}


def _load_linear_velocity_lowpass_config(config_path: Path) -> dict[str, Any]:
    """Load low-pass config for derivative linear velocities."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    signal_cfg = raw.get("signal_processing", {})
    if not isinstance(signal_cfg, dict):
        raise ValueError("config.signal_processing must be a mapping.")

    if "linear_velocity_lowpass" not in signal_cfg:
        raise ValueError("config.signal_processing.linear_velocity_lowpass is required.")
    cfg = signal_cfg["linear_velocity_lowpass"]
    if not isinstance(cfg, dict):
        raise ValueError("config.signal_processing.linear_velocity_lowpass must be a mapping.")

    enabled = _parse_bool(
        cfg.get("enabled", True),
        field_name="signal_processing.linear_velocity_lowpass.enabled",
    )
    try:
        cutoff_hz = float(cfg.get("cutoff_hz", 6.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("signal_processing.linear_velocity_lowpass.cutoff_hz must be numeric.") from exc
    if cutoff_hz <= 0:
        raise ValueError("signal_processing.linear_velocity_lowpass.cutoff_hz must be > 0.")

    try:
        order = int(cfg.get("order", 4))
    except (TypeError, ValueError) as exc:
        raise ValueError("signal_processing.linear_velocity_lowpass.order must be an integer.") from exc
    if order <= 0:
        raise ValueError("signal_processing.linear_velocity_lowpass.order must be > 0.")

    return {"enabled": enabled, "cutoff_hz": cutoff_hz, "order": order}


def _load_forceplate_lowpass_config(config_path: Path) -> dict[str, Any]:
    """Load native forceplate force/moment low-pass config."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")
    signal_cfg = raw.get("signal_processing", {})
    if not isinstance(signal_cfg, dict):
        raise ValueError("config.signal_processing must be a mapping.")
    if "forceplate_lowpass" not in signal_cfg:
        raise ValueError("config.signal_processing.forceplate_lowpass is required.")
    cfg = signal_cfg["forceplate_lowpass"]
    if not isinstance(cfg, dict):
        raise ValueError("config.signal_processing.forceplate_lowpass must be a mapping.")

    enabled = _parse_bool(
        cfg.get("enabled", True),
        field_name="signal_processing.forceplate_lowpass.enabled",
    )
    try:
        cutoff_hz = float(cfg.get("cutoff_hz", 6.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("signal_processing.forceplate_lowpass.cutoff_hz must be numeric.") from exc
    if cutoff_hz <= 0:
        raise ValueError("signal_processing.forceplate_lowpass.cutoff_hz must be > 0.")
    try:
        order = int(cfg.get("order", 4))
    except (TypeError, ValueError) as exc:
        raise ValueError("signal_processing.forceplate_lowpass.order must be an integer.") from exc
    if order <= 0:
        raise ValueError("signal_processing.forceplate_lowpass.order must be > 0.")

    apply_to = [str(v).strip() for v in cfg.get("apply_to", ["force", "moment"])]
    if apply_to != ["force", "moment"]:
        raise ValueError("signal_processing.forceplate_lowpass.apply_to must be ['force', 'moment'].")
    stage = str(cfg.get("stage", "")).strip()
    expected_stage = "native_analog_after_inertial_subtract"
    if stage != expected_stage:
        raise ValueError(f"signal_processing.forceplate_lowpass.stage must be {expected_stage!r}.")

    return {
        "enabled": enabled,
        "cutoff_hz": cutoff_hz,
        "order": order,
        "apply_to": apply_to,
        "stage": stage,
    }


def _make_timeseries_dataframe(
    *,
    subject: str,
    velocity: float,
    trial: int,
    end_frame: int,
    platform_onset_local: int,
    platform_offset_local: int,
    step_onset_local: int | None,
    COM: np.ndarray,
    vCOM: np.ndarray,
    COM_platform: np.ndarray,
    vCOM_platform: np.ndarray,
    xCOM_platform: np.ndarray,
    mos: Any,
    angles: Any | None,
    forceplate_payload: dict[str, np.ndarray],
    joint_velocity_payload: dict[str, np.ndarray],
    joint_moment_payload: dict[str, np.ndarray],
    upper_body_staticref_angles: UpperBodyStaticNormalizedAngles3D | None = None,
) -> pd.DataFrame:
    """Build one trial's long-format export row block."""

    mocap_frames = np.arange(1, end_frame + 1, dtype=int)
    onset_idx0 = int(platform_onset_local) - 1
    if onset_idx0 < 0 or onset_idx0 >= int(end_frame):
        raise ValueError(
            "platform_onset_local out of range for this trial export window: "
            f"platform_onset_local={platform_onset_local}, end_frame={end_frame}."
        )

    is_platform_onset = mocap_frames == int(platform_onset_local)
    if step_onset_local is None:
        is_step_onset = np.zeros_like(is_platform_onset, dtype=bool)
    else:
        is_step_onset = mocap_frames == int(step_onset_local)

    frame_count = len(mocap_frames)
    payload: dict[str, Any] = {
        "subject": [subject] * frame_count,
        "velocity": [float(velocity)] * frame_count,
        "trial": [int(trial)] * frame_count,
        "platform_onset_local": [int(platform_onset_local)] * frame_count,
        "platform_offset_local": [int(platform_offset_local)] * frame_count,
        "step_onset_local": [None if step_onset_local is None else int(step_onset_local)] * frame_count,
        "analysis_end_local": [int(end_frame)] * frame_count,
        "MocapFrame": mocap_frames,
        "COM_Z": COM[:end_frame, 2],
        "vCOM_Z": vCOM[:end_frame, 2],
        "COM_X": COM_platform[:end_frame, 0],
        "COM_Y": COM_platform[:end_frame, 1],
        "vCOM_X": vCOM_platform[:end_frame, 0],
        "vCOM_Y": vCOM_platform[:end_frame, 1],
        "xCOM_X": xCOM_platform[:end_frame, 0],
        "xCOM_Y": xCOM_platform[:end_frame, 1],
        "BOS_area": mos.BOS_area,
        "BOS_minX": mos.BOS_minX,
        "BOS_maxX": mos.BOS_maxX,
        "BOS_minY": mos.BOS_minY,
        "BOS_maxY": mos.BOS_maxY,
        "MOS_minDist_signed": mos.MOS_signed,
        "MOS_X_v3d": mos.MOS_X_v3d,
        "MOS_Y_v3d": mos.MOS_Y_v3d,
        "Is_platform_onset_frame": is_platform_onset,
        "Is_step_onset_frame": is_step_onset,
    }

    trunk_abs = np.full(end_frame, np.nan, dtype=float)
    neck_abs = np.full(end_frame, np.nan, dtype=float)
    if upper_body_staticref_angles is not None:
        trunk_abs = np.asarray(upper_body_staticref_angles.trunk_X, dtype=float)
        neck_abs = np.asarray(upper_body_staticref_angles.neck_X, dtype=float)

    trunk_y_abs = np.full(end_frame, np.nan, dtype=float)
    trunk_z_abs = np.full(end_frame, np.nan, dtype=float)
    neck_y_abs = np.full(end_frame, np.nan, dtype=float)
    neck_z_abs = np.full(end_frame, np.nan, dtype=float)
    if upper_body_staticref_angles is not None:
        trunk_y_abs = np.asarray(upper_body_staticref_angles.trunk_Y, dtype=float)
        trunk_z_abs = np.asarray(upper_body_staticref_angles.trunk_Z, dtype=float)
        neck_y_abs = np.asarray(upper_body_staticref_angles.neck_Y, dtype=float)
        neck_z_abs = np.asarray(upper_body_staticref_angles.neck_Z, dtype=float)

    if angles is None:
        # Some C3D files may lack required trunk/neck markers (e.g., T10).
        # Keep the trial and export NaNs for joint angles rather than failing
        # the whole batch export.
        angle_cols = [
            "Hip_L_X_deg", "Hip_L_Y_deg", "Hip_L_Z_deg",
            "Hip_R_X_deg", "Hip_R_Y_deg", "Hip_R_Z_deg",
            "Knee_L_X_deg", "Knee_L_Y_deg", "Knee_L_Z_deg",
            "Knee_R_X_deg", "Knee_R_Y_deg", "Knee_R_Z_deg",
            "Ankle_L_X_deg", "Ankle_L_Y_deg", "Ankle_L_Z_deg",
            "Ankle_R_X_deg", "Ankle_R_Y_deg", "Ankle_R_Z_deg",
        ]
        for c in angle_cols:
            payload[f"{c}_abs"] = np.full(end_frame, np.nan, dtype=float)
    else:
        # Joint angles (raw geometry export assembly):
        # - public sign convention is applied after angle/angular kinematics payload assembly
        # - no quiet-standing or platform-onset baseline subtraction
        df_angles = pl.DataFrame(
            {
                "MocapFrame": mocap_frames,
                "Hip_L_X_deg": angles.hip_L_X,
                "Hip_L_Y_deg": angles.hip_L_Y,
                "Hip_L_Z_deg": angles.hip_L_Z,
                "Hip_R_X_deg": angles.hip_R_X,
                "Hip_R_Y_deg": angles.hip_R_Y,
                "Hip_R_Z_deg": angles.hip_R_Z,
                "Knee_L_X_deg": angles.knee_L_X,
                "Knee_L_Y_deg": angles.knee_L_Y,
                "Knee_L_Z_deg": angles.knee_L_Z,
                "Knee_R_X_deg": angles.knee_R_X,
                "Knee_R_Y_deg": angles.knee_R_Y,
                "Knee_R_Z_deg": angles.knee_R_Z,
                "Ankle_L_X_deg": angles.ankle_L_X,
                "Ankle_L_Y_deg": angles.ankle_L_Y,
                "Ankle_L_Z_deg": angles.ankle_L_Z,
                "Ankle_R_X_deg": angles.ankle_R_X,
                "Ankle_R_Y_deg": angles.ankle_R_Y,
                "Ankle_R_Z_deg": angles.ankle_R_Z,
            }
        )
        df_pp, _meta_pp = postprocess_joint_angles(
            df_angles,
            frame_col="MocapFrame",
            unify_lr_sign=False,
            baseline_frames=None,
        )
        angle_cols = [c for c in df_pp.columns if c.endswith("_deg")]
        for c in angle_cols:
            payload[f"{c}_abs"] = df_pp[c].to_numpy()

    payload["Trunk_X_deg_abs"] = trunk_abs
    payload["Trunk_Y_deg_abs"] = trunk_y_abs
    payload["Trunk_Z_deg_abs"] = trunk_z_abs
    payload["Neck_X_deg_abs"] = neck_abs
    payload["Neck_Y_deg_abs"] = neck_y_abs
    payload["Neck_Z_deg_abs"] = neck_z_abs

    for key, values in joint_velocity_payload.items():
        payload[key] = values

    for key, values in joint_moment_payload.items():
        payload[key] = values

    for key, values in forceplate_payload.items():
        payload[key] = values

    return pl.DataFrame(payload).to_pandas()


def _expected_joint_angular_kinematics_cols() -> list[str]:
    joints = ["Hip_L", "Hip_R", "Knee_L", "Knee_R", "Ankle_L", "Ankle_R", "Trunk", "Neck"]
    cols: list[str] = []
    for joint in joints:
        for res in ("ref", "mov"):
            for axis in ("X", "Y", "Z"):
                for suffix in ("deg_s", "deg_s2", "deg_s3"):
                    cols.append(f"{joint}_{res}_{axis}_{suffix}")
    return cols

def _expected_joint_moment_cols() -> list[str]:
    joints = ["Hip_L", "Hip_R", "Knee_L", "Knee_R", "Ankle_L", "Ankle_R", "Trunk", "Neck"]
    cols: list[str] = []
    for joint in joints:
        for axis in ("X", "Y", "Z"):
            cols.append(f"{joint}_ref_{axis}_Nm")
    return cols


def _expected_forceplate_raw_cols(selected_forceplate_ids: list[int]) -> list[str]:
    cols: list[str] = []
    for plate_index_1based in selected_forceplate_ids:
        prefix = f"FP{int(plate_index_1based)}"
        for axis in ("X", "Y", "Z"):
            cols.append(f"{prefix}_GRF_{axis}_N_abs")
        for axis in ("X", "Y", "Z"):
            cols.append(f"{prefix}_GRM_{axis}_Nm_abs")
        cols.append(f"{prefix}_COP_X_m")
        cols.append(f"{prefix}_COP_Y_m")
        cols.append(f"{prefix}_vCOP_X_m_s")
        cols.append(f"{prefix}_vCOP_Y_m_s")
        cols.append(f"{prefix}_ContactValid")
    return cols


def _build_forceplate_raw_payload(
    *,
    per_plate_payloads: list[ForceplateWrenchSeries],
    selected_forceplate_ids: list[int],
    end_frame: int,
    rate_hz: float,
    linear_velocity_lowpass: dict[str, Any] | None,
) -> dict[str, np.ndarray]:
    series_by_plate_id = {int(series.plate_index_1based): series for series in per_plate_payloads}
    payload: dict[str, np.ndarray] = {}

    for plate_index_1based in selected_forceplate_ids:
        plate_index_1based = int(plate_index_1based)
        if plate_index_1based not in series_by_plate_id:
            raise ValueError(f"Missing forceplate series for selected plate: fp{plate_index_1based}")
        series = series_by_plate_id[plate_index_1based]

        prefix = f"FP{plate_index_1based}"
        grf = np.asarray(series.grf_lab[:end_frame], dtype=float)
        grm = np.asarray(series.grm_lab_at_fp_origin[:end_frame], dtype=float)
        payload[f"{prefix}_GRF_X_N_abs"] = grf[:, 0]
        payload[f"{prefix}_GRF_Y_N_abs"] = grf[:, 1]
        payload[f"{prefix}_GRF_Z_N_abs"] = grf[:, 2]
        payload[f"{prefix}_GRM_X_Nm_abs"] = grm[:, 0]
        payload[f"{prefix}_GRM_Y_Nm_abs"] = grm[:, 1]
        payload[f"{prefix}_GRM_Z_Nm_abs"] = grm[:, 2]
        cop_x = np.asarray(series.cop_x_m[:end_frame], dtype=float)
        cop_y = np.asarray(series.cop_y_m[:end_frame], dtype=float)
        payload[f"{prefix}_COP_X_m"] = cop_x
        payload[f"{prefix}_COP_Y_m"] = cop_y
        contact_valid = np.asarray(series.valid_contact_mask[:end_frame], dtype=bool)
        vcop_valid = contact_valid & np.isfinite(cop_x) & np.isfinite(cop_y)
        vcop = np.column_stack(
            [
                _gradient_finite_runs(np.where(vcop_valid, cop_x, np.nan), 1.0 / float(rate_hz)),
                _gradient_finite_runs(np.where(vcop_valid, cop_y, np.nan), 1.0 / float(rate_hz)),
            ]
        )
        cfg = linear_velocity_lowpass or {}
        if bool(cfg.get("enabled", False)):
            vcop = butter_lowpass_filter_finite_segments(
                vcop,
                cutoff_hz=float(cfg.get("cutoff_hz", 6.0)),
                fs=float(rate_hz),
                order=int(cfg.get("order", 4)),
            )
        payload[f"{prefix}_vCOP_X_m_s"] = vcop[:, 0]
        payload[f"{prefix}_vCOP_Y_m_s"] = vcop[:, 1]
        payload[f"{prefix}_ContactValid"] = contact_valid

    missing = [c for c in _expected_forceplate_raw_cols(selected_forceplate_ids) if c not in payload]
    if missing:
        raise RuntimeError(f"Forceplate raw payload missing expected columns: {missing}")
    return payload


def _gradient_finite_runs(values: np.ndarray, dt: float) -> np.ndarray:
    """Differentiate finite contiguous runs and keep invalid gaps as NaN."""
    arr = np.asarray(values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    finite = np.isfinite(arr)
    n = int(arr.shape[0])
    start = 0
    while start < n:
        while start < n and not finite[start]:
            start += 1
        if start >= n:
            break
        end = start
        while end < n and finite[end]:
            end += 1
        if end - start >= 2:
            out[start:end] = np.gradient(arr[start:end], float(dt), edge_order=1)
        start = end
    return out


def _nan_joint_moment_payload_all(end_frame: int) -> dict[str, np.ndarray]:
    return {c: np.full(int(end_frame), np.nan, dtype=float) for c in _expected_joint_moment_cols()}


def _forceplate_selection_text(indices_1based: list[int]) -> str:
    return ",".join([f"fp{idx}" for idx in indices_1based])


def _compute_inverse_dynamics_payload(
    *,
    c3d_file: Path,
    subject: str,
    trial: int,
    selected_forceplate_ids: list[int],
    velocity: float,
    points: np.ndarray,
    labels: list[str],
    rate_hz: float,
    end_frame: int,
    platform_onset_local: int,
    platform_offset_local: int,
    fp_inertial_templates: dict[int, Any],
    fp_inertial_policy: str,
    fp_inertial_qc_fz_threshold_n: float,
    fp_inertial_qc_margin_m: float,
    fp_inertial_qc_strict: bool,
    fp_corner_overrides: dict[int, np.ndarray] | None,
    platform_motion_config: PlatformMotionConfig | None,
    platform_motion_library: PlatformMotionLibrary | None,
    linear_velocity_lowpass: dict[str, Any] | None,
    forceplate_lowpass: dict[str, Any],
) -> tuple[list[int], dict[str, Any], dict[str, Any]]:
    """Build the forceplate payload consumed by inverse dynamics.

    The returned `ForceplateWrenchSeries` objects carry inertial-corrected
    Stage01 GRF/GRM plus absolute COP. Public platform-corrected COM/xCOM
    exports reuse the same platform-motion series later, but they are not fed
    directly into the joint-moment functions.
    """

    fp_coll = read_force_platforms(c3d_file)
    fp_coll = apply_force_platform_corner_overrides(fp_coll, fp_corner_overrides)
    analog_avg = fp_coll.analog.values
    analog_raw = fp_coll.analog_raw
    if analog_raw is None:
        raise ValueError(f"Native analog forceplate stream is missing for {c3d_file.name}.")
    n_frames = int(points.shape[0])
    if analog_avg.shape[0] != n_frames:
        raise ValueError(
            f"Analog frames ({analog_avg.shape[0]}) != point frames ({n_frames}). "
            "Check that C3D is trimmed consistently."
        )
    if analog_raw.values.shape[0] != n_frames:
        raise ValueError(
            f"Raw analog frames ({analog_raw.values.shape[0]}) != point frames ({n_frames}). "
            "Check that C3D is trimmed consistently."
        )

    frames0 = np.arange(n_frames, dtype=int)
    onset0 = int(platform_onset_local) - 1
    offset0 = int(platform_offset_local) - 1
    time_from_onset = (frames0 - onset0) / float(rate_hz)

    end = int(end_frame)
    if onset0 < 0 or onset0 >= end:
        raise ValueError(
            "platform_onset_local out of range for forceplate payload window: "
            f"platform_onset_local={platform_onset_local}, onset0={onset0}, end_frame={end_frame}."
        )

    platform_motion_series: PlatformMotionSeries = zero_platform_motion_series(n_frames)
    if platform_motion_config is not None and bool(platform_motion_config.enabled):
        if platform_motion_library is None:
            raise RuntimeError("platform_motion is enabled but library was not loaded.")
        selected_template = select_platform_motion_for_trial(
            library=platform_motion_library,
            subject=str(subject),
            velocity=float(velocity),
            trial=int(trial),
            selection_policy=str(platform_motion_config.selection_policy),
            strict_missing_template=bool(platform_motion_config.strict_missing_template),
        )
        platform_motion_series = align_platform_motion_to_trial(
            selected=selected_template,
            frame_count=n_frames,
            platform_onset_local=int(platform_onset_local),
            platform_offset_local=int(platform_offset_local),
            rate_hz=float(rate_hz),
        )
        logger.info(
            "platform_motion applied for %s: source_kind=%s, source_name=%s",
            c3d_file.name,
            platform_motion_series.source_kind,
            platform_motion_series.source_name,
        )

    selected_platforms = select_force_platforms(fp_coll.platforms, selected_forceplate_ids)
    selected_text = _forceplate_selection_text(selected_forceplate_ids)
    logger.info("inverse-dynamics forceplates from config: [%s]", selected_text)

    per_plate_payloads: list[ForceplateWrenchSeries] = []
    per_plate_public_payloads: list[ForceplateWrenchSeries] = []
    debug_payload: dict[str, Any] = {}
    for fp in selected_platforms:
        idx = fp.channel_indices_0based.astype(int)
        force_moment_raw = np.asarray(analog_raw.values[:, :, idx], dtype=float).reshape((-1, 6))
        F_raw = force_moment_raw[:, 0:3]
        M_raw = force_moment_raw[:, 3:6]
        F_stage01_raw, M_stage01_raw = transform_force_moment_to_stage01(
            F_in=F_raw,
            M_in=M_raw,
        )

        force_moment_stage01 = np.column_stack([F_stage01_raw, M_stage01_raw])
        force_moment_shared_sign = -1.0 * force_moment_stage01
        context = (
            f"{c3d_file.name} subject={subject} velocity={velocity} "
            f"trial={trial} fp{fp.index_1based}"
        )
        force_moment_corrected_raw, inertial_info = apply_forceplate_inertial_subtract_raw(
            force_moment_shared_sign,
            velocity=float(velocity),
            onset_frame0=int(onset0),
            offset_frame0=int(offset0),
            samples_per_frame=int(analog_raw.samples_per_frame),
            templates=fp_inertial_templates,
            missing_policy=str(fp_inertial_policy),
            force_platform=fp,
            qc_fz_threshold_n=float(fp_inertial_qc_fz_threshold_n),
            qc_margin_m=float(fp_inertial_qc_margin_m),
        )
        if not inertial_info.get("applied"):
            raise ValueError(
                "Forceplate inertial subtract did not apply "
                f"for {c3d_file.name} / fp{fp.index_1based} "
                f"(reason={inertial_info.get('reason')}, policy={inertial_info.get('missing_policy')})."
            )
        if inertial_info.get("qc_failed"):
            msg = (
                "[WARN] Forceplate inertial subtract QC failed "
                f"for {c3d_file.name} / fp{fp.index_1based} "
                f"(COP in-bounds after={inertial_info.get('after_qc_cop_in_bounds_frac')}). "
                "Check axis transform / templates."
            )
            if fp_inertial_qc_strict:
                raise ValueError(msg)
            logger.warning("%s", msg)

        if bool(forceplate_lowpass.get("enabled", False)):
            force_moment_mocap = filter_force_moment_native_to_mocap(
                force_moment_corrected_raw,
                sample_rate_hz=float(analog_raw.rate_hz),
                samples_per_frame=int(analog_raw.samples_per_frame),
                cutoff_hz=float(forceplate_lowpass.get("cutoff_hz", 6.0)),
                order=int(forceplate_lowpass.get("order", 4)),
                context=context,
            )
        else:
            force_moment_mocap = force_moment_corrected_raw.reshape(
                (-1, int(analog_raw.samples_per_frame), 6)
            ).mean(axis=1)

        F_stage01 = force_moment_mocap[:, 0:3]
        M_stage01 = force_moment_mocap[:, 3:6]
        cop_stage01_xy = compute_cop_stage01_xy(
            F_stage01=F_stage01,
            M_stage01=M_stage01,
        )
        cop_x_abs_static = cop_stage01_xy[:, 0] + float(fp.origin_lab[0])
        cop_y_abs_static = cop_stage01_xy[:, 1] + float(fp.origin_lab[1])
        disp_xyz = np.asarray(platform_motion_series.disp_xyz_m, dtype=float)
        cop_x_abs = cop_x_abs_static + disp_xyz[:, 0]
        cop_y_abs = cop_y_abs_static + disp_xyz[:, 1]
        cop_x_public = align_public_cop_ap_x_to_marker(
            cop_x_m=cop_x_abs,
            platform_disp_x_m=disp_xyz[:, 0],
        )
        fz = np.asarray(F_stage01[:, 2], dtype=float)
        valid_contact_mask = (
            np.isfinite(cop_stage01_xy[:, 0])
            & np.isfinite(cop_stage01_xy[:, 1])
            & (np.abs(fz) >= float(fp_inertial_qc_fz_threshold_n))
        )

        if (
            platform_motion_config is not None
            and bool(platform_motion_config.enabled)
            and bool(platform_motion_config.export_debug_columns)
        ):
            prefix = f"FP{int(fp.index_1based)}"
            debug_payload[f"{prefix}_COP_X_staticOrigin_m"] = np.asarray(cop_x_abs_static[:end], dtype=float)
            debug_payload[f"{prefix}_COP_Y_staticOrigin_m"] = np.asarray(cop_y_abs_static[:end], dtype=float)
            debug_payload[f"{prefix}_COP_X_plate_m"] = np.asarray(cop_stage01_xy[:end, 0], dtype=float)
            debug_payload[f"{prefix}_COP_Y_plate_m"] = np.asarray(cop_stage01_xy[:end, 1], dtype=float)

        # Joint moments consume corrected Stage01 kinetics and the absolute COP
        # derived from that same corrected source.
        per_plate_payloads.append(
            ForceplateWrenchSeries(
                plate_index_1based=int(fp.index_1based),
                fp_origin_lab=np.asarray(fp.origin_lab, dtype=float),
                grf_lab=np.asarray(F_stage01[:end], dtype=float),
                grm_lab_at_fp_origin=np.asarray(M_stage01[:end], dtype=float),
                cop_x_m=np.asarray(cop_x_abs[:end], dtype=float),
                cop_y_m=np.asarray(cop_y_abs[:end], dtype=float),
                valid_contact_mask=np.asarray(valid_contact_mask[:end], dtype=bool),
                corners_lab=np.asarray(fp.corners_lab, dtype=float),
            )
        )
        per_plate_public_payloads.append(
            ForceplateWrenchSeries(
                plate_index_1based=int(fp.index_1based),
                fp_origin_lab=np.asarray(fp.origin_lab, dtype=float),
                grf_lab=np.asarray(F_stage01[:end], dtype=float),
                grm_lab_at_fp_origin=np.asarray(M_stage01[:end], dtype=float),
                cop_x_m=np.asarray(cop_x_public[:end], dtype=float),
                cop_y_m=np.asarray(cop_y_abs[:end], dtype=float),
                valid_contact_mask=np.asarray(valid_contact_mask[:end], dtype=bool),
                corners_lab=np.asarray(fp.corners_lab, dtype=float),
            )
        )

    mode = "single_plate_strict" if len(selected_platforms) == 1 else "multi_plate_v3d"
    logger.info("mode=%s", mode)
    if mode == "single_plate_strict":
        logger.info("lower-limb torque/joint moments skipped because only one forceplate was selected")
        logger.info("trunk/neck joint moments are preserved from the single-plate upper-body path (when available)")

    payload: dict[str, Any] = {
        "time_from_platform_onset_s": time_from_onset[:end],
        "inverse_dynamics_forceplates": [selected_text] * end,
        "inverse_dynamics_mode": [mode] * end,
    }
    motion_applied = bool(
        platform_motion_config
        and platform_motion_config.enabled
        and str(platform_motion_series.source_kind) != "none"
    )
    payload["platform_motion_applied"] = [motion_applied] * end
    payload["platform_motion_source_kind"] = [str(platform_motion_series.source_kind)] * end
    payload["platform_motion_source_name"] = [str(platform_motion_series.source_name)] * end
    if platform_motion_config is not None and bool(platform_motion_config.enabled):
        payload["PlatformDisp_X_m"] = np.asarray(platform_motion_series.disp_xyz_m[:end, 0], dtype=float)
        payload["PlatformDisp_Y_m"] = np.asarray(platform_motion_series.disp_xyz_m[:end, 1], dtype=float)
        payload["PlatformDisp_Z_m"] = np.asarray(platform_motion_series.disp_xyz_m[:end, 2], dtype=float)
        payload["PlatformVel_X_m_s"] = np.asarray(platform_motion_series.vel_xyz_m_s[:end, 0], dtype=float)
        payload["PlatformVel_Y_m_s"] = np.asarray(platform_motion_series.vel_xyz_m_s[:end, 1], dtype=float)
        payload["PlatformVel_Z_m_s"] = np.asarray(platform_motion_series.vel_xyz_m_s[:end, 2], dtype=float)
        payload["PlatformAcc_X_m_s2"] = np.asarray(platform_motion_series.acc_xyz_m_s2[:end, 0], dtype=float)
        payload["PlatformAcc_Y_m_s2"] = np.asarray(platform_motion_series.acc_xyz_m_s2[:end, 1], dtype=float)
        payload["PlatformAcc_Z_m_s2"] = np.asarray(platform_motion_series.acc_xyz_m_s2[:end, 2], dtype=float)
        if bool(platform_motion_config.export_debug_columns):
            payload.update(debug_payload)
    payload.update(
        _build_forceplate_raw_payload(
            per_plate_payloads=per_plate_public_payloads,
            selected_forceplate_ids=selected_forceplate_ids,
            end_frame=end,
            rate_hz=float(rate_hz),
            linear_velocity_lowpass=linear_velocity_lowpass,
        )
    )

    raw_wrench_payload = {
        "mode": mode,
        "forceplates": per_plate_payloads,
        "platform_motion_series": platform_motion_series,
    }
    return list(selected_forceplate_ids), payload, raw_wrench_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Batch export unified time series (MOS/COM/xCOM/BOS + joint angles + inverse dynamics meta) from C3D files.\n"
            "\n"
            "Output is a long-format CSV: one row per subject-velocity-trial x MocapFrame.\n"
            "\n"
            "Notes:\n"
            "- Exports the full trimmed C3D range.\n"
            "- FORCE_PLATFORM/ANALOG is required (forceplates); missing forceplate aborts the run.\n"
        )
    )
    parser.add_argument("--c3d_dir", required=True, help="Directory containing C3D files (recursive).")
    parser.add_argument("--event_xlsm", required=True, help="Event workbook (perturb_inform.xlsm).")
    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config.yaml"),
        help="Config YAML path (forceplate.coordination overrides + inverse-dynamics plate selection).",
    )
    parser.add_argument(
        "--out_csv",
        default=str(_REPO_ROOT / "output" / "all_trials_timeseries.csv"),
        help="Output CSV path (default: output/all_trials_timeseries.csv).",
    )
    parser.add_argument(
        "--pre_frames",
        type=int,
        default=100,
        help="Assumed pre-frames used when trimming mocap around platform onset (default: 100).",
    )
    parser.add_argument(
        "--fp_inertial_templates",
        default="src/replace_v3d/torque/assets/fp_inertial_templates.npz",
        help="NPZ created by scripts/20_torque_build_fp_inertial_templates.py (repo-relative OK)",
    )
    parser.add_argument(
        "--fp_inertial_policy",
        choices=["skip", "nearest", "interpolate"],
        default="skip",
        help="If template for this velocity is missing: skip | nearest | interpolate",
    )
    parser.add_argument(
        "--fp_inertial_qc_fz_threshold",
        type=float,
        default=20.0,
        help="QC threshold (N) for COP-in-bounds check",
    )
    parser.add_argument(
        "--fp_inertial_qc_margin_m",
        type=float,
        default=0.0,
        help="QC margin (m) added to plate bounds when checking COP",
    )
    parser.add_argument(
        "--fp_inertial_qc_strict",
        action="store_true",
        help="If QC fails after subtraction, raise instead of warning.",
    )
    parser.add_argument(
        "--skip_unmatched",
        action="store_true",
        help="Skip subject/event matching failures and continue batch processing (torque forceplate failures still abort).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV if it already exists.",
    )
    parser.add_argument(
        "--backup_on_overwrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If --overwrite and output exists, move it to a .bak_TIMESTAMP file first (default: enabled).",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="CSV text encoding (default: utf-8-sig; recommended for Korean text in Excel).",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional cap on number of C3D files (for quick checks).",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    c3d_dir = Path(args.c3d_dir)
    event_xlsm = Path(args.event_xlsm)
    config_path = Path(args.config)
    out_csv = Path(args.out_csv)
    pre_frames = int(args.pre_frames)

    if not c3d_dir.exists():
        raise FileNotFoundError(f"C3D directory not found: {c3d_dir}")
    if not event_xlsm.exists():
        raise FileNotFoundError(f"Event workbook not found: {event_xlsm}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    if out_csv.exists():
        if args.overwrite:
            if args.backup_on_overwrite:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = out_csv.with_name(f"{out_csv.name}.bak_{timestamp}")
                out_csv.replace(backup_path)
                logger.info("Existing output backed up: %s", backup_path)
            else:
                out_csv.unlink()
        else:
            raise FileExistsError(f"Output already exists: {out_csv}. Use --overwrite to replace it.")

    all_c3d_files = iter_c3d_files(c3d_dir)
    c3d_files, static_by_subject = _split_c3d_files_for_batch(all_c3d_files)
    fallback_static_dir = c3d_dir.parent / "static_data"
    if fallback_static_dir.exists() and fallback_static_dir != c3d_dir:
        _, fallback_static_by_subject = _split_c3d_files_for_batch(iter_c3d_files(fallback_static_dir))
        for subject, path in fallback_static_by_subject.items():
            if subject in static_by_subject and static_by_subject[subject] != path:
                raise ValueError(
                    f"Conflicting static files for subject {subject!r}: "
                    f"{static_by_subject[subject]} and {path}"
                )
            static_by_subject.setdefault(subject, path)
    if args.max_files is not None:
        c3d_files = c3d_files[: int(args.max_files)]
    if not c3d_files:
        raise FileNotFoundError(f"No .c3d files found under {c3d_dir}")

    header_written = False
    processed = 0
    skipped = 0

    tmpl_path = Path(args.fp_inertial_templates)
    if not tmpl_path.is_absolute():
        tmpl_path = _REPO_ROOT / tmpl_path
    if not tmpl_path.exists():
        raise FileNotFoundError(f"Inertial templates not found: {tmpl_path}")
    fp_inertial_templates = load_forceplate_inertial_templates(tmpl_path)
    fp_corner_overrides = _load_forceplate_corner_overrides(config_path)
    inverse_dynamics_forceplate_ids = _load_inverse_dynamics_forceplate_selection(config_path)
    force_assignment_config = _load_force_assignment_config(config_path)
    platform_motion_config = _load_platform_motion_config(
        config_path,
        default_event_xlsm=event_xlsm,
    )
    xcom_config = _load_xcom_config(config_path)
    linear_velocity_lowpass_config = _load_linear_velocity_lowpass_config(config_path)
    forceplate_lowpass_config = _load_forceplate_lowpass_config(config_path)
    joint_angular_kinematics_config = _load_joint_angular_kinematics_config(config_path)
    upper_body_static_reference_config = _load_upper_body_static_reference_config(config_path)
    require_upper_body_static_c3d = bool(upper_body_static_reference_config["require_static_c3d"])
    platform_motion_library: PlatformMotionLibrary | None = None
    if bool(platform_motion_config.enabled):
        platform_motion_library = load_platform_motion_library(platform_motion_config)
        logger.info(
            "platform_motion enabled: marker_files=%s, selection_policy=%s, strict_missing_template=%s",
            len(platform_motion_library.marker_files),
            platform_motion_config.selection_policy,
            platform_motion_config.strict_missing_template,
        )
        if bool(platform_motion_config.display_rotation_is_plot_only):
            logger.info("platform_motion note: plot rotation (CCW90) is display-only; CSV COP is already corrected.")
    if fp_corner_overrides:
        enabled = ", ".join([f"FP{idx}" for idx in sorted(fp_corner_overrides.keys())])
        logger.info("forceplate corner override enabled: %s", enabled)

    trial_meta_lookup: dict[str, dict[str, Any]] = {}
    trial_meta_table = _build_trial_meta_table(event_xlsm)
    for row in trial_meta_table.iter_rows(named=True):
        trial_key = build_trial_key(
            str(row["subject"]).strip(),
            float(row["velocity"]),
            int(row["trial"]),
        )
        trial_meta_lookup[trial_key] = {
            "age_group": row["age_group"],
            "주손 or 주발": row["주손 or 주발"],
            "dominant_side": row["dominant_side"],
            "non_dominant_side": row["non_dominant_side"],
            "step_TF": row["step_TF"],
            "state": row["state"],
            "filter_pass": row["filter_pass"],
        }
    logger.info(
        "trial meta attached: subjects=%s, trials=%s",
        trial_meta_table.select("subject").unique().height,
        trial_meta_table.height,
    )

    missing_static_subjects = _validate_static_lookup_for_dynamic_subjects(c3d_files, static_by_subject, event_xlsm)
    if missing_static_subjects:
        missing_action = (
            "those files will be skipped"
            if require_upper_body_static_c3d
            else "Trunk/Neck static-reference angles will be exported as NaN for those files"
        )
        logger.warning(
            "Static trial missing for %s dynamic subject-trial(s); %s: %s",
            len(missing_static_subjects),
            missing_action,
            "; ".join(sorted(missing_static_subjects)),
        )
    static_ref_cache: dict[str, UpperBodyStaticReference | None] = {}

    for c3d_file in c3d_files:
        # Subject/token + events matching can be skipped. Forceplates must abort.
        try:
            subject_token, velocity, trial = parse_subject_velocity_trial_from_filename(c3d_file.name)
            subject = resolve_subject_from_token(event_xlsm, subject_token)
        except Exception as exc:
            message = f"[SKIP] {c3d_file.name}: {exc}"
            if args.skip_unmatched:
                skipped += 1
                logger.warning("%s", message)
                continue
            raise RuntimeError(f"Failed on file '{c3d_file}': {exc}") from exc

        trial_key = build_trial_key(str(subject).strip(), float(velocity), int(trial))
        trial_meta = trial_meta_lookup.get(trial_key)
        subject_key = str(subject).strip()
        static_path = static_by_subject.get(subject_key)
        if static_path is None and require_upper_body_static_c3d:
            skipped += 1
            logger.warning(
                "[SKIP] %s: missing static trial for resolved subject %r",
                c3d_file.name,
                subject_key,
            )
            continue

        try:
            body_mass_kg = load_subject_body_mass_kg(event_xlsm, subject)

            events = load_trial_events(
                event_xlsm=event_xlsm,
                subject=subject,
                velocity=velocity,
                trial=trial,
                pre_frames=pre_frames,
                sheet_name="platform",
            )
        except Exception as exc:
            message = f"[SKIP] {c3d_file.name}: {exc}"
            if args.skip_unmatched:
                skipped += 1
                logger.warning("%s", message)
                continue
            raise RuntimeError(f"Failed on file '{c3d_file}': {exc}") from exc

        # Read points
        try:
            c3d = read_c3d_points(c3d_file)
        except Exception as exc:
            message = f"[SKIP] {c3d_file.name}: cannot read C3D points ({exc})"
            if args.skip_unmatched:
                skipped += 1
                logger.warning("%s", message)
                continue
            raise RuntimeError(f"Failed on file '{c3d_file}': {exc}") from exc

        rate_hz = float(c3d.rate_hz)
        dt = 1.0 / rate_hz
        total_frames = int(c3d.points.shape[0])

        end_frame = total_frames
        end_frame = max(1, min(end_frame, total_frames))

        # Forceplate extraction requires FORCE_PLATFORM/ANALOG; always abort on failure.
        try:
            force_plate_used, forceplate_payload, raw_wrench_payload = _compute_inverse_dynamics_payload(
                c3d_file=c3d_file,
                subject=str(subject),
                trial=int(trial),
                selected_forceplate_ids=inverse_dynamics_forceplate_ids,
                velocity=float(velocity),
                points=c3d.points,
                labels=c3d.labels,
                rate_hz=rate_hz,
                end_frame=end_frame,
                platform_onset_local=int(events.platform_onset_local),
                platform_offset_local=int(events.platform_offset_local),
                fp_inertial_templates=fp_inertial_templates,
                fp_inertial_policy=str(args.fp_inertial_policy),
                fp_inertial_qc_fz_threshold_n=float(args.fp_inertial_qc_fz_threshold),
                fp_inertial_qc_margin_m=float(args.fp_inertial_qc_margin_m),
                fp_inertial_qc_strict=bool(args.fp_inertial_qc_strict),
                fp_corner_overrides=fp_corner_overrides,
                platform_motion_config=platform_motion_config,
                platform_motion_library=platform_motion_library,
                linear_velocity_lowpass=linear_velocity_lowpass_config,
                forceplate_lowpass=forceplate_lowpass_config,
            )
        except Exception as exc:
            logger.exception(
                "[ID][FAIL] file=%s subject=%s velocity=%s trial=%s forceplates=%s",
                c3d_file.name,
                subject,
                velocity,
                trial,
                inverse_dynamics_forceplate_ids,
            )
            raise RuntimeError(f"Forceplate extraction failed for '{c3d_file.name}': {exc}") from exc

        # Remaining computations can be skipped if requested.
        try:
            params = COMModelParams()
            COM = compute_whole_body_com(c3d.points, c3d.labels, params=params)
            vCOM = derivative(COM, dt=dt)
            static_xcom = compute_static_xcom_params(
                COM,
                platform_onset_local=int(events.platform_onset_local),
                static_window_frames=int(xcom_config["static_window_frames"]),
                include_onset_frame=bool(xcom_config["include_onset_frame"]),
            )
            platform_motion_series = raw_wrench_payload["platform_motion_series"]
            platform_series = build_platform_com_velocity_series(
                COM,
                vCOM,
                platform_disp=np.asarray(platform_motion_series.disp_xyz_m, dtype=float),
                platform_vel=np.asarray(platform_motion_series.vel_xyz_m_s, dtype=float),
                tau_xcom_s=float(static_xcom.tau_xcom_s),
                linear_velocity_lowpass=linear_velocity_lowpass_config,
                rate_hz=rate_hz,
            )
            vCOM_export = np.asarray(vCOM, dtype=float).copy()
            if bool(linear_velocity_lowpass_config.get("enabled", False)):
                vCOM_export[:, 2] = butter_lowpass_filter_finite_segments(
                    vCOM_export[:, 2],
                    cutoff_hz=float(linear_velocity_lowpass_config.get("cutoff_hz", 6.0)),
                    fs=float(rate_hz),
                    order=int(linear_velocity_lowpass_config.get("order", 4)),
                )

            mos = compute_mos_timeseries(
                points=c3d.points,
                labels=c3d.labels,
                xcom=platform_series.xcom_platform,
                vcom=platform_series.vcom_platform,
                end_frame=end_frame,
                platform_disp=np.asarray(platform_motion_series.disp_xyz_m, dtype=float),
            )

            angles = None
            frames = None
            joint_centers = None
            try:
                angles, frames, joint_centers = compute_v3d_joint_angles_with_frames(
                    c3d.points,
                    c3d.labels,
                    end_frame=end_frame,
                )
            except Exception as exc:
                # Keep exporting COM/COP/GRF/MoS for trials that lack required
                # joint-angle markers (e.g., T10). Export NaNs for joint angles.
                logger.warning("Joint angle computation skipped for %s: %s", c3d_file.name, exc)

            upper_body_staticref_angles = None

            static_ref = static_ref_cache.get(subject_key)
            if static_path is None:
                static_ref_cache[subject_key] = None
                logger.warning(
                    "Upper-body static-reference angles exported as NaN for %s: missing static C3D",
                    c3d_file.name,
                )
                static_ref = None
            elif subject_key not in static_ref_cache:
                try:
                    static_c3d = read_c3d_points(static_path)
                    static_ref = compute_upper_body_static_reference(static_c3d.points, static_c3d.labels)
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to compute upper-body static reference for {subject_key!r} "
                        f"from '{static_path.name}': {exc}"
                    ) from exc
                static_ref_cache[subject_key] = static_ref
            if frames is not None and static_ref is not None:
                upper_body_staticref_angles = compute_upper_body_static_normalized_angles(frames, static_ref)

            joint_velocity_payload: dict[str, np.ndarray]
            if frames is None:
                joint_velocity_payload = {
                    c: np.full(end_frame, np.nan, dtype=float)
                    for c in _expected_joint_angular_kinematics_cols()
                }
            else:
                joint_velocity_payload = compute_joint_angular_kinematics_columns(
                    frames,
                    rate_hz=rate_hz,
                    smoothing=joint_angular_kinematics_config,
                )

            joint_moment_payload: dict[str, np.ndarray]
            if raw_wrench_payload["mode"] == "single_plate_strict":
                if frames is None or joint_centers is None or body_mass_kg is None:
                    joint_moment_payload = _nan_joint_moment_payload_all(end_frame)
                    if body_mass_kg is None:
                        logger.warning(
                            "Joint moment computation skipped for %s: body mass missing in meta sheet",
                            c3d_file.name,
                        )
                else:
                    try:
                        fp_series: ForceplateWrenchSeries = raw_wrench_payload["forceplates"][0]
                        single_plate_joint_moment_payload = compute_joint_moment_columns(
                            points=c3d.points,
                            labels=c3d.labels,
                            frames=frames,
                            joint_centers=joint_centers,
                            rate_hz=rate_hz,
                            body_mass_kg=float(body_mass_kg),
                            fp_origin_lab=fp_series.fp_origin_lab,
                            grf_lab=fp_series.grf_lab,
                            grm_lab_at_fp_origin=fp_series.grm_lab_at_fp_origin,
                            cop_x_m=fp_series.cop_x_m,
                            cop_y_m=fp_series.cop_y_m,
                        )
                        joint_moment_payload = _mask_lower_limb_joint_moment_payload(
                            single_plate_joint_moment_payload
                        )
                    except Exception as exc:
                        logger.warning(
                            "Joint moment computation skipped for %s: single-plate upper-body inverse dynamics failed (%s)",
                            c3d_file.name,
                            exc,
                        )
                        joint_moment_payload = _nan_joint_moment_payload_all(end_frame)
            elif frames is None or joint_centers is None or body_mass_kg is None:
                joint_moment_payload = _nan_joint_moment_payload_all(end_frame)
                if body_mass_kg is None:
                    logger.warning(
                        "Joint moment computation skipped for %s: body mass missing in meta sheet",
                        c3d_file.name,
                    )
            else:
                try:
                    joint_moment_payload = compute_joint_moment_columns_multi(
                        points=c3d.points,
                        labels=c3d.labels,
                        frames=frames,
                        joint_centers=joint_centers,
                        rate_hz=rate_hz,
                        body_mass_kg=float(body_mass_kg),
                        forceplates=raw_wrench_payload["forceplates"],
                        assignment_config=force_assignment_config,
                    )
                except Exception as exc:
                    logger.exception(
                        "[ID][multi][FAIL] file=%s subject=%s velocity=%s trial=%s forceplates=%s",
                        c3d_file.name,
                        subject,
                        velocity,
                        trial,
                        inverse_dynamics_forceplate_ids,
                    )
                    raise InverseDynamicsError(
                        f"Inverse dynamics (multi-plate) failed for '{c3d_file.name}'"
                    ) from exc
                if all(bool(np.all(np.isnan(v))) for v in joint_moment_payload.values()):
                    logger.warning(
                        "Joint moment computation returned all-NaN for %s (check COP/markers/labels)",
                        c3d_file.name,
                    )

            df_ts = _make_timeseries_dataframe(
                subject=subject,
                velocity=velocity,
                trial=trial,
                end_frame=end_frame,
                platform_onset_local=int(events.platform_onset_local),
                platform_offset_local=int(events.platform_offset_local),
                step_onset_local=None if events.step_onset_local is None else int(events.step_onset_local),
                COM=COM,
                vCOM=vCOM_export,
                COM_platform=platform_series.com_platform,
                vCOM_platform=platform_series.vcom_platform,
                xCOM_platform=platform_series.xcom_platform,
                mos=mos,
                angles=angles,
                forceplate_payload=forceplate_payload,
                joint_velocity_payload=joint_velocity_payload,
                joint_moment_payload=joint_moment_payload,
                upper_body_staticref_angles=upper_body_staticref_angles,
            )
            if trial_meta is not None:
                for meta_col, meta_val in trial_meta.items():
                    df_ts[meta_col] = meta_val
            df_ts = apply_public_joint_sign_convention(df_ts)
            df_ts = add_dominance_alias_columns(df_ts)

            header_written = append_rows_to_csv(
                out_csv,
                df_ts,
                header_written=header_written,
                encoding=str(args.encoding),
            )
            processed += 1
        except Exception as exc:
            if isinstance(exc, InverseDynamicsError):
                logger.exception(
                    "[FAIL][ID] file=%s subject=%s velocity=%s trial=%s mode=%s forceplates=%s",
                    c3d_file.name,
                    subject,
                    velocity,
                    trial,
                    raw_wrench_payload.get("mode"),
                    inverse_dynamics_forceplate_ids,
                )
                raise RuntimeError(f"Inverse dynamics failed on file '{c3d_file}': {exc}") from exc
            message = f"[SKIP] {c3d_file.name}: {exc}"
            if args.skip_unmatched:
                skipped += 1
                logger.warning("%s", message)
                continue
            logger.exception(
                "[FAIL] file=%s subject=%s velocity=%s trial=%s mode=%s forceplates=%s",
                c3d_file.name,
                subject,
                velocity,
                trial,
                raw_wrench_payload.get("mode"),
                inverse_dynamics_forceplate_ids,
            )
            raise RuntimeError(f"Failed on file '{c3d_file}': {exc}") from exc

    logger.info("Saved: %s", out_csv)
    logger.info("Processed files: %s", processed)
    logger.info("Skipped files: %s", skipped)


if __name__ == "__main__":
    main()

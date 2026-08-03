"""Build platform motion series from marker CSV templates.

Loads marker-library CSV files, selects exact-trial or same-velocity templates,
and aligns displacement/velocity/acceleration to a target trial window.
Used to export corrected absolute COP in the batch pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from replace_v3d.io.events_excel import (
    load_trial_events,
    parse_subject_velocity_trial_from_filename,
)


def _normalize_subject(value: str) -> str:
    return str(value).strip()


def _normalize_velocity(value: float) -> float:
    return float(round(float(value), 6))


@dataclass(frozen=True)
class TrialKey:
    subject: str
    velocity: float
    trial: int

    @classmethod
    def from_values(cls, subject: str, velocity: float, trial: int) -> "TrialKey":
        return cls(
            subject=_normalize_subject(subject),
            velocity=_normalize_velocity(float(velocity)),
            trial=int(trial),
        )


@dataclass(frozen=True)
class PlatformMotionConfig:
    enabled: bool
    marker_velocity_dir: Path
    event_xlsm_source: Path
    travel_distance_m: float
    selection_policy: str
    strict_missing_template: bool
    export_debug_columns: bool
    display_rotation_is_plot_only: bool
    normalize_to_travel_distance: bool


@dataclass(frozen=True)
class MotionTemplate:
    key: TrialKey
    source_name: str
    progress: np.ndarray  # (N,) [0..1]
    displacement_xyz_m: np.ndarray  # (N,3)


@dataclass(frozen=True)
class SelectedMotionTemplate:
    source_kind: str  # exact_trial | velocity_template
    source_name: str
    template: MotionTemplate


@dataclass(frozen=True)
class PlatformMotionSeries:
    disp_xyz_m: np.ndarray  # (T,3)
    vel_xyz_m_s: np.ndarray  # (T,3)
    acc_xyz_m_s2: np.ndarray  # (T,3)
    source_kind: str
    source_name: str


@dataclass(frozen=True)
class PlatformMotionLibrary:
    by_exact_trial: dict[TrialKey, MotionTemplate]
    by_velocity: dict[float, MotionTemplate]
    marker_files: tuple[Path, ...]


def _parse_trial_key_from_marker_filename(path: Path) -> TrialKey:
    stem = str(path.stem)
    subject_token, velocity, trial = parse_subject_velocity_trial_from_filename(f"{stem}.c3d")
    return TrialKey.from_values(subject_token, velocity, trial)


def _read_marker_xyx_from_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # Motive CSV: metadata rows + one header row at line 7.
    raw = pd.read_csv(path, skiprows=6, encoding="utf-8-sig")
    required = ("Frame", "X", "Y", "Z")
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Marker CSV missing required columns {missing}: {path.name}")

    frame = pd.to_numeric(raw["Frame"], errors="coerce").to_numpy(dtype=float)
    xyz = np.column_stack(
        [
            pd.to_numeric(raw["X"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(raw["Y"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(raw["Z"], errors="coerce").to_numpy(dtype=float),
        ]
    )

    # The force-plate axis map flips X ("-X"), so apply the same flip to the marker.
    xyz[:, 0] *= -1

    finite_mask = np.isfinite(frame) & np.all(np.isfinite(xyz), axis=1)
    if not np.any(finite_mask):
        raise ValueError(f"No finite marker samples in {path.name}")

    frame_valid = frame[finite_mask].astype(int)
    xyz_valid = xyz[finite_mask]
    order = np.argsort(frame_valid)
    frame_valid = frame_valid[order]
    xyz_valid = xyz_valid[order]

    uniq_frame, uniq_idx = np.unique(frame_valid, return_index=True)
    return uniq_frame.astype(int), xyz_valid[uniq_idx].astype(float)


def _interp_xyz(frame_src: np.ndarray, xyz_src: np.ndarray, frame_target: np.ndarray) -> np.ndarray:
    out = np.empty((int(frame_target.size), 3), dtype=float)
    frame_src_f = frame_src.astype(float)
    target_f = frame_target.astype(float)
    for axis in range(3):
        out[:, axis] = np.interp(
            target_f,
            frame_src_f,
            xyz_src[:, axis],
            left=float(xyz_src[0, axis]),
            right=float(xyz_src[-1, axis]),
        )
    return out


def _normalize_displacement_to_travel(
    disp_xyz_m: np.ndarray,
    travel_distance_m: float,
) -> np.ndarray:
    disp = np.asarray(disp_xyz_m, dtype=float)
    if disp.shape[0] == 0:
        return disp
    endpoint = disp[-1]
    scale_basis = abs(float(endpoint[0]))
    if scale_basis < 1e-9:
        scale_basis = float(np.linalg.norm(endpoint[:2]))
    if scale_basis < 1e-9:
        return disp
    scale = float(travel_distance_m) / scale_basis
    return disp * scale


def _build_motion_template(
    *,
    marker_path: Path,
    event_xlsm: Path,
    travel_distance_m: float,
    normalize_to_travel_distance: bool,
) -> tuple[TrialKey, MotionTemplate]:
    key = _parse_trial_key_from_marker_filename(marker_path)
    events = load_trial_events(
        event_xlsm=event_xlsm,
        subject=key.subject,
        velocity=key.velocity,
        trial=key.trial,
        pre_frames=100,
        sheet_name="platform",
    )

    if int(events.platform_offset_original) < int(events.platform_onset_original):
        raise ValueError(
            f"Invalid event window in platform sheet for {key.subject}-{key.velocity}-{key.trial}: "
            f"onset={events.platform_onset_original}, offset={events.platform_offset_original}"
        )

    frame_src, xyz_src = _read_marker_xyx_from_csv(marker_path)
    src_min = int(frame_src.min())
    src_max = int(frame_src.max())
    onset_original = int(events.platform_onset_original)
    offset_original = int(events.platform_offset_original)
    if src_min > onset_original or src_max < offset_original:
        raise ValueError(
            "Marker CSV frame coverage is insufficient for event window: "
            f"file={marker_path.name}, frame_min={src_min}, frame_max={src_max}, "
            f"platform_onset={onset_original}, platform_offset={offset_original}"
        )
    frame_window = np.arange(
        onset_original,
        offset_original + 1,
        dtype=int,
    )
    xyz_window = _interp_xyz(frame_src, xyz_src, frame_window)
    disp_window = xyz_window - xyz_window[0]
    if normalize_to_travel_distance:
        disp_window = _normalize_displacement_to_travel(
            disp_window,
            travel_distance_m=float(travel_distance_m),
        )

    if disp_window.shape[0] == 1:
        progress = np.asarray([0.0, 1.0], dtype=float)
        disp = np.vstack([np.zeros((1, 3), dtype=float), disp_window])
    else:
        progress = np.linspace(0.0, 1.0, num=disp_window.shape[0], dtype=float)
        disp = np.asarray(disp_window, dtype=float)

    template = MotionTemplate(
        key=key,
        source_name=marker_path.name,
        progress=progress,
        displacement_xyz_m=disp,
    )
    return key, template


def _build_velocity_template(
    velocity: float,
    templates: Iterable[MotionTemplate],
) -> MotionTemplate:
    items = list(templates)
    if not items:
        raise ValueError(f"Cannot build velocity template with empty source list: velocity={velocity}")

    progress_grid = np.linspace(0.0, 1.0, num=201, dtype=float)
    stacked = np.stack(
        [
            np.column_stack(
                [
                    np.interp(progress_grid, t.progress, t.displacement_xyz_m[:, axis])
                    for axis in range(3)
                ]
            )
            for t in items
        ],
        axis=0,
    )
    disp_median = np.nanmedian(stacked, axis=0)
    key = TrialKey.from_values("__velocity_template__", velocity, 0)
    return MotionTemplate(
        key=key,
        source_name=f"velocity={_normalize_velocity(velocity)}|n={len(items)}",
        progress=progress_grid,
        displacement_xyz_m=disp_median,
    )


def load_platform_motion_library(config: PlatformMotionConfig) -> PlatformMotionLibrary:
    if not config.marker_velocity_dir.exists():
        raise FileNotFoundError(f"platform_motion.marker_velocity_dir not found: {config.marker_velocity_dir}")
    if not config.event_xlsm_source.exists():
        raise FileNotFoundError(f"platform_motion.event_xlsm_source not found: {config.event_xlsm_source}")

    marker_files = sorted(config.marker_velocity_dir.glob("*.csv"))
    if not marker_files:
        raise FileNotFoundError(f"No marker CSV found under: {config.marker_velocity_dir}")

    by_exact: dict[TrialKey, MotionTemplate] = {}
    by_vel_trials: dict[float, list[MotionTemplate]] = {}

    for marker_file in marker_files:
        key, template = _build_motion_template(
            marker_path=marker_file,
            event_xlsm=config.event_xlsm_source,
            travel_distance_m=float(config.travel_distance_m),
            normalize_to_travel_distance=bool(config.normalize_to_travel_distance),
        )
        by_exact[key] = template
        by_vel_trials.setdefault(_normalize_velocity(key.velocity), []).append(template)

    by_velocity: dict[float, MotionTemplate] = {}
    for vel, templates in by_vel_trials.items():
        by_velocity[vel] = _build_velocity_template(float(vel), templates)

    return PlatformMotionLibrary(
        by_exact_trial=by_exact,
        by_velocity=by_velocity,
        marker_files=tuple(marker_files),
    )


def select_platform_motion_for_trial(
    *,
    library: PlatformMotionLibrary,
    subject: str,
    velocity: float,
    trial: int,
    selection_policy: str,
    strict_missing_template: bool,
) -> SelectedMotionTemplate | None:
    policy = str(selection_policy).strip().lower()
    allow_exact = policy in {"exact_then_velocity_template", "exact_only"}
    allow_velocity_template = policy in {"exact_then_velocity_template", "velocity_template_only"}
    if not (allow_exact or allow_velocity_template):
        raise ValueError(
            "platform_motion.selection_policy must be one of: "
            "exact_then_velocity_template, exact_only, velocity_template_only"
        )

    trial_key = TrialKey.from_values(subject, velocity, trial)
    if allow_exact and trial_key in library.by_exact_trial:
        template = library.by_exact_trial[trial_key]
        return SelectedMotionTemplate(
            source_kind="exact_trial",
            source_name=template.source_name,
            template=template,
        )

    vel_key = _normalize_velocity(float(velocity))
    if allow_velocity_template and vel_key in library.by_velocity:
        template = library.by_velocity[vel_key]
        return SelectedMotionTemplate(
            source_kind="velocity_template",
            source_name=template.source_name,
            template=template,
        )

    if strict_missing_template:
        raise FileNotFoundError(
            "No platform motion template found for "
            f"subject={subject}, velocity={float(velocity)}, trial={int(trial)} "
            f"(policy={policy}, strict_missing_template=True)."
        )
    return None


def zero_platform_motion_series(frame_count: int) -> PlatformMotionSeries:
    n = int(frame_count)
    zeros = np.zeros((n, 3), dtype=float)
    return PlatformMotionSeries(
        disp_xyz_m=zeros.copy(),
        vel_xyz_m_s=zeros.copy(),
        acc_xyz_m_s2=zeros.copy(),
        source_kind="none",
        source_name="none",
    )


def align_platform_motion_to_trial(
    *,
    selected: SelectedMotionTemplate | None,
    frame_count: int,
    platform_onset_local: int,
    platform_offset_local: int,
    rate_hz: float,
) -> PlatformMotionSeries:
    n = int(frame_count)
    if n <= 0:
        raise ValueError("frame_count must be > 0.")
    if selected is None:
        return zero_platform_motion_series(n)

    onset0 = int(platform_onset_local) - 1
    offset0 = int(platform_offset_local) - 1
    if onset0 < 0 or onset0 >= n:
        raise ValueError(
            "platform_onset_local out of range while aligning platform motion: "
            f"platform_onset_local={platform_onset_local}, frame_count={n}."
        )
    if offset0 < onset0:
        offset0 = onset0
    if offset0 >= n:
        offset0 = n - 1

    disp = np.zeros((n, 3), dtype=float)
    template = selected.template
    end_disp = np.asarray(template.displacement_xyz_m[-1], dtype=float)

    if offset0 == onset0:
        disp[offset0:, :] = end_disp[None, :]
    else:
        active_frames = np.arange(onset0, offset0 + 1, dtype=int)
        progress = (active_frames - onset0) / float(offset0 - onset0)
        for axis in range(3):
            disp[active_frames, axis] = np.interp(
                progress,
                template.progress,
                template.displacement_xyz_m[:, axis],
            )
        if offset0 + 1 < n:
            disp[offset0 + 1 :, :] = end_disp[None, :]

    dt = 1.0 / float(rate_hz)
    vel = np.gradient(disp, dt, axis=0, edge_order=1)
    acc = np.gradient(vel, dt, axis=0, edge_order=1)
    return PlatformMotionSeries(
        disp_xyz_m=disp,
        vel_xyz_m_s=vel,
        acc_xyz_m_s2=acc,
        source_kind=selected.source_kind,
        source_name=selected.source_name,
    )

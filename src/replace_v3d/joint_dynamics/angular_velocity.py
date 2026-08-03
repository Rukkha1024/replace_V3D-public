"""Relative joint angular kinematics from segment rotation matrices.

Implements w = vee(Rdot * R^T), then builds joint-relative velocity as:
  w_rel_lab = w_moving_lab - w_reference_lab
and resolves it in reference and moving frames (ref/mov).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np

from replace_v3d.joint_angles.v3d_joint_angles import SegmentFrames
from replace_v3d.signal import butter_lowpass_filter

logger = logging.getLogger(__name__)


def _gradient(x: np.ndarray, dt: float) -> np.ndarray:
    if x.shape[0] < 3:
        return np.gradient(x, dt, axis=0)
    return np.gradient(x, dt, axis=0, edge_order=2)


def _skew_to_vec(S: np.ndarray) -> np.ndarray:
    """Convert skew-symmetric matrix to vector w (so that S @ v == w x v)."""

    if S.ndim != 3 or S.shape[1:] != (3, 3):
        raise ValueError(f"S must have shape (T,3,3). Got {S.shape}")
    return np.column_stack([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]])


def segment_angular_velocity_lab(R: np.ndarray, rate_hz: float) -> np.ndarray:
    """Segment angular velocity vector resolved in lab coordinates (rad/s)."""

    R_arr = np.asarray(R, dtype=float)
    if R_arr.ndim != 3 or R_arr.shape[1:] != (3, 3):
        raise ValueError(f"R must have shape (T,3,3). Got {R_arr.shape}")

    dt = 1.0 / float(rate_hz)
    Rdot = _gradient(R_arr, dt)
    Omega = np.matmul(Rdot, np.transpose(R_arr, (0, 2, 1)))
    return _skew_to_vec(Omega)


def segment_angular_velocity_segment(R: np.ndarray, rate_hz: float) -> np.ndarray:
    """Segment angular velocity vector resolved in the segment frame (rad/s)."""

    w_lab = segment_angular_velocity_lab(R, rate_hz=rate_hz)
    R_arr = np.asarray(R, dtype=float)
    return np.einsum("tji,tj->ti", R_arr, w_lab)


@dataclass(frozen=True)
class RelativeAngularVelocity:
    lab: np.ndarray
    reference: np.ndarray
    moving: np.ndarray


def relative_angular_velocity(ref: np.ndarray, moving: np.ndarray, rate_hz: float) -> RelativeAngularVelocity:
    """Relative angular velocity between reference and moving segments (rad/s)."""

    w_ref_lab = segment_angular_velocity_lab(ref, rate_hz=rate_hz)
    w_mov_lab = segment_angular_velocity_lab(moving, rate_hz=rate_hz)
    w_rel_lab = w_mov_lab - w_ref_lab

    ref_arr = np.asarray(ref, dtype=float)
    mov_arr = np.asarray(moving, dtype=float)
    w_rel_ref = np.einsum("tji,tj->ti", ref_arr, w_rel_lab)
    w_rel_mov = np.einsum("tji,tj->ti", mov_arr, w_rel_lab)
    return RelativeAngularVelocity(lab=w_rel_lab, reference=w_rel_ref, moving=w_rel_mov)


def _joint_frame_pairs(frames: SegmentFrames) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "Hip_L": (frames.pelvis, frames.thigh_L),
        "Hip_R": (frames.pelvis, frames.thigh_R),
        "Knee_L": (frames.thigh_L, frames.shank_L),
        "Knee_R": (frames.thigh_R, frames.shank_R),
        "Ankle_L": (frames.shank_L, frames.foot_L),
        "Ankle_R": (frames.shank_R, frames.foot_R),
        "Trunk": (frames.pelvis, frames.thorax),
        "Neck": (frames.thorax, frames.head),
    }


def _smooth_signal(signal: np.ndarray, *, rate_hz: float, smoothing: dict[str, Any] | None) -> np.ndarray:
    cfg = smoothing or {}
    if not bool(cfg.get("enabled", True)):
        return np.asarray(signal, dtype=float)

    cutoff_hz = float(cfg.get("cutoff_hz", 6.0))
    order = int(cfg.get("order", 4))
    return butter_lowpass_filter(
        np.asarray(signal, dtype=float),
        cutoff_hz=cutoff_hz,
        fs=float(rate_hz),
        order=order,
    )


def _can_apply_butterworth(signal: np.ndarray, *, smoothing: dict[str, Any] | None) -> bool:
    cfg = smoothing or {}
    if not bool(cfg.get("enabled", True)):
        return False

    order = int(cfg.get("order", 4))
    min_frames = 3 * (order + 1)
    frame_count = int(np.asarray(signal).shape[0])
    if frame_count <= min_frames:
        logger.warning(
            "Joint angular kinematics Butterworth smoothing skipped: "
            "frame_count=%s is not greater than required padlen=%s. "
            "Export continues with unsmoothed angular kinematics for this trial.",
            frame_count,
            min_frames,
        )
        return False
    return True


def _append_joint_kinematics_columns(
    out: dict[str, np.ndarray],
    *,
    joint: str,
    resolution: str,
    velocity_deg_s: np.ndarray,
    rate_hz: float,
    smoothing: dict[str, Any] | None,
) -> None:
    dt = 1.0 / float(rate_hz)
    velocity_smoothed = _smooth_signal(velocity_deg_s, rate_hz=rate_hz, smoothing=smoothing)
    acceleration = _gradient(velocity_smoothed, dt)
    acceleration_smoothed = _smooth_signal(acceleration, rate_hz=rate_hz, smoothing=smoothing)
    jerk = _gradient(acceleration_smoothed, dt)
    jerk_smoothed = _smooth_signal(jerk, rate_hz=rate_hz, smoothing=smoothing)

    for axis, j in zip(("X", "Y", "Z"), range(3)):
        out[f"{joint}_{resolution}_{axis}_deg_s"] = velocity_smoothed[:, j]
        out[f"{joint}_{resolution}_{axis}_deg_s2"] = acceleration_smoothed[:, j]
        out[f"{joint}_{resolution}_{axis}_deg_s3"] = jerk_smoothed[:, j]


def compute_joint_angular_velocity_columns(frames: SegmentFrames, rate_hz: float) -> dict[str, np.ndarray]:
    """Compute strict V3D-style joint angular velocity columns (deg/s).

    Column naming contract:
    - <Joint>_<Side>_ref_[X|Y|Z]_deg_s
    - <Joint>_<Side>_mov_[X|Y|Z]_deg_s
    - Trunk/Neck omit side.
    """

    out: dict[str, np.ndarray] = {}
    for joint, (ref, mov) in _joint_frame_pairs(frames).items():
        rel = relative_angular_velocity(ref, mov, rate_hz=rate_hz)
        ref_deg_s = np.degrees(rel.reference)
        mov_deg_s = np.degrees(rel.moving)
        for axis, j in zip(("X", "Y", "Z"), range(3)):
            out[f"{joint}_ref_{axis}_deg_s"] = ref_deg_s[:, j]
            out[f"{joint}_mov_{axis}_deg_s"] = mov_deg_s[:, j]
    return out


def compute_joint_angular_kinematics_columns(
    frames: SegmentFrames,
    rate_hz: float,
    smoothing: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Compute smoothed angular velocity, acceleration, and jerk columns."""

    smoothing_for_trial = smoothing
    first_frame = next(iter(_joint_frame_pairs(frames).values()))[0]
    if not _can_apply_butterworth(first_frame, smoothing=smoothing):
        smoothing_for_trial = {**(smoothing or {}), "enabled": False}

    out: dict[str, np.ndarray] = {}
    for joint, (ref, mov) in _joint_frame_pairs(frames).items():
        rel = relative_angular_velocity(ref, mov, rate_hz=rate_hz)
        _append_joint_kinematics_columns(
            out,
            joint=joint,
            resolution="ref",
            velocity_deg_s=np.degrees(rel.reference),
            rate_hz=rate_hz,
            smoothing=smoothing_for_trial,
        )
        _append_joint_kinematics_columns(
            out,
            joint=joint,
            resolution="mov",
            velocity_deg_s=np.degrees(rel.moving),
            rate_hz=rate_hz,
            smoothing=smoothing_for_trial,
        )
    return out

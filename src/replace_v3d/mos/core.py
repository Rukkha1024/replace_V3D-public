from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ..geometry.geometry2d import (
    convex_hull_2d,
    polygon_area,
    polygon_bounds,
    signed_min_distance_point_to_polygon,
)


BOS_MARKERS_DEFAULT = [
    "LHEE",
    "LTOE",
    "LANK",
    "LFoot_3",
    "RHEE",
    "RTOE",
    "RANK",
    "RFoot_3",
]


@dataclass(frozen=True)
class MOSResult:
    """MoS / BoS time series container.

    Notes
    -----
    Visual3D's MoS tutorial ("Original definition") uses the distance from xCoM to
    the *closest* BoS boundary at each frame (via the Closest_Bound meta-command).

    Your old implementation used a *velocity-sign switch* (pick minX vs maxX based
    on vCOM sign). That is not Visual3D's logic, and it produces step-like jumps
    whenever vCOM crosses 0 (which can happen frequently due to filtering noise).

    This repo now exposes:

    - MOS_X_v3d / MOS_Y_v3d:
        Visual3D-style closest-bound distances (recommended).

    - MOS_signed:
        Polygon-based signed min distance to the convex hull boundary (+inside).
        This is *not* the same as Visual3D's original scalar MoS, but can be
        useful for convex-hull distance analysis.
    """

    # Polygon signed min distance (convex hull boundary)
    MOS_signed: np.ndarray  # (T,)

    # Visual3D (original) style: closest bound in each direction
    MOS_X_v3d: np.ndarray  # (T,)
    MOS_Y_v3d: np.ndarray  # (T,)

    # BoS geometry summaries
    BOS_area: np.ndarray  # (T,)
    BOS_minX: np.ndarray  # (T,)
    BOS_maxX: np.ndarray  # (T,)
    BOS_minY: np.ndarray  # (T,)
    BOS_maxY: np.ndarray  # (T,)


def _closest_bound_1d(x: float, xmin: float, xmax: float) -> float:
    """Signed distance to the closest of two bounds.

    Returns
    -------
    d : float
        Positive if xmin <= x <= xmax, negative otherwise.

    Notes
    -----
    This matches Visual3D's "Closest_Bound" behavior for two candidate bounds
    at each frame (take the smaller of the two distances).
    """

    return min(x - xmin, xmax - x)


def compute_mos_timeseries(
    points: np.ndarray,
    labels: List[str],
    xcom: np.ndarray,
    vcom: np.ndarray,
    end_frame: Optional[int] = None,
    bos_markers: List[str] = BOS_MARKERS_DEFAULT,
    platform_disp: np.ndarray | None = None,
) -> MOSResult:
    """Compute MoS for each frame.

    BoS
    ---
    - BoS polygon is the convex hull of foot-landmark markers (ground plane: X-Y)
    - Also returns axis-aligned bounds (minX/maxX/minY/maxY) of that hull

    MoS outputs
    ---
    - MOS_signed: signed min distance from xCOM(XY) to hull boundary (+inside)

    - MOS_X_v3d / MOS_Y_v3d:
        Visual3D "original" style closest-bound distance.

    Parameters
    ----------
    points:
        (T, N, 3)
    labels:
        list of marker labels of length N
    xcom:
        (T, 3)
    vcom:
        (T, 3)
    end_frame:
        If provided, compute only frames [1..end_frame] (1-based)
    bos_markers:
        Marker names used to form the BoS hull.
    platform_disp:
        Optional platform displacement series (T,3). When provided, the BoS
        hull is translated into the same platform-corrected frame as `xcom`.

    Returns
    -------
    MOSResult
    """

    T = points.shape[0]
    if end_frame is None:
        end = T
    else:
        end = max(1, min(int(end_frame), T))

    # marker indices for BoS
    idx = []
    for m in bos_markers:
        if m not in labels:
            raise KeyError(f"BoS marker not found: {m}")
        idx.append(labels.index(m))

    disp_xy: np.ndarray | None = None
    if platform_disp is not None:
        disp_arr = np.asarray(platform_disp, dtype=float)
        if disp_arr.shape[0] != T or disp_arr.ndim != 2 or disp_arr.shape[1] != 3:
            raise ValueError(
                "platform_disp must have shape (T,3) aligned to points. "
                f"Got {disp_arr.shape} for T={T}."
            )
        disp_xy = disp_arr[:end, :2]

    MOS_signed = np.zeros(end, dtype=float)

    MOS_X_v3d = np.zeros(end, dtype=float)
    MOS_Y_v3d = np.zeros(end, dtype=float)

    area = np.zeros(end, dtype=float)
    minX = np.zeros(end, dtype=float)
    maxX = np.zeros(end, dtype=float)
    minY = np.zeros(end, dtype=float)
    maxY = np.zeros(end, dtype=float)

    for t in range(end):
        pts_xy = points[t, idx, :2]  # (M,2)
        if disp_xy is not None:
            pts_xy = pts_xy - disp_xy[t]

        hull = convex_hull_2d(pts_xy)
        area[t] = polygon_area(hull)
        bminx, bmaxx, bminy, bmaxy = polygon_bounds(hull)
        minX[t], maxX[t], minY[t], maxY[t] = bminx, bmaxx, bminy, bmaxy

        p = xcom[t, :2]
        MOS_signed[t] = signed_min_distance_point_to_polygon(p, hull)

        # Visual3D "original" style = closest bound (no velocity switching)
        # NOTE: In this repo's coordinate setup, X is A/P and Y is M/L (see plan.md).
        MOS_X_v3d[t] = _closest_bound_1d(float(p[0]), bminx, bmaxx)
        MOS_Y_v3d[t] = _closest_bound_1d(float(p[1]), bminy, bmaxy)

    return MOSResult(
        MOS_signed=MOS_signed,
        MOS_X_v3d=MOS_X_v3d,
        MOS_Y_v3d=MOS_Y_v3d,
        BOS_area=area,
        BOS_minX=minX,
        BOS_maxX=maxX,
        BOS_minY=minY,
        BOS_maxY=maxY,
    )

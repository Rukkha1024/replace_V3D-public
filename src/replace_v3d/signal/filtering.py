"""Low-pass Butterworth filter (zero-phase)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, sosfiltfilt


def butter_lowpass_filter(
    signal: np.ndarray,
    cutoff_hz: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter.

    Parameters
    ----------
    signal : np.ndarray
        Input array. Shape (T,) or (T, D). Each column is filtered independently.
    cutoff_hz : float
        Cutoff frequency in Hz.
    fs : float
        Sampling frequency in Hz.
    order : int
        Filter order (applied twice via filtfilt, so effective order = 2*order).

    Returns
    -------
    np.ndarray
        Filtered signal with the same shape as *signal*.
    """
    nyq = 0.5 * fs
    normalized_cutoff = cutoff_hz / nyq
    b, a = butter(order, normalized_cutoff, btype="low")
    if signal.ndim == 1:
        return filtfilt(b, a, signal)
    out = np.empty_like(signal)
    for col in range(signal.shape[1]):
        out[:, col] = filtfilt(b, a, signal[:, col])
    return out


def butter_lowpass_filter_strict(
    signal: np.ndarray,
    cutoff_hz: float,
    fs: float,
    order: int = 4,
    *,
    context: str = "signal",
) -> np.ndarray:
    """Apply strict zero-phase SOS low-pass filtering."""
    arr = np.asarray(signal, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{context} expected 1-D or 2-D signal, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{context} contains non-finite values.")

    nyq = 0.5 * float(fs)
    normalized_cutoff = float(cutoff_hz) / nyq
    if not (0.0 < normalized_cutoff < 1.0):
        raise ValueError(
            f"{context} cutoff must be between 0 and Nyquist; cutoff_hz={cutoff_hz}, fs={fs}."
        )

    sos = butter(int(order), normalized_cutoff, btype="low", output="sos")
    try:
        return sosfiltfilt(sos, arr, axis=0)
    except ValueError as exc:
        raise ValueError(f"{context} is too short for 6 Hz zero-phase filtering.") from exc


def butter_lowpass_filter_finite_segments(
    signal: np.ndarray,
    cutoff_hz: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """Low-pass each finite run while preserving NaN gaps and short runs."""
    arr = np.asarray(signal, dtype=float)
    out = arr.copy()
    padlen = 3 * (int(order) + 1)

    if arr.ndim == 1:
        _filter_finite_1d_inplace(out, cutoff_hz=cutoff_hz, fs=fs, order=order, padlen=padlen)
        return out
    if arr.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D signal, got shape {arr.shape}.")

    for col in range(arr.shape[1]):
        _filter_finite_1d_inplace(out[:, col], cutoff_hz=cutoff_hz, fs=fs, order=order, padlen=padlen)
    return out


def _filter_finite_1d_inplace(
    values: np.ndarray,
    *,
    cutoff_hz: float,
    fs: float,
    order: int,
    padlen: int,
) -> None:
    finite = np.isfinite(values)
    n = int(values.shape[0])
    start = 0
    while start < n:
        while start < n and not finite[start]:
            start += 1
        if start >= n:
            break
        end = start
        while end < n and finite[end]:
            end += 1
        if end - start > padlen:
            values[start:end] = butter_lowpass_filter(
                values[start:end],
                cutoff_hz=cutoff_hz,
                fs=fs,
                order=order,
            )
        start = end

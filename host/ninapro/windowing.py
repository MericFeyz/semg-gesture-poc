"""Sliding-window helpers for continuous multichannel signals."""

from __future__ import annotations

import numpy as np


def window_signal(x: np.ndarray, *, window_size: int, stride: int) -> np.ndarray:
    """Create sliding windows from a continuous multichannel signal.

    Args:
        x: float array shaped [T, C] or [T].
        window_size: samples per window.
        stride: step between window starts. Use ``window_size // 2`` for 50% overlap.

    Returns:
        float array shaped [num_windows, window_size, C] (C=1 if input was [T]).
    """
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError(f"Expected x shaped [T,C] or [T], got {x.shape}")

    t, c = x.shape
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be > 0")
    if t < window_size:
        return np.empty((0, window_size, c), dtype=x.dtype)

    starts = np.arange(0, t - window_size + 1, stride)
    out = np.empty((starts.size, window_size, c), dtype=x.dtype)
    for i, s in enumerate(starts):
        out[i] = x[s : s + window_size]
    return out


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Per-channel z-score using fixed statistics.

    ``mean`` and ``std`` are length-C arrays (fitted on the training set). This
    is trivially reproducible on the MCU: the firmware stores the same C means
    and C stds as constants and computes ``(x - mean) / (std + eps)`` per channel.
    """
    eps = 1e-6
    return (x - mean) / (std + eps)


def channel_statistics(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over a stack of [N, T, C] windows."""
    flat = windows.reshape(-1, windows.shape[-1])
    return flat.mean(axis=0), flat.std(axis=0)

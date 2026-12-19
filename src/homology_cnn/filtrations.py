"""Filtration transforms for 2D images and 3D volumes."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def normalize_unit(arr: np.ndarray) -> np.ndarray:
    """Normalize a numeric array to [0, 1] as float32 (returns zeros if constant)."""
    x = np.asarray(arr, dtype=np.float32)
    lo = float(np.min(x))
    hi = float(np.max(x))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def otsu_threshold(arr: np.ndarray, n_bins: int = 256) -> float:
    """Compute Otsu's threshold in pure NumPy."""
    x = np.asarray(arr, dtype=np.float64).ravel()
    lo = float(np.min(x))
    hi = float(np.max(x))
    if hi - lo <= 1e-12:
        return lo

    hist, bin_edges = np.histogram(x, bins=n_bins, range=(lo, hi))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.5 * (lo + hi)

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg

    valid = (weight_bg > 0) & (weight_fg > 0)
    if not np.any(valid):
        return 0.5 * (lo + hi)

    sum_bg = np.cumsum(hist * centers)
    mean_bg = np.zeros_like(sum_bg)
    mean_fg = np.zeros_like(sum_bg)
    total_sum = sum_bg[-1]

    mean_bg[valid] = sum_bg[valid] / weight_bg[valid]
    mean_fg[valid] = (total_sum - sum_bg[valid]) / weight_fg[valid]

    var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    best_idx = int(np.argmax(var_between))
    return float(centers[best_idx])


def foreground_signed_distance(
    arr: np.ndarray,
    threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute outward signed Euclidean distance from foreground ``F = {arr >= threshold}``.

    Returns ``(phi, fg_mask)`` where ``phi = EDT(~F) - EDT(F)``:
    - Foreground pixels/voxels satisfy ``phi <= 0`` (minima along medial skeletons).
    - Background and enclosed holes/cavities satisfy ``phi > 0`` (maxima at hole centers).
    """
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got shape {x.shape}")

    thr = otsu_threshold(x) if threshold is None else float(threshold)
    fg = x >= thr
    if not np.any(fg) or np.all(fg):
        return np.zeros_like(x, dtype=np.float64), fg

    phi = distance_transform_edt(~fg) - distance_transform_edt(fg)
    return phi.astype(np.float64, copy=False), fg

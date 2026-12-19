"""Spatial persistent-homology vectorization ("Homology Images") for 2D and 3D CNNs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import cripser
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as nd_label

from .filtrations import foreground_signed_distance, normalize_unit

FeatureMode = Literal[
    "none",
    "signed_distance",
    "grayscale",
    "hybrid",
    "histogram",
]


@dataclass(frozen=True)
class HomologyFeatureConfig:
    """Configuration for converting a 2D image or 3D volume into spatial homology channels.

    Parameters
    ----------
    mode:
        - ``"none"``: raw input image/volume only (1 channel).
        - ``"signed_distance"`` (default): input + H0 component isolation + F2 representative
          cycles (H1 in 2D; H1 tunnels & H2 cavity shells in 3D) + enclosed hole/cavity interiors.
        - ``"grayscale"``: threshold-free sublevel & superlevel grayscale persistence maps
          for continuous textures and porous media.
        - ``"hybrid"``: combines signed-distance geometric channels with grayscale superlevel
          cycle persistence for faint or multi-contrast strokes.
        - ``"histogram"``: spatial birth-lifetime histogram channels via ``cripser``.
    max_life:
        Persistence saturation scale. If ``<= 0``, defaults to ``0.22 * min(shape)`` for
        distance filtrations and ``0.5`` for unit grayscale filtrations.
    min_life:
        Minimum persistence threshold suppressing sub-pixel/sub-voxel discretization ripples.
    sigma:
        Spatial tubular decay width (in pixels/voxels) for max-Gaussian cycle envelopes.
    threshold:
        Optional foreground binarization threshold; ``None`` uses Otsu's method.
    include_input:
        If ``True``, prepend the unit-normalized input image/volume as channel 0.
    n_birth_bins:
        Number of birth bins when ``mode="histogram"``.
    n_life_bins:
        Number of lifetime bins when ``mode="histogram"``.
    """

    mode: FeatureMode = "signed_distance"
    max_life: float = 0.0
    min_life: float = 0.75
    sigma: float = 1.05
    threshold: float | None = None
    include_input: bool = True
    n_birth_bins: int = 3
    n_life_bins: int = 3


def channel_names(ndim: int, config: HomologyFeatureConfig | None = None) -> tuple[str, ...]:
    """Return channel names for a 2D or 3D input under ``config``."""
    cfg = config or HomologyFeatureConfig()
    if ndim not in (2, 3):
        raise ValueError(f"Expected ndim in (2, 3), got {ndim}")

    prefix: list[str] = ["input"] if cfg.include_input else []
    if cfg.mode == "none":
        return tuple(prefix or ["input"])
    if cfg.mode == "signed_distance":
        if ndim == 2:
            return tuple(prefix + ["h0_components", "h1_cycles", "h1_interiors"])
        return tuple(prefix + ["h0_components", "h1_tunnels", "h2_cavities", "enclosed_interiors"])
    if cfg.mode == "grayscale":
        if ndim == 2:
            return tuple(prefix + ["sublevel_h0", "sublevel_h1", "superlevel_h0", "superlevel_h1"])
        return tuple(
            prefix
            + [
                "sublevel_h0",
                "sublevel_h1",
                "sublevel_h2",
                "superlevel_h0",
                "superlevel_h1",
                "superlevel_h2",
            ]
        )
    if cfg.mode == "hybrid":
        if ndim == 2:
            return tuple(prefix + ["h0_components", "h1_cycles", "h1_interiors", "grayscale_h1"])
        return tuple(
            prefix + ["h0_components", "h1_tunnels", "h2_cavities", "enclosed_interiors", "grayscale_h1"]
        )
    if cfg.mode == "histogram":
        names = [
            f"h{d}_b{bi}_l{li}"
            for d in range(ndim)
            for li in range(cfg.n_life_bins)
            for bi in range(cfg.n_birth_bins)
        ]
        return tuple(prefix + names)
    raise ValueError(f"Unknown feature mode: {cfg.mode}")


def num_output_channels(ndim: int, config: HomologyFeatureConfig | None = None) -> int:
    """Return the number of channels produced for ``ndim`` (2 or 3)."""
    return len(channel_names(ndim, config))


def _parabolic_envelope_1d(cost: np.ndarray, inv_two_sigma2: float) -> np.ndarray:
    """Exact 1D lower envelope ``min_q (cost[q] + inv_two_sigma2 * (p - q)^2)`` along last axis."""
    n = cost.shape[-1]
    flat = cost.reshape(-1, n)
    m = flat.shape[0]
    out = np.empty_like(flat)
    a = inv_two_sigma2

    v = np.zeros(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)
    INF = 1e30

    for row_idx in range(m):
        f = flat[row_idx]
        k = 0
        v[0] = 0
        z[0] = -INF
        z[1] = INF
        for q in range(1, n):
            fq = f[q]
            if fq >= 1e18:
                continue
            while True:
                vk = v[k]
                fvk = f[vk]
                if fvk >= 1e18:
                    s = -INF
                else:
                    s = ((fq + a * q * q) - (fvk + a * vk * vk)) / (2.0 * a * (q - vk))
                if s > z[k] or k == 0:
                    if s <= z[k] and k == 0:
                        v[0] = q
                        z[1] = INF
                        break
                    k += 1
                    v[k] = q
                    z[k] = s
                    z[k + 1] = INF
                    break
                k -= 1

        if f[v[0]] >= 1e18:
            out[row_idx].fill(1e20)
            continue

        cur = 0
        for p in range(n):
            while z[cur + 1] < p:
                cur += 1
            vp = v[cur]
            diff = p - vp
            out[row_idx, p] = f[vp] + a * diff * diff

    return out.reshape(cost.shape)


def max_gaussian_envelope(field: np.ndarray, sigma: float) -> np.ndarray:
    """Exact separable max-Gaussian tubular envelope ``max_y field(y) exp(-||x-y||^2 / (2 sigma^2))``.

    Unlike linear Gaussian convolution multiplied by an inverse-peak gain, this morphological
    envelope preserves exact peak heights ``field(y) in [0, 1]`` for points, 1D curves, and 2D
    surfaces alike in both 2D and 3D, and never oversaturates when multiple features lie close by.
    """
    arr = np.clip(np.asarray(field, dtype=np.float64), 0.0, 1.0)
    if sigma <= 0.05 or not np.any(arr > 1e-7):
        return arr.astype(np.float32, copy=False)

    cost = np.where(arr > 1e-7, -np.log(np.maximum(arr, 1e-7)), 1e20)
    inv_two_sigma2 = 0.5 / (float(sigma) ** 2)

    for axis in range(arr.ndim):
        moved = np.moveaxis(cost, axis, -1)
        env = _parabolic_envelope_1d(moved, inv_two_sigma2)
        cost = np.moveaxis(env, -1, axis)

    out = np.where(cost < 50.0, np.exp(-cost), 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _resolve_max_life(shape: Sequence[int], cfg: HomologyFeatureConfig, *, grayscale: bool = False) -> float:
    if cfg.max_life > 0:
        return float(cfg.max_life)
    if grayscale:
        return 0.5
    return max(2.5, 0.22 * float(min(shape)))


def _rasterize_cycle_cells_2d(canvas: np.ndarray, cells: np.ndarray, dim: int, weight: float) -> None:
    if cells.size == 0:
        return
    h, w = canvas.shape
    xs, ys, cts = cells[:, 0], cells[:, 1], cells[:, 3]

    def put(px: np.ndarray, py: np.ndarray) -> None:
        valid = (px >= 0) & (px < h) & (py >= 0) & (py < w)
        if np.any(valid):
            np.maximum.at(canvas, (px[valid], py[valid]), weight)

    put(xs, ys)
    if dim == 1:
        m0 = cts == 0
        if np.any(m0):
            put(xs[m0] + 1, ys[m0])
        m1 = cts == 1
        if np.any(m1):
            put(xs[m1], ys[m1] + 1)


def _rasterize_cycle_cells_3d(canvas: np.ndarray, cells: np.ndarray, dim: int, weight: float) -> None:
    if cells.size == 0:
        return
    sx, sy, sz = canvas.shape
    xs, ys, zs, cts = cells[:, 0], cells[:, 1], cells[:, 2], cells[:, 3]

    def put(px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> None:
        valid = (px >= 0) & (px < sx) & (py >= 0) & (py < sy) & (pz >= 0) & (pz < sz)
        if np.any(valid):
            np.maximum.at(canvas, (px[valid], py[valid], pz[valid]), weight)

    put(xs, ys, zs)
    if dim == 1:
        m0 = cts == 0
        if np.any(m0):
            put(xs[m0] + 1, ys[m0], zs[m0])
        m1 = cts == 1
        if np.any(m1):
            put(xs[m1], ys[m1] + 1, zs[m1])
        m2 = cts == 2
        if np.any(m2):
            put(xs[m2], ys[m2], zs[m2] + 1)
    elif dim == 2:
        m0 = cts == 0
        if np.any(m0):
            put(xs[m0] + 1, ys[m0], zs[m0])
            put(xs[m0], ys[m0] + 1, zs[m0])
            put(xs[m0] + 1, ys[m0] + 1, zs[m0])
        m1 = cts == 1
        if np.any(m1):
            put(xs[m1] + 1, ys[m1], zs[m1])
            put(xs[m1], ys[m1], zs[m1] + 1)
            put(xs[m1] + 1, ys[m1], zs[m1] + 1)
        m2 = cts == 2
        if np.any(m2):
            put(xs[m2], ys[m2] + 1, zs[m2])
            put(xs[m2], ys[m2], zs[m2] + 1)
            put(xs[m2], ys[m2] + 1, zs[m2] + 1)


def _enclosed_positive_basins(phi: np.ndarray) -> tuple[np.ndarray, set[int]]:
    pos = phi > 0.0
    labels, n_comp = nd_label(pos)
    if n_comp == 0:
        return labels, set()

    border_ids: set[int] = set()
    for axis in range(phi.ndim):
        sl0 = [slice(None)] * phi.ndim
        sl1 = [slice(None)] * phi.ndim
        sl0[axis] = 0
        sl1[axis] = phi.shape[axis] - 1
        border_ids.update(int(v) for v in np.unique(labels[tuple(sl0)]) if v != 0)
        border_ids.update(int(v) for v in np.unique(labels[tuple(sl1)]) if v != 0)
    return labels, border_ids


def _symmetric_h0_isolation_map(
    phi: np.ndarray,
    *,
    max_life: float,
    min_life: float,
    sigma: float,
) -> np.ndarray:
    """Symmetric Elder-Rule-free H0 component isolation field for foreground ``{phi <= 0}``.

    - If ``{phi <= 0}`` has <= 1 connected component, returns all zeros.
    - If ``{phi <= 0}`` has k >= 2 disconnected components ``C_1, ..., C_k``, each component
      ``C_m`` receives weight proportional to ``half_gap(C_m) - min_{C_m} phi``, where
      ``half_gap(C_m) = 0.5 * dist(C_m, F \\ C_m)`` is the exact sublevel saddle value at which
      ``C_m`` merges with the nearest other foreground component. Because every component is
      treated symmetrically without discarding the global-minimum component, small thickness
      perturbations never cause discontinuous Elder-Rule flips.
    """
    fg = phi <= 0.0
    comp_labels, n_comp = nd_label(fg)
    if n_comp <= 1:
        return np.zeros(phi.shape, dtype=np.float32)

    # Exact Euclidean distance to each component via Voronoi nearest-foreground labeling
    _, nearest_indices = distance_transform_edt(~fg, return_distances=True, return_indices=True)
    voronoi_labels = comp_labels[tuple(nearest_indices)]

    # Saddle half-gap between adjacent Voronoi cells
    min_saddle: dict[int, float] = {cid: float("inf") for cid in range(1, n_comp + 1)}
    for axis in range(phi.ndim):
        sl_a = [slice(None)] * phi.ndim
        sl_b = [slice(None)] * phi.ndim
        sl_a[axis] = slice(0, phi.shape[axis] - 1)
        sl_b[axis] = slice(1, phi.shape[axis])
        la = voronoi_labels[tuple(sl_a)]
        lb = voronoi_labels[tuple(sl_b)]
        diff_mask = la != lb
        if not np.any(diff_mask):
            continue
        saddle_vals = 0.5 * (phi[tuple(sl_a)][diff_mask] + phi[tuple(sl_b)][diff_mask])
        for cid_a, cid_b, sv in zip(la[diff_mask], lb[diff_mask], saddle_vals):
            ia, ib = int(cid_a), int(cid_b)
            fsv = float(sv)
            if fsv < min_saddle[ia]:
                min_saddle[ia] = fsv
            if fsv < min_saddle[ib]:
                min_saddle[ib] = fsv

    canvas = np.zeros(phi.shape, dtype=np.float32)
    active_components = 0
    comp_weights: dict[int, float] = {}
    for cid in range(1, n_comp + 1):
        d_merge = min_saddle[cid]
        if not np.isfinite(d_merge) or d_merge <= 0.35:
            continue
        mask = comp_labels == cid
        b_min = float(np.min(phi[mask]))
        persistence = d_merge - b_min
        if persistence >= min_life:
            active_components += 1
            comp_weights[cid] = float(min(persistence, max_life) / max_life)

    if active_components < 2:
        return canvas

    for cid, w in comp_weights.items():
        canvas[comp_labels == cid] = w

    return max_gaussian_envelope(canvas, sigma=max(0.5, 0.55 * sigma))


def _compute_filtration_maps(
    phi: np.ndarray,
    *,
    max_life: float,
    min_life: float,
    sigma: float,
    want_interior: bool,
    signed_distance: bool = True,
) -> dict[str, np.ndarray]:
    """Compute bounded, spatially supported persistence maps on ``phi`` (2D or 3D)."""
    ndim = phi.ndim
    shape = phi.shape
    pairs, cycles = cripser.compute_ph(phi, maxdim=ndim - 1, representatives=True)

    h1_raw = np.zeros(shape, dtype=np.float32)
    h2_raw = np.zeros(shape, dtype=np.float32) if ndim == 3 else None
    interior_raw = np.zeros(shape, dtype=np.float32) if want_interior else None
    h0_gray_raw = np.zeros(shape, dtype=np.float32) if not signed_distance else None

    pos_labels, border_ids = _enclosed_positive_basins(phi) if want_interior else (None, set())

    for idx in range(pairs.shape[0]):
        row = pairs[idx]
        dim = int(row[0])
        birth = float(row[1])
        death = float(row[2])

        if not np.isfinite(death):
            continue
        life = death - birth
        if life < min_life:
            continue

        gap_factor = 1.0
        if signed_distance:
            if dim == 0:
                continue
            # Continuous soft attenuation for narrow gaps; eliminates wide-open concave arcs
            if death <= 0.6:
                continue
            if birth > 2.2:
                continue
            if birth > 0.0:
                gap_factor = float(np.exp(-0.5 * (birth / 0.85) ** 2))

        weight = float(min(life, max_life) / max_life) * gap_factor
        if weight <= 1e-4:
            continue

        b_coord = tuple(int(np.clip(round(row[3 + a]), 0, shape[a] - 1)) for a in range(ndim))
        d_coord = tuple(int(np.clip(round(row[6 + a]), 0, shape[a] - 1)) for a in range(ndim))

        if dim == 0 and not signed_distance and h0_gray_raw is not None:
            if weight > h0_gray_raw[b_coord]:
                h0_gray_raw[b_coord] = weight
        elif dim == 1:
            cells = np.asarray(cycles[idx], dtype=np.int64)
            if ndim == 2:
                _rasterize_cycle_cells_2d(h1_raw, cells, 1, weight)
            else:
                _rasterize_cycle_cells_3d(h1_raw, cells, 1, weight)

            if want_interior and interior_raw is not None:
                used_basin = False
                if ndim == 2 and pos_labels is not None:
                    lid = int(pos_labels[d_coord])
                    if lid != 0 and lid not in border_ids:
                        np.maximum(interior_raw, weight * (pos_labels == lid).astype(np.float32), out=interior_raw)
                        used_basin = True
                if not used_basin and weight > interior_raw[d_coord]:
                    interior_raw[d_coord] = weight
        elif dim == 2 and ndim == 3 and h2_raw is not None:
            cells = np.asarray(cycles[idx], dtype=np.int64)
            _rasterize_cycle_cells_3d(h2_raw, cells, 2, weight)

            if want_interior and interior_raw is not None:
                used_basin = False
                if pos_labels is not None:
                    lid = int(pos_labels[d_coord])
                    if lid != 0 and lid not in border_ids:
                        np.maximum(interior_raw, weight * (pos_labels == lid).astype(np.float32), out=interior_raw)
                        used_basin = True
                if not used_basin and weight > interior_raw[d_coord]:
                    interior_raw[d_coord] = weight

    if signed_distance:
        h0_field = _symmetric_h0_isolation_map(phi, max_life=max_life, min_life=min_life, sigma=sigma)
    else:
        assert h0_gray_raw is not None
        h0_field = max_gaussian_envelope(h0_gray_raw, sigma=max(0.8, 1.1 * sigma))

    result: dict[str, np.ndarray] = {
        "h0": h0_field,
        "h1": max_gaussian_envelope(h1_raw, sigma=sigma),
    }
    if ndim == 3 and h2_raw is not None:
        result["h2"] = max_gaussian_envelope(h2_raw, sigma=sigma)
    if want_interior and interior_raw is not None:
        result["interior"] = max_gaussian_envelope(interior_raw, sigma=max(0.7, 0.9 * sigma))

    return result


def compute_homology_channels(
    arr: np.ndarray,
    config: HomologyFeatureConfig | None = None,
) -> np.ndarray:
    """Convert a 2D image ``(H, W)`` or 3D volume ``(D, H, W)`` into ``(C, ...)`` float32 channels."""
    cfg = config or HomologyFeatureConfig()
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D image or 3D volume, got shape {x.shape}")

    x_unit = normalize_unit(x)
    channels: list[np.ndarray] = [x_unit] if cfg.include_input else []

    if cfg.mode == "none":
        return np.stack(channels or [x_unit], axis=0).astype(np.float32, copy=False)

    if cfg.mode in ("signed_distance", "hybrid"):
        # Light pre-denoising for coarse voxelized point clouds before Otsu distance transform
        x_for_phi = gaussian_filter(x_unit, sigma=0.45, mode="nearest") if min(x_unit.shape) <= 20 else x_unit
        phi, _ = foreground_signed_distance(x_for_phi, threshold=cfg.threshold)
        eff_min_life = max(cfg.min_life, 1.15) if x_unit.ndim == 3 and min(x_unit.shape) <= 20 else cfg.min_life
        max_life = _resolve_max_life(x_unit.shape, cfg, grayscale=False)
        maps = _compute_filtration_maps(
            phi,
            max_life=max_life,
            min_life=eff_min_life,
            sigma=cfg.sigma,
            want_interior=True,
            signed_distance=True,
        )
        channels.append(maps["h0"])
        channels.append(maps["h1"])
        if x_unit.ndim == 3:
            channels.append(maps["h2"])
        channels.append(maps["interior"])

        if cfg.mode == "hybrid":
            sup_maps = _compute_filtration_maps(
                (1.0 - x_unit).astype(np.float64),
                max_life=_resolve_max_life(x_unit.shape, cfg, grayscale=True),
                min_life=0.10,
                sigma=cfg.sigma,
                want_interior=False,
                signed_distance=False,
            )
            channels.append(sup_maps["h1"])

        return np.stack(channels, axis=0).astype(np.float32, copy=False)

    if cfg.mode == "grayscale":
        max_life = _resolve_max_life(x_unit.shape, cfg, grayscale=True)
        min_life = min(cfg.min_life, 0.08)
        sub_maps = _compute_filtration_maps(
            x_unit.astype(np.float64),
            max_life=max_life,
            min_life=min_life,
            sigma=cfg.sigma,
            want_interior=False,
            signed_distance=False,
        )
        sup_maps = _compute_filtration_maps(
            (1.0 - x_unit).astype(np.float64),
            max_life=max_life,
            min_life=min_life,
            sigma=cfg.sigma,
            want_interior=False,
            signed_distance=False,
        )
        for m in (sub_maps, sup_maps):
            channels.append(m["h0"])
            channels.append(m["h1"])
            if x_unit.ndim == 3:
                channels.append(m["h2"])
        return np.stack(channels, axis=0).astype(np.float32, copy=False)

    if cfg.mode == "histogram":
        phi, _ = foreground_signed_distance(x_unit, threshold=cfg.threshold)
        max_life = _resolve_max_life(x_unit.shape, cfg, grayscale=False)
        ph = cripser.compute_ph(phi, maxdim=x_unit.ndim - 1)
        if ph.shape[0] > 0:
            finite = np.isfinite(ph[:, 2]) & ((ph[:, 2] - ph[:, 1]) >= cfg.min_life)
            ph = ph[finite]
        vol = cripser.create_PH_histogram_volume(
            ph,
            image_shape=x_unit.shape,
            homology_dims=tuple(range(x_unit.ndim)),
            n_birth_bins=cfg.n_birth_bins,
            n_life_bins=cfg.n_life_bins,
            birth_range=(-max_life, max_life),
            life_range=(cfg.min_life, max_life),
            dtype=np.float32,
        )
        for c in range(vol.shape[0]):
            if np.any(vol[c] > 0):
                vol[c] = max_gaussian_envelope(np.tanh(vol[c]), sigma=cfg.sigma)
        return np.concatenate([np.stack(channels, axis=0), vol], axis=0) if channels else vol

    raise ValueError(f"Unsupported feature mode: {cfg.mode}")


def compute_persistence_summary_vector(
    arr: np.ndarray,
    *,
    n_bins: int = 8,
    max_life: float = 0.0,
    min_life: float = 0.75,
) -> np.ndarray:
    """Compute a non-spatial global TDA feature vector (persistence statistics + lifespan histogram).

    Used as the coordinate-free TDA baseline (``Global PH + MLP``) to contrast against
    spatially localized Homology Images fed into a ConvNet.
    """
    x_unit = normalize_unit(np.asarray(arr, dtype=np.float32))
    x_for_phi = gaussian_filter(x_unit, sigma=0.45, mode="nearest") if min(x_unit.shape) <= 20 else x_unit
    phi, _ = foreground_signed_distance(x_for_phi)
    ndim = x_unit.ndim
    eff_max = max_life if max_life > 0 else max(2.5, 0.22 * float(min(x_unit.shape)))
    eff_min = max(min_life, 1.15) if ndim == 3 and min(x_unit.shape) <= 20 else min_life

    ph = cripser.compute_ph(phi, maxdim=ndim - 1)
    feats: list[float] = []
    edges = np.linspace(eff_min, eff_max, n_bins + 1)

    for d in range(ndim):
        sub = ph[(ph[:, 0] == d) & np.isfinite(ph[:, 2])] if ph.shape[0] else np.empty((0, 9))
        if d == 0:
            sub = sub[(sub[:, 1] <= 0.5) & (sub[:, 2] > 0.35)] if len(sub) else sub
        else:
            sub = sub[(sub[:, 1] <= 2.0) & (sub[:, 2] > 0.6)] if len(sub) else sub
        lifes = (sub[:, 2] - sub[:, 1]) if len(sub) else np.empty((0,))
        lifes = lifes[lifes >= eff_min]

        count = float(len(lifes)) / 5.0
        total_p = float(np.sum(lifes)) / (2.0 * eff_max) if len(lifes) else 0.0
        max_p = float(np.max(lifes)) / eff_max if len(lifes) else 0.0
        second_p = float(np.sort(lifes)[-2]) / eff_max if len(lifes) >= 2 else 0.0
        hist, _ = np.histogram(np.clip(lifes, eff_min, eff_max), bins=edges)
        feats.extend([count, total_p, max_p, second_p, *(hist.astype(float) / 3.0).tolist()])

    return np.asarray(feats, dtype=np.float32)


def stack_dataset_features(
    images: np.ndarray,
    config: HomologyFeatureConfig | None = None,
) -> np.ndarray:
    """Batch-convert ``(N, H, W)`` or ``(N, D, H, W)`` arrays to ``(N, C, ...)`` float32 tensors."""
    cfg = config or HomologyFeatureConfig()
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected batch of 2D images (N,H,W) or 3D volumes (N,D,H,W), got {arr.shape}")
    if arr.shape[0] == 0:
        c = num_output_channels(arr.ndim - 1, cfg)
        return np.empty((0, c, *arr.shape[1:]), dtype=np.float32)
    return np.stack([compute_homology_channels(arr[i], cfg) for i in range(arr.shape[0])], axis=0)


def stack_persistence_vectors(images: np.ndarray) -> np.ndarray:
    """Batch-compute non-spatial global persistence feature vectors ``(N, F)``."""
    arr = np.asarray(images, dtype=np.float32)
    return np.stack([compute_persistence_summary_vector(arr[i]) for i in range(arr.shape[0])], axis=0)

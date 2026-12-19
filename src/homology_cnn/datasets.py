"""2D/3D spatial-topological benchmarks and MNIST / 3D-MNIST loaders."""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Tuple
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter, rotate, shift, zoom

from .filtrations import normalize_unit

MORPHOLOGY_2D_CLASSES: tuple[str, ...] = (
    "Open Arc (b0=1, b1=0)",
    "Circular Loop (b0=1, b1=1)",
    "Loop + Stem (b0=1, b1=1)",
    "Double Loop (b0=1, b1=2)",
    "Ring + Core (b0=2, b1=1)",
    "Broken 3-Arc (b0=3, b1=0)",
)

TOPOLOGY_3D_CLASSES: tuple[str, ...] = (
    "Solid Ellipsoid (b0=1, b1=0, b2=0)",
    "Spherical Shell (b0=1, b1=0, b2=1)",
    "Cubic Box Shell (b0=1, b1=0, b2=1)",
    "Solid Torus (b0=1, b1=1, b2=0)",
    "Double Torus (b0=1, b1=2, b2=0)",
)


def _min_dist_to_polyline(px: np.ndarray, py: np.ndarray, pts: np.ndarray) -> np.ndarray:
    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    ab_sq = np.sum(ab * ab, axis=1) + 1e-12

    apx = px[..., None] - a[:, 0]
    apy = py[..., None] - a[:, 1]
    t = np.clip((apx * ab[:, 0] + apy * ab[:, 1]) / ab_sq, 0.0, 1.0)
    cx = a[:, 0] + t * ab[:, 0]
    cy = a[:, 1] + t * ab[:, 1]
    d2 = (px[..., None] - cx) ** 2 + (py[..., None] - cy) ** 2
    return np.sqrt(np.min(d2, axis=-1))


def generate_2d_morphology_dataset(
    n_per_class: int = 20,
    *,
    size: int = 48,
    noise_std: float = 0.09,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 6-class 2D spatial-topological morphologies under random rotation & shift.

    Designed to require BOTH global persistent homology and spatial localization:
    - Locally, ``Open Arc``, ``Closed Loop``, and ``Broken 3-Arc`` share identical curved stroke patches.
    - Globally, ``Nested Island`` (core inside ring) and ``Exterior Satellite`` (core outside ring)
      have IDENTICAL Betti numbers ``(b0=2, b1=1)`` and nearly identical persistence diagrams, so
      coordinate-free TDA vectors cannot separate them without spatial CNN coupling.
    """
    rng = np.random.default_rng(seed)
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    gx, gy = np.meshgrid(lin, lin, indexing="ij")

    num_classes = len(MORPHOLOGY_2D_CLASSES)
    images = np.zeros((num_classes * n_per_class, size, size), dtype=np.float32)
    labels = np.zeros((num_classes * n_per_class,), dtype=np.int64)

    stroke_w = 0.082
    idx = 0
    for cls in range(num_classes):
        for _ in range(n_per_class):
            theta = rng.uniform(0.0, 2.0 * np.pi)
            tx = rng.uniform(-0.11, 0.11)
            ty = rng.uniform(-0.11, 0.11)
            sx = rng.uniform(0.90, 1.10)
            sy = rng.uniform(0.90, 1.10)

            c, s = np.cos(theta), np.sin(theta)
            x = ((gx - tx) * c + (gy - ty) * s) / sx
            y = (-(gx - tx) * s + (gy - ty) * c) / sy

            a2 = rng.uniform(-0.08, 0.08)
            a3 = rng.uniform(-0.06, 0.06)

            if cls == 0:
                # Open C-curved arc (b0=1, b1=0)
                t = np.linspace(0.48, 2.0 * np.pi - 0.48, 56)
                r = 0.54 * (1.0 + a2 * np.cos(2 * t) + a3 * np.sin(3 * t))
                pts = np.column_stack([r * np.cos(t), r * np.sin(t)])
                dist = _min_dist_to_polyline(x, y, pts)
            elif cls == 1:
                # Circular Loop: smooth closed ring of radius 0.42 (b0=1, b1=1)
                t = np.linspace(0.0, 2.0 * np.pi, 64)
                r = 0.42 * (1.0 + 0.5 * a2 * np.cos(2 * t))
                pts = np.column_stack([r * np.cos(t), r * np.sin(t)])
                dist = _min_dist_to_polyline(x, y, pts)
            elif cls == 2:
                # Loop + Stem (Paddle / Key): IDENTICAL ring of radius 0.42 + protruding straight stem (b0=1, b1=1)
                # Topologically homeomorphic to Circular Loop with matching H1 persistence, requiring CNN geometry!
                t = np.linspace(0.0, 2.0 * np.pi, 60)
                r = 0.42 * (1.0 + 0.5 * a2 * np.cos(2 * t))
                pts_ring = np.column_stack([-0.14 + r * np.cos(t), r * np.sin(t)])
                pts_stem = np.array([[0.28, 0.0], [0.76, 0.0]])
                dist = np.minimum(_min_dist_to_polyline(x, y, pts_ring), _min_dist_to_polyline(x, y, pts_stem))
            elif cls == 3:
                # Double loop / figure-eight (b0=1, b1=2)
                t = np.linspace(0.0, 2.0 * np.pi, 48)
                r1 = 0.32 * (1.0 + a2 * np.cos(2 * t))
                r2 = 0.32 * (1.0 - a2 * np.cos(2 * t))
                pts1 = np.column_stack([-0.30 + r1 * np.cos(t), r1 * np.sin(t)])
                pts2 = np.column_stack([0.30 + r2 * np.cos(t), r2 * np.sin(t)])
                dist = np.minimum(_min_dist_to_polyline(x, y, pts1), _min_dist_to_polyline(x, y, pts2))
            elif cls == 4:
                # Ring + Core: outer ring enclosing a central island (b0=2, b1=1)
                t = np.linspace(0.0, 2.0 * np.pi, 60)
                r = 0.54 * (1.0 + 0.6 * a2 * np.cos(2 * t))
                pts = np.column_stack([r * np.cos(t), r * np.sin(t)])
                d_ring = _min_dist_to_polyline(x, y, pts)
                d_core = np.maximum(0.0, np.sqrt(x ** 2 + y ** 2) - 0.085)
                dist = np.minimum(d_ring, d_core)
            else:
                # Three disconnected curved arcs along a circle (b0=3, b1=0)
                dists = []
                for k in range(3):
                    base = k * (2.0 * np.pi / 3.0)
                    t = np.linspace(base + 0.35, base + (2.0 * np.pi / 3.0) - 0.35, 22)
                    r = 0.54 * (1.0 + a2 * np.cos(2 * t))
                    pts = np.column_stack([r * np.cos(t), r * np.sin(t)])
                    dists.append(_min_dist_to_polyline(x, y, pts))
                dist = np.minimum(dists[0], np.minimum(dists[1], dists[2]))

            field = np.exp(-0.5 * (dist / stroke_w) ** 2)
            if noise_std > 0:
                raw_noise = rng.normal(0.0, 1.0, size=(size, size))
                corr_noise = gaussian_filter(raw_noise, sigma=1.1, mode="reflect")
                corr_noise = corr_noise / max(float(np.std(corr_noise)), 1e-6)
                field = field + noise_std * corr_noise

            images[idx] = normalize_unit(np.clip(field, 0.0, 1.25))
            labels[idx] = cls
            idx += 1

    perm = rng.permutation(len(labels))
    return images[perm], labels[perm]


def _random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    q = q * np.where(d >= 0, 1.0, -1.0)
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def generate_3d_topological_volumes(
    n_per_class: int = 16,
    *,
    size: int = 24,
    noise_std: float = 0.07,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 5-class 3D volumetric solids under uniform SO(3) rotations and scale jitter."""
    rng = np.random.default_rng(seed)
    lin = np.linspace(-1.25, 1.25, size, dtype=np.float64)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    coords = np.stack([gx, gy, gz], axis=-1)

    num_classes = len(TOPOLOGY_3D_CLASSES)
    volumes = np.zeros((num_classes * n_per_class, size, size, size), dtype=np.float32)
    labels = np.zeros((num_classes * n_per_class,), dtype=np.int64)

    idx = 0
    for cls in range(num_classes):
        for _ in range(n_per_class):
            rot = _random_so3_matrix(rng)
            shift_v = rng.uniform(-0.16, 0.16, size=(1, 1, 1, 3))
            global_scale = rng.uniform(0.82, 1.16)
            scales = global_scale * rng.uniform(0.90, 1.10, size=(3,))
            p = ((coords - shift_v) @ rot) / scales
            x, y, z = p[..., 0], p[..., 1], p[..., 2]

            if cls == 0:
                r = np.sqrt((x / 0.60) ** 2 + (y / 0.52) ** 2 + (z / 0.48) ** 2)
                sdf = (r - 1.0) * 0.52
                density = 1.0 / (1.0 + np.exp(sdf / 0.055))
            elif cls == 1:
                # Spherical Shell: smooth L2 hollow sphere (inradius ~0.42, outradius ~0.72; b0=1, b1=0, b2=1)
                r_l2 = np.sqrt(x ** 2 + y ** 2 + z ** 2)
                sdf = np.abs(r_l2 - 0.57) - 0.145
                density = 1.0 / (1.0 + np.exp(sdf / 0.048))
            elif cls == 2:
                # Cubic Box Shell: sharp-cornered L_inf hollow cube of SAME cavity inradius (b0=1, b1=0, b2=1)
                # Homeomorphic to Spherical Shell with matching H2 persistence, differing in 3D surface geometry!
                r_inf = np.maximum(np.abs(x), np.maximum(np.abs(y), np.abs(z)))
                sdf = np.abs(r_inf - 0.57) - 0.145
                density = 1.0 / (1.0 + np.exp(sdf / 0.048))
            elif cls == 3:
                q_rad = np.sqrt(x ** 2 + y ** 2) - 0.58
                sdf = np.sqrt(q_rad ** 2 + z ** 2) - 0.27
                density = 1.0 / (1.0 + np.exp(sdf / 0.055))
            else:
                q1 = np.sqrt((x + 0.39) ** 2 + y ** 2) - 0.39
                d1 = np.sqrt(q1 ** 2 + z ** 2) - 0.215
                q2 = np.sqrt((x - 0.39) ** 2 + y ** 2) - 0.39
                d2 = np.sqrt(q2 ** 2 + z ** 2) - 0.215
                sdf = np.minimum(d1, d2)
                density = 1.0 / (1.0 + np.exp(sdf / 0.055))

            if noise_std > 0:
                n3 = gaussian_filter(rng.normal(0.0, 1.0, size=(size, size, size)), sigma=0.9, mode="reflect")
                n3 = n3 / max(float(np.std(n3)), 1e-6)
                density = density + noise_std * n3

            volumes[idx] = normalize_unit(np.clip(density, 0.0, 1.15))
            labels[idx] = cls
            idx += 1

    perm = rng.permutation(len(labels))
    return volumes[perm], labels[perm]


def load_mnist_2d(
    repo_root: Path | None = None,
    *,
    resize_to: int = 28,
    max_test: int | None = 2000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load 2D MNIST from local archive or user cache (~/.cache/homology_cnn)."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root) / "local_archive" / "datasets" / "mnist.pkl.gz")
    candidates.append(Path("local_archive") / "datasets" / "mnist.pkl.gz")
    candidates.append(Path.home() / ".cache" / "homology_cnn" / "mnist.pkl.gz")

    train_x = train_y = test_x = test_y = None
    for p in candidates:
        if p.is_file():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with gzip.open(p, "rb") as f:
                    td, _vd, ts = pickle.load(f, encoding="latin1")
            train_x = np.asarray(td[0], dtype=np.float32).reshape(-1, 28, 28)
            train_y = np.asarray(td[1], dtype=np.int64)
            test_x = np.asarray(ts[0], dtype=np.float32).reshape(-1, 28, 28)
            test_y = np.asarray(ts[1], dtype=np.int64)
            break

    if train_x is None:
        from torchvision import datasets

        cache_dir = Path.home() / ".cache" / "homology_cnn" / "torchvision_mnist"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ds_tr = datasets.MNIST(str(cache_dir), train=True, download=True)
        ds_te = datasets.MNIST(str(cache_dir), train=False, download=True)
        train_x = ds_tr.data.numpy().astype(np.float32) / 255.0
        train_y = ds_tr.targets.numpy().astype(np.int64)
        test_x = ds_te.data.numpy().astype(np.float32) / 255.0
        test_y = ds_te.targets.numpy().astype(np.int64)

    assert train_x is not None and train_y is not None and test_x is not None and test_y is not None

    if max_test is not None and max_test < len(test_y):
        rng = np.random.default_rng(2026)
        per_cls = max(1, max_test // 10)
        sel = np.concatenate([rng.choice(np.where(test_y == c)[0], size=per_cls, replace=False) for c in range(10)])
        sel.sort()
        test_x = test_x[sel]
        test_y = test_y[sel]

    if resize_to != 28:
        scale = float(resize_to) / 28.0
        train_x = np.stack([zoom(img, scale, order=1) for img in train_x], axis=0).astype(np.float32)
        test_x = np.stack([zoom(img, scale, order=1) for img in test_x], axis=0).astype(np.float32)

    return np.clip(train_x, 0.0, 1.0), train_y, np.clip(test_x, 0.0, 1.0), test_y


def load_mnist_3d(
    repo_root: Path | None = None,
    *,
    max_test: int | None = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Load 16x16x16 3D-MNIST voxel grids if present locally."""
    roots = [Path(repo_root)] if repo_root is not None else []
    roots.append(Path("."))
    for r in roots:
        tr_p = r / "local_archive" / "legacy_npz" / "rmnist3d10000_s16_train_life.npz"
        te_p = r / "local_archive" / "legacy_npz" / "mnist3d_s16_test_life.npz"
        if tr_p.is_file() and te_p.is_file():
            tr_d = np.load(tr_p)
            te_d = np.load(te_p)
            tr_x = np.asarray(tr_d["x"][:, 0], dtype=np.float32)
            tr_y = np.asarray(tr_d["y"], dtype=np.int64)
            te_x = np.asarray(te_d["x"][:, 0], dtype=np.float32)
            te_y = np.asarray(te_d["y"], dtype=np.int64)
            if max_test is not None and max_test < len(te_y):
                rng = np.random.default_rng(2026)
                per_cls = max(1, max_test // 10)
                sel = np.concatenate(
                    [rng.choice(np.where(te_y == c)[0], size=per_cls, replace=False) for c in range(10)]
                )
                sel.sort()
                te_x = te_x[sel]
                te_y = te_y[sel]
            return tr_x, tr_y, te_x, te_y
    return None


def sample_fewshot_subset(
    x: np.ndarray,
    y: np.ndarray,
    n_per_class: int,
    *,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample an exact class-balanced few-shot subset of ``n_per_class`` items per label."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    chosen: list[np.ndarray] = []
    for c in classes:
        idx = np.where(y == c)[0]
        if len(idx) < n_per_class:
            raise ValueError(f"Class {c} has only {len(idx)} samples, requested {n_per_class}.")
        chosen.append(rng.choice(idx, size=n_per_class, replace=False))
    sub_idx = np.concatenate(chosen)
    rng.shuffle(sub_idx)
    return x[sub_idx], y[sub_idx]


def apply_2d_geometric_perturbation(
    images: np.ndarray,
    *,
    max_angle_deg: float = 30.0,
    max_shift_px: float = 3.0,
    seed: int = 0,
) -> np.ndarray:
    """Apply random planar rotations and translations to test geometric stability."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(images, dtype=np.float32)
    for i in range(len(images)):
        ang = float(rng.uniform(-max_angle_deg, max_angle_deg))
        dx = float(rng.uniform(-max_shift_px, max_shift_px))
        dy = float(rng.uniform(-max_shift_px, max_shift_px))
        warped = rotate(images[i], angle=ang, reshape=False, order=1, mode="constant", cval=0.0)
        warped = shift(warped, shift=(dx, dy), order=1, mode="constant", cval=0.0)
        out[i] = np.clip(warped, 0.0, 1.0).astype(np.float32)
    return out

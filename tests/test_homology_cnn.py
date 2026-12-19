"""Mathematical invariant, model, CLI, and repository hygiene tests for HomologyCNN."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest
import torch

from homology_cnn import (
    HomologyFeatureConfig,
    channel_names,
    compute_homology_channels,
    compute_persistence_summary_vector,
    generate_2d_morphology_dataset,
    max_gaussian_envelope,
    num_output_channels,
    stack_dataset_features,
    stack_persistence_vectors,
)
from homology_cnn.cli import main as cli_main
from homology_cnn.models import HomologyConvNet, PersistenceMLP, differentiable_total_persistence
from homology_cnn.training import train_and_evaluate


def test_max_gaussian_envelope_prevents_3d_additive_oversaturation() -> None:
    """Dense clusters of low-weight 3D voxels must never additively blow up above their weight."""
    vol = np.zeros((16, 16, 16), dtype=np.float32)
    vol[5:11, 5:11, 5:11] = 0.25
    env = max_gaussian_envelope(vol, sigma=1.6)
    assert env.shape == (16, 16, 16)
    assert np.isclose(float(env.max()), 0.25, atol=1e-5)
    assert float(env[2, 8, 8]) < 0.25 and float(env[2, 8, 8]) > 0.0


def test_2d_ring_vs_open_arc_topological_discrimination() -> None:
    """A closed 2D ring activates H1 cycle & interior channels; an open C-arc does not."""
    lin = np.linspace(-1.0, 1.0, 40)
    gx, gy = np.meshgrid(lin, lin, indexing="ij")
    r = np.sqrt(gx ** 2 + gy ** 2)
    ang = np.arctan2(gy, gx)

    ring = np.exp(-0.5 * ((r - 0.55) / 0.08) ** 2).astype(np.float32)
    open_arc = (ring * (np.abs(ang) > 0.65)).astype(np.float32)

    cfg = HomologyFeatureConfig(mode="signed_distance", sigma=1.0)
    f_ring = compute_homology_channels(ring, cfg)
    f_arc = compute_homology_channels(open_arc, cfg)

    assert f_ring.shape == (4, 40, 40)
    assert float(f_ring[2].max()) > 0.6
    assert float(f_ring[3].max()) > 0.6
    assert float(f_arc[2].max()) < 0.05
    assert float(f_arc[3].max()) < 0.05


def test_symmetric_h0_has_no_elder_rule_flip() -> None:
    """Perturbing relative component thickness must not flip which component is painted in H0."""
    lin = np.linspace(-1.0, 1.0, 44)
    gx, gy = np.meshgrid(lin, lin, indexing="ij")

    # Large ring on left + small disk on right; vary small disk radius across ring thickness
    d_ring = np.abs(np.sqrt((gx + 0.25) ** 2 + gy ** 2) - 0.36)
    ring_part = np.exp(-0.5 * (d_ring / 0.075) ** 2)

    disk_thin = np.exp(-0.5 * (np.maximum(0.0, np.sqrt((gx - 0.62) ** 2 + gy ** 2) - 0.04) / 0.07) ** 2)
    disk_thick = np.exp(-0.5 * (np.maximum(0.0, np.sqrt((gx - 0.62) ** 2 + gy ** 2) - 0.11) / 0.07) ** 2)

    cfg = HomologyFeatureConfig(mode="signed_distance", sigma=0.9)
    ch_a = compute_homology_channels(np.maximum(ring_part, disk_thin).astype(np.float32), cfg)
    ch_b = compute_homology_channels(np.maximum(ring_part, disk_thick).astype(np.float32), cfg)

    # Both the left ring region and right disk region remain illuminated in both cases
    assert float(ch_a[1, :22, :].max()) > 0.3 and float(ch_a[1, 30:, :].max()) > 0.3
    assert float(ch_b[1, :22, :].max()) > 0.3 and float(ch_b[1, 30:, :].max()) > 0.3


def test_spatial_coupling_distinguishes_nested_island_from_exterior_satellite() -> None:
    """Nested Island and Exterior Satellite share (b0=2, b1=1) but differ in H0 * H1_interior overlap."""
    lin = np.linspace(-1.0, 1.0, 48)
    gx, gy = np.meshgrid(lin, lin, indexing="ij")

    ring_in = np.exp(-0.5 * (np.abs(np.sqrt(gx ** 2 + gy ** 2) - 0.50) / 0.075) ** 2)
    core_in = np.exp(-0.5 * (np.maximum(0.0, np.sqrt(gx ** 2 + gy ** 2) - 0.08) / 0.075) ** 2)
    nested = np.maximum(ring_in, core_in).astype(np.float32)

    ring_out = np.exp(-0.5 * (np.abs(np.sqrt((gx + 0.18) ** 2 + gy ** 2) - 0.38) / 0.075) ** 2)
    core_out = np.exp(-0.5 * (np.maximum(0.0, np.sqrt((gx - 0.62) ** 2 + gy ** 2) - 0.08) / 0.075) ** 2)
    satellite = np.maximum(ring_out, core_out).astype(np.float32)

    cfg = HomologyFeatureConfig(mode="signed_distance", sigma=1.0)
    f_nested = compute_homology_channels(nested, cfg)
    f_sat = compute_homology_channels(satellite, cfg)

    # Inside nested configuration, the central core sits surrounded by the H1 interior moat
    center_overlap_nested = float(np.mean(f_nested[1, 20:28, 20:28]) * np.mean(f_nested[3, 14:34, 14:34]))
    sat_region_interior = float(np.mean(f_sat[3, 35:, 20:28]))
    assert center_overlap_nested > 0.05
    assert sat_region_interior < 0.01


def test_3d_ball_torus_and_hollow_shell_homology_separation() -> None:
    lin = np.linspace(-1.25, 1.25, 20)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    r = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)

    ball = (r <= 0.75).astype(np.float32)
    shell = ((r <= 0.90) & (r >= 0.48)).astype(np.float32)
    torus = (((np.sqrt(gx ** 2 + gy ** 2) - 0.68) ** 2 + gz ** 2) <= 0.26 ** 2).astype(np.float32)

    cfg = HomologyFeatureConfig(mode="signed_distance", sigma=0.9)
    c_ball = compute_homology_channels(ball, cfg)
    c_shell = compute_homology_channels(shell, cfg)
    c_torus = compute_homology_channels(torus, cfg)

    assert c_ball.shape == (5, 20, 20, 20)
    assert float(c_ball[2].max()) < 0.05 and float(c_ball[3].max()) < 0.05
    assert float(c_torus[2].max()) > 0.45 and float(c_torus[3].max()) < 0.05
    assert float(c_shell[2].max()) < 0.05 and float(c_shell[3].max()) > 0.45 and float(c_shell[4].max()) > 0.45


@pytest.mark.parametrize("mode", ["none", "signed_distance", "grayscale", "hybrid", "histogram"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_all_feature_modes_shapes_and_constant_safety(mode: str, ndim: int) -> None:
    cfg = HomologyFeatureConfig(mode=mode, n_birth_bins=2, n_life_bins=2)  # type: ignore[arg-type]
    shape = (18, 18) if ndim == 2 else (12, 12, 12)
    expected_c = num_output_channels(ndim, cfg)
    assert len(channel_names(ndim, cfg)) == expected_c

    rng = np.random.default_rng(42)
    arr = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
    out = compute_homology_channels(arr, cfg)
    assert out.shape == (expected_c, *shape)
    assert np.all(np.isfinite(out))

    out_z = compute_homology_channels(np.zeros(shape, dtype=np.float32), cfg)
    assert out_z.shape == (expected_c, *shape)
    assert np.all(np.isfinite(out_z))


def test_90_degree_rotation_invariance_of_persistence_integrals() -> None:
    imgs, _ = generate_2d_morphology_dataset(n_per_class=1, size=36, seed=7)
    img = imgs[0]
    rot_img = np.rot90(img, k=1)

    cfg = HomologyFeatureConfig(mode="signed_distance", sigma=1.0)
    f0 = compute_homology_channels(img, cfg)
    f1 = compute_homology_channels(rot_img, cfg)

    np.testing.assert_allclose(f0.max(axis=(1, 2)), f1.max(axis=(1, 2)), atol=1e-4)
    np.testing.assert_allclose(f0.mean(axis=(1, 2)), f1.mean(axis=(1, 2)), atol=1e-4)


@pytest.mark.parametrize("dim,size", [(2, 24), (3, 16)])
@pytest.mark.parametrize("pool", ["spp", "gap_gmp", "fc"])
def test_residual_spp_convnet_and_persistence_mlp(dim: int, size: int, pool: str) -> None:
    shape = (4, 4, size, size) if dim == 2 else (3, 5, size, size, size)
    x = torch.randn(*shape, requires_grad=True)
    model = HomologyConvNet(
        in_channels=shape[1],
        num_classes=5,
        dim=dim,
        spatial_size=size,
        base_channels=16,
        pool=pool,  # type: ignore[arg-type]
    )
    logits = model(x)
    assert logits.shape == (shape[0], 5)
    logits.sum().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))

    vec = compute_persistence_summary_vector(np.zeros((size,) * dim, dtype=np.float32))
    mlp = PersistenceMLP(in_features=len(vec), num_classes=5)
    out_mlp = mlp(torch.from_numpy(vec).unsqueeze(0))
    assert out_mlp.shape == (1, 5)


def test_differentiable_total_persistence_gradients() -> None:
    lin = torch.linspace(-1.0, 1.0, 20)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    arr = torch.abs(torch.sqrt(gx ** 2 + gy ** 2) - 0.55).clone().detach().requires_grad_(True)

    tp = differentiable_total_persistence(arr, dim=1, min_life=0.05)
    assert float(tp.item()) > 0.1
    tp.backward()
    assert arr.grad is not None and float(arr.grad.abs().sum().item()) > 0.0


def test_end_to_end_training_and_cli_extract(tmp_path: Path) -> None:
    x_tr, y_tr = generate_2d_morphology_dataset(n_per_class=2, size=24, seed=1)
    x_te, y_te = generate_2d_morphology_dataset(n_per_class=2, size=24, seed=2)
    cfg = HomologyFeatureConfig(mode="signed_distance")
    f_tr = stack_dataset_features(x_tr, cfg)
    f_te = stack_dataset_features(x_te, cfg)

    _, res = train_and_evaluate(
        f_tr, y_tr, f_te, y_te, epochs=3, batch_size=6, base_channels=16, device="cpu", seed=0, eval_points=0
    )
    assert 0.0 <= res.accuracy <= 100.0

    p_tr = stack_persistence_vectors(x_tr)
    p_te = stack_persistence_vectors(x_te)
    _, res_mlp = train_and_evaluate(
        p_tr, y_tr, p_te, y_te, epochs=3, batch_size=6, base_channels=16, device="cpu", seed=0, eval_points=0
    )
    assert 0.0 <= res_mlp.accuracy <= 100.0

    in_npy = tmp_path / "sample.npy"
    out_npy = tmp_path / "stacked.npy"
    np.save(in_npy, x_tr[0])
    rc = cli_main(["extract", str(in_npy), "-o", str(out_npy), "--mode", "signed_distance"])
    assert rc == 0
    assert np.load(out_npy).shape == (4, 24, 24)


def test_no_hardcoded_user_paths_in_public_files() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    path_re = re.compile(r"([A-Za-z]:\\Users\\[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+)")
    checked = 0
    for ext in ("*.py", "*.toml", "*.md", "*.html", "*.js", "*.css", "*.cff", "*.yml"):
        for fp in repo_root.rglob(ext):
            if "local_archive" in fp.parts or ".git" in fp.parts or ".claude" in fp.parts:
                continue
            if fp.resolve() == Path(__file__).resolve():
                continue
            text = fp.read_text(encoding="utf-8")
            assert not path_re.search(text), f"Hardcoded user path found in {fp}"
            checked += 1
    assert checked >= 5

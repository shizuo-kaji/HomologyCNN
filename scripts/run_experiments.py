#!/usr/bin/env python3
"""Run 2D & 3D HomologyCNN benchmarks, export live browser weights, and render figures.

Compares three complementary approaches:
  1. CNN (Image Only): local convolutional features without persistent homology.
  2. Global PH + MLP (Non-Spatial): persistent homology summary vectors without spatial maps.
  3. HomologyCNN: spatially localized homology channels coupled with 2D/3D ConvNets.

Run with:
    PYTHONPATH=src python -u -X utf8 scripts/run_experiments.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from homology_cnn.datasets import (
    MORPHOLOGY_2D_CLASSES,
    TOPOLOGY_3D_CLASSES,
    apply_2d_geometric_perturbation,
    generate_2d_morphology_dataset,
    generate_3d_topological_volumes,
    load_mnist_2d,
    sample_fewshot_subset,
)
from homology_cnn.features import (
    HomologyFeatureConfig,
    compute_homology_channels,
    stack_dataset_features,
    stack_persistence_vectors,
)
from homology_cnn.models import HomologyConvNet
from homology_cnn.training import evaluate_classifier, train_and_evaluate

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
DATA_DIR = REPO_ROOT / "docs" / "data"

METHOD_SPECS = [
    ("none", "CNN (Image Only)", "#64748b", "--", "o"),
    ("tda_mlp", "Global PH + MLP (Non-Spatial)", "#d97706", "-.", "s"),
    ("signed_distance", "HomologyCNN (Image + Homology Maps)", "#0284c7", "-", "D"),
]


def _setup_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _extract_method_features(raw: np.ndarray, method: str) -> np.ndarray:
    if method == "tda_mlp":
        return stack_persistence_vectors(raw)
    return stack_dataset_features(raw, HomologyFeatureConfig(mode=method))  # type: ignore[arg-type]


def run_morphology_2d_sweep(device: str, n_trials: int = 8) -> dict:
    print("\n[1/3] 2D Spatial-Topological Morphology Benchmark (6 classes)...")
    ns = [2, 5, 10, 20]
    size = 48
    test_raw, test_y = generate_2d_morphology_dataset(n_per_class=100, size=size, seed=9100)
    n_cls = len(MORPHOLOGY_2D_CLASSES)

    pre_full = stack_dataset_features(test_raw, HomologyFeatureConfig(mode="signed_distance"))
    precomputed_test = {
        "none": pre_full[:, :1],
        "tda_mlp": stack_persistence_vectors(test_raw),
        "signed_distance": pre_full,
    }
    results: Dict[str, dict] = {"n_values": ns, "classes": list(MORPHOLOGY_2D_CLASSES), "methods": {}}
    conf_n5: Dict[str, list] = {}
    per_cls_n5: Dict[str, list] = {}

    split_cache: dict[tuple[int, int], tuple[dict[str, np.ndarray], np.ndarray]] = {}
    for n in ns:
        for t in range(n_trials):
            seed = 1000 + 37 * t + n
            tr_raw, tr_y = generate_2d_morphology_dataset(n_per_class=n, size=size, seed=seed)
            f_full = stack_dataset_features(tr_raw, HomologyFeatureConfig(mode="signed_distance"))
            split_cache[(n, t)] = (
                {
                    "none": f_full[:, :1],
                    "tda_mlp": stack_persistence_vectors(tr_raw),
                    "signed_distance": f_full,
                },
                tr_y,
            )

    for method, label, *_ in METHOD_SPECS:
        means, stds, top2_means, all_trials = [], [], [], []
        for n in ns:
            accs, top2s = [], []
            cls_mat: List[List[float]] = []
            conf_sum = np.zeros((n_cls, n_cls), dtype=np.int64)
            epochs = 140 if n <= 5 else 110
            for t in range(n_trials):
                seed = 1000 + 37 * t + n
                tr_dict, tr_y = split_cache[(n, t)]
                tr_feat = tr_dict[method]
                _, ev = train_and_evaluate(
                    tr_feat,
                    tr_y,
                    precomputed_test[method],
                    test_y,
                    num_classes=n_cls,
                    epochs=epochs,
                    batch_size=min(24, len(tr_y)),
                    lr=2.2e-3,
                    seed=seed,
                    device=device,
                    eval_points=0,
                )
                accs.append(ev.accuracy)
                top2s.append(ev.top2_accuracy)
                cls_mat.append(ev.per_class_accuracy)
                conf_sum += np.asarray(ev.confusion_matrix, dtype=np.int64)

            m_acc = float(np.mean(accs))
            s_acc = float(np.std(accs))
            means.append(round(m_acc, 2))
            stds.append(round(s_acc, 2))
            top2_means.append(round(float(np.mean(top2s)), 2))
            all_trials.append([round(v, 2) for v in accs])
            if n == 5:
                row_sums = np.maximum(conf_sum.sum(axis=1, keepdims=True), 1)
                conf_n5[method] = np.round(100.0 * conf_sum / row_sums, 1).tolist()
                per_cls_n5[method] = np.round(np.mean(np.asarray(cls_mat), axis=0), 2).tolist()
            print(f"  morphology2d | {method:15s} | n={n:2d} | Acc={m_acc:6.2f}% +- {s_acc:4.2f}%")

        results["methods"][method] = {
            "label": label,
            "acc_mean": means,
            "acc_std": stds,
            "top2_mean": top2_means,
            "trials": all_trials,
        }

    results["confusion_n5_pct"] = conf_n5
    results["per_class_n5"] = per_cls_n5
    return results


def run_mnist_2d_experiments(device: str, n_trials: int = 8) -> dict:
    print("\n[2/3] 2D Handwritten Digits (Few-Shot & Rotated/Shifted MNIST)...")
    ns = [1, 2, 5, 10]
    size = 36
    tr_all_x, tr_all_y, test_clean_raw, test_y = load_mnist_2d(
        REPO_ROOT, resize_to=size, max_test=2000
    )
    test_pert_raw = apply_2d_geometric_perturbation(
        test_clean_raw, max_angle_deg=26.0, max_shift_px=2.5, seed=2026
    )

    f_clean_full = stack_dataset_features(test_clean_raw, HomologyFeatureConfig(mode="signed_distance"))
    f_pert_full = stack_dataset_features(test_pert_raw, HomologyFeatureConfig(mode="signed_distance"))
    test_clean_feat = {
        "none": f_clean_full[:, :1],
        "tda_mlp": stack_persistence_vectors(test_clean_raw),
        "signed_distance": f_clean_full,
    }
    test_pert_feat = {
        "none": f_pert_full[:, :1],
        "tda_mlp": stack_persistence_vectors(test_pert_raw),
        "signed_distance": f_pert_full,
    }

    split_cache: dict[tuple[int, int], tuple[dict[str, np.ndarray], np.ndarray]] = {}
    for n in ns:
        for t in range(n_trials):
            seed = 2000 + 53 * t + n
            tr_raw, tr_y = sample_fewshot_subset(tr_all_x, tr_all_y, n_per_class=n, seed=seed)
            f_full = stack_dataset_features(tr_raw, HomologyFeatureConfig(mode="signed_distance"))
            split_cache[(n, t)] = (
                {
                    "none": f_full[:, :1],
                    "tda_mlp": stack_persistence_vectors(tr_raw),
                    "signed_distance": f_full,
                },
                tr_y,
            )

    results: Dict[str, dict] = {
        "n_values": ns,
        "clean_methods": {},
        "perturbed_methods": {},
        "per_digit_n2_clean": {},
        "per_digit_n5_perturbed": {},
    }

    for method, label, *_ in METHOD_SPECS:
        c_means, c_stds, c_top2 = [], [], []
        p_means, p_stds, p_top2 = [], [], []

        for n in ns:
            c_accs, c_t2s = [], []
            p_accs, p_t2s = [], []
            c_per_cls_acc: List[List[float]] = []
            p_per_cls_acc: List[List[float]] = []
            epochs = 140 if n <= 2 else 115

            for t in range(n_trials):
                seed = 2000 + 53 * t + n
                tr_dict, tr_y = split_cache[(n, t)]
                tr_feat = tr_dict[method]

                model, ev_clean = train_and_evaluate(
                    tr_feat,
                    tr_y,
                    test_clean_feat[method],
                    test_y,
                    num_classes=10,
                    epochs=epochs,
                    batch_size=min(20, len(tr_y)),
                    lr=2.0e-3,
                    seed=seed,
                    device=device,
                    eval_points=0,
                )
                p_acc, p_t2, p_cls, _ = evaluate_classifier(
                    model,
                    test_pert_feat[method],
                    test_y,
                    num_classes=10,
                    batch_size=512,
                    device=device,
                )

                c_accs.append(ev_clean.accuracy)
                c_t2s.append(ev_clean.top2_accuracy)
                p_accs.append(p_acc)
                p_t2s.append(p_t2)
                c_per_cls_acc.append(ev_clean.per_class_accuracy)
                p_per_cls_acc.append(p_cls)

            cm, cs = float(np.mean(c_accs)), float(np.std(c_accs))
            pm, ps = float(np.mean(p_accs)), float(np.std(p_accs))
            c_means.append(round(cm, 2))
            c_stds.append(round(cs, 2))
            c_top2.append(round(float(np.mean(c_t2s)), 2))
            p_means.append(round(pm, 2))
            p_stds.append(round(ps, 2))
            p_top2.append(round(float(np.mean(p_t2s)), 2))

            if n == 2:
                results["per_digit_n2_clean"][method] = np.round(
                    np.mean(np.asarray(c_per_cls_acc), axis=0), 2
                ).tolist()
            if n == 5:
                results["per_digit_n5_perturbed"][method] = np.round(
                    np.mean(np.asarray(p_per_cls_acc), axis=0), 2
                ).tolist()

            print(
                f"  mnist2d      | {method:15s} | n={n:2d} | "
                f"Clean={cm:5.2f}%+-{cs:4.2f}% | Rot/Shift={pm:5.2f}%+-{ps:4.2f}%"
            )

        results["clean_methods"][method] = {
            "label": label,
            "acc_mean": c_means,
            "acc_std": c_stds,
            "top2_mean": c_top2,
        }
        results["perturbed_methods"][method] = {
            "label": label,
            "acc_mean": p_means,
            "acc_std": p_stds,
            "top2_mean": p_top2,
        }

    return results


def run_volumes_3d_sweep(device: str, n_trials: int = 8) -> dict:
    print("\n[3/3] 3D SO(3)-Rotated Volumetric Classification (5 classes, Conv3d)...")
    ns = [1, 2, 4, 8]
    size = 24
    test_raw, test_y = generate_3d_topological_volumes(n_per_class=60, size=size, seed=9300)
    n_cls = len(TOPOLOGY_3D_CLASSES)

    pre3_full = stack_dataset_features(test_raw, HomologyFeatureConfig(mode="signed_distance"))
    precomputed_test = {
        "none": pre3_full[:, :1],
        "tda_mlp": stack_persistence_vectors(test_raw),
        "signed_distance": pre3_full,
    }
    results: Dict[str, dict] = {"n_values": ns, "classes": list(TOPOLOGY_3D_CLASSES), "methods": {}}
    per_cls_n2: Dict[str, list] = {}

    split_cache: dict[tuple[int, int], tuple[dict[str, np.ndarray], np.ndarray]] = {}
    for n in ns:
        for t in range(n_trials):
            seed = 3000 + 41 * t + n
            tr_raw, tr_y = generate_3d_topological_volumes(n_per_class=n, size=size, seed=seed)
            f_full = stack_dataset_features(tr_raw, HomologyFeatureConfig(mode="signed_distance"))
            split_cache[(n, t)] = (
                {
                    "none": f_full[:, :1],
                    "tda_mlp": stack_persistence_vectors(tr_raw),
                    "signed_distance": f_full,
                },
                tr_y,
            )

    for method, label, *_ in METHOD_SPECS:
        means, stds, top2_means, all_trials = [], [], [], []
        for n in ns:
            accs, top2s = [], []
            cls_mat: List[List[float]] = []
            epochs = 120 if n <= 2 else 95
            for t in range(n_trials):
                seed = 3000 + 41 * t + n
                tr_dict, tr_y = split_cache[(n, t)]
                tr_feat = tr_dict[method]
                _, ev = train_and_evaluate(
                    tr_feat,
                    tr_y,
                    precomputed_test[method],
                    test_y,
                    num_classes=n_cls,
                    epochs=epochs,
                    batch_size=min(16, len(tr_y)),
                    lr=2.0e-3,
                    base_channels=24,
                    pool="gap_gmp",  # SO(3) rotation invariance
                    seed=seed,
                    device=device,
                    eval_points=0,
                )
                accs.append(ev.accuracy)
                top2s.append(ev.top2_accuracy)
                cls_mat.append(ev.per_class_accuracy)

            m_acc = float(np.mean(accs))
            s_acc = float(np.std(accs))
            means.append(round(m_acc, 2))
            stds.append(round(s_acc, 2))
            top2_means.append(round(float(np.mean(top2s)), 2))
            all_trials.append([round(v, 2) for v in accs])
            if n == 2:
                per_cls_n2[method] = np.round(np.mean(np.asarray(cls_mat), axis=0), 2).tolist()
            print(f"  volumes3d    | {method:15s} | n={n:2d} | Acc={m_acc:6.2f}% +- {s_acc:4.2f}%")

        results["methods"][method] = {
            "label": label,
            "acc_mean": means,
            "acc_std": stds,
            "top2_mean": top2_means,
            "trials": all_trials,
        }

    results["per_class_n2"] = per_cls_n2
    return results


def _b64_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def _fold_conv_bn(block: nn.Sequential) -> dict:
    conv: nn.Conv2d = block[0]  # type: ignore[assignment]
    bn: nn.BatchNorm2d = block[1]  # type: ignore[assignment]
    w = conv.weight.detach().cpu().numpy()  # (out_ch, in_ch, 3, 3)
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()  # type: ignore[union-attr]
    var = bn.running_var.detach().cpu().numpy()  # type: ignore[union-attr]
    scale = gamma / np.sqrt(var + bn.eps)
    w_fold = w * scale[:, None, None, None]
    b_fold = beta - mean * scale
    return {
        "in_ch": int(w.shape[1]),
        "out_ch": int(w.shape[0]),
        "w": _b64_f32(w_fold),
        "b": _b64_f32(b_fold),
    }


def _export_linear(lin: nn.Linear) -> dict:
    w = lin.weight.detach().cpu().numpy()
    b = lin.bias.detach().cpu().numpy()
    return {
        "in_ch": int(w.shape[1]),
        "out_ch": int(w.shape[0]),
        "w": _b64_f32(w),
        "b": _b64_f32(b),
    }


def export_live_browser_models(device: str) -> None:
    """Train compact (base_channels=10) 40x40 few-shot CNN & HomologyCNN models for live browser inference."""
    print("\nExporting live browser inference weights (40x40, n=4 few-shot)...")
    size = 40
    tr_raw, tr_y = generate_2d_morphology_dataset(n_per_class=4, size=size, noise_std=0.06, seed=77)
    te_raw, te_y = generate_2d_morphology_dataset(n_per_class=40, size=size, noise_std=0.06, seed=88)

    exported: dict = {
        "grid_size": size,
        "classes_en": list(MORPHOLOGY_2D_CLASSES),
        "classes_ja": [
            "開曲線アーク (b0=1, b1=0)",
            "円形ループ (b0=1, b1=1)",
            "ループ＋直線軸 (b0=1, b1=1)",
            "二重ループ (b0=1, b1=2)",
            "リング＋中心核 (b0=2, b1=1)",
            "3分割アーク (b0=3, b1=0)",
        ],
    }

    for key, mode in [("cnn", "none"), ("homology_cnn", "signed_distance")]:
        cfg = HomologyFeatureConfig(mode=mode, sigma=1.05)  # type: ignore[arg-type]
        ftr = stack_dataset_features(tr_raw, cfg)
        fte = stack_dataset_features(te_raw, cfg)
        model, ev = train_and_evaluate(
            ftr,
            tr_y,
            fte,
            te_y,
            num_classes=len(MORPHOLOGY_2D_CLASSES),
            epochs=160,
            batch_size=12,
            lr=2.5e-3,
            base_channels=10,
            pool="spp",
            seed=77,
            device=device,
            eval_points=0,
        )
        assert isinstance(model, HomologyConvNet)
        model.eval()
        print(f"  Live browser {key:13s} (n=4 few-shot test acc): {ev.accuracy:.2f}% ({ev.num_parameters} params)")

        spec: dict = {
            "in_channels": model.in_channels,
            "num_classes": model.num_classes,
            "spp_grid": model.spp_grid,
            "test_acc": round(ev.accuracy, 1),
            "stem_img": _fold_conv_bn(model.stem_img),
            "stem_topo": _fold_conv_bn(model.stem_topo) if model.stem_topo is not None else None,
            "topo_gate": _b64_f32(model.topo_gate.detach().cpu().numpy().ravel())
            if model.topo_gate is not None
            else None,
            "topo_head_ln": {
                "w": _b64_f32(model.topo_head[0].weight.detach().cpu().numpy()),  # type: ignore[index]
                "b": _b64_f32(model.topo_head[0].bias.detach().cpu().numpy()),  # type: ignore[index]
            }
            if model.topo_head is not None
            else None,
            "topo_head_fc1": _export_linear(model.topo_head[1])  # type: ignore[arg-type,index]
            if model.topo_head is not None
            else None,
            "topo_head_fc2": _export_linear(model.topo_head[4])  # type: ignore[arg-type,index]
            if model.topo_head is not None
            else None,
            "block2": _fold_conv_bn(model.block2),
            "block3": _fold_conv_bn(model.block3),
            "block4": _fold_conv_bn(model.block4),
            "fc1": _export_linear(model.head[0]),  # type: ignore[arg-type]
            "fc2": _export_linear(model.head[3]),  # type: ignore[arg-type]
        }
        exported[key] = spec

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_p = DATA_DIR / "live_models_2d.json"
    out_p.write_text(json.dumps(exported, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


def export_demo_presets() -> None:
    """Export compact 2D & 3D presets for the interactive GitHub Pages demo."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    presets: List[dict] = []

    ja_2d = [
        "開曲線アーク (b0=1, b1=0)",
        "円形ループ (b0=1, b1=1)",
        "ループ＋直線軸 (b0=1, b1=1)",
        "二重ループ・8の字 (b0=1, b1=2)",
        "リング＋中心核 (b0=2, b1=1)",
        "3分割断片アーク (b0=3, b1=0)",
    ]
    m_imgs, m_lbls = generate_2d_morphology_dataset(n_per_class=2, size=40, noise_std=0.04, seed=42)
    seen_m: set[int] = set()
    for img, lbl in zip(m_imgs, m_lbls):
        c = int(lbl)
        if c not in seen_m:
            seen_m.add(c)
            presets.append(
                {
                    "id": f"morph_{c}",
                    "category": "morphology2d",
                    "title_en": MORPHOLOGY_2D_CLASSES[c],
                    "title_ja": ja_2d[c],
                    "size": 40,
                    "grid": np.round(img, 3).tolist(),
                }
            )
        if len(seen_m) == len(MORPHOLOGY_2D_CLASSES):
            break
    presets.sort(key=lambda d: d["id"])

    tr_x, tr_y, _, _ = load_mnist_2d(REPO_ROOT, resize_to=40, max_test=100)
    for digit in (8, 0, 6, 9, 3, 4, 1):
        idxs = np.where(tr_y == digit)[0]
        best_i = int(idxs[np.argmax(tr_x[idxs].sum(axis=(1, 2))[:15])])
        b1 = 2 if digit == 8 else (1 if digit in (0, 6, 9) else 0)
        presets.append(
            {
                "id": f"mnist_{digit}",
                "category": "mnist2d",
                "title_en": f"MNIST Digit '{digit}' (b1={b1})",
                "title_ja": f"MNIST 手書き数字 '{digit}' (b1={b1})",
                "size": 40,
                "grid": np.round(tr_x[best_i], 3).tolist(),
            }
        )

    v_all, v_lbls = generate_3d_topological_volumes(n_per_class=3, size=24, noise_std=0.04, seed=17)
    cfg3 = HomologyFeatureConfig(mode="signed_distance", sigma=0.9)
    presets_3d: List[dict] = []
    seen_3d: set[int] = set()
    ja_3d = [
        "中実楕円体 (b0=1, b1=0, b2=0)",
        "球面中空シェル (b0=1, b1=0, b2=1)",
        "立方体中空シェル (b0=1, b1=0, b2=1)",
        "中実トーラス (b0=1, b1=1, b2=0)",
        "種数2 ダブルトーラス (b0=1, b1=2, b2=0)",
    ]
    for vol, lbl in zip(v_all, v_lbls):
        c = int(lbl)
        if c in seen_3d:
            continue
        seen_3d.add(c)
        ch3 = compute_homology_channels(vol, cfg3)
        mid = vol.shape[0] // 2
        presets_3d.append(
            {
                "id": f"vol3d_{c}",
                "title_en": TOPOLOGY_3D_CLASSES[c],
                "title_ja": ja_3d[c],
                "size": 24,
                "mid_input": np.round(ch3[0, :, :, mid], 3).tolist(),
                "mip_h1": np.round(ch3[2].max(axis=2), 3).tolist(),
                "mip_h2": np.round(ch3[3].max(axis=2), 3).tolist(),
                "mip_interior": np.round(ch3[4].max(axis=2), 3).tolist(),
            }
        )
    presets_3d.sort(key=lambda d: d["id"])

    out_path = DATA_DIR / "demo_presets.json"
    out_path.write_text(
        json.dumps({"presets_2d": presets, "presets_3d": presets_3d}, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def render_figures(all_results: dict) -> None:
    """Render 4 pedagogical, self-contained figures into docs/assets/."""
    _setup_matplotlib_style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: Spatial Homology Channels Fed to a 2D ConvNet
    # ------------------------------------------------------------------
    m_imgs, m_lbls = generate_2d_morphology_dataset(n_per_class=2, size=48, noise_std=0.04, seed=12)
    tr_x, tr_y, _, _ = load_mnist_2d(REPO_ROOT, resize_to=48, max_test=100)

    def pick_morph(cls_id: int) -> np.ndarray:
        return m_imgs[np.where(m_lbls == cls_id)[0][0]]

    def pick_digit(d: int) -> np.ndarray:
        idxs = np.where(tr_y == d)[0]
        return tr_x[idxs[np.argmax(tr_x[idxs[:12]].sum(axis=(1, 2)))]]

    exemplars = [
        ("Open Arc\n(b0=1, b1=0)", pick_morph(0)),
        ("Circular Loop\n(b0=1, b1=1)", pick_morph(1)),
        ("Loop + Stem\n(b0=1, b1=1)", pick_morph(2)),
        ("Ring + Core\n(b0=2, b1=1)", pick_morph(4)),
        ("MNIST '8'\n(b0=1, b1=2)", pick_digit(8)),
    ]

    cfg = HomologyFeatureConfig(mode="signed_distance", sigma=1.05)
    fig, axes = plt.subplots(len(exemplars), 4, figsize=(9.4, 9.0), constrained_layout=True)
    col_titles = [
        "Ch 0: Input Image\n(Local Geometry)",
        "Ch 1: H0 Components\n(Disconnected Basins)",
        "Ch 2: H1 Loop Cycles\n(F2 Representatives)",
        "Ch 3: H1 Interiors\n(Enclosed Holes)",
    ]
    cmaps = ["gray", "viridis", "plasma", "inferno"]

    for r_idx, (row_label, img) in enumerate(exemplars):
        ch = compute_homology_channels(img, cfg)
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.imshow(ch[c_idx], cmap=cmaps[c_idx], vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#cbd5e1")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.2, pad=7)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=9.6, fontweight="bold", rotation=0, labelpad=54, va="center")

    fig.suptitle(
        "Homology Images: Multi-Channel Spatial Encoding of Connected Components and Cycles",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(ASSETS_DIR / "fig_homology_channels.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: 3-Panel Sample-Efficiency Comparison (CNN vs Non-Spatial PH vs HomologyCNN)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    panels_spec = [
        (
            axes[0],
            all_results["morphology2d"]["n_values"],
            all_results["morphology2d"]["methods"],
            "(a) 2D Spatial-Topological Patterns",
            "Training samples per class (n)",
        ),
        (
            axes[1],
            all_results["mnist2d"]["n_values"],
            all_results["mnist2d"]["perturbed_methods"],
            "(b) Few-Shot 2D MNIST (Rotated/Shifted)",
            "Training samples per digit class (n)",
        ),
        (
            axes[2],
            all_results["volumes3d"]["n_values"],
            all_results["volumes3d"]["methods"],
            "(c) 3D SO(3)-Rotated Volumes (Conv3d)",
            "Training volumes per class (n)",
        ),
    ]

    for ax, xs, m_dict, title, xlabel in panels_spec:
        for method, label, color, ls, marker in METHOD_SPECS:
            entry = m_dict[method]
            y = np.asarray(entry["acc_mean"], dtype=float)
            s = np.asarray(entry["acc_std"], dtype=float)
            ax.plot(xs, y, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=6)
            ax.fill_between(xs, np.clip(y - s, 0, 100), np.clip(y + s, 0, 100), color=color, alpha=0.14)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_xticks(xs)
        ax.set_ylim(15.0, 102.0)

    axes[0].legend(loc="lower right", fontsize=8.6)
    fig.savefig(ASSETS_DIR / "fig_benchmark_overview.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: 2D MNIST Clean Few-Shot Curve + Per-Digit Breakdown
    # ------------------------------------------------------------------
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(12.4, 4.3), gridspec_kw={"width_ratios": [1.0, 1.35]}, constrained_layout=True
    )

    ns_m = all_results["mnist2d"]["n_values"]
    for method, label, color, ls, marker in METHOD_SPECS:
        yc = np.asarray(all_results["mnist2d"]["clean_methods"][method]["acc_mean"])
        sc = np.asarray(all_results["mnist2d"]["clean_methods"][method]["acc_std"])
        ax_left.plot(ns_m, yc, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.1)
        ax_left.fill_between(ns_m, yc - sc, yc + sc, color=color, alpha=0.13)
    ax_left.set_title("(a) Few-Shot 2D MNIST (Standard Test)")
    ax_left.set_xlabel("Training samples per digit class (n)")
    ax_left.set_ylabel("Test Accuracy (%)")
    ax_left.set_xticks(ns_m)
    ax_left.set_ylim(15.0, 96.0)
    ax_left.legend(loc="lower right", fontsize=8.5)

    digits = np.arange(10)
    cnn_d = np.asarray(all_results["mnist2d"]["per_digit_n5_perturbed"]["none"])
    tda_d = np.asarray(all_results["mnist2d"]["per_digit_n5_perturbed"]["tda_mlp"])
    hom_d = np.asarray(all_results["mnist2d"]["per_digit_n5_perturbed"]["signed_distance"])

    w = 0.27
    ax_right.bar(digits - w, cnn_d, width=w, color="#94a3b8", label="CNN (Image Only)")
    ax_right.bar(digits, tda_d, width=w, color="#f59e0b", label="Global PH + MLP (Non-Spatial)")
    ax_right.bar(digits + w, hom_d, width=w, color="#0284c7", label="HomologyCNN")

    loop_digits = {0: "b1=1", 6: "b1=1", 8: "b1=2", 9: "b1=1"}
    for d, tag in loop_digits.items():
        top_y = max(cnn_d[d], tda_d[d], hom_d[d])
        ax_right.text(
            d,
            min(97.0, top_y + 2.0),
            tag,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0369a1",
        )

    ax_right.set_title("(b) Per-Digit Accuracy under Rotation & Shift (n=5)")
    ax_right.set_xlabel("MNIST Digit Class (loop-bearing digits annotated with Betti number b1)")
    ax_right.set_ylabel("Test Accuracy (%)")
    ax_right.set_xticks(digits)
    ax_right.set_ylim(0, 115)
    ax_right.legend(loc="upper right", fontsize=8.5)

    fig.savefig(ASSETS_DIR / "fig_mnist_analysis.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: 3D Volumetric Homology Projections & Confusion Matrices (CNN vs TDA vs HomologyCNN)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(13.0, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.35])

    sub_left = gs[0, 0].subgridspec(5, 3, wspace=0.06, hspace=0.12)
    v_all, v_lbls = generate_3d_topological_volumes(n_per_class=2, size=24, noise_std=0.03, seed=21)
    cfg3 = HomologyFeatureConfig(mode="signed_distance", sigma=0.9)
    short_3d = [
        "Solid Ellipsoid\n(b0=1, b2=0)",
        "Spherical Shell\n(b0=1, b2=1)",
        "Cubic Box Shell\n(b0=1, b2=1)",
        "Solid Torus\n(b1=1, b2=0)",
        "Double Torus\n(b1=2, b2=0)",
    ]
    col3_titles = ["3D Mid-Slice\n(Input Density)", "3D H1 Tunnels\n(Max Projection)", "3D H2 Cavities\n(Max Projection)"]
    for cls_i in range(5):
        vol = v_all[np.where(v_lbls == cls_i)[0][0]]
        ch3 = compute_homology_channels(vol, cfg3)
        mid = vol.shape[0] // 2
        views = [ch3[0, :, :, mid], ch3[2].max(axis=2), ch3[3].max(axis=2)]
        for j, (vw, cm) in enumerate(zip(views, ["gray", "plasma", "inferno"])):
            ax = fig.add_subplot(sub_left[cls_i, j])
            ax.imshow(vw, cmap=cm, vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if cls_i == 0:
                ax.set_title(col3_titles[j], fontsize=9.3)
            if j == 0:
                ax.set_ylabel(short_3d[cls_i], fontsize=8.4, fontweight="bold", rotation=0, labelpad=44, va="center")

    # Right: 3 confusion matrices at n=5 (CNN vs Non-Spatial PH vs HomologyCNN)
    sub_right = gs[0, 1].subgridspec(1, 3, wspace=0.18)
    short_m = ["Arc", "Loop", "Loop+Stem", "2-Loop", "Ring+Core", "3-Arc"]
    cm_specs = [
        ("none", "CNN\n(Image Only)"),
        ("tda_mlp", "Global PH + MLP\n(Non-Spatial)"),
        ("signed_distance", "HomologyCNN\n(Spatial Maps)"),
    ]
    for idx_cm, (m_key, title_cm) in enumerate(cm_specs):
        ax_cm = fig.add_subplot(sub_right[0, idx_cm])
        mat = np.asarray(all_results["morphology2d"]["confusion_n5_pct"][m_key], dtype=float)
        ax_cm.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0)
        ax_cm.set_title(title_cm, fontsize=9.6)
        ax_cm.set_xticks(range(6))
        ax_cm.set_yticks(range(6))
        ax_cm.set_xticklabels(short_m, fontsize=7.5, rotation=38, ha="right")
        if idx_cm == 0:
            ax_cm.set_yticklabels(short_m, fontsize=7.8)
        else:
            ax_cm.set_yticklabels([])
        for i in range(6):
            for j in range(6):
                val = mat[i, j]
                if val >= 2.0 or i == j:
                    ax_cm.text(
                        j,
                        i,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        color="white" if val > 52 else "#0f172a",
                    )

    fig.savefig(ASSETS_DIR / "fig_3d_and_confusion.png", dpi=220)
    plt.close(fig)
    print("Rendered 4 figures under docs/assets/")


def main() -> int:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Running HomologyCNN experiments on {device} ({gpu_name})")

    morph_res = run_morphology_2d_sweep(device=device, n_trials=8)
    mnist_res = run_mnist_2d_experiments(device=device, n_trials=8)
    vol3d_res = run_volumes_3d_sweep(device=device, n_trials=8)

    all_results = {
        "metadata": {
            "device": gpu_name,
            "trials_per_point": 8,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "morphology2d": morph_res,
        "mnist2d": mnist_res,
        "volumes3d": vol3d_res,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_json = DATA_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")

    export_live_browser_models(device=device)
    export_demo_presets()
    render_figures(all_results)
    print(f"Completed in {time.time() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

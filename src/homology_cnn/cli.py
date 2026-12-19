"""Command-line interface for HomologyCNN (`homology-cnn`)."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from .datasets import (
    MORPHOLOGY_2D_CLASSES,
    TOPOLOGY_3D_CLASSES,
    generate_2d_morphology_dataset,
    generate_3d_topological_volumes,
    load_mnist_2d,
    sample_fewshot_subset,
)
from .features import (
    HomologyFeatureConfig,
    channel_names,
    compute_homology_channels,
    stack_dataset_features,
    stack_persistence_vectors,
)


def _load_array(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path)
    if ext == ".npz":
        dat = np.load(path)
        key = "x" if "x" in dat.files else dat.files[0]
        return dat[key]
    from PIL import Image

    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _cmd_extract(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    arr = _load_array(in_path)
    cfg = HomologyFeatureConfig(
        mode=args.mode,
        max_life=args.max_life,
        min_life=args.min_life,
        sigma=args.sigma,
        include_input=not args.no_input,
    )
    if arr.ndim in (2, 3):
        out = compute_homology_channels(arr, cfg)
        names = channel_names(arr.ndim, cfg)
    elif arr.ndim == 4:
        out = stack_dataset_features(arr, cfg)
        names = channel_names(3, cfg)
    else:
        raise ValueError(f"Unsupported input shape {arr.shape}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, out)
    print(f"Saved {out_path} with shape {out.shape} and channels {list(names)}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .training import train_and_evaluate

    methods = args.methods
    print(f"=== HomologyCNN Benchmark: task={args.task} n_per_class={args.n_per_class} trials={args.trials} ===")

    if args.task == "morphology2d":
        test_raw, test_y = generate_2d_morphology_dataset(
            n_per_class=args.n_test, size=args.size or 48, seed=9000
        )
        n_cls = len(MORPHOLOGY_2D_CLASSES)
    elif args.task == "volumes3d":
        test_raw, test_y = generate_3d_topological_volumes(
            n_per_class=max(12, args.n_test // 2), size=args.size or 24, seed=9000
        )
        n_cls = len(TOPOLOGY_3D_CLASSES)
    else:
        tr_all_x, tr_all_y, test_raw, test_y = load_mnist_2d(
            resize_to=args.size or 36, max_test=min(2000, args.n_test * 10)
        )
        n_cls = 10

    summary: dict[str, dict] = {}
    for method in methods:
        if method == "tda_mlp":
            test_feat = stack_persistence_vectors(test_raw)
        else:
            cfg = HomologyFeatureConfig(mode=method, sigma=args.sigma)  # type: ignore[arg-type]
            test_feat = stack_dataset_features(test_raw, cfg)

        accs: list[float] = []
        top2s: list[float] = []

        for t in range(args.trials):
            seed = 100 + t
            if args.task == "morphology2d":
                train_raw, train_y = generate_2d_morphology_dataset(
                    n_per_class=args.n_per_class, size=test_raw.shape[1], seed=seed
                )
            elif args.task == "volumes3d":
                train_raw, train_y = generate_3d_topological_volumes(
                    n_per_class=args.n_per_class, size=test_raw.shape[1], seed=seed
                )
            else:
                train_raw, train_y = sample_fewshot_subset(
                    tr_all_x, tr_all_y, n_per_class=args.n_per_class, seed=seed
                )

            if method == "tda_mlp":
                train_feat = stack_persistence_vectors(train_raw)
            else:
                train_feat = stack_dataset_features(train_raw, cfg)

            _, res = train_and_evaluate(
                train_feat,
                train_y,
                test_feat,
                test_y,
                num_classes=n_cls,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=seed,
                device=args.device,
                eval_points=0,
            )
            accs.append(res.accuracy)
            top2s.append(res.top2_accuracy)

        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs))
        mean_top2 = float(np.mean(top2s))
        print(
            f"  [{method:15s}] shape={tuple(test_feat.shape[1:])}  "
            f"Acc: {mean_acc:6.2f}% +- {std_acc:4.2f}%  |  Top-2: {mean_top2:6.2f}%"
        )
        summary[method] = {
            "acc_mean": round(mean_acc, 3),
            "acc_std": round(std_acc, 3),
            "top2_mean": round(mean_top2, 3),
            "trials": [round(a, 3) for a in accs],
        }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote summary JSON to {out_p}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    docs_dir = Path(args.dir).resolve()
    if not (docs_dir / "index.html").is_file():
        print(f"docs/index.html not found under {docs_dir}", file=sys.stderr)
        return 1
    handler = partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    server = ThreadingHTTPServer((args.bind, args.port), handler)
    print(f"Serving HomologyCNN Interactive Web Demo at http://{args.bind}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="homology-cnn",
        description="Homology-assisted Convolutional Neural Networks for 2D/3D image classification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Compute stacked homology channels for a 2D/3D image or .npy array")
    p_ext.add_argument("input", help="Input .npy, .npz, or 2D image path")
    p_ext.add_argument("-o", "--output", default="homology_stacked.npy", help="Output .npy path")
    p_ext.add_argument(
        "--mode",
        default="signed_distance",
        choices=["none", "signed_distance", "grayscale", "hybrid", "histogram"],
    )
    p_ext.add_argument("--max-life", type=float, default=0.0)
    p_ext.add_argument("--min-life", type=float, default=0.75)
    p_ext.add_argument("--sigma", type=float, default=1.05)
    p_ext.add_argument("--no-input", action="store_true", help="Omit raw input channel 0")
    p_ext.set_defaults(func=_cmd_extract)

    p_bm = sub.add_parser("benchmark", help="Run reproducible 2D/3D HomologyCNN classification benchmarks")
    p_bm.add_argument("--task", default="morphology2d", choices=["morphology2d", "mnist2d", "volumes3d"])
    p_bm.add_argument(
        "--methods",
        nargs="+",
        default=["none", "tda_mlp", "signed_distance"],
        choices=["none", "tda_mlp", "signed_distance", "grayscale", "hybrid", "histogram"],
    )
    p_bm.add_argument("-n", "--n-per-class", type=int, default=5)
    p_bm.add_argument("--n-test", type=int, default=60, help="Test samples per class")
    p_bm.add_argument("--size", type=int, default=0, help="Spatial resolution override")
    p_bm.add_argument("--trials", type=int, default=5)
    p_bm.add_argument("--epochs", type=int, default=110)
    p_bm.add_argument("--batch-size", type=int, default=32)
    p_bm.add_argument("--lr", type=float, default=2e-3)
    p_bm.add_argument("--sigma", type=float, default=1.05)
    p_bm.add_argument("--device", default=None, help="PyTorch device (e.g. cuda or cpu)")
    p_bm.add_argument("--out-json", default="", help="Optional path to save JSON metrics")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_sv = sub.add_parser("serve", help="Serve the local interactive web demo (docs/)")
    p_sv.add_argument("--dir", default="docs", help="Path to docs/ directory")
    p_sv.add_argument("--bind", default="127.0.0.1", help="Bind address")
    p_sv.add_argument("--port", type=int, default=8765, help="HTTP port")
    p_sv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

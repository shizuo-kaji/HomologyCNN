"""Reproducible PyTorch training and evaluation utilities for 2D/3D HomologyCNN."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .models import HomologyConvNet, PersistenceMLP, PoolMode


@dataclass
class EvaluationResult:
    """Detailed classification metrics on a test set."""

    accuracy: float
    top2_accuracy: float
    per_class_accuracy: List[float]
    confusion_matrix: List[List[int]]
    train_loss_curve: List[float]
    test_acc_curve: List[float]
    num_parameters: int


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_classifier(
    model: nn.Module,
    test_x: np.ndarray | torch.Tensor,
    test_y: np.ndarray | torch.Tensor,
    *,
    num_classes: int,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> tuple[float, float, list[float], list[list[int]]]:
    """Evaluate top-1 accuracy, top-2 accuracy, per-class accuracy, and confusion matrix."""
    dev = torch.device(device)
    model.eval()
    vx = (
        test_x.to(dev, dtype=torch.float32)
        if isinstance(test_x, torch.Tensor)
        else torch.as_tensor(np.asarray(test_x, dtype=np.float32), device=dev)
    )
    vy_np = (
        test_y.detach().cpu().numpy().astype(np.int64)
        if isinstance(test_y, torch.Tensor)
        else np.asarray(test_y, dtype=np.int64)
    )

    n_total = len(vy_np)
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    top2_correct = 0
    k = min(2, num_classes)

    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            logits = model(vx[start:end])
            topk = torch.topk(logits, k=k, dim=1).indices.cpu().numpy()
            y_slice = vy_np[start:end]
            np.add.at(conf, (y_slice, topk[:, 0]), 1)
            if k == 2:
                top2_correct += int(np.sum((topk[:, 0] == y_slice) | (topk[:, 1] == y_slice)))
            else:
                top2_correct += int(np.sum(topk[:, 0] == y_slice))

    top1 = 100.0 * float(np.trace(conf)) / max(n_total, 1)
    top2 = 100.0 * float(top2_correct) / max(n_total, 1)
    per_cls: list[float] = []
    for c in range(num_classes):
        denom = int(conf[c].sum())
        per_cls.append(100.0 * float(conf[c, c]) / denom if denom > 0 else 0.0)

    return top1, top2, per_cls, conf.tolist()


def train_and_evaluate(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    *,
    num_classes: int | None = None,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    base_channels: int = 32,
    pool: PoolMode = "spp",
    dropout: float = 0.2,
    seed: int = 0,
    device: str | None = None,
    eval_points: int = 6,
) -> Tuple[nn.Module, EvaluationResult]:
    """Train a 2D/3D ``HomologyConvNet`` (or 1D ``PersistenceMLP`` if input is 2D ``(N, F)``)."""
    set_reproducible_seed(seed)

    tx = np.asarray(train_x, dtype=np.float32)
    ty = np.asarray(train_y, dtype=np.int64)
    vx = np.asarray(test_x, dtype=np.float32)
    vy = np.asarray(test_y, dtype=np.int64)
    n_cls = int(num_classes or (max(int(ty.max()), int(vy.max())) + 1))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)

    if tx.ndim == 2:
        model: nn.Module = PersistenceMLP(
            in_features=int(tx.shape[1]),
            num_classes=n_cls,
            hidden_dim=base_channels * 2,
            dropout=dropout * 0.75,
        ).to(dev)
    elif tx.ndim in (4, 5):
        model = HomologyConvNet(
            in_channels=int(tx.shape[1]),
            num_classes=n_cls,
            dim=tx.ndim - 2,
            spatial_size=int(tx.shape[2]),
            base_channels=base_channels,
            pool=pool,
            dropout=dropout,
        ).to(dev)
    else:
        raise ValueError(f"Expected (N,F), (N,C,H,W), or (N,C,D,H,W), got {tx.shape}")

    eff_bs = min(batch_size, len(ty))
    tx_dev = torch.as_tensor(tx, device=dev)
    ty_dev = torch.as_tensor(ty, device=dev)
    vx_dev = torch.as_tensor(vx, device=dev)
    n_train = len(ty)

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    train_loss_curve: list[float] = []
    test_acc_curve: list[float] = []
    stride = max(1, epochs // max(1, eval_points)) if eval_points > 0 else 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g).to(dev)
        loss_sum = 0.0
        for start in range(0, n_train, eff_bs):
            idx = perm[start : start + eff_bs]
            optimizer.zero_grad(set_to_none=True)
            logits = model(tx_dev[idx])
            loss = criterion(logits, ty_dev[idx])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(idx)
        scheduler.step()

        if stride > 0 and (ep % stride == 0 or ep == epochs):
            train_loss_curve.append(round(loss_sum / max(n_train, 1), 5))
            acc_ep, _, _, _ = evaluate_classifier(
                model, vx_dev, vy, num_classes=n_cls, batch_size=512, device=dev
            )
            test_acc_curve.append(round(acc_ep, 3))

    acc, top2, per_cls, conf = evaluate_classifier(
        model, vx_dev, vy, num_classes=n_cls, batch_size=512, device=dev
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return model, EvaluationResult(
        accuracy=round(acc, 4),
        top2_accuracy=round(top2, 4),
        per_class_accuracy=[round(v, 4) for v in per_cls],
        confusion_matrix=conf,
        train_loss_curve=train_loss_curve,
        test_acc_curve=test_acc_curve,
        num_parameters=n_params,
    )

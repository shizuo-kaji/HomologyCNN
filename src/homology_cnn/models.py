"""Unified 2D/3D Convolutional Neural Networks with Residual Topological Stem & SPP."""

from __future__ import annotations

from typing import Literal

import cripser
import torch
import torch.nn as nn
import torch.nn.functional as F

PoolMode = Literal["spp", "gap_gmp", "avg", "max", "fc"]


def _conv_block(dim: int, in_ch: int, out_ch: int) -> nn.Sequential:
    conv_cls = nn.Conv2d if dim == 2 else nn.Conv3d
    bn_cls = nn.BatchNorm2d if dim == 2 else nn.BatchNorm3d
    return nn.Sequential(
        conv_cls(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        bn_cls(out_ch),
        nn.GELU(),
    )


class HomologyConvNet(nn.Module):
    """Dimension-agnostic 2D/3D ConvNet with a residual topological input stem and SPP head.

    When ``in_channels > 1``, channel 0 is processed by ``stem_img`` while the topological
    channels ``1..C-1`` are processed by ``stem_topo`` and fused residually:
        ``h = stem_img(x[:, :1]) + topo_gate * stem_topo(x[:, 1:])``.
    This preserves raw image feature extraction when topological channels are sparse or coarse,
    while directly injecting localized global topology into full-resolution spatial feature maps.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        *,
        dim: int = 2,
        spatial_size: int = 32,
        base_channels: int = 32,
        pool: PoolMode = "spp",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {dim}")
        self.dim = dim
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.pool_mode = pool

        maxpool = nn.MaxPool2d(2, 2) if dim == 2 else nn.MaxPool3d(2, 2)
        spatial_drop = nn.Dropout2d(dropout * 0.4) if dim == 2 else nn.Dropout3d(dropout * 0.4)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 2

        self.stem_img = _conv_block(dim, 1, c1)
        if in_channels > 1:
            self.stem_topo = _conv_block(dim, in_channels - 1, c1)
            gate_shape = (1, c1) + (1,) * dim
            self.topo_gate = nn.Parameter(torch.full(gate_shape, 0.4))
        else:
            self.stem_topo = None
            self.topo_gate = None

        self.block2 = _conv_block(dim, c1, c2)
        self.pool1 = maxpool
        self.sdrop1 = spatial_drop

        self.block3 = _conv_block(dim, c2, c3)
        self.pool2 = maxpool
        self.sdrop2 = spatial_drop

        self.block4 = _conv_block(dim, c3, c3)

        if pool == "spp":
            grid_k = 3 if dim == 2 else 2
            self.spp_grid = grid_k
            conv_feat_dim = c3 * (2 + grid_k ** dim)
        elif pool == "gap_gmp":
            self.spp_grid = 1
            conv_feat_dim = c3 * 2
        elif pool in ("avg", "max"):
            self.spp_grid = 1
            conv_feat_dim = c3
        elif pool == "fc":
            self.spp_grid = 1
            reduced = max(1, spatial_size // 8)
            conv_feat_dim = c3 * (reduced ** dim)
            self.pool3 = maxpool
        else:
            raise ValueError(f"Unsupported pool mode: {pool}")

        self.head = nn.Sequential(
            nn.Linear(conv_feat_dim, c3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

        # Direct SE(d)-invariant topological & spatial co-localization residual readout
        n_topo = max(0, in_channels - 1)
        if n_topo > 0:
            self.skip_raw_dim = 6 * n_topo + (n_topo * (n_topo - 1)) // 2
            self.topo_head: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(self.skip_raw_dim),
                nn.Linear(self.skip_raw_dim, c3),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(c3, num_classes),
            )
        else:
            self.skip_raw_dim = 0
            self.topo_head = None

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.stem_topo is not None and self.topo_gate is not None and x.shape[1] > 1:
            h = self.stem_img(x[:, :1]) + self.topo_gate * self.stem_topo(x[:, 1:])
        else:
            h = self.stem_img(x[:, :1])

        h = self.sdrop1(self.pool1(self.block2(h)))
        h = self.sdrop2(self.pool2(self.block3(h)))
        h = self.block4(h)

        spatial_axes = tuple(range(2, 2 + self.dim))
        if self.pool_mode == "spp":
            avg_p = h.mean(dim=spatial_axes)
            max_p = h.amax(dim=spatial_axes)
            if self.dim == 2:
                coarse = F.adaptive_max_pool2d(h, (self.spp_grid, self.spp_grid)).flatten(1)
            else:
                coarse = F.adaptive_max_pool3d(
                    h, (self.spp_grid, self.spp_grid, self.spp_grid)
                ).flatten(1)
            conv_feats = torch.cat([avg_p, max_p, coarse], dim=1)
        elif self.pool_mode == "gap_gmp":
            avg_p = h.mean(dim=spatial_axes)
            max_p = h.amax(dim=spatial_axes)
            conv_feats = torch.cat([avg_p, max_p], dim=1)
        elif self.pool_mode == "avg":
            conv_feats = h.mean(dim=spatial_axes)
        elif self.pool_mode == "max":
            conv_feats = h.amax(dim=spatial_axes)
        else:
            conv_feats = torch.flatten(self.pool3(h), start_dim=1)

        return conv_feats

    def compute_spatial_topo_descriptors(self, x: torch.Tensor) -> torch.Tensor:
        """Compute SE(d)-invariant topological & spatial co-localization descriptors from x."""
        spatial_axes = tuple(range(2, 2 + self.dim))
        img = x[:, :1]
        topo = x[:, 1:]
        n_topo = topo.shape[1]

        parts = [
            topo.mean(dim=spatial_axes),
            topo.amax(dim=spatial_axes),
            F.relu(topo - 0.15).mean(dim=spatial_axes),
            F.relu(topo - 0.35).mean(dim=spatial_axes),
            F.relu(topo - 0.55).mean(dim=spatial_axes),
            (img * topo).mean(dim=spatial_axes),
        ]
        for a in range(n_topo):
            for b in range(a + 1, n_topo):
                parts.append((topo[:, a : a + 1] * topo[:, b : b + 1]).mean(dim=spatial_axes))
        return torch.cat(parts, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.forward_features(x))
        if self.topo_head is not None and x.shape[1] > 1:
            logits = logits + self.topo_head(self.compute_spatial_topo_descriptors(x))
        return logits


class PersistenceMLP(nn.Module):
    """Classifier operating solely on non-spatial global persistent-homology summary vectors."""

    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def differentiable_total_persistence(
    arr: torch.Tensor,
    *,
    dim: int = 1,
    min_life: float = 0.05,
    power: float = 1.0,
) -> torch.Tensor:
    """Differentiable total persistence via ``cripser.compute_ph_torch``."""
    ph = cripser.compute_ph_torch(arr, maxdim=max(1, dim))
    if ph.numel() == 0:
        return arr.sum() * 0.0
    mask = (ph[:, 0] == float(dim)) & torch.isfinite(ph[:, 2])
    if not torch.any(mask):
        return arr.sum() * 0.0
    lifetimes = F.relu(ph[mask, 2] - ph[mask, 1] - min_life)
    return torch.sum(lifetimes ** power)

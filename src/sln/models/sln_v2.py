"""SLN-v2: the prototype's idea (conv front-end + optional SNR branch) with its flaws fixed."""

from __future__ import annotations

import torch
from torch import nn

from sln.models.base import AMCModel
from sln.models.registry import register


def conv_bn(cin: int, cout: int, k: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU. BN stabilizes training across very different SNRs."""
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, padding="same", bias=False), nn.BatchNorm1d(cout), nn.ReLU()
    )


@register("sln_v2")
class SLNv2(AMCModel):
    """Changes vs SLN (each one is tested by an ablation):

    1. Kernels 7/5/3 + pooling: wider receptive field than two 3-tap convs.
    2. Global avg+max pooling instead of Flatten -> Dense(128): ~129k vs ~537k params, less overfitting.
       pool="flatten" restores the original head for the ablation.
    3. Joint unit-power input normalization (set in the data config, not here).
    """

    def __init__(
        self,
        num_classes: int,
        use_snr: bool = False,
        length: int = 128,
        channels: int = 64,
        pool: str = "gap",
        dropout: float = 0.4,
    ) -> None:
        super().__init__(num_classes, use_snr, snr_dim=8, head_hidden=64, head_dropout=dropout)
        c = channels
        self.body = nn.Sequential(
            conv_bn(2, c, 7),
            conv_bn(c, c, 5),
            nn.MaxPool1d(2),  # 128 -> 64
            conv_bn(c, 2 * c, 3),
            conv_bn(2 * c, 2 * c, 3),
            nn.Dropout1d(0.2),
        )
        self.pool = pool
        if pool == "gap":
            self.feature_dim = 4 * c  # avg + max of 2c channels
            self.proj: nn.Module = nn.Identity()
        elif pool == "flatten":
            self.proj = nn.Sequential(
                nn.Flatten(), nn.Linear(2 * c * (length // 2), 128), nn.ReLU(), nn.Dropout(dropout)
            )
            self.feature_dim = 128
        else:
            raise ValueError(f"pool must be 'gap' or 'flatten', got '{pool}'")
        self.build_head()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)  # (B, 2c, L/2)
        if self.pool == "gap":
            # Avg pool = average texture; max pool = strongest local pattern.
            return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        out: torch.Tensor = self.proj(h)
        return out

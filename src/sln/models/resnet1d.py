"""ResNet for AMC (O'Shea, Roy & Clancy, 2018): residual stacks + SELU dense head."""

from __future__ import annotations

import torch
from torch import nn

from sln.models.base import AMCModel
from sln.models.registry import register


class ResidualUnit(nn.Module):
    """conv-relu-conv + identity skip."""

    def __init__(self, ch: int, k: int = 3) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding="same"),
            nn.BatchNorm1d(ch),
            nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding="same"),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.act(x + self.body(x))
        return out


class ResidualStack(nn.Module):
    """1x1 conv (channel change) -> 2 residual units -> maxpool /2."""

    def __init__(self, in_ch: int, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, ch, 1), ResidualUnit(ch), ResidualUnit(ch), nn.MaxPool1d(2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


@register("resnet1d")
class ResNet1D(AMCModel):
    """Paper uses 6 stacks on 1024 samples; 4 stacks fit 128 samples (128 -> 8)."""

    def __init__(
        self,
        num_classes: int,
        use_snr: bool = False,
        length: int = 128,
        channels: int = 32,
        stacks: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__(num_classes, use_snr)
        layers: list[nn.Module] = [
            ResidualStack(2 if i == 0 else channels, channels) for i in range(stacks)
        ]
        self.backbone = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(channels * (length >> stacks), 128),
            nn.SELU(),
            nn.AlphaDropout(dropout),  # dropout that preserves SELU statistics
            nn.Linear(128, 128),
            nn.SELU(),
            nn.AlphaDropout(dropout),
        )
        self.feature_dim = 128
        self.build_head()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.backbone(x)
        return out

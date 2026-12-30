"""MCLDNN: multi-channel CNN + LSTM (Xu et al., IEEE WCL 2020). Re-implementation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from sln.models.base import AMCModel
from sln.models.registry import register


class CausalConv1d(nn.Conv1d):
    """Conv1d padded on the left only (paper uses causal convs on I and Q)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(x, (pad, 0)))


@register("mcldnn")
class MCLDNN(AMCModel):
    """Three views (IQ jointly, I alone, Q alone) -> fused conv -> 2x LSTM -> 2x SELU dense."""

    def __init__(self, num_classes: int, use_snr: bool = False, dropout: float = 0.5) -> None:
        super().__init__(num_classes, use_snr)
        self.iq_conv = nn.Conv2d(1, 50, (2, 8), padding="same")  # joint I/Q view
        self.i_conv = CausalConv1d(1, 50, 8)
        self.q_conv = CausalConv1d(1, 50, 8)
        self.sep_conv = nn.Conv2d(50, 50, (1, 8), padding="same")  # fuses I and Q views
        self.fuse = nn.Conv2d(100, 100, (2, 5))  # collapses the I/Q axis: H 2 -> 1
        self.lstm = nn.LSTM(100, 128, num_layers=2, batch_first=True)
        self.dense = nn.Sequential(
            nn.Linear(128, 128),
            nn.SELU(),
            nn.AlphaDropout(dropout),
            nn.Linear(128, 128),
            nn.SELU(),
            nn.AlphaDropout(dropout),
        )
        self.feature_dim = 128
        self.build_head()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        a = F.relu(self.iq_conv(x.unsqueeze(1)))  # (B,50,2,L)
        i = F.relu(self.i_conv(x[:, 0:1]))  # (B,50,L)
        q = F.relu(self.q_conv(x[:, 1:2]))
        b = F.relu(self.sep_conv(torch.stack([i, q], dim=2)))  # (B,50,2,L)
        z = F.relu(self.fuse(torch.cat([a, b], dim=1)))  # (B,100,1,L-4)
        _, (h, _) = self.lstm(z.squeeze(2).transpose(1, 2))
        out: torch.Tensor = self.dense(h[-1])
        return out

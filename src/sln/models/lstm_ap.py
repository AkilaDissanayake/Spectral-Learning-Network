"""LSTM on amplitude/phase (Rajendran et al., 2018)."""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn

from sln.models.base import AMCModel
from sln.models.registry import register


@register("lstm_ap")
class LSTMAP(AMCModel):
    """2-layer LSTM(128) over 128 time steps of (amplitude, phase)."""

    representation: ClassVar[str] = "amp_phase"  # data pipeline converts I/Q for us

    def __init__(
        self, num_classes: int, use_snr: bool = False, hidden: int = 128, layers: int = 2
    ) -> None:
        super().__init__(num_classes, use_snr)
        self.lstm = nn.LSTM(2, hidden, num_layers=layers, batch_first=True)
        self.feature_dim = hidden
        self.build_head()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x.transpose(1, 2))  # (B,2,L) -> (B,L,2)
        out: torch.Tensor = h[-1]
        return out

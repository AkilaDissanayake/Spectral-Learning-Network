"""CLDNN: convolutional + LSTM + dense network (West & O'Shea, 2017)."""

from __future__ import annotations

import torch
from torch import nn

from sln.models.base import AMCModel
from sln.models.registry import register


@register("cldnn")
class CLDNN(AMCModel):
    """3 convs with a skip from conv1 to conv3 output, then LSTM over time, then dense."""

    def __init__(
        self,
        num_classes: int,
        use_snr: bool = False,
        filters: int = 50,
        kernel: int = 8,
        lstm: int = 50,
        dropout: float = 0.5,
    ) -> None:
        super().__init__(num_classes, use_snr)

        def block(cin: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(cin, filters, kernel, padding="same"),
                nn.ReLU(),
                nn.Dropout(dropout * 0.4),
            )

        self.c1, self.c2, self.c3 = block(2), block(filters), block(filters)
        # Concatenating early and late conv features (the "skip") feeds the LSTM.
        self.lstm = nn.LSTM(2 * filters, lstm, batch_first=True)
        self.dense = nn.Sequential(nn.Linear(lstm, 256), nn.ReLU(), nn.Dropout(dropout))
        self.feature_dim = 256
        self.build_head()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.c1(x)
        h3 = self.c3(self.c2(h1))
        seq = torch.cat([h1, h3], dim=1).transpose(1, 2)  # (B, L, 2F)
        _, (h, _) = self.lstm(seq)
        out: torch.Tensor = self.dense(h[-1])  # last hidden state
        return out

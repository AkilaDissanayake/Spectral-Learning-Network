"""VT-CNN2: the original RadioML CNN (O'Shea, Corgan & Clancy, 2016)."""

from __future__ import annotations

import torch
from torch import nn

from sln.models.base import AMCModel
from sln.models.registry import register


@register("vtcnn2")
class VTCNN2(AMCModel):
    """Treats the frame as a 1x2x128 image: Conv(256,1x3) -> Conv(80,2x3) -> Dense(256)."""

    def __init__(
        self, num_classes: int, use_snr: bool = False, length: int = 128, dropout: float = 0.5
    ) -> None:
        super().__init__(num_classes, use_snr)
        self.backbone = nn.Sequential(
            # padding (0,2) == Keras ZeroPadding2D((0,2)) used in the paper code
            nn.Conv2d(1, 256, (1, 3), padding=(0, 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(256, 80, (2, 3), padding=(0, 2)),  # (2,3) kernel mixes I and Q
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Flatten(),
            nn.Linear(80 * (length + 4), 256),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.feature_dim = 256
        self.build_head()

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.backbone(x.unsqueeze(1))  # (B,2,L) -> (B,1,2,L)
        return out

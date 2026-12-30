"""SLN: faithful PyTorch port of the prototype Keras model (legacy/Final.ipynb, cell 9)."""

from __future__ import annotations

import torch
from torch import nn

from sln.models.base import AMCModel
from sln.models.registry import register


@register("sln")
class SLN(AMCModel):
    """Conv1D(32,3) x2 -> SpatialDropout -> Flatten -> Dense(128) [+ SNR Dense(8)] -> Dense(64) -> out.

    Matches the prototype: 537,243 params with SNR, 11 classes.
    Keras L2(1e-4) on every kernel except the output layer is reproduced
    in regularization_loss(), so the default optimizer here should be plain Adam.
    """

    def __init__(
        self,
        num_classes: int,
        use_snr: bool = False,
        length: int = 128,
        filters: int = 32,
        kernel: int = 3,
        dense: int = 128,
        l2: float = 1e-4,
    ) -> None:
        super().__init__(num_classes, use_snr, snr_dim=8, head_hidden=64, head_dropout=0.4)
        self.l2 = l2
        self.backbone = nn.Sequential(
            # Keras ran Conv1D on (128, 2); channels-first (2, 128) is the same op.
            nn.Conv1d(2, filters, kernel, padding="same"),
            nn.ReLU(),
            nn.Conv1d(filters, filters, kernel, padding="same"),
            nn.ReLU(),
            nn.Dropout1d(0.2),  # == Keras SpatialDropout1D: drops whole channels
            nn.Flatten(),
            nn.Linear(filters * length, dense),  # holds ~98% of all params
            nn.ReLU(),
            nn.Dropout(0.4),
        )
        self.feature_dim = dense
        self.build_head()
        self._keras_init()

    def _keras_init(self) -> None:
        """Glorot-uniform weights, zero biases (Keras defaults)."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d | nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.backbone(x)
        return out

    def regularization_loss(self) -> torch.Tensor:
        """Keras l2(1e-4): 1e-4 * sum(w^2) over kernels, excluding the output layer."""
        out_layer = self.head[-1] if isinstance(self.head, nn.Sequential) else self.head
        excluded = {id(out_layer.weight)}
        total = torch.zeros((), device=next(self.parameters()).device)
        for m in self.modules():
            if isinstance(m, nn.Conv1d | nn.Linear) and id(m.weight) not in excluded:
                total = total + m.weight.pow(2).sum()
        return self.l2 * total

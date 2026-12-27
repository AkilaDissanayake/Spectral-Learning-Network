"""Shared model contract: backbone features + optional SNR branch + classifier head."""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn


class AMCModel(nn.Module):
    """Every model = features(x) -> [concat SNR embedding] -> head.

    Subclasses implement `features` and set `feature_dim`.
    The SNR branch lives here, so ANY model can be run with or without SNR.
    That is what makes the SNR ablation fair.
    """

    feature_dim: int
    # Input the model expects: 'iq' or 'amp_phase'. data.representation='auto' uses this.
    representation: ClassVar[str] = "iq"

    def __init__(
        self,
        num_classes: int,
        use_snr: bool = False,
        snr_dim: int = 8,
        head_hidden: int | None = None,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_snr = use_snr
        self.snr_dim = snr_dim
        self.head_hidden = head_hidden
        self.head_dropout = head_dropout

    def build_head(self) -> None:
        """Call at the end of the subclass __init__, once feature_dim is known."""
        in_dim = self.feature_dim
        if self.use_snr:
            # Small dense embedding of the scalar SNR (as in the prototype).
            self.snr_branch = nn.Sequential(nn.Linear(1, self.snr_dim), nn.ReLU())
            in_dim += self.snr_dim
        if self.head_hidden:
            self.head: nn.Module = nn.Sequential(
                nn.Linear(in_dim, self.head_hidden),
                nn.ReLU(),
                nn.Dropout(self.head_dropout),
                nn.Linear(self.head_hidden, self.num_classes),
            )
        else:
            self.head = nn.Linear(in_dim, self.num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, snr: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, 2, L). snr: (B, 1) scaled SNR, required only if use_snr."""
        z = self.features(x)
        if self.use_snr:
            if snr is None:
                raise ValueError("This model was built with use_snr=True; pass snr.")
            z = torch.cat([z, self.snr_branch(snr)], dim=-1)
        out: torch.Tensor = self.head(z)
        return out

    def regularization_loss(self) -> torch.Tensor:
        """Extra loss term (e.g. Keras-style L2). Zero by default."""
        return torch.zeros((), device=next(self.parameters()).device)

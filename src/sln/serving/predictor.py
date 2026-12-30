"""Load a finished run and classify raw I/Q frames with the training-time preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sln.config import from_dict
from sln.models.registry import build_model, model_class
from sln.preprocessing import coerce_iq_shape, get_normalizer, scale_snr, to_amp_phase
from sln.snr.factory import make_estimator
from sln.utils import get_device, load_json


@dataclass
class Prediction:
    modulation: str
    confidence: float
    probabilities: dict[str, float]


class Predictor:
    """Wraps one run directory written by sln.train."""

    def __init__(self, run_dir: str | Path, device: str = "auto") -> None:
        run = Path(run_dir)
        for name in ("config.json", "metrics.json", "best.pt"):
            if not (run / name).exists():
                raise FileNotFoundError(
                    f"{run / name} not found; {run} is not a finished training run"
                )
        cfg = from_dict(load_json(run / "config.json"))
        cfg.train.device = device
        self.cfg = cfg
        self.device = get_device(device)
        self.classes: list[str] = load_json(run / "metrics.json")["classes"]
        self.snr_mode = cfg.model.snr_mode
        rep = cfg.data.representation
        self.representation = model_class(cfg.model.name).representation if rep == "auto" else rep
        self.normalize = get_normalizer(cfg.data.normalizer)
        self.estimator = make_estimator(cfg) if self.snr_mode == "estimated" else None
        self.model = build_model(
            cfg.model.name, len(self.classes), use_snr=self.snr_mode != "none", **cfg.model.kwargs
        ).to(self.device)
        state = torch.load(run / "best.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @property
    def needs_snr(self) -> bool:
        """True if the caller must supply the SNR."""
        return self.snr_mode == "oracle"

    def inputs(
        self, frames: np.ndarray, snr_db: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Raw (N,2,L) I/Q -> model inputs, on the CPU."""
        x = self.normalize(frames)
        if self.representation == "amp_phase":
            x = to_amp_phase(x)
        if self.snr_mode == "none":
            return torch.from_numpy(x), None
        if self.estimator is not None:
            snr_db = self.estimator(frames)
        if snr_db is None:
            raise ValueError(
                "This model was trained with the true SNR as input; snr_db is required"
            )
        snr = scale_snr(np.asarray(snr_db)).reshape(-1, 1)
        if len(snr) != len(x):
            raise ValueError(f"Got {len(snr)} SNR values for {len(x)} frames")
        return torch.from_numpy(x), torch.from_numpy(snr)

    @torch.no_grad()
    def predict(
        self, frames: list[np.ndarray] | np.ndarray, snr_db: np.ndarray | None = None
    ) -> list[Prediction]:
        """Classify frames of shape (2,L) or (L,2)."""
        batch = np.stack([coerce_iq_shape(np.asarray(f, dtype=np.float32)) for f in frames])
        x, snr = self.inputs(batch, snr_db)
        logits = self.model(x.to(self.device), None if snr is None else snr.to(self.device))
        probs = logits.float().softmax(dim=-1).cpu().numpy()
        return [
            Prediction(
                modulation=self.classes[int(p.argmax())],
                confidence=float(p.max()),
                probabilities={c: float(v) for c, v in zip(self.classes, p, strict=True)},
            )
            for p in probs
        ]

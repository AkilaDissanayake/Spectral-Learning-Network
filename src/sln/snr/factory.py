"""Pick an SNR estimator from the config."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from sln.config import ExperimentConfig
from sln.snr.estimators import m2m4_snr_db


def default_regressor_ckpt(cfg: ExperimentConfig) -> Path:
    return Path(cfg.out_dir) / "snr_regressor" / cfg.data.name / "best.pt"


def make_estimator(cfg: ExperimentConfig) -> Callable[[np.ndarray], np.ndarray]:
    """Return f(raw_iq (N,2,L)) -> SNR in dB (N,)."""
    name = cfg.model.snr_estimator
    if name == "m2m4":
        return m2m4_snr_db
    if name == "learned":
        from sln.snr.learned import LearnedSNREstimator

        ckpt = Path(cfg.model.snr_estimator_ckpt or default_regressor_ckpt(cfg))
        if not ckpt.exists():
            raise FileNotFoundError(f"No SNR regressor at {ckpt}. Run `sln train-snr` first.")
        return LearnedSNREstimator(ckpt, device=cfg.train.device)
    raise ValueError(f"Unknown snr_estimator '{name}'")

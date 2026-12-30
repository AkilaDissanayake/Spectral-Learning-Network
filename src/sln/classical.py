"""Classical baseline: cumulant features + gradient-boosted trees. Same split and metrics as the DL models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from sln.config import ExperimentConfig, to_dict
from sln.data.rml import RMLArrays, get_or_make_split, select
from sln.features.cumulants import cumulant_features
from sln.metrics import summarize
from sln.preprocessing import get_normalizer
from sln.utils import save_json


def run_classical(cfg: ExperimentConfig, data: RMLArrays | None = None) -> dict[str, Any]:
    """Train HistGradientBoosting on cumulant features; write the same files as sln.train."""
    from sln.train import processed_path  # local import keeps torch out of module import

    d = cfg.data
    data = data if data is not None else RMLArrays.load(processed_path(cfg))
    split = get_or_make_split(
        data,
        Path(d.root) / "splits" / f"RML{d.name}_seed{d.split_seed}.npz",
        d.fractions,
        d.split_seed,
    )
    norm = get_normalizer(d.normalizer)

    def feats(idx: np.ndarray) -> np.ndarray:
        return cumulant_features(norm(data.X[idx]))

    t0 = time.time()
    # Validation set acts as the early-stopping holdout, like the DL models.
    train_idx, val_idx, test_idx = (
        select(data, i, d.subset, d.min_snr) for i in (split.train, split.val, split.test)
    )
    trval = np.concatenate([train_idx, val_idx])
    clf = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.1,
        early_stopping=True,
        validation_fraction=len(val_idx) / len(trval),
        random_state=cfg.train.seed,
    )
    clf.fit(feats(trval), data.y[trval])

    pred = clf.predict(feats(test_idx))
    y, snr = data.y[test_idx], data.snr[test_idx]
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(to_dict(cfg), run_dir / "config.json")
    np.savez_compressed(run_dir / "test_predictions.npz", pred=pred, y=y, snr=snr)
    metrics = summarize(y, pred, snr, data.classes)
    metrics.update(train_seconds=time.time() - t0, params=None)
    save_json(metrics, run_dir / "metrics.json")
    print(f"TEST acc={metrics['acc_overall']:.4f}  -> {run_dir}")
    return metrics

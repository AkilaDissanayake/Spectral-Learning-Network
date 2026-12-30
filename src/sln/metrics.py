"""AMC metrics: accuracy per SNR, summary numbers, confusion matrices."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def accuracy_by_snr(y: np.ndarray, pred: np.ndarray, snr: np.ndarray) -> dict[int, float]:
    """The standard AMC curve: accuracy at each SNR level."""
    return {int(s): float(np.mean(pred[snr == s] == y[snr == s])) for s in np.unique(snr)}


def summarize(
    y: np.ndarray,
    pred: np.ndarray,
    snr: np.ndarray,
    classes: list[str],
    cm_snrs: tuple[int, ...] = (-10, 0, 10, 18),
) -> dict[str, Any]:
    """All headline numbers for one run, JSON-serializable."""
    by_snr = accuracy_by_snr(y, pred, snr)
    labels = np.arange(len(classes))
    return {
        "acc_overall": float(np.mean(pred == y)),
        "acc_mean_over_snr": float(np.mean(list(by_snr.values()))),
        "acc_snr_ge_0": float(np.mean(pred[snr >= 0] == y[snr >= 0])) if np.any(snr >= 0) else None,
        "acc_snr_ge_10": float(np.mean(pred[snr >= 10] == y[snr >= 10]))
        if np.any(snr >= 10)
        else None,
        "acc_peak": float(max(by_snr.values())),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "acc_by_snr": by_snr,
        "confusion": {
            int(s): confusion_matrix(y[snr == s], pred[snr == s], labels=labels).tolist()
            for s in cm_snrs
            if np.any(snr == s)
        },
        "classes": classes,
    }

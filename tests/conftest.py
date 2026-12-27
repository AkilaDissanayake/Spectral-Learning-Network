"""Shared fixtures: a tiny synthetic RadioML-like dataset (no download needed)."""

from __future__ import annotations

import numpy as np
import pytest

CLASSES = ["BPSK", "QPSK", "QAM16"]
SNRS = [-10, 0, 10]
PER_CELL = 20  # examples per (class, SNR) cell


def make_fake_dict(seed: int = 0) -> dict[tuple[str, int], np.ndarray]:
    """Mimic the official pickle layout: {(mod, snr): (N, 2, 128)}."""
    rng = np.random.default_rng(seed)
    return {
        (m, s): rng.normal(size=(PER_CELL, 2, 128)).astype(np.float32) * 0.01
        for m in CLASSES
        for s in SNRS
    }


@pytest.fixture
def fake_dict() -> dict[tuple[str, int], np.ndarray]:
    return make_fake_dict()

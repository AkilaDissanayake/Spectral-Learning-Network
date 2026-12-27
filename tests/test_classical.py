"""Cumulant features: shape, finiteness, and that they separate BPSK from QPSK."""

import numpy as np

from sln.features.cumulants import cumulant_features
from sln.preprocessing import unit_power


def _psk(order: int, n: int = 64, length: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sym = np.exp(2j * np.pi * rng.integers(0, order, size=(n, length)) / order)
    return unit_power(np.stack([sym.real, sym.imag], axis=1))


def test_shape_and_finite() -> None:
    f = cumulant_features(_psk(2))
    assert f.shape == (64, 27) and np.all(np.isfinite(f))


def test_c40_separates_bpsk_qpsk() -> None:
    # Theory: |C40| = 2 for BPSK, 1 for QPSK (noise-free, unit power).
    bpsk, qpsk = cumulant_features(_psk(2)), cumulant_features(_psk(4))
    c40 = 3  # index of |C40| in the feature vector
    np.testing.assert_allclose(bpsk[:, c40].mean(), 2.0, atol=0.05)
    np.testing.assert_allclose(qpsk[:, c40].mean(), 1.0, atol=0.05)

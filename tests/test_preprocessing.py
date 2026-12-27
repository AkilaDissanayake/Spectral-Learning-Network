"""Preprocessing: shapes, power, and the I/Q-geometry property."""

import numpy as np
import pytest

from sln.preprocessing import (
    coerce_iq_shape,
    scale_snr,
    to_amp_phase,
    unit_power,
    zscore_per_channel,
)


def test_unit_power_gives_unit_energy() -> None:
    x = np.random.default_rng(0).normal(size=(5, 2, 128)) * 7
    p = np.mean(unit_power(x)[:, 0] ** 2 + unit_power(x)[:, 1] ** 2, axis=-1)
    np.testing.assert_allclose(p, 1.0, rtol=1e-5)


def test_unit_power_keeps_iq_ratio() -> None:
    # Q is 3x I. Joint scaling must keep that ratio; z-score destroys it.
    i = np.random.default_rng(1).normal(size=128)
    x = np.stack([i, 3 * i])[None]
    up, zs = unit_power(x), zscore_per_channel(x)
    np.testing.assert_allclose(up[0, 1] / up[0, 0], 3.0, rtol=1e-4)
    assert not np.allclose(zs[0, 1] / zs[0, 0], 3.0)


def test_scale_snr_endpoints() -> None:
    np.testing.assert_allclose(scale_snr(np.array([-20, 18])), [0.0, 1.0])


def test_amp_phase_shape_and_range() -> None:
    ap = to_amp_phase(np.random.default_rng(2).normal(size=(4, 2, 128)))
    assert ap.shape == (4, 2, 128)
    assert np.all(np.abs(ap[:, 1]) <= 1.0)


def test_coerce_shape() -> None:
    assert coerce_iq_shape(np.zeros((128, 2))).shape == (2, 128)
    with pytest.raises(ValueError):
        coerce_iq_shape(np.zeros((3, 128)))

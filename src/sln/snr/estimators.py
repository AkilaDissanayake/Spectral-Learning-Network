"""Blind SNR estimators, so 'SNR as input' can be tested without the true label."""

from __future__ import annotations

import numpy as np

from sln.preprocessing import SNR_MIN_DB, SNR_RANGE_DB


def m2m4_snr_db(iq: np.ndarray) -> np.ndarray:
    """Classical M2M4 moment estimator (Pauluzzi & Beaulieu, 2000).

    Exact for constant-envelope signals in AWGN; biased for QAM/AM. That bias is
    part of what the ablation measures. Output is clipped to the dataset range.
    """
    p = iq[..., 0, :] ** 2 + iq[..., 1, :] ** 2  # |x|^2
    m2, m4 = p.mean(axis=-1), (p**2).mean(axis=-1)
    s = np.sqrt(np.clip(2 * m2**2 - m4, 0.0, None))  # signal power estimate
    n = np.clip(m2 - s, 1e-12, None)  # noise power estimate
    snr = 10 * np.log10(np.clip(s / n, 1e-12, None))
    return np.clip(snr, SNR_MIN_DB, SNR_MIN_DB + SNR_RANGE_DB).astype(np.float32)

"""Hand-crafted AMC features: higher-order cumulants + amplitude/phase/frequency stats.

Formulas follow Swami & Sadler (2000), "Hierarchical digital modulation classification
using cumulants". Inputs should be unit-power normalized I/Q frames.
"""

from __future__ import annotations

import numpy as np


def _moment(z: np.ndarray, p: int, q: int) -> np.ndarray:
    """M_pq = E[z^(p-q) * conj(z)^q] per frame."""
    return np.mean(z ** (p - q) * np.conj(z) ** q, axis=-1)


def cumulant_features(iq: np.ndarray) -> np.ndarray:
    """(N, 2, L) -> (N, F) real feature matrix."""
    z = iq[:, 0, :] + 1j * iq[:, 1, :]
    m = {(p, q): _moment(z, p, q) for p, q in [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3),
                                              (6, 0), (6, 1), (6, 3), (2, 2)]}
    m20, m21, m22 = m[(2, 0)], m[(2, 1)], m[(2, 2)]
    m40, m41, m42, m43 = m[(4, 0)], m[(4, 1)], m[(4, 2)], m[(4, 3)]
    m60, m61, m63 = m[(6, 0)], m[(6, 1)], m[(6, 3)]

    c20, c21 = m20, m21
    c40 = m40 - 3 * m20**2
    c41 = m41 - 3 * m20 * m21
    c42 = m42 - np.abs(m20) ** 2 - 2 * m21**2
    c60 = m60 - 15 * m20 * m40 + 30 * m20**3
    c61 = m61 - 5 * m21 * m40 - 10 * m20 * m41 + 30 * m20**2 * m21
    c63 = m63 - 9 * c42 * c21 - 6 * c21**3 - 3 * m20 * m43 - 3 * m22 * m41 + 18 * m20 * m21 * m22

    # Normalize order-n cumulants by C21^(n/2): makes them scale-invariant.
    p = np.abs(c21) + 1e-12
    cums = [c20 / p, c40 / p**2, c41 / p**2, c42 / p**2, c60 / p**3, c61 / p**3, c63 / p**3]
    cum_feats = [f(c) for c in cums for f in (np.abs, np.real, np.imag)]

    # Envelope / phase / instantaneous-frequency statistics.
    amp = np.abs(z)
    amp_n = amp / (amp.mean(axis=-1, keepdims=True) + 1e-12) - 1  # centred normalized amplitude
    phase = np.unwrap(np.angle(z), axis=-1)
    freq = np.diff(phase, axis=-1)
    stats = [
        amp_n.std(axis=-1),
        np.mean(amp_n**4, axis=-1) / (np.mean(amp_n**2, axis=-1) ** 2 + 1e-12),  # envelope kurtosis
        np.abs(np.fft.fft(amp_n, axis=-1)).max(axis=-1) ** 2 / amp.shape[-1],  # gamma_max
        np.std(np.angle(z), axis=-1),
        freq.std(axis=-1),
        np.abs(freq).mean(axis=-1),
    ]
    return np.stack(cum_feats + stats, axis=-1).astype(np.float32)

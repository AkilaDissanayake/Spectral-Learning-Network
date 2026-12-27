"""I/Q and SNR preprocessing. Single source of truth for training AND serving."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# Shape convention everywhere: (..., 2, L) with row 0 = I, row 1 = Q.
EPS = 1e-8

# Legacy SNR scaling from the prototype: maps [-20, 18] dB to ~[0, 1].
SNR_MIN_DB = -20.0
SNR_RANGE_DB = 38.0


def unit_power(iq: np.ndarray) -> np.ndarray:
    """Scale each frame so mean |x|^2 = 1.

    I and Q share one scale factor, so constellation geometry is kept.
    """
    power = np.mean(iq[..., 0, :] ** 2 + iq[..., 1, :] ** 2, axis=-1)  # (...,)
    scale = 1.0 / np.sqrt(power + EPS)
    return (iq * scale[..., None, None]).astype(np.float32)


def zscore_per_channel(iq: np.ndarray) -> np.ndarray:
    """Legacy prototype normalization: z-score I and Q independently.

    Kept only for the ablation. It distorts the I/Q amplitude ratio.
    """
    mean = iq.mean(axis=-1, keepdims=True)
    std = iq.std(axis=-1, keepdims=True) + 1e-6  # same epsilon as the prototype
    return ((iq - mean) / std).astype(np.float32)


def identity(iq: np.ndarray) -> np.ndarray:
    """No normalization (raw RadioML amplitudes)."""
    return iq.astype(np.float32)


NORMALIZERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "unit_power": unit_power,
    "zscore": zscore_per_channel,
    "none": identity,
}


def get_normalizer(name: str) -> Callable[[np.ndarray], np.ndarray]:
    """Look up a normalizer by config name."""
    try:
        return NORMALIZERS[name]
    except KeyError as e:
        raise ValueError(f"Unknown normalizer '{name}'. Options: {sorted(NORMALIZERS)}") from e


def scale_snr(snr_db: np.ndarray | float) -> np.ndarray:
    """Map SNR in dB to the model's input range (same as the prototype)."""
    return ((np.asarray(snr_db, dtype=np.float32) - SNR_MIN_DB) / SNR_RANGE_DB).astype(np.float32)


def to_amp_phase(iq: np.ndarray) -> np.ndarray:
    """Convert (..., 2, L) I/Q to (..., 2, L) amplitude / phase (used by LSTM-AP)."""
    amp = np.sqrt(iq[..., 0, :] ** 2 + iq[..., 1, :] ** 2)
    amp = amp / (np.linalg.norm(amp, axis=-1, keepdims=True) + EPS)  # L2-normalize amplitude
    phase = np.arctan2(iq[..., 1, :], iq[..., 0, :]) / np.pi  # scale to [-1, 1]
    return np.stack([amp, phase], axis=-2).astype(np.float32)


def coerce_iq_shape(iq: np.ndarray, length: int = 128) -> np.ndarray:
    """Accept (2, L) or (L, 2) and return (2, L). Raise on anything else."""
    if iq.shape == (2, length):
        return iq
    if iq.shape == (length, 2):
        return iq.T
    raise ValueError(f"Invalid I/Q shape {iq.shape}; expected (2, {length}) or ({length}, 2)")

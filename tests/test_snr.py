"""M2M4 should recover the SNR of a noisy constant-envelope (QPSK) signal."""

import numpy as np
import pytest

from sln.snr.estimators import m2m4_snr_db


@pytest.mark.parametrize("snr_db", [0, 10])
def test_m2m4_on_qpsk(snr_db: float) -> None:
    rng = np.random.default_rng(0)
    n, length = 200, 1024
    sym = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, (n, length))))
    noise_std = np.sqrt(10 ** (-snr_db / 10) / 2)
    z = sym + noise_std * (rng.normal(size=sym.shape) + 1j * rng.normal(size=sym.shape))
    est = m2m4_snr_db(np.stack([z.real, z.imag], axis=1))
    assert abs(float(np.median(est)) - snr_db) < 1.0


def test_learned_regressor_train_eval(tmp_path, fake_dict) -> None:  # type: ignore[no-untyped-def]
    """Tiny end-to-end: train the regressor 1 epoch, then use it as snr_mode=estimated."""
    from sln.config import load_config
    from sln.data.convert import dict_to_arrays
    from sln.data.rml import RMLArrays
    from sln.snr.learned import evaluate_snr_estimators, train_snr_regressor
    from sln.train import train

    data = RMLArrays(*dict_to_arrays(fake_dict))
    common = [
        f"out_dir={tmp_path / 'runs'}",
        f"data.root={tmp_path / 'data'}",
        "train.batch_size=16",
        "train.num_workers=0",
        "train.device=cpu",
        "train.epochs=1",
    ]
    cfg = load_config(overrides=common)
    assert train_snr_regressor(cfg, data, epochs=1).exists()
    df = evaluate_snr_estimators(cfg, data, out_dir=tmp_path / "tables")
    assert set(df.estimator) == {"m2m4", "learned"}

    cfg2 = load_config(
        overrides=[*common, "model.snr_mode=estimated", "model.snr_estimator=learned"]
    )
    assert 0.0 <= train(cfg2, data)["acc_overall"] <= 1.0

"""End-to-end smoke test: train 1 epoch on synthetic data, check outputs exist."""

from pathlib import Path

from sln.config import load_config
from sln.data.convert import dict_to_arrays
from sln.data.rml import RMLArrays
from sln.train import train


def test_train_smoke(tmp_path: Path, fake_dict: dict) -> None:
    cfg = load_config(
        overrides=[
            f"out_dir={tmp_path / 'runs'}",
            f"data.root={tmp_path / 'data'}",
            "model.snr_mode=oracle",
            "train.epochs=2",
            "train.batch_size=16",
            "train.num_workers=0",
            "train.device=cpu",
        ]
    )
    m = train(cfg, data=RMLArrays(*dict_to_arrays(fake_dict)))
    run = cfg.run_dir()
    for f in ("best.pt", "metrics.json", "history.json", "config.json", "test_predictions.npz"):
        assert (run / f).exists(), f
    assert 0.0 <= m["acc_overall"] <= 1.0
    assert set(m["acc_by_snr"]) == {-10, 0, 10}


def test_config_overrides_and_unknown_keys() -> None:
    import pytest

    cfg = load_config("configs/experiments/legacy_repro.yaml", ["train.seed=3"])
    assert (
        cfg.train.seed == 3 and cfg.data.min_snr == 1 and cfg.data.fractions == (0.75, 0.125, 0.125)
    )
    with pytest.raises(KeyError):
        load_config(overrides=["train.bogus=1"])

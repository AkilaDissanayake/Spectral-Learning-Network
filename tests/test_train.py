"""End-to-end smoke test: train 1 epoch on synthetic data, check outputs exist."""

import json
from pathlib import Path

import pytest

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
    cfg = load_config("configs/experiments/legacy_repro.yaml", ["train.seed=3"])
    assert (
        cfg.train.seed == 3 and cfg.data.min_snr == 1 and cfg.data.fractions == (0.75, 0.125, 0.125)
    )
    with pytest.raises(KeyError):
        load_config(overrides=["train.bogus=1"])


@pytest.mark.parametrize("metric", ["val_loss", "val_acc"])
def test_keeps_best_epoch_of_select_metric(tmp_path: Path, fake_dict: dict, metric: str) -> None:
    cfg = load_config(
        overrides=[
            f"out_dir={tmp_path / 'runs'}",
            f"data.root={tmp_path / 'data'}",
            f"train.select_metric={metric}",
            "train.epochs=6",
            "train.batch_size=16",
            "train.device=cpu",
        ]
    )
    m = train(cfg, data=RMLArrays(*dict_to_arrays(fake_dict)))
    history = json.loads((cfg.run_dir() / "history.json").read_text())
    values = [row[metric] for row in history]
    best = min(values) if metric == "val_loss" else max(values)
    assert m["best_epoch"] == values.index(best)
    assert m[f"best_{metric}"] == best


def test_unknown_select_metric_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="select_metric"):
        train(load_config(overrides=[f"out_dir={tmp_path}", "train.select_metric=bogus"]))

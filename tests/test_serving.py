"""Predictor, HTTP API and ONNX export on a freshly trained tiny model."""

from pathlib import Path

import numpy as np
import pytest

from sln.config import load_config
from sln.data.convert import dict_to_arrays
from sln.data.rml import RMLArrays
from sln.serving.predictor import Predictor
from sln.train import train
from tests.conftest import CLASSES

pytest.importorskip("fastapi")


def _train(tmp_path: Path, fake_dict: dict, *extra: str) -> Path:
    cfg = load_config(
        overrides=[
            f"out_dir={tmp_path / 'runs'}",
            f"data.root={tmp_path / 'data'}",
            "train.epochs=1",
            "train.batch_size=16",
            "train.device=cpu",
            *extra,
        ]
    )
    train(cfg, RMLArrays(*dict_to_arrays(fake_dict)))
    return cfg.run_dir()


def test_api(tmp_path: Path, fake_dict: dict) -> None:
    from fastapi.testclient import TestClient

    from sln.serving.api import create_app

    run = _train(tmp_path, fake_dict, "model.snr_mode=oracle")
    client = TestClient(create_app(Predictor(run, "cpu")))
    assert client.get("/health").json()["needs_snr"] is True

    frame = np.random.default_rng(0).normal(size=(2, 128))
    ok = client.post(
        "/predict", json={"frames": [frame.tolist(), frame.T.tolist()], "snr_db": [5, 5]}
    )
    assert ok.status_code == 200
    a, b = ok.json()["predictions"]
    assert a["modulation"] in CLASSES and a == b  # both layouts mean the same frame
    assert sum(a["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)

    for bad in (
        {"frames": [frame.tolist()]},  # SNR missing
        {"frames": [frame.tolist()], "snr_db": [1, 2]},  # SNR count mismatch
        {"frames": [[[1.0, 2.0]]], "snr_db": [1]},  # wrong shape
        {"frames": [[[1.0], [1.0, 2.0]]], "snr_db": [1]},  # ragged
        {"frames": []},
    ):
        assert client.post("/predict", json=bad).status_code == 422


@pytest.mark.parametrize(
    "extra",
    [
        ["model.name=sln_v2"],
        ["model.name=sln", "model.snr_mode=oracle"],
        ["model.name=lstm_ap"],
        ["model.name=mcldnn"],
    ],
)
def test_onnx_export_matches_torch(tmp_path: Path, fake_dict: dict, extra: list[str]) -> None:
    pytest.importorskip("onnxruntime")
    from sln.serving.export import export_onnx

    out = export_onnx(_train(tmp_path, fake_dict, *extra))  # raises on mismatch
    assert out.exists() and out.with_suffix(".json").exists()


def test_onnx_export_prints_only_cp1252(
    tmp_path: Path, fake_dict: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Redirected output on Windows is cp1252; anything outside it raises."""
    pytest.importorskip("onnxruntime")
    import io
    import sys

    from sln.serving.export import export_onnx

    run = _train(tmp_path, fake_dict)
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    assert export_onnx(run).exists()

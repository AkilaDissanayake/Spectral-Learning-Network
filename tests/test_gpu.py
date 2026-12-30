"""Real training on the GPU. Skipped on machines without CUDA (e.g. CI)."""

from pathlib import Path

import pytest
import torch

from sln.config import load_config
from sln.data.convert import dict_to_arrays
from sln.data.rml import RMLArrays
from sln.models.registry import available
from sln.train import make_loaders, train

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _overrides(tmp_path: Path, *extra: str) -> list[str]:
    return [
        f"out_dir={tmp_path / 'runs'}",
        f"data.root={tmp_path / 'data'}",
        "train.device=cuda",
        "train.epochs=2",
        "train.batch_size=16",
        *extra,
    ]


@pytest.mark.parametrize("name", available())
def test_every_model_trains_on_cuda(name: str, tmp_path: Path, fake_dict: dict) -> None:
    torch.cuda.reset_peak_memory_stats()
    cfg = load_config(overrides=_overrides(tmp_path, f"model.name={name}", "model.snr_mode=oracle"))
    m = train(cfg, RMLArrays(*dict_to_arrays(fake_dict)))
    assert m["device"].startswith("cuda")
    assert torch.cuda.max_memory_allocated() > 0


def test_cached_batches_are_on_cuda(tmp_path: Path, fake_dict: dict) -> None:
    loaders = make_loaders(
        load_config(overrides=_overrides(tmp_path)), RMLArrays(*dict_to_arrays(fake_dict))
    )
    assert all(v.device.type == "cuda" for b in loaders.train for v in b.values())

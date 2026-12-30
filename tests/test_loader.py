"""DeviceLoader, split caching and safe pickle loading."""

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from sln.data.convert import convert, dict_to_arrays, load_pickle
from sln.data.download import download
from sln.data.rml import DeviceLoader, RMLArrays, RMLDataset, get_or_make_split


def _data(d: dict) -> RMLArrays:
    return RMLArrays(*dict_to_arrays(d))


def test_device_loader_covers_every_item_once(fake_dict: dict) -> None:
    data = _data(fake_dict)
    ds = RMLDataset(data, np.arange(len(data)))
    batches = list(DeviceLoader(ds, 32, torch.device("cpu"), shuffle=True))
    x = torch.cat([b["x"] for b in batches])
    assert len(x) == len(ds) and not torch.equal(x, ds.tensors["x"])
    torch.testing.assert_close(x.sum(0), ds.tensors["x"].sum(0), atol=1e-3, rtol=1e-3)


def test_device_loader_drop_last_and_seed(fake_dict: dict) -> None:
    data = _data(fake_dict)
    ds = RMLDataset(data, np.arange(len(data)))  # 180 items
    cpu = torch.device("cpu")
    a, b = (DeviceLoader(ds, 50, cpu, shuffle=True, drop_last=True, seed=1) for _ in range(2))
    assert len(a) == 3 and len(DeviceLoader(ds, 50, cpu)) == 4
    for p, q in zip(a, b, strict=True):
        torch.testing.assert_close(p["x"], q["x"])


def test_split_cache_separates_fractions_and_rejects_other_data(
    tmp_path: Path, fake_dict: dict
) -> None:
    data, path = _data(fake_dict), tmp_path / "split.npz"
    a = get_or_make_split(data, path, (0.6, 0.2, 0.2), 0)
    b = get_or_make_split(data, path, (0.5, 0.25, 0.25), 0)
    assert len(a.train) != len(b.train)
    np.testing.assert_array_equal(get_or_make_split(data, path, (0.6, 0.2, 0.2), 0).train, a.train)
    half = RMLArrays(data.X[::2], data.y[::2], data.snr[::2], data.classes)
    with pytest.raises(ValueError, match="different data"):
        get_or_make_split(half, path, (0.6, 0.2, 0.2), 0)


def test_convert_roundtrip(tmp_path: Path, fake_dict: dict) -> None:
    raw = tmp_path / "raw.pkl"
    raw.write_bytes(pickle.dumps(fake_dict, protocol=2))
    data = RMLArrays.load(convert(raw, tmp_path / "out.npz"))
    np.testing.assert_array_equal(data.X, _data(fake_dict).X)
    assert data.classes == sorted({m for m, _ in fake_dict})


def test_pickle_with_code_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(pickle.dumps(print))
    with pytest.raises(pickle.UnpicklingError, match="Blocked"):
        load_pickle(bad)


def test_download_without_archive_explains_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="--url"):
        download("2016.10a", tmp_path)

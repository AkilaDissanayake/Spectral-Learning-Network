"""Data pipeline: conversion, stratified split, Dataset."""

from pathlib import Path

import numpy as np

from sln.data.convert import dict_to_arrays
from sln.data.rml import RMLArrays, RMLDataset, Split, stratified_split
from tests.conftest import CLASSES, PER_CELL, SNRS


def test_dict_to_arrays(fake_dict: dict) -> None:
    x, y, snr, classes = dict_to_arrays(fake_dict)
    assert x.shape == (len(CLASSES) * len(SNRS) * PER_CELL, 2, 128)
    assert classes == sorted(CLASSES)
    # Label ids must match class names.
    np.testing.assert_array_equal(
        x[y == classes.index("QPSK")][:PER_CELL], fake_dict[("QPSK", -10)]
    )
    assert set(np.unique(snr)) == set(SNRS)


def test_split_is_disjoint_complete_and_stratified(fake_dict: dict) -> None:
    _, y, snr, _ = dict_to_arrays(fake_dict)
    s = stratified_split(y, snr, (0.6, 0.2, 0.2), seed=0)
    allidx = np.concatenate([s.train, s.val, s.test])
    assert len(allidx) == len(y) == len(np.unique(allidx))  # no overlap, nothing lost
    # Every (class, SNR) cell has exactly 60/20/20.
    for c in np.unique(y):
        for v in np.unique(snr):
            cell = (y == c) & (snr == v)
            assert cell[s.train].sum() == 12 and cell[s.val].sum() == 4 and cell[s.test].sum() == 4


def test_split_is_seeded(fake_dict: dict) -> None:
    _, y, snr, _ = dict_to_arrays(fake_dict)
    a, b = stratified_split(y, snr, seed=1), stratified_split(y, snr, seed=1)
    np.testing.assert_array_equal(a.train, b.train)


def test_split_roundtrip(tmp_path: Path, fake_dict: dict) -> None:
    _, y, snr, _ = dict_to_arrays(fake_dict)
    s = stratified_split(y, snr)
    s.save(tmp_path / "split.npz")
    np.testing.assert_array_equal(Split.load(tmp_path / "split.npz").test, s.test)


def test_dataset_items_and_snr_filter(fake_dict: dict) -> None:
    data = RMLArrays(*dict_to_arrays(fake_dict))
    idx = np.arange(len(data))
    ds = RMLDataset(data, idx)
    item = ds[0]
    assert item["x"].shape == (2, 128) and item["snr_in"].shape == (1,)
    assert len(RMLDataset(data, idx, min_snr=1)) == len(CLASSES) * PER_CELL  # only SNR=10 left

"""RadioML arrays, the shared stratified split, and datasets/loaders for training."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from sln.preprocessing import get_normalizer, scale_snr, to_amp_phase

Batch = dict[str, torch.Tensor]


@dataclass
class RMLArrays:
    """The whole dataset in memory. X holds raw (un-normalized) I/Q."""

    X: np.ndarray  # (N, 2, L) float32
    y: np.ndarray  # (N,) int64 index into classes
    snr: np.ndarray  # (N,) int16, dB
    classes: list[str]

    def __len__(self) -> int:
        return len(self.y)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=self.X, y=self.y, snr=self.snr, classes=np.array(self.classes))

    @classmethod
    def load(cls, path: Path) -> RMLArrays:
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found. Run `sln download` then `sln convert`.")
        with np.load(path) as z:
            return cls(z["X"], z["y"], z["snr"], [str(c) for c in z["classes"]])


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    fingerprint: str = ""  # identifies the labels and fractions the split was made for

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            train=self.train,
            val=self.val,
            test=self.test,
            fingerprint=np.array(self.fingerprint),
        )

    @classmethod
    def load(cls, path: Path) -> Split:
        with np.load(path) as z:
            return cls(z["train"], z["val"], z["test"], str(z["fingerprint"]))


def stratified_split(
    y: np.ndarray,
    snr: np.ndarray,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> Split:
    """Split every (class, SNR) cell by the same fractions. Test takes the rounding remainder."""
    if len(fractions) != 3 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must be three positive numbers summing to 1, got {fractions}")
    rng = np.random.default_rng(seed)
    parts: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] = ([], [], [])
    for c in np.unique(y):
        for s in np.unique(snr):
            idx = rng.permutation(np.flatnonzero((y == c) & (snr == s)))
            a = round(len(idx) * fractions[0])
            b = a + round(len(idx) * fractions[1])
            for part, chunk in zip(parts, (idx[:a], idx[a:b], idx[b:]), strict=True):
                part.append(chunk)
    train, val, test = (np.sort(np.concatenate(p)) for p in parts)
    return Split(train, val, test)


def get_or_make_split(
    data: RMLArrays, path: Path, fractions: tuple[float, float, float], seed: int
) -> Split:
    """Load the shared split, or create it on first use.

    The fractions are added to the file name, so experiments with different fractions
    never pick up each other's split. A split made for other data raises an error.
    """
    tag = "-".join(f"{f:g}" for f in fractions)
    path = path.with_name(f"{path.stem}_{tag}{path.suffix}")
    h = hashlib.sha256(repr((tuple(fractions), seed)).encode())
    h.update(np.asarray(data.y, dtype=np.int64).tobytes())
    h.update(np.asarray(data.snr, dtype=np.int64).tobytes())
    fingerprint = h.hexdigest()[:16]

    if path.exists():
        split = Split.load(path)
        if split.fingerprint != fingerprint:
            raise ValueError(f"{path} was made for different data; delete it to create a new one.")
        return split
    split = stratified_split(data.y, data.snr, fractions, seed)
    split.fingerprint = fingerprint
    split.save(path)
    return split


def select(
    data: RMLArrays, idx: np.ndarray, subset: float = 1.0, min_snr: int | None = None
) -> np.ndarray:
    """Apply the config's `subset` (seeded random fraction) and `min_snr` filters to indices."""
    if subset < 1.0:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(idx, max(1, int(len(idx) * subset)), replace=False))
    if min_snr is not None:
        idx = idx[data.snr[idx] >= min_snr]
    return idx


class RMLDataset(Dataset[Batch]):
    """Preprocessed frames. Items: x (2,L), y, snr_db (true label), snr_in (1,) scaled SNR.

    snr_in comes from the true label, or from `estimator(raw_iq)` when one is given.
    """

    def __init__(
        self,
        data: RMLArrays,
        idx: np.ndarray,
        normalizer: str = "unit_power",
        representation: str = "iq",
        min_snr: int | None = None,
        estimator: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        idx = select(data, idx, min_snr=min_snr)
        raw = data.X[idx]
        x = get_normalizer(normalizer)(raw)
        if representation == "amp_phase":
            x = to_amp_phase(x)
        elif representation != "iq":
            raise ValueError(f"Unknown representation '{representation}'. Options: iq, amp_phase")
        snr_db = data.snr[idx]
        snr_in = scale_snr(snr_db if estimator is None else estimator(raw))
        self.tensors: Batch = {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(data.y[idx].astype(np.int64)),
            "snr_db": torch.from_numpy(snr_db.astype(np.int64)),
            "snr_in": torch.from_numpy(snr_in).unsqueeze(1),
        }

    def __len__(self) -> int:
        return len(self.tensors["y"])

    def __getitem__(self, i: int) -> Batch:
        return {k: v[i] for k, v in self.tensors.items()}


class DeviceLoader:
    """Batches sliced from a dataset that lives entirely on `device`.

    RadioML fits easily in GPU memory (0.2 GB for 10a, 1.2 GB for 10b). Keeping it there
    avoids per-sample collation and host-to-GPU copies, which would otherwise dominate
    the training time of these small models.
    """

    def __init__(
        self,
        ds: RMLDataset,
        batch_size: int,
        device: torch.device,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        self.tensors = {k: v.to(device) for k, v in ds.tensors.items()}
        self.n = len(ds)
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle
        self.drop_last = drop_last
        # CPU generator: the same seed gives the same batch order on every device.
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        full, rest = divmod(self.n, self.batch_size)
        return full + int(rest > 0 and not self.drop_last)

    def __iter__(self) -> Iterator[Batch]:
        order = (
            torch.randperm(self.n, generator=self.generator)
            if self.shuffle
            else torch.arange(self.n)
        )
        order = order.to(self.device)
        for b in range(len(self)):
            idx = order[b * self.batch_size : (b + 1) * self.batch_size]
            yield {k: v[idx] for k, v in self.tensors.items()}

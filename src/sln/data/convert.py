"""Convert the official RadioML pickle {(mod, snr): (N, 2, 128)} to flat arrays."""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

# Everything a pickled dict of NumPy arrays needs. Any other global could run code on load.
_ALLOWED = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
    ("_codecs", "encode"),
}


class _ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"Blocked global in dataset pickle: {module}.{name}")
        return super().find_class(module, name)


def load_pickle(path: Path) -> dict[tuple[str, int], np.ndarray]:
    """Load the Python-2 era pickle (hence latin1)."""
    with path.open("rb") as f:
        out: dict[tuple[str, int], np.ndarray] = _ArrayUnpickler(f, encoding="latin1").load()
    return out


def dict_to_arrays(
    d: Mapping[tuple[str, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return X (N,2,L) float32, y int64, snr int16 and the sorted class names.

    Cells are ordered by (class, SNR), so the result does not depend on dict order.
    """
    classes = sorted({mod for mod, _ in d})
    keys = sorted(d, key=lambda k: (k[0], int(k[1])))
    counts = [len(d[k]) for k in keys]
    x = np.concatenate([np.asarray(d[k], dtype=np.float32) for k in keys])
    y = np.repeat(np.array([classes.index(m) for m, _ in keys], dtype=np.int64), counts)
    snr = np.repeat(np.array([int(s) for _, s in keys], dtype=np.int16), counts)
    return x, y, snr, classes


def convert(pickle_path: Path, out_path: Path) -> Path:
    """Raw pickle -> processed .npz."""
    from sln.data.rml import RMLArrays

    if not pickle_path.exists():
        raise FileNotFoundError(f"{pickle_path} not found. Run `sln download` first.")
    data = RMLArrays(*dict_to_arrays(load_pickle(pickle_path)))
    data.save(out_path)
    print(f"{len(data):,} frames, {len(data.classes)} classes -> {out_path}")
    return out_path

"""Export a trained run to ONNX and check it against PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from sln.serving.predictor import Predictor
from sln.utils import save_json


def export_onnx(run_dir: Path, out: Path | None = None, atol: float = 1e-3) -> Path:
    """Write model.onnx plus a .json sidecar describing the expected input.

    The graph takes preprocessed frames `x` (N,2,L), and `snr` (N,1) if the model uses it,
    and returns `logits`. Raises if ONNX Runtime and PyTorch disagree by more than `atol`.
    """
    import onnxruntime as ort

    out = out or run_dir / "model.onnx"
    pred = Predictor(run_dir, device="cpu")
    frames = np.random.default_rng(0).normal(size=(5, 2, 128)).astype(np.float32)
    x, snr = pred.inputs(frames, np.linspace(-10, 10, len(frames)))

    batch = torch.export.Dim("batch")
    names = ["x"] if snr is None else ["x", "snr"]
    args = (x,) if snr is None else (x, snr)
    shapes: dict[str, Any] = {n: {0: batch} for n in names}
    if snr is None:
        shapes["snr"] = None  # forward() has an optional snr argument
        args = (x, None)  # type: ignore[assignment]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        pred.model,
        args,
        str(out),
        input_names=names,
        output_names=["logits"],
        dynamic_shapes=shapes,
        dynamo=True,
        verbose=False,  # its progress emoji crash on Windows when output is redirected
        external_data=False,  # one self-contained file
    )

    # Check two batch sizes, neither special-cased by the export example.
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for n in (1, 3):
        feed = {"x": x[:n].numpy()}
        if snr is not None:
            feed["snr"] = snr[:n].numpy()
        got = session.run(["logits"], feed)[0]
        with torch.no_grad():
            want = pred.model(x[:n], None if snr is None else snr[:n]).numpy()
        gap = float(np.abs(got - want).max())
        if gap > atol:
            out.unlink()
            raise RuntimeError(f"ONNX output differs from PyTorch by {gap:.2e} (batch size {n})")

    save_json(
        {
            "model": pred.cfg.model.name,
            "classes": pred.classes,
            "normalizer": pred.cfg.data.normalizer,
            "representation": pred.representation,
            "snr_mode": pred.snr_mode,
        },
        out.with_suffix(".json"),
    )
    print(f"ONNX model verified -> {out}")
    return out

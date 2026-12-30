"""Learned blind SNR estimator: a small CNN that regresses SNR (dB) from one I/Q frame."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from sln.config import ExperimentConfig
from sln.data.rml import DeviceLoader, RMLArrays, RMLDataset, get_or_make_split, select
from sln.preprocessing import SNR_MIN_DB, SNR_RANGE_DB, unit_power
from sln.snr.estimators import m2m4_snr_db
from sln.utils import get_device, save_json, seed_everything


class SNRRegressor(nn.Module):
    """3 conv blocks -> global average pool -> MLP -> scalar SNR in [0, 1] (scaled dB)."""

    def __init__(self, ch: int = 32) -> None:
        super().__init__()

        def block(cin: int, cout: int, k: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(cin, cout, k, padding="same"), nn.BatchNorm1d(cout), nn.ReLU()
            )

        self.net = nn.Sequential(
            block(2, ch, 7),
            block(ch, ch, 5),
            nn.MaxPool1d(2),
            block(ch, 2 * ch, 3),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(2 * ch, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x).squeeze(-1)
        return out


def _prep(raw: np.ndarray) -> torch.Tensor:
    # Unit power: the net must read SNR from signal structure, not absolute amplitude.
    return torch.from_numpy(unit_power(raw))


def _to_db(scaled: np.ndarray) -> np.ndarray:
    return np.clip(scaled * SNR_RANGE_DB + SNR_MIN_DB, SNR_MIN_DB, SNR_MIN_DB + SNR_RANGE_DB)


class LearnedSNREstimator:
    """Callable estimator: raw (N,2,L) -> SNR dB (N,). Loads a trained checkpoint."""

    def __init__(self, ckpt: Path, device: str = "auto", batch_size: int = 4096) -> None:
        self.device = get_device(device)
        self.model = SNRRegressor().to(self.device).eval()
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
        self.batch_size = batch_size

    @torch.no_grad()
    def __call__(self, raw: np.ndarray) -> np.ndarray:
        x = _prep(raw)
        out = [
            self.model(x[i : i + self.batch_size].to(self.device)).cpu()
            for i in range(0, len(x), self.batch_size)
        ]
        return _to_db(torch.cat(out).numpy()).astype(np.float32)


def train_snr_regressor(
    cfg: ExperimentConfig, data: RMLArrays | None = None, epochs: int = 40, patience: int = 6
) -> Path:
    """Train on the shared train split, early-stop on val MAE. Returns the checkpoint path."""
    from sln.snr.factory import default_regressor_ckpt
    from sln.train import processed_path

    seed_everything(cfg.train.seed)
    device = get_device(cfg.train.device)
    d = cfg.data
    data = data if data is not None else RMLArrays.load(processed_path(cfg))
    split = get_or_make_split(
        data,
        Path(d.root) / "splits" / f"RML{d.name}_seed{d.split_seed}.npz",
        d.fractions,
        d.split_seed,
    )

    def ds(idx: np.ndarray) -> RMLDataset:
        # Same input as _prep(); the target is snr_in, the true SNR scaled to [0, 1].
        return RMLDataset(data, select(data, idx, d.subset), "unit_power", "iq", d.min_snr)

    bs = cfg.train.batch_size
    train_ds = ds(split.train)
    train_dl = DeviceLoader(
        train_ds, bs, device, shuffle=True, drop_last=len(train_ds) >= bs, seed=cfg.train.seed
    )
    val_dl = DeviceLoader(ds(split.val), bs * 4, device)

    model = SNRRegressor().to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    loss_fn = nn.SmoothL1Loss(beta=0.05)  # robust to the very noisy low-SNR frames

    ckpt = default_regressor_ckpt(cfg)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best, bad = float("inf"), 0
    for epoch in range(epochs):
        model.train()
        for b in train_dl:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(b["x"]), b["snr_in"].squeeze(1))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            err = torch.cat([(model(b["x"]) - b["snr_in"].squeeze(1)).abs() for b in val_dl])
        val_mae_db = float(err.mean()) * SNR_RANGE_DB
        print(f"[snr {epoch:2d}] val MAE {val_mae_db:.2f} dB")
        if val_mae_db < best:
            best, bad = val_mae_db, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                break
    print(f"Best val MAE {best:.2f} dB -> {ckpt}")
    return ckpt


def evaluate_snr_estimators(
    cfg: ExperimentConfig, data: RMLArrays | None = None, out_dir: Path = Path("reports/tables")
) -> pd.DataFrame:
    """MAE and bias (dB) per true SNR on the TEST split, for every available estimator."""
    from sln.snr.factory import default_regressor_ckpt
    from sln.train import processed_path

    d = cfg.data
    data = data if data is not None else RMLArrays.load(processed_path(cfg))
    split = get_or_make_split(
        data,
        Path(d.root) / "splits" / f"RML{d.name}_seed{d.split_seed}.npz",
        d.fractions,
        d.split_seed,
    )
    test_idx = select(data, split.test, d.subset, d.min_snr)
    raw, true = data.X[test_idx], data.snr[test_idx].astype(np.float32)

    estimators: dict[str, Any] = {"m2m4": m2m4_snr_db}
    ckpt = default_regressor_ckpt(cfg)
    if ckpt.exists():
        estimators["learned"] = LearnedSNREstimator(ckpt, device=cfg.train.device)

    rows = []
    for name, fn in estimators.items():
        t0 = time.time()
        est = fn(raw)
        sec = time.time() - t0
        for s in np.unique(true):
            e = est[true == s] - s
            rows.append(
                {
                    "estimator": name,
                    "snr_db": int(s),
                    "mae_db": float(np.abs(e).mean()),
                    "bias_db": float(e.mean()),
                }
            )
        rows.append(
            {
                "estimator": name,
                "snr_db": "all",
                "mae_db": float(np.abs(est - true).mean()),
                "bias_db": float((est - true).mean()),
                "us_per_frame": 1e6 * sec / len(raw),
            }
        )
    df = pd.DataFrame(rows)
    out = out_dir / f"snr_estimators_RML{d.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    save_json(df[df.snr_db == "all"].to_dict("records"), out.with_suffix(".json"))
    print(df[df.snr_db == "all"].to_string(index=False))
    return df

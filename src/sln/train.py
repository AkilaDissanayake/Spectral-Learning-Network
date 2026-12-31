"""Training loop: one config in, one run directory (checkpoint + metrics) out."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from sln.config import ExperimentConfig, to_dict
from sln.data.rml import Batch, DeviceLoader, RMLArrays, RMLDataset, get_or_make_split, select
from sln.metrics import summarize
from sln.models.base import AMCModel
from sln.models.registry import build_model, model_class
from sln.snr.factory import make_estimator
from sln.utils import device_label, get_device, save_json, seed_everything


@dataclass
class Loaders:
    train: Iterable[Batch]
    val: Iterable[Batch]
    test: Iterable[Batch]
    classes: list[str]


def processed_path(cfg: ExperimentConfig) -> Path:
    return Path(cfg.data.root) / "processed" / f"RML{cfg.data.name}.npz"


def make_loaders(cfg: ExperimentConfig, data: RMLArrays | None = None) -> Loaders:
    """Load data, reuse the shared split, build DataLoaders."""
    d = cfg.data
    data = data if data is not None else RMLArrays.load(processed_path(cfg))
    split_file = Path(d.root) / "splits" / f"RML{d.name}_seed{d.split_seed}.npz"
    split = get_or_make_split(data, split_file, d.fractions, d.split_seed)

    # 'auto' = whatever input the chosen model was designed for.
    rep = (
        model_class(cfg.model.name).representation
        if d.representation == "auto"
        else d.representation
    )

    # snr_mode=estimated -> dataset fills snr_in with a blind estimate instead of the label.
    est = make_estimator(cfg) if cfg.model.snr_mode == "estimated" else None

    def ds(idx: np.ndarray) -> RMLDataset:
        return RMLDataset(data, select(data, idx, d.subset), d.normalizer, rep, d.min_snr, est)

    t = cfg.train
    train_ds, val_ds, test_ds = ds(split.train), ds(split.val), ds(split.test)
    # Drop the ragged last batch, unless it is the only one.
    drop_last = len(train_ds) >= t.batch_size
    if t.device_cache:
        device = get_device(t.device)
        return Loaders(
            train=DeviceLoader(
                train_ds, t.batch_size, device, shuffle=True, drop_last=drop_last, seed=t.seed
            ),
            val=DeviceLoader(val_ds, t.batch_size * 4, device),
            test=DeviceLoader(test_ds, t.batch_size * 4, device),
            classes=data.classes,
        )

    pin = torch.cuda.is_available()
    kw: dict[str, Any] = {
        "num_workers": t.num_workers,
        "pin_memory": pin,
        "persistent_workers": t.num_workers > 0,
    }
    g = torch.Generator().manual_seed(t.seed)  # seeded shuffling
    return Loaders(
        train=DataLoader(
            train_ds, t.batch_size, shuffle=True, generator=g, drop_last=drop_last, **kw
        ),
        val=DataLoader(val_ds, t.batch_size * 4, **kw),
        test=DataLoader(test_ds, t.batch_size * 4, **kw),
        classes=data.classes,
    )


def _snr_input(
    batch: dict[str, torch.Tensor], mode: str, device: torch.device
) -> torch.Tensor | None:
    """Pick what the model sees as SNR."""
    if mode == "none":
        return None
    if mode in ("oracle", "estimated"):  # dataset already put the right value in snr_in
        return batch["snr_in"].to(device, non_blocking=True)
    raise ValueError(f"Unknown snr_mode '{mode}'")


@torch.no_grad()
def predict(
    model: AMCModel, loader: Iterable[Batch], snr_mode: str, device: torch.device
) -> dict[str, np.ndarray]:
    """Return logits, labels and true SNR (dB) for a whole loader."""
    model.eval()
    logits, ys, snrs = [], [], []
    for b in loader:
        x = b["x"].to(device, non_blocking=True)
        logits.append(model(x, _snr_input(b, snr_mode, device)).float().cpu())
        ys.append(b["y"].cpu())
        snrs.append(b["snr_db"].cpu())
    return {
        "logits": torch.cat(logits).numpy(),
        "y": torch.cat(ys).numpy(),
        "snr": torch.cat(snrs).numpy().astype(np.int16),
    }


def _make_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    t = cfg.train
    if t.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    if t.optimizer == "adam":  # used with the Keras-style explicit L2 of the SLN port
        return torch.optim.Adam(model.parameters(), lr=t.lr)
    raise ValueError(f"Unknown optimizer '{t.optimizer}'")


def train(cfg: ExperimentConfig, data: RMLArrays | None = None) -> dict[str, Any]:
    """Train, early-stop on `train.select_metric`, evaluate the best checkpoint on test."""
    if cfg.train.select_metric not in ("val_loss", "val_acc"):
        raise ValueError(f"Unknown select_metric '{cfg.train.select_metric}'")
    seed_everything(cfg.train.seed)
    device = get_device(cfg.train.device)
    print(f"Training {cfg.model.name} (seed {cfg.train.seed}) on {device_label(device)}")
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(to_dict(cfg), run_dir / "config.json")

    loaders = make_loaders(cfg, data)
    mode = cfg.model.snr_mode
    model = build_model(
        cfg.model.name, len(loaders.classes), use_snr=mode != "none", **cfg.model.kwargs
    ).to(device)

    opt = _make_optimizer(model, cfg)
    t = cfg.train
    sched: Any = None
    if t.scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=max(1, t.patience // 3)
        )
    elif t.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=t.label_smoothing)
    use_amp = t.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    writer = SummaryWriter(run_dir / "tb")

    best_score, best_epoch, bad_epochs = float("inf"), -1, 0
    ckpt = run_dir / "best.pt"
    history: list[dict[str, float]] = []
    t0 = time.time()

    for epoch in range(t.epochs):
        model.train()
        # Summed on the device: calling .item() per batch would stall the GPU every step.
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        tr_n = 0
        for b in loaders.train:
            x, y = b["x"].to(device, non_blocking=True), b["y"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(x, _snr_input(b, mode, device))
                loss = loss_fn(logits, y) + model.regularization_loss()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * len(y)
            correct += (logits.argmax(1) == y).sum()
            tr_n += len(y)

        # Validation: plain CE (no L2 term) so it compares across models.
        v = predict(model, loaders.val, mode, device)
        val_loss = float(
            nn.functional.cross_entropy(torch.from_numpy(v["logits"]), torch.from_numpy(v["y"]))
        )
        if not math.isfinite(val_loss):
            raise FloatingPointError(f"Validation loss is {val_loss} at epoch {epoch}")
        val_acc = float(np.mean(v["logits"].argmax(1) == v["y"]))
        row = {
            "epoch": epoch,
            "train_loss": loss_sum.item() / tr_n,
            "train_acc": correct.item() / tr_n,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": opt.param_groups[0]["lr"],
        }
        history.append(row)
        for k, val in row.items():
            if k != "epoch":
                writer.add_scalar(k, val, epoch)
        print(
            f"[{epoch:3d}] train {row['train_loss']:.4f}/{row['train_acc']:.3f}  val {val_loss:.4f}/{val_acc:.3f}"
        )

        if sched is not None:
            sched.step(val_loss) if t.scheduler == "plateau" else sched.step()

        score = val_loss if t.select_metric == "val_loss" else -val_acc  # lower is better
        if score < best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= t.patience:
                print(f"Early stop at epoch {epoch}; best was {best_epoch}")
                break
    writer.close()

    # Test on the best checkpoint only.
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    p = predict(model, loaders.test, mode, device)
    pred = p["logits"].argmax(1)
    np.savez_compressed(
        run_dir / "test_predictions.npz", pred=pred, logits=p["logits"], y=p["y"], snr=p["snr"]
    )  # kept for paired stats tests

    metrics = summarize(p["y"], pred, p["snr"], loaders.classes)
    metrics.update(
        best_epoch=best_epoch,
        # Both at the kept epoch.
        best_val_loss=history[best_epoch]["val_loss"],
        best_val_acc=history[best_epoch]["val_acc"],
        train_seconds=time.time() - t0,
        device=device_label(device),
        params=sum(q.numel() for q in model.parameters()),
    )
    save_json(metrics, run_dir / "metrics.json")
    save_json(history, run_dir / "history.json")
    print(
        f"TEST acc={metrics['acc_overall']:.4f}  mean-over-SNR={metrics['acc_mean_over_snr']:.4f}  -> {run_dir}"
    )
    return metrics

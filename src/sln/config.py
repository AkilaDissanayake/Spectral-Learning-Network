"""Experiment config: typed dataclasses loaded from YAML, with CLI overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    name: str = "2016.10a"  # 2016.10a | 2016.10b
    root: str = "data"  # raw/ and processed/ live under here
    normalizer: str = "unit_power"  # unit_power | zscore | none
    representation: str = "auto"  # auto (model default) | iq | amp_phase
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    split_seed: int = 0  # fixed: all models and seeds share ONE split
    min_snr: int | None = None  # None = full range; 1 reproduces the prototype (SNR > 0)
    subset: float = 1.0  # <1 for smoke tests only


@dataclass
class ModelConfig:
    name: str = "sln"
    snr_mode: str = "none"  # none | oracle | estimated
    snr_estimator: str = "m2m4"  # used when snr_mode=estimated: m2m4 | learned
    snr_estimator_ckpt: str | None = (
        None  # learned only; default runs/snr_regressor/<dataset>/best.pt
    )
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 256
    optimizer: str = "adamw"  # adamw | adam
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "plateau"  # plateau | cosine | none
    patience: int = 10  # early-stopping patience on select_metric
    select_metric: str = "val_loss"  # which epoch to keep: val_loss | val_acc
    label_smoothing: float = 0.0
    amp: bool = True  # mixed precision on CUDA
    device_cache: bool = True  # keep the dataset on the training device (fast)
    num_workers: int = 2  # only used when device_cache is false
    seed: int = 0
    device: str = "auto"


@dataclass
class ExperimentConfig:
    name: str = "default"
    out_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def run_dir(self) -> Path:
        """runs/<exp>/<dataset>/<model>-<snr_mode>/seed<k>"""
        tag = f"{self.model.name}-snr_{self.model.snr_mode}"
        if self.model.snr_mode == "estimated":
            tag += f"_{self.model.snr_estimator}"  # m2m4 and learned runs must not collide
        return Path(self.out_dir) / self.name / self.data.name / tag / f"seed{self.train.seed}"


def _build(cls: type, values: dict[str, Any]) -> Any:
    """Recursively build nested dataclasses from a dict. Unknown keys are errors."""
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(names)
    if unknown:
        raise KeyError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for k, v in values.items():
        sub = names[k].default_factory
        if dataclasses.is_dataclass(sub) and isinstance(v, dict):
            kwargs[k] = _build(sub, v)
        elif k == "fractions":
            kwargs[k] = tuple(v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def _apply_override(d: dict[str, Any], dotted: str) -> None:
    """Apply 'a.b.c=value' (value parsed as YAML, so 1e-3, true, null work)."""
    key, _, raw = dotted.partition("=")
    if not _:
        raise ValueError(f"Override must look like key=value, got '{dotted}'")
    *parents, leaf = key.strip().split(".")
    node = d
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(raw)


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None
) -> ExperimentConfig:
    """YAML file (optional) + 'key=value' overrides -> ExperimentConfig."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for o in overrides or []:
        _apply_override(raw, o)
    return from_dict(raw)


def from_dict(d: dict[str, Any]) -> ExperimentConfig:
    """Inverse of to_dict (also accepts partial dicts)."""
    cfg: ExperimentConfig = _build(ExperimentConfig, d)
    return cfg


def to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Plain dict for saving next to results."""
    return dataclasses.asdict(cfg)

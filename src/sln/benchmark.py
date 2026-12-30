"""Run a suite: many named configs x many seeds, resumable."""

from __future__ import annotations

import gc
import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml

from sln.config import ExperimentConfig, load_config, to_dict
from sln.data.rml import RMLArrays
from sln.utils import load_json


@dataclass
class Suite:
    name: str
    base: Path
    seeds: list[int]
    reference: str  # run label that every other run is compared with
    runs: dict[str, list[str]]  # label -> config overrides
    overrides: list[str] = field(default_factory=list)  # applied to every run

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> Suite:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        s = cls(
            name=raw["name"],
            base=path.parent / raw["base"],
            seeds=list(raw["seeds"]),
            reference=raw["reference"],
            runs=raw["runs"],
            overrides=overrides or [],
        )
        if s.reference not in s.runs:
            raise ValueError(f"reference '{s.reference}' is not one of the runs: {sorted(s.runs)}")
        return s

    def config(self, label: str, seed: int) -> ExperimentConfig:
        """Outputs go to runs/<suite>/<label>/..., so variants of one model never collide."""
        return load_config(
            self.base,
            [*self.runs[label], *self.overrides, f"name={self.name}/{label}", f"train.seed={seed}"],
        )


def is_done(cfg: ExperimentConfig) -> bool:
    """True if this exact config already produced metrics."""
    run = cfg.run_dir()
    if not (run / "metrics.json").exists() or not (run / "config.json").exists():
        return False
    return bool(load_json(run / "config.json") == json.loads(json.dumps(to_dict(cfg))))


def _run_one(cfg: ExperimentConfig, data: RMLArrays) -> None:
    from sln.classical import run_classical
    from sln.snr.factory import default_regressor_ckpt
    from sln.snr.learned import train_snr_regressor
    from sln.train import train

    # A stale metrics.json must not survive if this run is interrupted.
    (cfg.run_dir() / "metrics.json").unlink(missing_ok=True)
    if cfg.model.name == "cumulant_gbdt":
        run_classical(cfg, data)
        return
    m = cfg.model
    needs_regressor = m.snr_mode == "estimated" and m.snr_estimator == "learned"
    if needs_regressor and not m.snr_estimator_ckpt and not default_regressor_ckpt(cfg).exists():
        train_snr_regressor(cfg, data)
    train(cfg, data)


def run_suite(
    suite: Suite, only: list[str] | None = None, data: RMLArrays | None = None
) -> list[str]:
    """Run every unfinished (label, seed). Returns the failed ones; one failure does not stop the rest."""
    from sln.train import processed_path

    labels = only or list(suite.runs)
    if unknown := set(labels) - set(suite.runs):
        raise ValueError(f"Unknown runs {sorted(unknown)}. Options: {sorted(suite.runs)}")

    cache: dict[Path, RMLArrays] = {}
    failed: list[str] = []
    # Seeds on the outside: an interrupted suite still has complete seeds for all models.
    jobs = [(label, seed) for seed in suite.seeds for label in labels]
    for i, (label, seed) in enumerate(jobs, 1):
        cfg = suite.config(label, seed)
        tag = f"{label}/seed{seed}"
        if is_done(cfg):
            print(f"({i}/{len(jobs)}) {tag}: already done")
            continue
        print(f"({i}/{len(jobs)}) {tag}")
        try:
            if data is None and processed_path(cfg) not in cache:
                cache[processed_path(cfg)] = RMLArrays.load(processed_path(cfg))
            _run_one(cfg, data if data is not None else cache[processed_path(cfg)])
        except Exception:
            traceback.print_exc()
            failed.append(tag)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return failed

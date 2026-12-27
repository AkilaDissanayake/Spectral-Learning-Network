"""Command line: `sln download | convert | train | models`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def download(name: str = "2016.10a", root: Path = Path("data")) -> None:
    """Download + extract a RadioML dataset into <root>/raw."""
    from sln.data.download import download as dl

    dl(name, root / "raw")


@app.command()
def convert(name: str = "2016.10a", root: Path = Path("data")) -> None:
    """Convert the raw pickle to <root>/processed/RML<name>.npz."""
    from sln.data.convert import convert as cv
    from sln.data.download import DATASETS

    cv(root / "raw" / DATASETS[name]["pickle"], root / "processed" / f"RML{name}.npz")


@app.command()
def train(
    config: Annotated[Path | None, typer.Argument(help="Experiment YAML")] = None,
    set_: Annotated[list[str] | None, typer.Option("--set", "-s", help="Override, e.g. train.seed=3")] = None,
) -> None:
    """Train + evaluate one run."""
    from sln.config import load_config
    from sln.train import train as run

    run(load_config(config, set_))


@app.command()
def classical(
    config: Annotated[Path | None, typer.Argument(help="Experiment YAML")] = None,
    set_: Annotated[list[str] | None, typer.Option("--set", "-s")] = None,
) -> None:
    """Cumulants + gradient boosting baseline (model.name is set to 'cumulant_gbdt')."""
    from sln.classical import run_classical
    from sln.config import load_config

    run_classical(load_config(config, [*(set_ or []), "model.name=cumulant_gbdt"]))


@app.command("train-snr")
def train_snr(
    config: Annotated[Path | None, typer.Argument(help="Experiment YAML")] = None,
    set_: Annotated[list[str] | None, typer.Option("--set", "-s")] = None,
) -> None:
    """Train the learned SNR regressor on the shared train split."""
    from sln.config import load_config
    from sln.snr.learned import train_snr_regressor

    train_snr_regressor(load_config(config, set_))


@app.command("eval-snr")
def eval_snr(
    config: Annotated[Path | None, typer.Argument(help="Experiment YAML")] = None,
    set_: Annotated[list[str] | None, typer.Option("--set", "-s")] = None,
) -> None:
    """MAE / bias per SNR for M2M4 and the learned estimator -> reports/tables/."""
    from sln.config import load_config
    from sln.snr.learned import evaluate_snr_estimators

    evaluate_snr_estimators(load_config(config, set_))


@app.command()
def models() -> None:
    """List registered models."""
    from sln.models.registry import available

    print("\n".join(available()))


if __name__ == "__main__":
    app()

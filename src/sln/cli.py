"""Command line entry point. `sln --help` lists the commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def download(
    name: str = "2016.10a",
    root: Path = Path("data"),
    url: Annotated[str | None, typer.Option(help="Download link received from DeepSig")] = None,
) -> None:
    """Extract a RadioML archive in <root>/raw, fetching it first if --url is given."""
    from sln.data.download import download as dl

    dl(name, root / "raw", url)


@app.command()
def convert(name: str = "2016.10a", root: Path = Path("data")) -> None:
    """Convert the raw pickle to <root>/processed/RML<name>.npz."""
    from sln.data.convert import convert as cv
    from sln.data.download import DATASETS

    cv(root / "raw" / DATASETS[name]["pickle"], root / "processed" / f"RML{name}.npz")


@app.command()
def train(
    config: Annotated[Path | None, typer.Argument(help="Experiment YAML")] = None,
    set_: Annotated[
        list[str] | None, typer.Option("--set", "-s", help="Override, e.g. train.seed=3")
    ] = None,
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
def bench(
    suite: Annotated[Path, typer.Argument(help="Suite YAML, e.g. configs/suites/benchmark.yaml")],
    only: Annotated[list[str] | None, typer.Option("--only", help="Run just these labels")] = None,
    set_: Annotated[
        list[str] | None, typer.Option("--set", "-s", help="Override for every run")
    ] = None,
) -> None:
    """Run every model x seed of a suite. Finished runs are skipped, so it can be resumed."""
    from sln.benchmark import Suite, run_suite

    if failed := run_suite(Suite.load(suite, set_), only):
        print(f"FAILED: {', '.join(failed)}")
        raise typer.Exit(1)


@app.command()
def report(
    suite: Annotated[Path, typer.Argument(help="Suite YAML")],
    out: Path = Path("reports"),
    set_: Annotated[
        list[str] | None, typer.Option("--set", "-s", help="Same overrides as for bench")
    ] = None,
) -> None:
    """Tables, significance tests and figures for a finished suite."""
    from sln.benchmark import Suite
    from sln.report import make_report

    make_report(Suite.load(suite, set_), out)


@app.command()
def export(
    run_dir: Path,
    out: Annotated[Path | None, typer.Option(help="Default: <run_dir>/model.onnx")] = None,
) -> None:
    """Export a trained run to ONNX and verify it against PyTorch."""
    from sln.serving.export import export_onnx

    export_onnx(run_dir, out)


@app.command()
def serve(run_dir: Path, host: str = "127.0.0.1", port: int = 8000, device: str = "auto") -> None:
    """Serve a trained run over HTTP (docs at /docs)."""
    import uvicorn

    from sln.serving.api import create_app
    from sln.serving.predictor import Predictor

    uvicorn.run(create_app(Predictor(run_dir, device)), host=host, port=port)


@app.command()
def demo(run_dir: Path, port: int = 7860, device: str = "auto") -> None:
    """Local web demo for a trained run (needs `--extra demo`)."""
    from sln.serving.demo import create_demo
    from sln.serving.predictor import Predictor

    create_demo(Predictor(run_dir, device)).launch(server_name="127.0.0.1", server_port=port)


@app.command()
def gpu() -> None:
    """Show which device training will use."""
    import torch

    from sln.utils import device_label, get_device

    print(f"torch {torch.__version__}, device: {device_label(get_device())}")


@app.command()
def models() -> None:
    """List registered models."""
    from sln.models.registry import available

    print("\n".join(available()))


if __name__ == "__main__":
    app()

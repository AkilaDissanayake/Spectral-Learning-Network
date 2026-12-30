"""Turn finished suite runs into tables (CSV) and figures (PNG)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from sln.benchmark import Suite, is_done
from sln.stats import holm, mean_ci, welch
from sln.utils import load_json

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colorblind-checked order; colors follow a run's position in the suite, not its rank.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])


@dataclass
class RunResult:
    label: str
    metrics: list[dict[str, Any]]  # one per finished seed
    preds: list[dict[str, np.ndarray]]


def collect(suite: Suite) -> dict[str, RunResult]:
    """Load finished runs whose saved config still matches the suite."""
    out: dict[str, RunResult] = {}
    for label in suite.runs:
        res = RunResult(label, [], [])
        for seed in suite.seeds:
            cfg = suite.config(label, seed)
            if not is_done(cfg):
                print(f"missing: {label}/seed{seed}")
                continue
            res.metrics.append(load_json(cfg.run_dir() / "metrics.json"))
            with np.load(cfg.run_dir() / "test_predictions.npz") as z:
                res.preds.append({k: z[k] for k in ("pred", "y", "snr")})
        if res.metrics:
            out[label] = res
    return out


def summary_table(results: dict[str, RunResult]) -> pd.DataFrame:
    """One row per run, best first. *_ci95 is the half-width over seeds."""
    rows = []
    for label, r in results.items():
        row: dict[str, Any] = {"run": label, "seeds": len(r.metrics)}
        for key in ("acc_overall", "acc_snr_ge_0", "acc_peak", "macro_f1"):
            vals = [m[key] for m in r.metrics if m[key] is not None]
            if vals:
                row[key], row[f"{key}_ci95"] = mean_ci(vals)
        row["params"] = r.metrics[0]["params"]
        row["train_seconds"] = float(np.mean([m["train_seconds"] for m in r.metrics]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("acc_overall", ascending=False, ignore_index=True)


def comparison_table(results: dict[str, RunResult], reference: str) -> pd.DataFrame:
    """Overall accuracy of each run minus the reference, with Holm-corrected Welch tests."""
    if reference not in results:
        print(f"No finished runs for reference '{reference}'; skipping comparisons")
        return pd.DataFrame()
    ref = results[reference]
    rows = []
    for label, r in results.items():
        if label == reference:
            continue
        # Only comparable on the same test frames.
        if not np.array_equal(r.preds[0]["y"], ref.preds[0]["y"]):
            print(f"{label}: different test set than {reference}, not compared")
            continue
        a = [m["acc_overall"] for m in r.metrics]
        b = [m["acc_overall"] for m in ref.metrics]
        p, half = welch(a, b)
        rows.append(
            {
                "run": label,
                "reference": reference,
                "acc_diff": float(np.mean(a) - np.mean(b)),
                "diff_ci95": half,
                "p": p,
            }
        )
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p"].to_numpy())
    return df


def snr_table(results: dict[str, RunResult]) -> pd.DataFrame:
    """Seed-averaged accuracy: one row per SNR, one column per run."""
    cols = {
        label: pd.DataFrame([m["acc_by_snr"] for m in r.metrics]).mean()
        for label, r in results.items()
    }
    df = pd.DataFrame(cols)
    df.index = df.index.astype(int)
    return df.sort_index().rename_axis("snr_db")


def _style(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def _save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_acc_vs_snr(table: pd.DataFrame, order: list[str], path: Path) -> None:
    """The standard AMC curve. Markers repeat the identity, so color is never the only cue."""
    if len(order) > len(SERIES):
        print(f"More than {len(SERIES)} runs: skipping the SNR curves, see the CSV")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, label in enumerate(order):
        if label in table:
            ax.plot(
                table.index,
                100 * table[label],
                color=SERIES[i],
                marker=MARKERS[i],
                markersize=5,
                linewidth=2,
                label=label,
            )
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylim(0, 100)
    ax.set_xlabel("SNR (dB)", color=MUTED)
    ax.set_ylabel("Test accuracy (%)", color=MUTED)
    ax.set_title("Accuracy by SNR, mean over seeds", loc="left", color=INK)
    ax.legend(frameon=False, labelcolor=INK, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _save(fig, path)


def plot_ranking(summary: pd.DataFrame, path: Path) -> None:
    """Overall accuracy with 95% CI, best at the top."""
    df = summary.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(df) + 1.2))
    acc, ci = 100 * df["acc_overall"], 100 * df["acc_overall_ci95"].fillna(0.0)
    ax.errorbar(acc, range(len(df)), xerr=ci, fmt="o", color=SERIES[0], markersize=8, linewidth=2)
    for i, (a, c) in enumerate(zip(acc, ci, strict=True)):
        ax.annotate(
            f"{a:.1f}",
            (a + c, i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    ax.set_yticks(range(len(df)), df["run"])
    ax.margins(x=0.15, y=0.1)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Test accuracy over all SNRs (%), 95% CI over seeds", color=MUTED)
    _save(fig, path)


def plot_confusion(result: RunResult, path: Path, min_snr: int = 0) -> None:
    """Row-normalized confusion matrix, all seeds pooled, for SNR >= min_snr."""
    classes = result.metrics[0]["classes"]
    k = len(classes)
    cm = np.zeros((k, k))
    for p in result.preds:
        hi = p["snr"] >= min_snr
        np.add.at(cm, (p["y"][hi], p["pred"][hi]), 1)
    if cm.sum() == 0:
        return
    pct = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.6 * k + 2, 0.6 * k + 1.5))
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
    for i, j in zip(*np.nonzero(pct >= 1), strict=True):
        ax.text(
            j,
            i,
            f"{pct[i, j]:.0f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if pct[i, j] > 55 else INK,
        )
    ax.set_xticks(range(k), classes, rotation=45, ha="right")
    ax.set_yticks(range(k), classes)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted", color=MUTED)
    ax.set_ylabel("True", color=MUTED)
    ax.set_title(
        f"{result.label}: % of each true class, SNR >= {min_snr} dB", loc="left", color=INK
    )
    _save(fig, path)


def make_report(suite: Suite, out: Path = Path("reports")) -> pd.DataFrame:
    """Write every table and figure for a suite; returns the summary table."""
    results = collect(suite)
    if not results:
        raise RuntimeError(f"No finished runs for suite '{suite.name}'. Run `sln bench` first.")
    summary, by_snr = summary_table(results), snr_table(results)
    comparisons = comparison_table(results, suite.reference)

    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / f"{suite.name}_summary.csv", index=False)
    by_snr.to_csv(tables / f"{suite.name}_acc_by_snr.csv")
    if len(comparisons):
        comparisons.to_csv(tables / f"{suite.name}_vs_{suite.reference}.csv", index=False)

    plot_acc_vs_snr(by_snr, list(suite.runs), figures / f"{suite.name}_acc_vs_snr.png")
    plot_ranking(summary, figures / f"{suite.name}_ranking.png")
    for label in dict.fromkeys([str(summary["run"].iloc[0]), suite.reference]):
        if label in results:
            plot_confusion(results[label], figures / f"{suite.name}_confusion_{label}.png")

    print(summary.to_string(index=False))
    if len(comparisons):
        print(comparisons.to_string(index=False))
    print(f"-> {tables} and {figures}")
    return summary

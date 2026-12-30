"""Suite runner, statistics and report."""

from pathlib import Path

import numpy as np
import pytest

from sln.benchmark import Suite, is_done, run_suite
from sln.data.convert import dict_to_arrays
from sln.data.rml import RMLArrays
from sln.report import make_report
from sln.stats import holm, mean_ci, welch


def test_mean_ci_known_value() -> None:
    mean, half = mean_ci([1.0, 2.0, 3.0])
    assert mean == 2.0 and half == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)
    assert np.isnan(mean_ci([1.0])[1])


def test_welch_matches_scipy() -> None:
    from scipy import stats

    a, b = [0.61, 0.62, 0.60, 0.63], [0.55, 0.58, 0.54, 0.57]
    p, half = welch(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    ci = ref.confidence_interval()
    assert p == pytest.approx(ref.pvalue)
    assert half == pytest.approx((ci.high - ci.low) / 2)


def test_holm() -> None:
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, np.nan]), [0.03, 0.06, 0.06, np.nan])


@pytest.mark.parametrize("path", ["benchmark", "ablations"])
def test_shipped_suites_have_distinct_run_dirs(path: str) -> None:
    s = Suite.load(Path(f"configs/suites/{path}.yaml"))
    dirs = [s.config(label, seed).run_dir() for label in s.runs for seed in s.seeds]
    assert len(set(dirs)) == len(dirs)


def test_suite_runs_resumes_and_reports(tmp_path: Path, fake_dict: dict) -> None:
    s = Suite.load(
        Path("configs/suites/benchmark.yaml"),
        [
            f"out_dir={tmp_path / 'runs'}",
            f"data.root={tmp_path / 'data'}",
            "train.device=cpu",
            "train.epochs=1",
            "train.batch_size=16",
        ],
    )
    s.seeds = [0, 1]
    s.runs = {k: s.runs[k] for k in ("sln", "sln_v2", "cumulant_gbdt")}
    data = RMLArrays(*dict_to_arrays(fake_dict))
    assert run_suite(s, data=data) == []

    marker = s.config("sln", 0).run_dir() / "metrics.json"
    before = marker.stat().st_mtime_ns
    assert is_done(s.config("sln", 0)) and run_suite(s, data=data) == []
    assert marker.stat().st_mtime_ns == before  # skipped, not retrained

    summary = make_report(s, tmp_path / "reports")
    assert set(summary["run"]) == set(s.runs)
    for f in (
        "tables/benchmark_summary.csv",
        "tables/benchmark_vs_sln.csv",
        "figures/benchmark_acc_vs_snr.png",
    ):
        assert (tmp_path / "reports" / f).exists(), f

"""Tests that paths computed from `__file__` still find the repository after the `src/` split."""

import subprocess
import sys
from pathlib import Path

import pytest

from lib import experiment_jobs, run_experiments
from plots import pilot_width, plot_incremental, plot_size_scan, plot_weight_scan

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "root",
    [
        run_experiments.REPO_ROOT,
        experiment_jobs.DATA_ROOT.parent,
        pilot_width.REPO_ROOT,
        plot_incremental.REPO_ROOT,
        plot_size_scan.REPO_ROOT,
        plot_weight_scan.REPO_ROOT,
    ],
)
def test_computed_repo_root_contains_pyproject(root: Path) -> None:
    assert (root / "pyproject.toml").is_file()
    assert root == REPO


def test_launcher_script_runs_from_the_repo_root() -> None:
    """The launcher works as a script, so the editable install must expose `lib` to it."""
    result = subprocess.run(
        [sys.executable, "src/lib/run_experiments.py", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--goal" in result.stdout

"""Shared helpers of the reconstructed launch scripts: run a recorded command, or count its runs."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from lib.run_experiments import parse_command_line, plan_jobs

__all__ = ["REPO", "count_planned_runs", "launch"]

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "src" / "lib" / "run_experiments.py"


def launch(argv: Sequence[str]) -> int:
    """Runs the launcher with `argv` from the repository root, as the recorded command did.

    Every launch appends a permanent entry to `docs/lab-book.md` and writes into `results/`.
    """
    return subprocess.run([sys.executable, str(LAUNCHER), *argv], cwd=REPO, check=False).returncode


def count_planned_runs(argv: Sequence[str]) -> int:
    """The number of runs the launcher plans for `argv`, without training anything.

    Raises:
        ValueError: if the arguments name an incomplete scan.
    """
    configs, request, _ = parse_command_line(argv)
    return sum(len(seeds) for _, seeds in plan_jobs(configs, request))

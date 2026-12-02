"""Shared helpers of the reconstructed launch scripts: run a recorded command, or count its runs."""

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from lib.run_experiments import parse_command_line, plan_jobs

__all__ = ["REPO", "count_planned_runs", "launch", "launch_resumable", "load_state"]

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


def load_state(state_path: Path) -> dict[str, str]:
    """The launches a driver finished (key -> launch directory name); empty without a state file.

    The state is loaded with `SKIP_DONE=0` too, so that a rerun keeps the record of launches it
    does not redo; `launch_resumable` decides what to skip.
    """
    return json.loads(state_path.read_text()) if state_path.is_file() else {}


def launch_resumable(
    state: dict[str, str],
    state_path: Path,
    key: str,
    argv: Sequence[str],
    *,
    planned: int,
    extra: str = "cpu",
) -> Path:
    """Runs one launch via `uv run` unless `state` says it finished; returns its directory.

    A launch that exits with a nonzero code stops the driver, unless all `planned` run files exist.
    The run files are the record, so the driver then prints a note that the failure came after training, probably from MLflow or the lab book, and goes on.
    Finished launches go into `state` and `state_path`, so an interrupted driver resumes; `SKIP_DONE=0` redoes launches instead of skipping them.
    A pause of 61 s follows, because two launches in one minute on one commit are refused.
    Run one driver at a time: a second launch in `results/` would be mistaken for this one's directory, and both would compete for the cores.

    Raises:
        SystemExit: if the launch failed without all run files, or did not make exactly one
            new launch directory.
    """
    results = REPO / "results"
    skip_done = os.environ.get("SKIP_DONE", "1") == "1"
    if skip_done and key in state and (results / state[key]).is_dir():
        print(f"[{key}] already done: {state[key]}", flush=True)
        return results / state[key]
    before = _list_launch_dirs(results)
    command = ["uv", "run", "--extra", extra, "python", str(LAUNCHER), *argv]
    print(f"[{key}] launching", flush=True)
    completed = subprocess.run(command, cwd=REPO, check=False)
    new_dirs = sorted(_list_launch_dirs(results) - before)
    if len(new_dirs) != 1:
        raise SystemExit(
            f"[{key}] exit code {completed.returncode} and {len(new_dirs)} new launch "
            "directories, expected 1; see the output."
        )
    (new,) = new_dirs
    finished = len(list((results / new).glob("*.h5")))
    if finished != planned:
        raise SystemExit(
            f"[{key}] exit code {completed.returncode} and {finished} of {planned} run files; "
            "see the output."
        )
    if completed.returncode != 0:
        print(
            f"[{key}] exit code {completed.returncode} with all {planned} run files written; "
            "the failure came after training, probably MLflow or the lab book (see the output above).",
            flush=True,
        )
    state[key] = new
    state_path.write_text(json.dumps(state, indent=2))
    time.sleep(61)
    return results / new


def _list_launch_dirs(results: Path) -> set[str]:
    """Names of the launch directories in `results`, which also holds loose JSON files."""
    return {p.name for p in results.iterdir() if p.is_dir()} if results.is_dir() else set()

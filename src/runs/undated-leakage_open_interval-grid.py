"""Runs the leakage search on the open interval (0, 1) at one or several widths, in order.

This is the new-grid driver that replaces the frozen 2026-11-24 script.
It has no lab-book date or entry yet, because nobody has launched it.
Per width it has 6 launches, 1 grid launch of 5 decays and 5 bisection launches of one decay each, every launch with 5 seeds, so it plans 25 + 5 x 5 = 50 runs per width (counted by construction in `tests/test_runs_scripts.py`).
The 2026-11-24 script `2026-11-24-single_class_learning-all_launches.py` stays as it was, with its grid, `best_neighbour_pair` and `keep_half` frozen inside it.
The main-comparison launches of the first version of this driver are gone: they belong to no goal of the robustness check, and half of them used the single-class protocol.

The grid is `utils.leakage_search.GRID`, geometrically spaced in memory length `1 / (1 - decay)` from 2 to 100 samples, and it excludes decay 0, decay 1, and memories shorter than 2 samples.
The bisection takes midpoints in log memory length (`get_midpoint`).
Every command passes `--examples-per-epoch 6000` explicitly, the fixed epoch length of new launches, so the epoch rule never depends on a default.
The training protocol is `cumulative`, and MLflow is on.

Launches (per width):
  1. leakage grid       leaky ai2, relu_sigmoid, cumulative, decays in `GRID`
  2. leakage bisection  5 launches, one decay each, inside the best-neighbour pair

Every launch goes through `src/lib/run_experiments.py`, so each gets its own lab-book entry.
The seeds are the five of the 17 Nov launches, shared by every launch.
Progress is kept in `results/pipeline_state_open_interval.json` (gitignored), under keys that carry the width: rerunning skips launches that finished, so an interrupted run resumes.
A launch that exits with a nonzero code stops the script, unless every planned run file exists: the run files are the record, so the script then notes the failure, probably MLflow or the lab book, and goes on.
The search summary of each width is written to `results/leakage_search_open_interval_w{width}.json`.

Run one driver at a time, since each launch uses all cores and the drivers share the `results/` directory.

Usage, from the repository root on a clean git tree (the lab book is exempt):

    uv run --extra cpu python src/runs/undated-leakage_open_interval-grid.py 7 8 9 10 11 12
    WORKERS=16 SKIP_DONE=1 ...                                         # WORKERS defaults to the number of cores

Without width arguments the script scans the `DEFAULT_WIDTHS`.
"""

import argparse
import json
import math
import os
import statistics
from collections.abc import Sequence
from pathlib import Path

from lib.run_store import list_runs
from runs.recorded import launch_resumable, load_state
from utils.leakage_search import GRID, best_neighbour_pair, get_midpoint, keep_half

__all__ = ["main"]

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
STATE = RESULTS / "pipeline_state_open_interval.json"
EXTRA = os.environ.get("UV_EXTRA", "cpu")
WORKERS = os.environ.get("WORKERS", str(os.cpu_count()))
SEEDS = ("972702667", "713491465", "1550456259", "1028926849", "1495001594")
DEFAULT_WIDTHS = (7, 8, 9, 10, 11, 12)
BISECTION_STEPS = 5
EXAMPLES_PER_EPOCH = "6000"
CODE_CHANGES = (
    "Leakage search on the open interval (0, 1) with a grid geometrically spaced in memory length, "
    "midpoints in log memory length, fixed-length epochs (--examples-per-epoch 6000), and the driver "
    "src/runs/undated-leakage_open_interval-grid.py, run at one width per search; final model "
    "parameters are stored in every run file (params/*)."
)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the search at every width given on the command line, one width after the other."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("widths", nargs="*", type=int, default=list(DEFAULT_WIDTHS))
    state = load_state(STATE)
    for width in parser.parse_args(argv).widths:
        _search_width(state, width)
    print("All launches finished.", flush=True)
    return 0


def get_state_key(step: str, width: int) -> str:
    """The key of a launch in the pipeline state; it carries the width so widths never collide."""
    return f"{step}_w{width}"


def get_summary_path(width: int) -> Path:
    """Where the search summary of `width` is written."""
    return RESULTS / f"leakage_search_open_interval_w{width}.json"


def _search_width(state: dict[str, str], width: int) -> None:
    grid_dir = _launch(
        state,
        get_state_key("grid", width),
        [
            "--width",
            str(width),
            "--models",
            "leaky",
            "--leaky-decays",
            *[str(d) for d in GRID],
        ],
        planned=len(GRID) * len(SEEDS),
        goal=(
            f"Leakage search at W={width}, step 1: accuracy of the leaky-integrate ai2 network "
            "over a decay grid, to find the best-neighbour pair for bisection."
        ),
        method=(
            f"Leaky ai2, relu_sigmoid, decay in {list(GRID)} (geometrically spaced in memory length, "
            f"strictly inside (0, 1)), W={width}, four equal hidden layers, mixed 20-class "
            "dataset, cumulative protocol, 5 epochs per stage, 6000 examples per epoch, 5 seeds."
        ),
    )
    results = _accuracies(grid_dir)
    means = {decay: statistics.fmean(v) for decay, v in results.items()}
    lo, hi = best_neighbour_pair(GRID, means)
    print(f"W={width}: best-neighbour pair: {lo}, {hi}", flush=True)

    for step in range(1, BISECTION_STEPS + 1):
        mid = get_midpoint(lo, hi)
        step_dir = _launch(
            state,
            get_state_key(f"bisect{step}", width),
            ["--width", str(width), "--models", "leaky", "--leaky-decays", repr(mid)],
            planned=len(SEEDS),
            goal=(
                f"Leakage search at W={width}, bisection step {step} of {BISECTION_STEPS}: "
                f"accuracy at the midpoint in log memory length, decay {mid:.6f}, of [{lo}, {hi}]."
            ),
            method=(
                f"Leaky ai2, relu_sigmoid, decay {mid:.6f}, W={width}, mixed 20-class "
                "dataset, cumulative protocol, 5 epochs per stage, 6000 examples per epoch, "
                "5 seeds."
            ),
        )
        step_results = _accuracies(step_dir)
        (decay,) = step_results
        results[decay] = step_results[decay]
        means[decay] = statistics.fmean(step_results[decay])
        lo, hi = keep_half(lo, hi, mid, means)
        print(
            f"W={width} step {step}: decay {mid:.6f} -> mean {means[decay]:.4f}; keep [{lo}, {hi}]"
        )

    best = max(means, key=lambda d: means[d])
    _write_summary(get_summary_path(width), results, best)
    print(f"W={width}: best decay {best} (mean {means[best]:.4f})", flush=True)


def _launch(
    state: dict[str, str], key: str, extra: list[str], *, planned: int, goal: str, method: str
) -> Path:
    """Runs one launch of the search unless `state` says it finished; returns its directory."""
    argv = [
        "--scan",
        "incremental",
        "--schemes",
        "relu_sigmoid",
        "--dataset",
        "mixed",
        "--initial-classes",
        "1",
        "--classes-per-stage",
        "1",
        "--protocol",
        "cumulative",
        "--num-seeds",
        str(len(SEEDS)),
        "--seeds",
        *SEEDS,
        "--epochs-per-stage",
        "5",
        "--examples-per-epoch",
        EXAMPLES_PER_EPOCH,
        "--split-seeds",
        "--workers",
        WORKERS,
        *extra,
        "--goal",
        goal,
        "--method",
        method,
        "--code-changes",
        CODE_CHANGES,
    ]
    return launch_resumable(state, STATE, key, argv, planned=planned, extra=EXTRA)


def _accuracies(launch_dir: Path) -> dict[float, list[float]]:
    """Final average accuracy per seed (in seed order), by leaky decay."""
    by_decay: dict[float, dict[int, float]] = {}
    for run in list_runs(launch_dir):
        config = run.meta["config"]
        if config["layer_kind"] != "leaky":
            continue
        by_decay.setdefault(config["decay"], {})[config["seed"]] = run.meta["metrics"][
            "final_avg_accuracy"
        ]
    for decay, seeds in by_decay.items():
        if len(seeds) != len(SEEDS):
            raise SystemExit(
                f"Decay {decay}: {len(seeds)} seeds in {launch_dir}, not {len(SEEDS)}."
            )
    return {d: [s[k] for k in sorted(s)] for d, s in by_decay.items()}


def _write_summary(path: Path, results: dict[float, list[float]], best: float) -> None:
    path.write_text(
        json.dumps(
            {
                "best_decay": best,
                "evaluated": {
                    str(d): {
                        "mean": statistics.fmean(v),
                        "std": statistics.stdev(v),
                        "per_seed": v,
                    }
                    for d, v in sorted(results.items())
                },
            },
            indent=2,
        )
    )
    assert all(math.isfinite(statistics.fmean(v)) for v in results.values())


if __name__ == "__main__":
    raise SystemExit(main())

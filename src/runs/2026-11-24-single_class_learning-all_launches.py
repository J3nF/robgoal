"""Runs the 14 launches of the single-class / activity-rate study, in order, on any machine.

This one script covers 14 lab-book entries: `2026-11-24-18-21_e0da58e` (grid), the five bisection
entries and the eight main-comparison entries, up to `2026-11-24-21-51_e0da58e`.
The entry `2026-11-24-18-18_e0da58e` has no results folder and looks like an aborted grid launch
that `18-21` redid, so no script exists for it.
The script was recorded at commit e0da58e and moved here from `scripts/run_all_launches.py`.
The lab-book `Command` blocks of these entries name `src/run_experiments.py`, which is now
`src/lib/run_experiments.py`.
Exact reproduction needs the e0da58e checkout, because the script calls today's code.

The grid, `best_neighbour_pair` and `keep_half` below are frozen copies of the 2026-11-24
versions, so the script keeps reproducing those launches after `utils/leakage_search.py` moved to
the open interval.
It pins `--examples-per-epoch full_pass`, the epoch rule of those launches.

Usage, from the repository root on a clean git tree (the lab book is exempt):

    uv run --extra cpu python src/runs/2026-11-24-single_class_learning-all_launches.py
    WORKERS=12 SKIP_DONE=1 ...                                         # defaults shown

Launches (1 + 5 + 8 = 14):
  1. leakage grid       leaky ai2, relu_sigmoid, W=12, cumulative, decays in `GRID`
  2. leakage bisection  5 launches, one decay each, inside the best-neighbour pair
  3. main comparison    W in {2, 4, 8, 12} x protocol {cumulative, single_class}: unrolled ai2, leaky
                        ai2 (best decay), FCNN control and CNN control, relu_sigmoid only

Every launch goes through `src/lib/run_experiments.py`, so each gets its own lab-book entry. The
seeds are the five of the 17 Nov launches, shared by every launch. Progress is kept in
`results/pipeline_state.json` (gitignored): rerunning skips launches that finished, so an interrupted
run resumes. A launch that fails (exit code != 0) stops the script; its partial directory is kept
and the launch is redone on the next run. The search summary is written to
`results/leakage_search.json`.
"""

import json
import math
import os
import statistics
import subprocess
import time
from itertools import pairwise
from pathlib import Path

from lib.run_store import list_runs

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
STATE = RESULTS / "pipeline_state.json"
SUMMARY = RESULTS / "leakage_search.json"
EXTRA = os.environ.get("UV_EXTRA", "cpu")
WORKERS = os.environ.get("WORKERS", "12")
SEEDS = ("972702667", "713491465", "1550456259", "1028926849", "1495001594")
WIDTHS = (2, 4, 8, 12)
SEARCH_WIDTH = 12
BISECTION_STEPS = 5
# Frozen 2026-11-24 grid: 0.99 stood in for 1, because `LeakyLayer` requires decay < 1.
GRID = (0.0, 0.25, 0.5, 0.75, 0.99)
CODE_CHANGES = (
    "Single-class protocol (--protocol single_class), per-neuron activity-rate recording "
    "(activity/* arrays) for all four model types, --models/--schemes/--seeds on the incremental "
    "scan, and the leakage-search driver scripts/run_all_launches.py."
)


def main() -> int:
    state = _load_state()
    grid_dir = _launch(
        state,
        "grid",
        [
            "--width",
            str(SEARCH_WIDTH),
            "--models",
            "leaky",
            "--leaky-decays",
            *[str(d) for d in GRID],
        ],
        goal=(
            "Leakage search, step 1: accuracy of the leaky-integrate ai2 network over a decay grid, "
            "to find the best-neighbour pair for bisection."
        ),
        method=(
            f"Leaky ai2, relu_sigmoid, decay in {list(GRID)} (0.99 stands in for 1, which the layer "
            f"forbids), W={SEARCH_WIDTH}, four equal hidden layers, mixed 20-class dataset, "
            "cumulative protocol, 5 epochs per stage, 5 seeds."
        ),
    )
    results = _accuracies(grid_dir)
    means = {decay: statistics.fmean(v) for decay, v in results.items()}
    lo, hi = best_neighbour_pair(GRID, means)
    print(f"Best-neighbour pair: {lo}, {hi}", flush=True)

    for step in range(1, BISECTION_STEPS + 1):
        mid = (lo + hi) / 2
        step_dir = _launch(
            state,
            f"bisect{step}",
            ["--width", str(SEARCH_WIDTH), "--models", "leaky", "--leaky-decays", repr(mid)],
            goal=(
                f"Leakage search, bisection step {step} of {BISECTION_STEPS}: accuracy at the "
                f"midpoint {mid:.6f} of [{lo}, {hi}]."
            ),
            method=(
                f"Leaky ai2, relu_sigmoid, decay {mid:.6f}, W={SEARCH_WIDTH}, mixed 20-class "
                "dataset, cumulative protocol, 5 epochs per stage, 5 seeds."
            ),
        )
        step_results = _accuracies(step_dir)
        (decay,) = step_results
        results[decay] = step_results[decay]
        means[decay] = statistics.fmean(step_results[decay])
        lo, hi = keep_half(lo, hi, mid, means)
        print(f"Step {step}: decay {mid:.6f} -> mean {means[decay]:.4f}; keep [{lo}, {hi}]")

    best = max(means, key=lambda d: means[d])
    _write_summary(results, best)
    print(f"Best decay: {best} (mean {means[best]:.4f})", flush=True)

    for protocol in ("cumulative", "single_class"):
        for width in WIDTHS:
            _launch(
                state,
                f"main_{protocol}_w{width}",
                [
                    "--width",
                    str(width),
                    "--leaky-decays",
                    repr(best),
                    "--protocol",
                    protocol,
                ],
                goal=(
                    f"Main comparison, {protocol} protocol, W={width}: final accuracy and "
                    "per-neuron activity rates of the unrolled ai2, leaky ai2, FCNN and CNN."
                ),
                method=(
                    f"Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay {best:.6f}, tuned at "
                    f"W={SEARCH_WIDTH} only), FCNN control and CNN control with matched channels, "
                    f"relu_sigmoid, four hidden layers of width {width}, mixed 20-class dataset, "
                    f"1 initial class and 1 class per stage, {protocol}, 5 epochs per stage, "
                    "5 seeds."
                ),
            )
    print("All launches finished.", flush=True)
    return 0


def _launch(state: dict[str, str], key: str, extra: list[str], goal: str, method: str) -> Path:
    """Runs one launch unless `state` says it finished; returns its results directory."""
    if key in state and (RESULTS / state[key]).is_dir():
        print(f"[{key}] already done: {state[key]}", flush=True)
        return RESULTS / state[key]
    before = {p.name for p in RESULTS.iterdir()} if RESULTS.is_dir() else set()
    command = [
        "uv",
        "run",
        "--extra",
        EXTRA,
        "python",
        "src/lib/run_experiments.py",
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
        "--num-seeds",
        str(len(SEEDS)),
        "--seeds",
        *SEEDS,
        "--epochs-per-stage",
        "5",
        "--examples-per-epoch",
        "full_pass",
        "--split-seeds",
        "--workers",
        WORKERS,
        "--no-mlflow",
        *extra,
        "--goal",
        goal,
        "--method",
        method,
        "--code-changes",
        CODE_CHANGES,
    ]
    print(f"[{key}] launching", flush=True)
    completed = subprocess.run(command, cwd=REPO, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"[{key}] failed with exit code {completed.returncode}; see the output.")
    (new,) = sorted({p.name for p in RESULTS.iterdir()} - before - {STATE.name, SUMMARY.name})
    state[key] = new
    STATE.write_text(json.dumps(state, indent=2))
    # Two launches in the same minute on the same commit are refused.
    time.sleep(61)
    return RESULTS / new


def _load_state() -> dict[str, str]:
    if os.environ.get("SKIP_DONE", "1") == "1" and STATE.is_file():
        return json.loads(STATE.read_text())
    return {}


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


def _write_summary(results: dict[float, list[float]], best: float) -> None:
    SUMMARY.write_text(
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


def best_neighbour_pair(grid: tuple[float, ...], means: dict[float, float]) -> tuple[float, float]:
    """The adjacent grid values with the highest summed mean accuracy (the first on ties).

    Frozen copy of the 2026-11-24 `leakage_search.best_neighbour_pair`.
    """
    sums = [means[lo] + means[hi] for lo, hi in pairwise(grid)]
    index = sums.index(max(sums))
    return grid[index], grid[index + 1]


def keep_half(lo: float, hi: float, mid: float, means: dict[float, float]) -> tuple[float, float]:
    """The sub-interval of `(lo, hi)` whose endpoints have the higher summed mean accuracy.

    Frozen copy of the 2026-11-24 `leakage_search.keep_half`; on a tie it keeps the lower half.
    """
    if means[lo] + means[mid] >= means[mid] + means[hi]:
        return lo, mid
    return mid, hi


if __name__ == "__main__":
    raise SystemExit(main())

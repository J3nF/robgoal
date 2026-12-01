"""Reconstruction of lab-book entry `2026-11-17-15-29_f7ca382`.

This script is a reconstruction from the recorded text of the entry; it was never the script that started the launch, and nobody has executed it.
Recorded commit: f7ca382fb86dfb107a4112b022f7485fbfc9473d (branch detached).
Exact reproduction needs that checkout, because the script calls today's code.
The recorded command named `src/run_experiments.py`, which is now `src/lib/run_experiments.py`.

The seeds are reproducible: the five seeds of the stored run files are [269216492, 704349365, 1629062670, 1944670419, 2095342570], shared by all configs, and `--seeds` below pins them in place of `--num-seeds` drawing fresh ones.
The script pins `--examples-per-epoch full_pass`, the epoch rule of the recorded launch, which did not have the option.
The recorded command had `--num-seeds 5` and no `--seeds`.

Scan: incremental, dataset mixed, planned runs 35.

Goal: Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN controls, mixed, width 12.

Method: Coarse: 1 epoch per stage (exhaustive uses 5), 25 percent of every stage training set (exhaustive uses all), mixed, 1 initial class and 1 class per stage in a random order per seed (20 stages), width 12 from the size pilot (four equal hidden layers), 7 configs (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 random seeds shared by all configs, every seed its own job.

Code changes: Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed shuffled mixed test order.
"""

from runs.recorded import launch

__all__ = ["ARGV", "PLANNED_RUNS", "main"]

PLANNED_RUNS = 35  # the entry's "Planned runs"
GOAL = (
    "Coarse run, Steps 2-6: heatmaps, newest-class curves and per-layer inhibition of "
    "unrolled ai2_gate (T=5, weight 1) and leaky inhibition (lambda 0.9) against FCNN and CNN"
    " controls, mixed, width 12."
)
METHOD = (
    "Coarse: 1 epoch per stage (exhaustive uses 5), 25 percent of every stage training set "
    "(exhaustive uses all), mixed, 1 initial class and 1 class per stage in a random order "
    "per seed (20 stages), width 12 from the size pilot (four equal hidden layers), 7 configs"
    " (CNN control with matched channels, 2 FCNN controls, 2 unrolled ai2_gate, 2 leaky), 5 "
    "random seeds shared by all configs, every seed its own job."
)
CODE_CHANGES = (
    "Launched from a detached worktree at the commit recorded here. New: LeakyLayer, mixed "
    "dataset, per-layer inhibition arrays, incremental scan, shared seeds per launch, fixed "
    "shuffled mixed test order."
)
ARGV = [
    "--scan",
    "incremental",
    "--width",
    "12",
    "--leaky-decays",
    "0.9",
    "--dataset",
    "mixed",
    "--initial-classes",
    "1",
    "--classes-per-stage",
    "1",
    "--num-seeds",
    "5",
    "--epochs-per-stage",
    "1",
    "--split-seeds",
    "--workers",
    "12",
    "--train-fraction",
    "0.25",
    "--examples-per-epoch",
    "full_pass",
    "--seeds",
    "269216492",
    "704349365",
    "1629062670",
    "1944670419",
    "2095342570",
    "--goal",
    GOAL,
    "--method",
    METHOD,
    "--code-changes",
    CODE_CHANGES,
]


def main() -> int:
    """Starts the launch; the check against `PLANNED_RUNS` is `count_planned_runs(ARGV)`."""
    return launch(ARGV)


if __name__ == "__main__":
    raise SystemExit(main())

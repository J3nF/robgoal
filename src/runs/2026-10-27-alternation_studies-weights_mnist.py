"""Reconstruction of lab-book entry `2026-10-27-03-54_5254e48`.

This script is a reconstruction from the recorded text of the entry; it was never the script that started the launch, and nobody has executed it.
Recorded commit: 5254e48232edb837264cc58e70339efb724a1e51 (branch alternation-studies).
Exact reproduction needs that checkout, because the script calls today's code.
The recorded command named `src/run_experiments.py`, which is now `src/lib/run_experiments.py`.

The seeds are not reproducible: the entry records only "5 random seeds per config", no results folder of this launch exists in the repository checkout, and the launcher draws fresh seeds.
The script pins `--examples-per-epoch full_pass`, the epoch rule of the recorded launch, which did not have the option.
The recorded command had no `--seeds`.

Scan: weights, dataset mnist, planned runs 140.

Goal: Check whether ai2 inhibition and output switch each other on and off across unroll steps (Q1), and whether activity or input-dependent signal shrinks with depth because of ai2 versus the w=0 control (Q2).

Method: 28 configs (2 variants x 2 schemes x 7 ai2_weight values), T=5, four hidden layers of width 32, 5 epochs per stage, 1 initial class and 1 class per stage, 5 random seeds, MNIST.

Code changes: ai2_weight in AutapticLayer/FCNN_AI2/RunConfig, per-epoch accuracy array (epoch, digit), unroll trace arrays stored per run, --scan weights, weight-scan plotting.
"""

from runs.recorded import launch

__all__ = ["ARGV", "PLANNED_RUNS", "main"]

PLANNED_RUNS = 140  # the entry's "Planned runs"
GOAL = (
    "Check whether ai2 inhibition and output switch each other on and off across unroll steps"
    " (Q1), and whether activity or input-dependent signal shrinks with depth because of ai2 "
    "versus the w=0 control (Q2)."
)
METHOD = (
    "28 configs (2 variants x 2 schemes x 7 ai2_weight values), T=5, four hidden layers of "
    "width 32, 5 epochs per stage, 1 initial class and 1 class per stage, 5 random seeds, "
    "MNIST."
)
CODE_CHANGES = (
    "ai2_weight in AutapticLayer/FCNN_AI2/RunConfig, per-epoch accuracy array (epoch, digit),"
    " unroll trace arrays stored per run, --scan weights, weight-scan plotting."
)
ARGV = [
    "--scan",
    "weights",
    "--dataset",
    "mnist",
    "--initial-classes",
    "1",
    "--classes-per-stage",
    "1",
    "--num-seeds",
    "5",
    "--workers",
    "12",
    "--no-mlflow",
    "--examples-per-epoch",
    "full_pass",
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

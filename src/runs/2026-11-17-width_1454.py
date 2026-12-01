"""Reconstruction of lab-book entry `2026-11-17-14-54_02ca940`.

This script is a reconstruction from the recorded text of the entry; it was never the script that started the launch, and nobody has executed it.
Recorded commit: 02ca94006525d58b72ed78f1261f2fea2ca22eb6 (branch detached).
Exact reproduction needs that checkout, because the script calls today's code.
The recorded command named `src/run_experiments.py`, which is now `src/lib/run_experiments.py`.

The seeds are not reproducible with today's launcher: the stored run files (105 files carry 105 distinct seeds) show that this launch drew a separate set of seeds per config, while `plan_jobs` now draws one set shared by all configs, so `--seeds` cannot reproduce them.
The script pins `--examples-per-epoch full_pass`, the epoch rule of the recorded launch, which did not have the option.
The recorded command had no `--seeds`.

Scan: width, dataset mnist, planned runs 105.

Goal: Step 1 size pilot (coarse: 1 epoch per stage), relaunch of an aborted launch: find the FCNN width W where catastrophic interference is neither present everywhere nor absent everywhere, using FCNN controls (T=1, both schemes) and matched CNN controls.

Method: 7 widths (2, 4, 8, 16, 32, 64, 128), four equal hidden layers, 2 FCNN controls + 1 CNN control with matched channels per width, MNIST, 1 initial class and 1 class per stage, 1 epoch per stage (coarse), 5 random seeds, every seed its own job. Launched from a detached worktree (/home/vscode/runner) so development edits cannot dirty the launched tree.

Code changes: Same code as the aborted launch 2026-11-17-14-47_6996f49 (plus analysis and plotting modules that the pilot does not run): LeakyLayer, mixed dataset helpers, per-layer inhibition recording, --scan width/incremental, --split-seeds, --epochs-per-stage, --train-fraction, num_classes in models.
"""

from runs.recorded import launch

__all__ = ["ARGV", "PLANNED_RUNS", "main"]

PLANNED_RUNS = 105  # the entry's "Planned runs"
GOAL = (
    "Step 1 size pilot (coarse: 1 epoch per stage), relaunch of an aborted launch: find the "
    "FCNN width W where catastrophic interference is neither present everywhere nor absent "
    "everywhere, using FCNN controls (T=1, both schemes) and matched CNN controls."
)
METHOD = (
    "7 widths (2, 4, 8, 16, 32, 64, 128), four equal hidden layers, 2 FCNN controls + 1 CNN "
    "control with matched channels per width, MNIST, 1 initial class and 1 class per stage, 1"
    " epoch per stage (coarse), 5 random seeds, every seed its own job. Launched from a "
    "detached worktree (/home/vscode/runner) so development edits cannot dirty the launched "
    "tree."
)
CODE_CHANGES = (
    "Same code as the aborted launch 2026-11-17-14-47_6996f49 (plus analysis and plotting "
    "modules that the pilot does not run): LeakyLayer, mixed dataset helpers, per-layer "
    "inhibition recording, --scan width/incremental, --split-seeds, --epochs-per-stage, "
    "--train-fraction, num_classes in models."
)
ARGV = [
    "--scan",
    "width",
    "--widths",
    "2",
    "4",
    "8",
    "16",
    "32",
    "64",
    "128",
    "--dataset",
    "mnist",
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

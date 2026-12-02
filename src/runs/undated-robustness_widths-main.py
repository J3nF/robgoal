"""Runs the main comparison of the robustness check at widths 4 to 12, one launch per width.

It has no lab-book date or entry yet, because nobody has launched it.
Per width it launches the FCNN control, the unrolled ai2 network (T=5, weight 1) and the leaky ai2 network (decay 0.99) with 10 seeds each, so it plans 3 x 10 = 30 runs per width and 270 runs in total (counted by construction in `tests/test_runs_scripts.py`).
The configuration follows the width-8 result of 2026-11-24 in which ai2 beat the FCNN control: `relu_sigmoid`, the mixed 20-class dataset, one initial class and one class per stage, 5 epochs per stage, the cumulative protocol, and the legacy epoch rule `--examples-per-epoch full_pass`, in which every epoch is a pass over all classes seen so far, so the number of training samples grows with each stage.
There is no CNN control, no single-class protocol, and MLflow is on.

The 10 seeds are the five of the 2026-11-24 launches (reused, `OLD_SEEDS`) and five new ones (`NEW_SEEDS`).
The new seeds are the first five values of `random.Random(20261202).randrange(2**31)`, drawn once and written down here so that the launch is reproducible.
Every launch's `--code-changes` text records which seeds are reused.
Every run file stores the final model parameters (`params/*`) and the activity (mean and variance) of every neuron in the test pass after each stage, so the last row is the final test.

Run one driver at a time, since each launch uses all cores and the drivers share the `results/` directory.

Usage, from the repository root on a clean git tree (the lab book is exempt):

    uv run --extra cpu python src/runs/undated-robustness_widths-main.py
    WORKERS=16 SKIP_DONE=1 ...                                         # WORKERS defaults to the number of cores

Progress is kept in `results/pipeline_state_robustness_main.json` (gitignored): rerunning skips launches that finished.
After the last launch, rename this script with its lab-book date.
"""

import argparse
import os
from collections.abc import Sequence

from runs.recorded import REPO, launch_resumable, load_state

__all__ = ["ARGV_FIXED", "build_argv", "main"]

STATE = REPO / "results" / "pipeline_state_robustness_main.json"
EXTRA = os.environ.get("UV_EXTRA", "cpu")
WORKERS = os.environ.get("WORKERS", str(os.cpu_count()))
WIDTHS = tuple(range(4, 13))
OLD_SEEDS = (972702667, 713491465, 1550456259, 1028926849, 1495001594)
NEW_SEEDS = (719805998, 1334274723, 50279581, 569787716, 1016442144)
SEEDS = OLD_SEEDS + NEW_SEEDS
MODELS = ("fcnn", "unrolled", "leaky")
DECAY = "0.99"
CODE_CHANGES = (
    "Final model parameters are stored in every run file (params/*), and the network plot draws "
    "edge widths proportional to |weight|. "
    f"Seeds: {len(OLD_SEEDS)} are reused from the 2026-11-24 launches {list(OLD_SEEDS)} and "
    f"{len(NEW_SEEDS)} are new {list(NEW_SEEDS)}, {len(SEEDS)} in total."
)
ARGV_FIXED = [
    "--scan",
    "incremental",
    "--models",
    *MODELS,
    "--schemes",
    "relu_sigmoid",
    "--leaky-decays",
    DECAY,
    "--dataset",
    "mixed",
    "--initial-classes",
    "1",
    "--classes-per-stage",
    "1",
    "--protocol",
    "cumulative",
    "--epochs-per-stage",
    "5",
    "--examples-per-epoch",
    "full_pass",
    "--split-seeds",
    "--num-seeds",
    str(len(SEEDS)),
    "--seeds",
    *[str(seed) for seed in SEEDS],
]


def build_argv(width: int, workers: str = WORKERS) -> list[str]:
    """The launcher arguments of the main comparison at `width`."""
    return [
        *ARGV_FIXED,
        "--width",
        str(width),
        "--workers",
        workers,
        "--goal",
        (
            f"Robustness check, W={width}: final accuracy and per-neuron activity of the unrolled "
            "ai2, leaky ai2 and FCNN control over 10 seeds."
        ),
        "--method",
        (
            f"Unrolled ai2_gate (T=5, weight 1), leaky ai2 (decay {DECAY}) and FCNN control, "
            f"relu_sigmoid, four hidden layers of width {width}, mixed 20-class dataset, 1 "
            "initial class and 1 class per stage, cumulative protocol with full-pass epochs "
            f"(growing training sets), 5 epochs per stage, {len(SEEDS)} seeds."
        ),
        "--code-changes",
        CODE_CHANGES,
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Launches the main comparison at every width given, or at all of `WIDTHS`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("widths", nargs="*", type=int, default=list(WIDTHS))
    state = load_state(STATE)
    for width in parser.parse_args(argv).widths:
        launch_resumable(
            state,
            STATE,
            f"main_w{width}",
            build_argv(width),
            planned=len(MODELS) * len(SEEDS),
            extra=EXTRA,
        )
    print("All launches finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Draws a briefly trained tiny network: disc area is relative activity, colour is relative variance.

Trains a leaky ai2 network (`relu_sigmoid`, decay 0.9) and its FCNN control (same widths) for a
few hundred examples on three MNIST classes, takes the weights and the final stage's recorded
activity (`activity/train_mean` and `activity/train_var`, the arrays a run file stores), and draws
both with `plot_utils.network_plot.plot_network`.
Both panels share the layout and the colour limits (the minimum and maximum squared CV over the two
networks), because they are plots of the same kind in one document.

This is a short test run, not a launch: it writes neither to `results/` nor to the lab book.

    uv run python src/plots/plot_network.py --out docs/figures/network_example.png
"""

import argparse
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import torch

from lib.activity_recording import build_activity_arrays
from lib.autapse import AutapticLayer, LayerKind, LeakyLayer
from lib.data import build_stage_digits, build_stages, get_mnist_data
from lib.experiment_jobs import DATA_ROOT
from lib.models import FCNN_AI2
from lib.recorded_training import train_and_record
from lib.run_config import RunConfig
from lib.sweep import build_model
from plot_utils import plotting_utils as pu
from plot_utils.network_plot import get_squared_cv, plot_network

__all__ = ["get_network_arrays", "main", "make_example_figure"]

HIDDEN = (8, 6)
STAGES = 3
EXAMPLES_PER_EPOCH = 300
SEED = 0


def get_network_arrays(
    model: FCNN_AI2, activity: dict, stage: int = -1
) -> tuple[list[np.ndarray], list[np.ndarray | None], list[np.ndarray | None]]:
    """Weights per layer and the activity of the nodes of each layer, for `plot_network`.

    `activity` is the dict of `activity/*` arrays of a run file (`RunArray`s).
    Input and output have no recorded activity, so their entries are `None`.
    """
    layers = [cast(AutapticLayer | LeakyLayer, layer) for layer in model.hidden_layers]
    weights = [layer.linear.weight.detach().numpy() for layer in layers]
    weights.append(model.output.weight.detach().numpy())
    mean = [None]
    var = [None]
    for k in range(len(layers)):
        mean.append(activity[f"activity/train_mean/hidden_layers.{k}"].data[stage])
        var.append(activity[f"activity/train_var/hidden_layers.{k}"].data[stage])
    return weights, [*mean, None], [*var, None]


def _train(config: RunConfig):
    torch.manual_seed(SEED)
    train_data, test_data = get_mnist_data(root=str(DATA_ROOT))
    stages = build_stages(train_data, test_data, stage_digits=build_stage_digits(10, 1, 1)[:STAGES])
    model = cast(FCNN_AI2, build_model(config))
    record = train_and_record(config, model, stages, torch.device("cpu"))
    return model, build_activity_arrays(record.activity)


def _make_config(name: str, layer_kind: LayerKind) -> RunConfig:
    """A tiny FCNN config; `T=1` makes the unrolled layers the FCNN control."""
    return RunConfig(
        name=name,
        sweep_axis="base",
        model_kind="fcnn",
        epochs_per_stage=1,
        ai2_variant="ai2_gate",
        activation_scheme="relu_sigmoid",
        T=1,
        hidden_sizes=HIDDEN,
        layer_kind=layer_kind,
        decay=0.9,
        examples_per_epoch=EXAMPLES_PER_EPOCH,
    )


def make_example_figure():
    """The two-panel figure: the leaky ai2 network and its FCNN control after a short training."""
    leaky = _make_config("leaky", "leaky")
    control = _make_config("control", "unrolled")
    panels = []
    for title, config in (("leaky ai2 (decay 0.9)", leaky), ("FCNN control", control)):
        model, activity = _train(config)
        panels.append((title, *get_network_arrays(model, activity)))
    cvs = [c for _, _, m, v in panels for c in get_squared_cv(m, v) if c is not None]
    limits = (min(float(c.min()) for c in cvs), max(float(c.max()) for c in cvs))
    pu.plot_setup()
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.2))
    for ax, (title, weights, mean, var) in zip(axes, panels, strict=True):
        plot_network(weights, mean, var, ax=ax, cv_limits=limits)
        ax.set_title(title, fontsize=6)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures/network_example.png"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pu.save_figure(make_example_figure(), args.out, dpi=300)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

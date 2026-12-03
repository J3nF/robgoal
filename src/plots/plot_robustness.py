"""Figures of the robustness check: accuracy against width, seed variance, FCNN failures, leakage.

Reads the run files of the main launches (FCNN control, unrolled ai2, leaky ai2; widths 4 to 12; 10 seeds, written by `src/runs/undated-robustness_widths-main.py`).
Reads the per-width leakage search summaries (`results/leakage_search_open_interval_w{width}.json`) as well.
No training and no MLflow.

Choices fixed here, because the task leaves them open (agent decisions, unconfirmed unless noted):

- Seed spread is the population standard deviation and variance (ddof=0), like `plotting_utils.mean_std`, in every figure.
  The summaries of the leakage search store the sample sd, so the figures recompute the population sd from the per-seed accuracies.
- An FCNN run underperforms if its final average accuracy is below the lowest of the two ai2 means at its width (confirmed by the researcher).
  Its heatmap lists the classes in the order the seed introduced them, with dotted lines at the stage boundaries, so "not yet seen" and "forgotten" can be told apart.
- The width of the network figures maximises the advantage, the mean over seeds of the mean of the unrolled and leaky accuracies minus the FCNN accuracy (confirmed).
  The seeds shown are drawn at random with `numpy.random.default_rng(DRAW_SEED)` before any result is looked at, and the same seeds are shown for all three networks.
  The width is chosen on the same runs it is shown for, so the advantage is optimistically biased, and a shown seed may have the FCNN ahead (the titles give each final accuracy).
  Edge widths share one weight scale over all drawn networks and show every weight of the hidden layers and the output layer.
  The colour scale of the squared CV spans 0 to the 95th percentile over all drawn neurons, because a few near-dead neurons have values in the thousands that would turn every other neuron the same colour (the legibility exception of the plotting specification).
  Disc areas are relative to each network's own mean activity, so they do not compare across the stacked networks, while colours and edge widths do.
  The edges leaving the input block show the L2 norm of a neuron's incoming weights, on one shared row-norm scale (agent decision, unconfirmed).
- The best decay of a width has the highest mean accuracy over the 5 seeds of the search.
  Its plateau is every decay whose mean is within one standard error (sample sd over the square root of 5) of the best mean, because earlier searches found accuracies equal within seed spread.
- Accuracies are shown on the whole interval 0 to 1, except in the zoomed variant of the leakage figure.
- Leakage axes are the memory `1 / (1 - decay)` in samples on a log scale from 2 to 100, labelled with the decay, because the search grid is geometric in memory and the bisection points would otherwise sit within 3 % of a linear decay axis.
- Text is 7 pt and figures are one column wide (3.4 in), so they stay readable when printed in a single column of a double-column A4 report.
"""

import argparse
import json
import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lib.run_store import RunFile
from plot_utils import plotting_utils as pu
from plot_utils.network_plot import (
    INPUT_NODES,
    get_input_scale,
    get_squared_cv,
    get_weight_scale,
    plot_network,
)
from plots.plot_study import get_end_activity, get_layers, get_network, get_width
from utils.leakage_search import GRID, get_memory

__all__ = [
    "NETWORKS",
    "check_complete",
    "choose_width",
    "draw_seeds",
    "get_accuracy_table",
    "get_advantage",
    "get_class_order",
    "get_network_inputs",
    "get_plateau",
    "get_underperformers",
    "group_main_runs",
    "main",
    "plot_accuracy_vs_width",
    "plot_best_leakage",
    "plot_leakage_accuracy",
    "plot_network_figure",
    "plot_underperformers",
    "plot_variance_heatmap",
]

NETWORKS = ("FCNN control", "unrolled ai2", "leaky ai2")
WIDTHS = tuple(range(4, 13))
NUM_SEEDS = 10
MAIN_PROTOCOL = "cumulative"
MAIN_DECAY = 0.99
CV_CLIP_PERCENTILE = 95  # of the squared CV over all drawn neurons, see the module docstring
SHOWN_SEEDS = 5
DRAW_SEED = 0
COLUMN_WIDTH = 3.4  # inches, one column of a double-column report
FONT_SIZE = 7
SAVE_DPI = 300
SCAN_MEMORY_RANGE = (get_memory(GRID[0]), get_memory(GRID[-1]))  # 2 to 100 samples
Cell = tuple[int, str]  # (width, network)


# --- bookkeeping and statistics ----------------------------------------------------------------


def group_main_runs(runs: Sequence[RunFile]) -> dict[Cell, list[RunFile]]:
    """Runs of the three networks grouped by (width, network), each group sorted by seed.

    Raises:
        ValueError: if a run belongs to none of `NETWORKS` (e.g. a CNN control), or does not use
            the main launches' protocol, epoch rule or leaky decay (e.g. a leakage-search run).
    """
    groups: dict[Cell, list[RunFile]] = {}
    for run in runs:
        network = get_network(run)
        if network not in NETWORKS:
            raise ValueError(f"Run {run.run_id} is a {network!r}, not one of {NETWORKS}.")
        _check_main_settings(run, network)
        groups.setdefault((get_width(run), network), []).append(run)
    return {
        key: sorted(group, key=lambda r: r.meta["config"]["seed"]) for key, group in groups.items()
    }


def _check_main_settings(run: RunFile, network: str) -> None:
    config = run.meta["config"]
    wrong = []
    if config["protocol"] != MAIN_PROTOCOL:
        wrong.append(f"protocol {config['protocol']!r}")
    if config["examples_per_epoch"] is not None:
        wrong.append(f"examples_per_epoch {config['examples_per_epoch']}")
    if network == "leaky ai2" and config["decay"] != MAIN_DECAY:
        wrong.append(f"decay {config['decay']}")
    if wrong:
        raise ValueError(f"Run {run.run_id} is not a main run: {', '.join(wrong)}.")


def check_complete(
    groups: dict[Cell, list[RunFile]], widths: Sequence[int] = WIDTHS, num_seeds: int = NUM_SEEDS
) -> list[str]:
    """Problems that make the figures incomplete: missing cells, wrong seed counts or seed sets."""
    problems = []
    seed_sets = set()
    for width in widths:
        for network in NETWORKS:
            group = groups.get((width, network), [])
            if len(group) != num_seeds:
                problems.append(f"W={width}, {network}: {len(group)} runs, expected {num_seeds}")
            seed_sets.add(tuple(r.meta["config"]["seed"] for r in group))
    if len(seed_sets) > 1:
        problems.append("the seed sets differ between cells, so the runs are not paired")
    return problems


def get_accuracy_table(groups: dict[Cell, list[RunFile]], widths: Sequence[int]) -> np.ndarray:
    """Final average accuracy, shape (widths, `NETWORKS`, seeds), seeds in ascending order."""
    return np.array(
        [
            [
                [r.meta["metrics"]["final_avg_accuracy"] for r in groups[(width, network)]]
                for network in NETWORKS
            ]
            for width in widths
        ]
    )


def get_advantage(table: np.ndarray) -> np.ndarray:
    """Per width, the mean over seeds of the mean ai2 accuracy minus the FCNN accuracy."""
    means = table.mean(axis=2)
    return (means[:, 1] + means[:, 2]) / 2 - means[:, 0]


def choose_width(widths: Sequence[int], advantage: np.ndarray) -> int:
    """The width with the largest advantage, the smallest width on ties.

    Warns if even the largest advantage is not positive, because the Goal 5 figures would then
    show no width where ai2 outperforms the FCNN control.
    """
    if float(advantage.max()) <= 0.0:
        warnings.warn("No width has an ai2 advantage over the FCNN control.", stacklevel=2)
    return int(widths[int(np.argmax(advantage))])


def draw_seeds(
    seeds: Sequence[int], count: int = SHOWN_SEEDS, rng_seed: int = DRAW_SEED
) -> list[int]:
    """`count` of `seeds`, drawn at random without replacement and returned in ascending order.

    Raises:
        ValueError: if `count` exceeds the number of seeds.
    """
    if count > len(seeds):
        raise ValueError(f"Cannot draw {count} of {len(seeds)} seeds.")
    rng = np.random.default_rng(rng_seed)
    return sorted(int(s) for s in rng.choice(sorted(seeds), count, replace=False))


def get_underperformers(
    groups: dict[Cell, list[RunFile]], table: np.ndarray, widths: Sequence[int]
) -> dict[int, list[RunFile]]:
    """Per width, the FCNN runs below the lowest ai2 mean; widths without such runs are absent."""
    result = {}
    for index, width in enumerate(widths):
        threshold = table[index, 1:].mean(axis=1).min()
        runs = [
            run
            for run, accuracy in zip(groups[(width, NETWORKS[0])], table[index, 0], strict=True)
            if accuracy < threshold
        ]
        if runs:
            result[width] = runs
    return result


def get_plateau(evaluated: dict[str, dict[str, Any]]) -> list[float]:
    """Decays whose mean accuracy is within one standard error of the best mean, ascending.

    `evaluated` maps decays (as text) to `mean`, `std` (sample) and `per_seed`, as in the summary
    files of `undated-leakage_open_interval-grid.py`.
    """
    best = max(evaluated.values(), key=lambda v: v["mean"])
    error = best["std"] / math.sqrt(len(best["per_seed"]))
    return sorted(float(d) for d, v in evaluated.items() if v["mean"] >= best["mean"] - error)


def get_class_order(run: RunFile) -> list[int]:
    """The classes of `run` in the order its seed introduced them, from `meta["stage_digits"]`."""
    return [digit for digits in run.meta["stage_digits"] for digit in digits]


def get_network_inputs(
    run: RunFile,
) -> tuple[list[np.ndarray], list[np.ndarray | None], list[np.ndarray | None]]:
    """Weights per layer and the last stage's test activity per node layer, for `plot_network`.

    The last row of the activity arrays is the test pass after the final training stage.
    Input and output have no recorded activity, so their entries are `None`.
    """
    layers = get_layers(run, "activity/test_mean")
    weights = [run.array(f"params/{layer}.linear.weight").read() for layer in layers]
    weights.append(run.array("params/output.weight").read())
    mean = get_end_activity(run, "mean")
    var = get_end_activity(run, "var")
    return (
        weights,
        [None, *[mean[layer] for layer in layers], None],
        [None, *[var[layer] for layer in layers], None],
    )


# --- figures -----------------------------------------------------------------------------------


def _set_style() -> None:
    pu.plot_setup()
    plt.rcParams.update(
        {
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
        }
    )


def plot_accuracy_vs_width(table: np.ndarray, widths: Sequence[int]) -> Figure:
    """Goal 1: mean final accuracy against width, one line per network, band is ± one sd."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.4))
    colors = pu.get_colorcycle(len(NETWORKS))
    for index, network in enumerate(NETWORKS):
        mean, std = pu.mean_std(table[:, index, :], axis=1)
        pu.plot_line_band(
            np.asarray(widths), mean, std, ax, color=colors[index], marker="o", ms=3, label=network
        )
    ax.set_ylim(0, 1)
    ax.set_xlim(widths[0] - 0.3, widths[-1] + 0.3)
    ax.set_xticks(list(widths))
    ax.set_xlabel("hidden-layer width")
    ax.set_ylabel("final accuracy")
    ax.legend(loc="lower right")
    return fig


def plot_variance_heatmap(variance: np.ndarray, widths: Sequence[int]) -> Figure:
    """Goal 2: variance of the final accuracy over seeds, network on x and width on y."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 3.0))
    top = float(variance.max())
    image = ax.imshow(variance, aspect="auto", cmap="viridis", vmin=0.0, vmax=top, origin="lower")
    for row in range(variance.shape[0]):
        for column in range(variance.shape[1]):
            value = variance[row, column]
            ax.text(
                column,
                row,
                f"{value:.1e}",
                ha="center",
                va="center",
                fontsize=FONT_SIZE,
                color="white" if value < top / 2 else "black",
            )
    ax.set_xticks(range(len(NETWORKS)), labels=NETWORKS)
    ax.set_yticks(range(len(widths)), labels=[str(w) for w in widths])
    ax.set_xlabel("network")
    ax.set_ylabel("hidden-layer width")
    fig.colorbar(image, ax=ax, label="variance of final accuracy")
    return fig


def plot_underperformers(width: int, runs: Sequence[RunFile], accuracy: Sequence[float]) -> Figure:
    """Goal 3: per-class test accuracy (colour) over epochs, one panel per underperforming run.

    Classes are ordered by introduction, so the first rows are the oldest classes.
    Dotted lines mark the stage boundaries.
    """
    columns = 2
    rows = math.ceil(len(runs) / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(COLUMN_WIDTH, 1.8 * rows + 0.3),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    image = None
    for ax, run, final in zip(axes.ravel(), runs, accuracy, strict=False):
        matrix = run.array("accuracy").read()[:, get_class_order(run)]
        image = ax.imshow(
            matrix.T,
            aspect="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            origin="lower",
            interpolation="nearest",
        )
        per_stage = run.meta["config"]["epochs_per_stage"]
        for boundary in range(per_stage, matrix.shape[0], per_stage):
            ax.axvline(boundary - 0.5, color="white", linestyle=":", linewidth=0.5)
        ax.set_title(
            f"seed {run.meta['config']['seed']}\nfinal accuracy {final:.2f}", fontsize=FONT_SIZE
        )
    for ax in axes.ravel()[len(runs) :]:
        ax.axis("off")
    last = matrix.shape[0] - 1
    axes[-1, 0].set_xticks([0, last // 2, last])
    axes[-1, 0].set_yticks([0, 5, 10, 15, matrix.shape[1] - 1])
    fig.supxlabel("epoch")
    fig.supylabel("class (order of introduction)")
    assert image is not None
    fig.colorbar(image, ax=axes, label="test accuracy", shrink=0.8)
    fig.suptitle(f"FCNN below the lowest ai2 mean, width {width}", fontsize=FONT_SIZE)
    return fig


def _sorted_points(
    evaluated: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decays ascending, with the mean and the population sd of the per-seed accuracies."""
    decays = sorted(evaluated, key=float)
    x = np.array([float(d) for d in decays])
    mean = np.array([np.mean(evaluated[d]["per_seed"]) for d in decays])
    std = np.array([np.std(evaluated[d]["per_seed"]) for d in decays])
    return x, mean, std


def _set_memory_axis(ax: Axes, axis: str) -> None:
    """Log memory scale over the scanned range, ticks at the grid and labelled by decay."""
    memories = [get_memory(d) for d in GRID]
    labels = [f"{d:.4g}" for d in GRID]
    if axis == "x":
        ax.set_xscale("log")
        ax.set_xlim(*SCAN_MEMORY_RANGE)
        ax.set_xticks(memories, labels=labels)
        ax.minorticks_off()
    else:
        ax.set_yscale("log")
        ax.set_ylim(*SCAN_MEMORY_RANGE)
        ax.set_yticks(memories, labels=labels)
        ax.minorticks_off()


def plot_leakage_accuracy(summaries: dict[int, dict[str, Any]], zoom: bool) -> Figure:
    """Goal 4: mean accuracy (population sd as error bars) against decay, one curve per width.

    The x axis is the memory of the decay on a log scale, labelled with the decay.
    `zoom` limits the y axis to the data instead of 0 to 1, because the curves of neighbouring
    widths overlap on the full interval.
    """
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.6))
    widths = sorted(summaries)
    colors = pu.get_colorcycle(len(widths))
    low, high = 1.0, 0.0
    for width, color in zip(widths, colors, strict=True):
        x, mean, std = _sorted_points(summaries[width]["evaluated"])
        ax.errorbar(
            [get_memory(d) for d in x],
            mean,
            yerr=std,
            color=color,
            marker="o",
            ms=3,
            capsize=1.5,
            lw=0.8,
            label=f"W={width}",
        )
        low, high = min(low, float((mean - std).min())), max(high, float((mean + std).max()))
    _set_memory_axis(ax, "x")
    ax.set_ylim((max(0.0, low - 0.01), min(1.0, high + 0.01)) if zoom else (0.0, 1.0))
    ax.set_xlabel("leakage decay (log memory scale)")
    ax.set_ylabel("final accuracy")
    ax.legend(ncols=2, loc="best" if zoom else "lower left")
    return fig


def plot_best_leakage(summaries: dict[int, dict[str, Any]]) -> Figure:
    """Goal 6: best decay per width; bars span the plateau of decays within one standard error.

    The y axis is the memory of the decay on a log scale, labelled with the decay.
    """
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.4))
    widths = sorted(summaries)
    for width in widths:
        plateau = [get_memory(d) for d in get_plateau(summaries[width]["evaluated"])]
        ax.vlines(
            width,
            min(plateau),
            max(plateau),
            color="C0",
            alpha=0.4,
            lw=4,
            label="within 1 SE of best" if width == widths[0] else "_nolegend_",
        )
    ax.plot(
        widths,
        [get_memory(summaries[w]["best_decay"]) for w in widths],
        "o",
        color="C1",
        ms=4,
        label="best decay",
    )
    _set_memory_axis(ax, "y")
    ax.set_xlim(widths[0] - 0.5, widths[-1] + 0.5)
    ax.set_xticks(widths)
    ax.set_xlabel("hidden-layer width")
    ax.set_ylabel("best leakage decay (log memory scale)")
    ax.legend(loc="lower right")
    return fig


def plot_network_figure(
    seed: int,
    runs_by_network: dict[str, RunFile],
    cv_limits: tuple[float, float],
    scales: tuple[float, float],
    width: int,
) -> Figure:
    """Goal 5: the three networks of one seed stacked, sharing colour limits and edge scales.

    `scales` are the edge weight scale and the input row-norm scale shared by all drawn networks.
    """
    fig, axes = plt.subplots(len(NETWORKS), 1, figsize=(COLUMN_WIDTH, 1.9 * len(NETWORKS)))
    for ax, network in zip(axes, NETWORKS, strict=True):
        run = runs_by_network[network]
        weights, mean, var = get_network_inputs(run)
        plot_network(
            weights,
            mean,
            var,
            ax=ax,
            cv_limits=cv_limits,
            cv_label=f"squared CV of activity\n(colour clipped at {cv_limits[1]:.1f})",
            weight_scale=scales[0],
            input_scale=scales[1],
            max_edges=max(w.size for w in weights[1:]),
        )
        accuracy = run.meta["metrics"]["final_avg_accuracy"]
        ax.set_title(f"{network}, W={width}, seed {seed}, acc {accuracy:.2f}", fontsize=FONT_SIZE)
    return fig


# --- driver ------------------------------------------------------------------------------------


def _save(fig: Figure, directory: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        pu.save_figure(fig, directory / f"{name}.{suffix}", dpi=SAVE_DPI, transparent=False)
    plt.close(fig)
    print(f"saved {directory / name}.png")


def _load_summaries(paths: Sequence[Path]) -> dict[int, dict[str, Any]]:
    summaries = {}
    for path in paths:
        width = int(path.stem.rsplit("_w", maxsplit=1)[1])
        summaries[width] = json.loads(path.read_text())
    return summaries


def main(launches: list[Path], leakage: list[Path], out_dir: Path) -> None:
    """Writes every figure and `summary.json` into a new `out_dir`.

    Raises:
        FileExistsError: if `out_dir` exists, so earlier figures are never overwritten.
        ValueError: if a main launch cell is incomplete.
    """
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; choose a new directory.")
    _set_style()
    groups = group_main_runs(pu.load_runs(*launches))
    problems = check_complete(groups)
    if problems:
        raise ValueError("incomplete main runs: " + "; ".join(problems))
    out_dir.mkdir(parents=True)
    table = get_accuracy_table(groups, WIDTHS)
    variance = table.var(axis=2)
    advantage = get_advantage(table)
    width = choose_width(WIDTHS, advantage)
    seeds = [r.meta["config"]["seed"] for r in groups[(width, NETWORKS[0])]]
    shown = draw_seeds(seeds)
    underperformers = get_underperformers(groups, table, WIDTHS)

    _save(plot_accuracy_vs_width(table, WIDTHS), out_dir, "goal1_accuracy_vs_width")
    _save(plot_variance_heatmap(variance, WIDTHS), out_dir, "goal2_seed_variance")
    for under_width, runs in underperformers.items():
        accuracy = [r.meta["metrics"]["final_avg_accuracy"] for r in runs]
        _save(
            plot_underperformers(under_width, runs, accuracy),
            out_dir,
            f"goal3_fcnn_underperformers_w{under_width}",
        )
    by_seed = {
        seed: {
            n: next(r for r in groups[(width, n)] if r.meta["config"]["seed"] == seed)
            for n in NETWORKS
        }
        for seed in shown
    }
    cvs = [
        c
        for runs in by_seed.values()
        for run in runs.values()
        for c in get_squared_cv(*get_network_inputs(run)[1:])
        if c is not None
    ]
    limits = (0.0, float(np.percentile(np.concatenate(cvs), CV_CLIP_PERCENTILE)))
    all_weights = [get_network_inputs(run)[0] for runs in by_seed.values() for run in runs.values()]
    scales = (
        max(get_weight_scale(w, block=w[0].shape[1] > INPUT_NODES) for w in all_weights),
        max(get_input_scale(w[0]) for w in all_weights),
    )
    for seed, runs in by_seed.items():
        _save(
            plot_network_figure(seed, runs, limits, scales, width),
            out_dir,
            f"goal5_network_w{width}_seed{seed}",
        )

    summaries = _load_summaries(leakage)
    if summaries:
        _save(plot_leakage_accuracy(summaries, zoom=False), out_dir, "goal4_leakage_accuracy")
        _save(plot_leakage_accuracy(summaries, zoom=True), out_dir, "goal4_leakage_accuracy_zoom")
        _save(plot_best_leakage(summaries), out_dir, "goal6_best_leakage_vs_width")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "widths": list(WIDTHS),
                "networks": list(NETWORKS),
                "accuracy_mean": table.mean(axis=2).tolist(),
                "accuracy_std": table.std(axis=2).tolist(),
                "accuracy_variance": variance.tolist(),
                "advantage_by_width": dict(zip(map(str, WIDTHS), advantage.tolist(), strict=True)),
                "chosen_width": width,
                "shown_seeds": shown,
                "fcnn_underperformers": {
                    str(w): [r.meta["config"]["seed"] for r in runs]
                    for w, runs in underperformers.items()
                },
                "leakage": {
                    str(w): {
                        "best_decay": s["best_decay"],
                        "plateau": get_plateau(s["evaluated"]),
                    }
                    for w, s in sorted(summaries.items())
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launches", nargs="+", type=Path, help="main launch directories")
    parser.add_argument("--leakage", nargs="*", type=Path, default=[], help="per-width summaries")
    parser.add_argument("--out-dir", type=Path, required=True, help="must not exist yet")
    arguments = parser.parse_args()
    main(arguments.launches, arguments.leakage, arguments.out_dir)

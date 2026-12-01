"""Figures of the single-class / activity-rate study: steps 5, 7 and 8 of the task.

Reads the run files of the main-comparison launches (four model types, widths, both protocols)
and `results/leakage_search.json`; no training, no MLflow. Seeds are aggregated as mean and
population std (`plotting_utils.mean_std`).

Choices fixed here (the task leaves them open):

- "End of a run" activity is the test-phase recording of the last stage. The Gini coefficients
  pool the neurons of all recorded hidden layers of one run and are then averaged over seeds.
- The training-phase histograms use the run-wide per-neuron mean (`pool_moments` over stages).
- "Final inhibition" is the last-stage test-phase inhibition mean, averaged over the layers.
"""

import argparse
import json
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats

from lib.activity_recording import pool_moments
from lib.incremental_scan import matched_channels
from lib.run_store import RunFile
from plot_utils import plotting_utils as pu
from utils import leakage_search

__all__ = [
    "NETWORKS",
    "Correlation",
    "check_complete",
    "correlate",
    "gini",
    "group_by_cell",
    "main",
    "plot_heatmap",
    "plot_inhibition_correlation",
    "plot_layer_histograms",
    "plot_leakage_search",
    "plot_network_histograms",
]

NETWORKS = ("unrolled ai2", "leaky ai2", "FCNN control", "CNN control")
PROTOCOLS = ("cumulative", "single_class")
WIDTHS = (2, 4, 8, 12)
SAVE_DPI = 300
HISTOGRAM_BINS = 30
PHASE_COLORS = {"train": "C0", "test": "C1"}
Cell = tuple[str, int, str]  # (protocol, width, network)


# --- run bookkeeping -------------------------------------------------------------------------


def get_network(run: RunFile) -> str:
    """The network type of a run, one of `NETWORKS`."""
    config = run.meta["config"]
    if config["model_kind"] == "cnn":
        return "CNN control"
    if config["layer_kind"] == "leaky":
        return "leaky ai2"
    return "FCNN control" if config["T"] == 1 else "unrolled ai2"


def get_width(run: RunFile, widths: Sequence[int] = WIDTHS) -> int:
    """The width W of a run: the FCNN hidden width, or the W whose `matched_channels` a CNN uses.

    Raises:
        ValueError: if a CNN's channels match none of `widths`.
    """
    config = run.meta["config"]
    if config["model_kind"] != "cnn":
        return config["hidden_sizes"][0]
    channels = tuple(config["channels"])
    matches = [width for width in widths if matched_channels(width) == channels]
    if not matches:
        raise ValueError(f"CNN channels {channels} match none of the widths {tuple(widths)}.")
    return matches[0]


def group_by_cell(runs: Sequence[RunFile]) -> dict[Cell, list[RunFile]]:
    """Runs grouped by (protocol, width, network), each group sorted by seed."""
    groups: dict[Cell, list[RunFile]] = {}
    for run in runs:
        key = (run.meta["config"]["protocol"], get_width(run), get_network(run))
        groups.setdefault(key, []).append(run)
    return {
        key: sorted(group, key=lambda r: r.meta["config"]["seed"]) for key, group in groups.items()
    }


def check_complete(groups: dict[Cell, list[RunFile]], num_seeds: int = 5) -> list[str]:
    """Problems that make the figures incomplete: missing cells, and cells with too few seeds."""
    problems = []
    for protocol in PROTOCOLS:
        for width in WIDTHS:
            for network in NETWORKS:
                count = len(groups.get((protocol, width, network), []))
                if count != num_seeds:
                    problems.append(
                        f"{protocol}, W={width}, {network}: {count} runs, expected {num_seeds}"
                    )
    return problems


def _layer_order(name: str) -> tuple[str, int]:
    match = re.search(r"(\d+)$", name)
    return name.rstrip("0123456789"), int(match.group(1)) if match else 0


def get_layers(run: RunFile, prefix: str) -> list[str]:
    """Layer names recorded under `prefix` (e.g. `activity/test_mean`), in network order."""
    start = prefix + "/"
    layers = [p[len(start) :] for p in run.dataset_paths() if p.startswith(start)]
    return sorted(layers, key=_layer_order)


def get_final_accuracy(run: RunFile) -> float:
    return run.meta["metrics"]["final_avg_accuracy"]


def get_end_activity(run: RunFile, statistic: str) -> dict[str, np.ndarray]:
    """Per-layer per-neuron `statistic` ("mean" or "var") of the last stage's test pass."""
    prefix = f"activity/test_{statistic}"
    return {layer: run.array(f"{prefix}/{layer}").read()[-1] for layer in get_layers(run, prefix)}


def get_train_activity(run: RunFile) -> dict[str, np.ndarray]:
    """Per-layer per-neuron mean training output over the whole run (`pool_moments`)."""
    counts = run.array("activity/train_count").read()
    return {
        layer: pool_moments(
            run.array(f"activity/train_mean/{layer}").read(),
            run.array(f"activity/train_var/{layer}").read(),
            counts,
        )[0]
        for layer in get_layers(run, "activity/train_mean")
    }


def get_final_inhibition(run: RunFile) -> float:
    """Last-stage test-phase inhibition mean, averaged over the layers.

    Raises:
        ValueError: if the run recorded no inhibition (a control).
    """
    layers = get_layers(run, "inhibition/test_mean")
    if not layers:
        raise ValueError(f"Run {run.run_id} has no inhibition recording.")
    return float(
        np.mean([run.array(f"inhibition/test_mean/{layer}").read()[-1] for layer in layers])
    )


# --- statistics ------------------------------------------------------------------------------


def gini(values: np.ndarray) -> float:
    """Gini coefficient of non-negative `values`: 0 = all equal, towards 1 = one value holds all.

    All-zero input has no inequality and gives 0.

    Raises:
        ValueError: if `values` is empty or has a negative entry.
    """
    values = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if values.size == 0:
        raise ValueError("Gini needs at least one value.")
    if values[0] < 0:
        raise ValueError(f"Gini needs non-negative values, got a minimum of {values[0]:g}.")
    total = values.sum()
    if total == 0:
        return 0.0
    ranks = np.arange(1, values.size + 1)
    return float(
        (2 * (ranks * values).sum() / (values.size * total)) - (values.size + 1) / values.size
    )


@dataclass(frozen=True)
class Correlation:
    """Pearson and Spearman coefficients of ratio against inhibition for one set of runs.

    `scope` is "all" or a network type; `width` is `None` for all widths pooled. Coefficients
    and p-values are NaN when there are fewer than 3 points or one variable is constant.
    """

    protocol: str
    width: int | None
    scope: str
    n: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float


def correlate(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """(Pearson r, p, Spearman rho, p); NaN for fewer than 3 points or a constant variable."""
    nan = float("nan")
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return nan, nan, nan, nan
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    return (
        float(pearson.statistic),
        float(pearson.pvalue),
        float(spearman.statistic),
        float(spearman.pvalue),
    )


@dataclass(frozen=True)
class Point:
    """One ai2 run: its final inhibition and its accuracy relative to the FCNN control."""

    width: int
    network: str
    seed: int
    inhibition: float
    ratio: float


def get_ratio_points(groups: dict[Cell, list[RunFile]], protocol: str) -> list[Point]:
    """Ratio points of the leaky and unrolled runs of `protocol`.

    The ratio is the run's final accuracy over the FCNN control's, same width and seed.

    Raises:
        ValueError: if an ai2 run has no control of the same seed, or the control's accuracy is 0.
    """
    points = []
    for width in WIDTHS:
        controls = {
            r.meta["config"]["seed"]: get_final_accuracy(r)
            for r in groups.get((protocol, width, "FCNN control"), [])
        }
        for network in ("unrolled ai2", "leaky ai2"):
            for run in groups.get((protocol, width, network), []):
                seed = run.meta["config"]["seed"]
                if seed not in controls:
                    raise ValueError(f"No FCNN control for {protocol}, W={width}, seed {seed}.")
                if controls[seed] == 0:
                    raise ValueError(
                        f"FCNN control accuracy is 0 for {protocol}, W={width}, seed {seed}."
                    )
                points.append(
                    Point(
                        width,
                        network,
                        seed,
                        get_final_inhibition(run),
                        get_final_accuracy(run) / controls[seed],
                    )
                )
    return points


def get_correlations(points: list[Point], protocol: str) -> list[Correlation]:
    """Correlations per width and pooled over widths, for both ai2 types together and each alone."""
    rows = []
    for width in (*WIDTHS, None):
        for scope in ("all", "unrolled ai2", "leaky ai2"):
            chosen = [
                p
                for p in points
                if (width is None or p.width == width) and scope in ("all", p.network)
            ]
            if not chosen:
                continue
            x = np.array([p.inhibition for p in chosen])
            y = np.array([p.ratio for p in chosen])
            rows.append(Correlation(protocol, width, scope, len(chosen), *correlate(x, y)))
    return rows


# --- figures ---------------------------------------------------------------------------------


def _shared_edges(
    panels: Sequence[dict[str, np.ndarray]], bins: int = HISTOGRAM_BINS
) -> np.ndarray:
    """Bin edges spanning the data of every panel, so all subplots share one activity axis."""
    low = min(float(v.min()) for phases in panels for v in phases.values())
    high = max(float(v.max()) for phases in panels for v in phases.values())
    return np.linspace(low, high, bins + 1) if high > low else np.array([low - 0.5, high + 0.5])


def _histogram_axes(ax: Axes, phases: dict[str, np.ndarray], title: str, edges: np.ndarray) -> None:
    """Step histograms of each phase's neuron rates, as the fraction of neurons per bin."""
    edge_list = edges.tolist()
    for phase, values in phases.items():
        ax.hist(
            values,
            bins=edge_list,
            weights=np.full(values.size, 1 / values.size),
            histtype="step",
            color=PHASE_COLORS[phase],
            label=phase,
        )
    ax.set_xlim(edges[0], edges[-1])
    ax.set_title(title, fontsize="x-small")


def plot_layer_histograms(groups: dict[Cell, list[RunFile]], protocol: str, width: int) -> Figure:
    """Rows are networks, columns the layers: training and test neuron rates, pooled over seeds.

    All subplots share the x axis (one activity range and one set of bins) and the y axis.
    """
    present = [n for n in NETWORKS if groups.get((protocol, width, n))]
    panels: dict[tuple[int, int], tuple[str, dict[str, np.ndarray]]] = {}
    for row, network in enumerate(present):
        runs = groups[(protocol, width, network)]
        train = [get_train_activity(r) for r in runs]
        test = [get_end_activity(r, "mean") for r in runs]
        for col, layer in enumerate(test[0]):
            panels[(row, col)] = (
                f"{network}, {layer}",
                {
                    "train": np.concatenate([t[layer] for t in train]),
                    "test": np.concatenate([t[layer] for t in test]),
                },
            )
    columns = 1 + max(col for _, col in panels)
    edges = _shared_edges([phases for _, phases in panels.values()])
    fig, axes = plt.subplots(
        len(present),
        columns,
        figsize=(2.2 * columns, 1.9 * len(present)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax in axes.flat:
        ax.set_visible(False)
    for (row, col), (title, phases) in panels.items():
        ax = axes[row, col]
        ax.set_visible(True)
        _histogram_axes(ax, phases, title, edges)
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("activity rate", fontsize="x-small")
        if col == 0:
            ax.set_ylabel("fraction of neurons", fontsize="x-small")
    axes[0, 0].legend(fontsize="x-small")
    fig.suptitle(
        f"{protocol}, W={width}: per-layer neuron activity rates, seeds pooled", fontsize="small"
    )
    return fig


def plot_network_histograms(groups: dict[Cell, list[RunFile]], protocol: str, width: int) -> Figure:
    """One subplot per network: training and test neuron rates of all layers and seeds pooled.

    All subplots share the x axis (one activity range and one set of bins) and the y axis.
    """
    present = [n for n in NETWORKS if groups.get((protocol, width, n))]
    panels = []
    for network in present:
        runs = groups[(protocol, width, network)]
        panels.append(
            {
                "train": np.concatenate([v for r in runs for v in get_train_activity(r).values()]),
                "test": np.concatenate(
                    [v for r in runs for v in get_end_activity(r, "mean").values()]
                ),
            }
        )
    edges = _shared_edges(panels)
    fig, axes = plt.subplots(
        1, len(present), figsize=(2.4 * len(present), 2.2), sharex=True, sharey=True, squeeze=False
    )
    for ax, network, phases in zip(axes[0], present, panels):
        _histogram_axes(ax, phases, network, edges)
        ax.set_xlabel("activity rate", fontsize="x-small")
    axes[0, 0].set_ylabel("fraction of neurons", fontsize="x-small")
    axes[0, 0].legend(fontsize="x-small")
    fig.suptitle(
        f"{protocol}, W={width}: neuron activity rates, all layers and seeds pooled",
        fontsize="small",
    )
    return fig


def get_cell_values(groups: dict[Cell, list[RunFile]], protocol: str, per_run: Any) -> np.ndarray:
    """(widths, networks) array of `per_run(run)` over the seeds of each cell, `[mean, var]` last axis.

    Cells without runs are NaN. The variance is the population variance over seeds.
    """
    table = np.full((len(WIDTHS), len(NETWORKS), 2), np.nan)
    for i, width in enumerate(WIDTHS):
        for j, network in enumerate(NETWORKS):
            runs = groups.get((protocol, width, network))
            if runs:
                values = np.array([per_run(r) for r in runs])
                table[i, j] = values.mean(), values.var()
    return table


def get_pooled_gini(statistic: str) -> Any:
    def per_run(run: RunFile) -> float:
        return gini(np.concatenate(list(get_end_activity(run, statistic).values())))

    return per_run


def plot_heatmap(table: np.ndarray, title: str, label: str) -> Figure:
    """Heat map of a (widths, networks) table: width on y, network on x, values printed."""
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    image = ax.imshow(table, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(NETWORKS)), NETWORKS, fontsize="x-small", rotation=20, ha="right")
    ax.set_yticks(range(len(WIDTHS)), [f"W={w}" for w in WIDTHS], fontsize="x-small")
    middle = np.nanmean(table) if np.isfinite(table).any() else 0.0
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            if np.isfinite(table[i, j]):
                ax.text(
                    j,
                    i,
                    f"{table[i, j]:.3g}",
                    ha="center",
                    va="center",
                    fontsize="x-small",
                    color="white" if table[i, j] < middle else "black",
                )
    fig.colorbar(image, ax=ax, label=label)
    ax.set_title(title, fontsize="small")
    return fig


def plot_inhibition_correlation(
    points: list[Point], protocol: str, rows: list[Correlation]
) -> Figure:
    """Ratio against final inhibition: one panel per width plus all widths, shared y-axis."""
    panels = [*WIDTHS, None]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(2.3 * len(panels), 2.4), sharey=True, squeeze=False
    )
    markers = {"unrolled ai2": "o", "leaky ai2": "s"}
    for ax, width in zip(axes[0], panels):
        chosen = [p for p in points if width is None or p.width == width]
        for network, marker in markers.items():
            subset = [p for p in chosen if p.network == network]
            ax.scatter(
                [p.inhibition for p in subset],
                [p.ratio for p in subset],
                marker=marker,
                s=12,
                label=network,
            )
        if chosen:
            ax.set_xlim(min(p.inhibition for p in chosen), max(p.inhibition for p in chosen))
        row = next(r for r in rows if r.width == width and r.scope == "all")
        ax.set_title(
            f"{'all widths' if width is None else f'W={width}'}\n"
            f"r={row.pearson_r:.2f} (p={row.pearson_p:.2g}), rho={row.spearman_rho:.2f} (p={row.spearman_p:.2g})",
            fontsize="xx-small",
        )
        ax.set_xlabel("final inhibition mean", fontsize="x-small")
    axes[0, 0].set_ylabel("ai2 / FCNN control accuracy", fontsize="x-small")
    axes[0, 0].legend(fontsize="x-small")
    fig.suptitle(
        f"{protocol}: accuracy ratio against inhibition (same width and seed)", fontsize="small"
    )
    return fig


# The 2026-11-24 study searched this grid with the rules below, and `utils.leakage_search` has
# since moved to the open interval (0, 1), so the study's figures keep frozen copies.
# 0.99 stood in for 1, because `LeakyLayer` requires decay < 1.
STUDY_GRID = (0.0, 0.25, 0.5, 0.75, 0.99)


def _best_neighbour_pair(grid: tuple[float, ...], means: dict[float, float]) -> tuple[float, float]:
    """The adjacent grid values with the highest summed mean accuracy (the first on ties)."""
    sums = [means[lo] + means[hi] for lo, hi in pairwise(grid)]
    index = sums.index(max(sums))
    return grid[index], grid[index + 1]


def _keep_half(lo: float, hi: float, mid: float, means: dict[float, float]) -> tuple[float, float]:
    """The half of `(lo, hi)` whose endpoints have the higher summed mean accuracy (lower on ties)."""
    if means[lo] + means[mid] >= means[mid] + means[hi]:
        return lo, mid
    return mid, hi


def is_study_search(evaluated: dict[float, float]) -> bool:
    """Whether `evaluated` comes from the 2026-11-24 search (its grid holds the decay 0)."""
    return all(decay in evaluated for decay in STUDY_GRID)


def get_search_sequence(evaluated: dict[float, float], steps: int) -> list[float]:
    """The bisection midpoints in the order the driver evaluated them, rebuilt from the means.

    The 2026-11-24 search (`is_study_search`) is replayed with its frozen grid and midpoints in
    decay, any other search with `utils.leakage_search` (midpoints in log memory length).

    Raises:
        KeyError: if a grid value is missing from `evaluated`.
        ValueError: if a rebuilt midpoint was not evaluated (the summary does not fit the driver).
    """
    study = is_study_search(evaluated)
    grid = STUDY_GRID if study else leakage_search.GRID
    best_pair = _best_neighbour_pair if study else leakage_search.best_neighbour_pair
    keep_half = _keep_half if study else leakage_search.keep_half
    means = {decay: evaluated[decay] for decay in grid}
    lo, hi = best_pair(grid, means)
    sequence = []
    for _ in range(steps):
        mid = (lo + hi) / 2 if study else leakage_search.get_midpoint(lo, hi)
        if mid not in evaluated:
            raise ValueError(f"Bisection midpoint {mid} is missing from the evaluated decays.")
        means[mid] = evaluated[mid]
        sequence.append(mid)
        lo, hi = keep_half(lo, hi, mid, means)
    return sequence


def plot_leakage_search(summary: dict[str, Any], steps: int = 5) -> tuple[Figure, Figure]:
    """(bisection step vs accuracy, every tested decay vs accuracy), seed std as error bars."""
    evaluated = {float(k): v for k, v in summary["evaluated"].items()}
    means = {d: v["mean"] for d, v in evaluated.items()}
    sequence = get_search_sequence(means, steps)

    fig_steps, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.errorbar(
        range(1, steps + 1),
        [evaluated[d]["mean"] for d in sequence],
        yerr=[evaluated[d]["std"] for d in sequence],
        marker="o",
        capsize=2,
    )
    for step, decay in enumerate(sequence, start=1):
        ax.annotate(
            f"{decay:.4g}",
            (step, evaluated[decay]["mean"]),
            fontsize="xx-small",
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xlim(1, steps)
    ax.set_xlabel("bisection step")
    ax.set_ylabel("final average accuracy")
    ax.set_title("Bisection steps (mean, std over seeds)", fontsize="small")

    fig_decay, ax = plt.subplots(figsize=(3.2, 2.4))
    decays = sorted(evaluated)
    bisected = set(sequence)
    for decay in decays:
        ax.errorbar(
            decay,
            evaluated[decay]["mean"],
            yerr=evaluated[decay]["std"],
            marker="s" if decay in bisected else "o",
            color="C1" if decay in bisected else "C0",
            capsize=2,
        )
    ax.axvline(
        summary["best_decay"],
        color="gray",
        linestyle=":",
        label=f"best {summary['best_decay']:.4g}",
    )
    ax.set_xlim(decays[0], decays[-1])
    ax.set_xlabel("decay (0.99 stands in for 1)" if is_study_search(means) else "decay")
    ax.set_ylabel("final average accuracy")
    ax.set_title("Every tested decay (grid blue, bisection orange)", fontsize="small")
    ax.legend(fontsize="x-small")
    return fig_steps, fig_decay


# --- driver ----------------------------------------------------------------------------------


def _save(fig: Figure, directory: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        pu.save_figure(fig, directory / f"{name}.{suffix}", dpi=SAVE_DPI, transparent=False)
    plt.close(fig)
    print(f"saved {directory / name}.png")


def main(launches: list[Path], leakage: Path | None, out_dir: Path) -> None:
    """Writes every figure plus `correlations.json` and `completeness.txt` into a new `out_dir`.

    Raises:
        FileExistsError: if `out_dir` exists, so earlier figures are never overwritten.
    """
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; choose a new directory.")
    pu.plot_setup()
    groups = group_by_cell(pu.load_runs(*launches))
    problems = check_complete(groups)
    out_dir.mkdir(parents=True)
    (out_dir / "completeness.txt").write_text(
        "\n".join(problems) + ("\n" if problems else "complete\n")
    )
    for problem in problems:
        print("INCOMPLETE:", problem)

    correlations: list[Correlation] = []
    for protocol in PROTOCOLS:
        for width in WIDTHS:
            _save(
                plot_layer_histograms(groups, protocol, width),
                out_dir,
                f"{protocol}_layer_hist_w{width}",
            )
            _save(
                plot_network_histograms(groups, protocol, width),
                out_dir,
                f"{protocol}_network_hist_w{width}",
            )
        gini_mean = get_cell_values(groups, protocol, get_pooled_gini("mean"))
        gini_var = get_cell_values(groups, protocol, get_pooled_gini("var"))
        accuracy = get_cell_values(groups, protocol, get_final_accuracy)
        _save(
            plot_heatmap(gini_mean[..., 0], f"{protocol}: Gini of mean activity", "Gini"),
            out_dir,
            f"{protocol}_gini_mean",
        )
        _save(
            plot_heatmap(gini_var[..., 0], f"{protocol}: Gini of activity variance", "Gini"),
            out_dir,
            f"{protocol}_gini_var",
        )
        _save(
            plot_heatmap(accuracy[..., 0], f"{protocol}: final accuracy", "accuracy"),
            out_dir,
            f"{protocol}_accuracy",
        )
        _save(
            plot_heatmap(
                accuracy[..., 1], f"{protocol}: between-seed variance of final accuracy", "variance"
            ),
            out_dir,
            f"{protocol}_accuracy_variance",
        )
        points = get_ratio_points(groups, protocol)
        rows = get_correlations(points, protocol)
        correlations.extend(rows)
        _save(
            plot_inhibition_correlation(points, protocol, rows),
            out_dir,
            f"{protocol}_inhibition_correlation",
        )
    (out_dir / "correlations.json").write_text(
        json.dumps([vars(c) for c in correlations], indent=2)
    )

    if leakage is not None:
        summary = json.loads(leakage.read_text())
        fig_steps, fig_decay = plot_leakage_search(summary)
        _save(fig_steps, out_dir, "leakage_bisection_steps")
        _save(fig_decay, out_dir, "leakage_all_decays")
        best = summary["evaluated"][str(summary["best_decay"])]
        print(
            f"best decay {summary['best_decay']}: mean {best['mean']:.4f}, std {statistics.pstdev(best['per_seed']):.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launches", nargs="+", type=Path, help="main-comparison launch directories")
    parser.add_argument("--leakage", type=Path, default=None, help="results/leakage_search.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="must not exist yet")
    arguments = parser.parse_args()
    main(arguments.launches, arguments.leakage, arguments.out_dir)

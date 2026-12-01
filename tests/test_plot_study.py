"""Tests for plot_study.py on synthetic run files (arrays written directly, no training)."""

import dataclasses
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from fakes import make_config

from lib.incremental_scan import matched_channels
from lib.run_config import RunConfig
from lib.run_store import Launch, RunArray, write_run
from plot_utils import plotting_utils as pu
from plots import plot_study as ps
from utils import leakage_search

SEEDS = (11, 12, 13, 14, 15)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _activity(rng: np.random.Generator, layers: list[str], neurons: int) -> dict[str, RunArray]:
    arrays = {"activity/train_count": RunArray(np.array([10, 10, 10]), ("stage",))}
    for layer in layers:
        for prefix in ("train_mean", "train_var", "test_mean", "test_var"):
            data = rng.uniform(0.1, 1.0, size=(3, neurons))
            arrays[f"activity/{prefix}/{layer}"] = RunArray(data, ("stage", "neuron"))
    return arrays


def _write(launch: Launch, protocol: str, width: int, network: str, seed: int, accuracy: float):
    rng = np.random.default_rng(seed + width)
    config: RunConfig
    if network == "CNN control":
        config = RunConfig(
            name="x", sweep_axis="base", model_kind="cnn", epochs_per_stage=1,
            channels=matched_channels(width),
        )  # fmt: skip
        layers = ["conv1", "conv2"]
    else:
        overrides: dict = {"hidden_sizes": (width, width)}
        if network == "leaky ai2":
            overrides.update(layer_kind="leaky", T=1)
        elif network == "FCNN control":
            overrides.update(T=1)
        else:
            overrides.update(T=5, ai2_variant="ai2_gate")
        config = make_config("x", **overrides)
        layers = ["hidden_layers.0", "hidden_layers.1"]
    name = f"{protocol}_w{width}_{network.replace(' ', '_')}_s{seed}"
    config = dataclasses.replace(config, name=name, seed=seed, protocol=protocol)
    arrays = _activity(rng, layers, width)
    if network in ("unrolled ai2", "leaky ai2"):
        for layer in layers:
            inhibition = rng.uniform(0.1, 0.9, size=3)
            arrays[f"inhibition/test_mean/{layer}"] = RunArray(inhibition, ("stage",))
    write_run(
        launch, config, arrays, config_name=name,
        metrics={"final_avg_accuracy": accuracy}, started_at="now", device="cpu",
    )  # fmt: skip


@pytest.fixture
def groups(launch: Launch):
    rng = np.random.default_rng(0)
    for protocol in ps.PROTOCOLS:
        for width in ps.WIDTHS:
            for network in ps.NETWORKS:
                for seed in SEEDS:
                    _write(launch, protocol, width, network, seed, float(rng.uniform(0.2, 0.9)))
    return ps.group_by_cell(pu.load_runs(launch.directory))


def test_grouping_width_and_network(groups) -> None:
    assert set(groups) == {(p, w, n) for p in ps.PROTOCOLS for w in ps.WIDTHS for n in ps.NETWORKS}
    assert [r.meta["config"]["seed"] for r in groups[("cumulative", 4, "CNN control")]] == list(
        SEEDS
    )
    assert ps.check_complete(groups) == []


def test_check_complete_reports_missing_seed(groups) -> None:
    groups[("single_class", 8, "leaky ai2")].pop()
    assert ps.check_complete(groups) == ["single_class, W=8, leaky ai2: 4 runs, expected 5"]


def test_cnn_width_with_unmatched_channels_raises(groups) -> None:
    run = groups[("cumulative", 2, "CNN control")][0]
    run.meta["config"]["channels"] = [99, 99]
    with pytest.raises(ValueError, match="match none"):
        ps.get_width(run)


def test_gini_known_values() -> None:
    assert ps.gini(np.array([1.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert ps.gini(np.array([0.0, 0.0, 0.0, 1.0])) == pytest.approx(0.75)
    assert ps.gini(np.zeros(4)) == 0.0
    assert ps.gini(np.array([5.0])) == 0.0


def test_gini_rejects_empty_and_negative() -> None:
    with pytest.raises(ValueError, match="at least one"):
        ps.gini(np.array([]))
    with pytest.raises(ValueError, match="non-negative"):
        ps.gini(np.array([1.0, -0.1]))


def test_correlate_known_and_degenerate() -> None:
    x = np.arange(6.0)
    r, p, rho, p_s = ps.correlate(x, 2 * x + 1)
    assert r == pytest.approx(1.0) and rho == pytest.approx(1.0)
    assert p < 0.01 and p_s < 0.01
    assert all(np.isnan(v) for v in ps.correlate(x, np.ones(6)))
    assert all(np.isnan(v) for v in ps.correlate(x[:2], x[:2]))


def test_ratio_points_match_control_of_same_seed(groups) -> None:
    points = ps.get_ratio_points(groups, "cumulative")
    assert len(points) == 2 * 5 * len(ps.WIDTHS)
    point = next(p for p in points if p.width == 4 and p.network == "leaky ai2")
    run = next(
        r for r in groups[("cumulative", 4, "leaky ai2")] if r.meta["config"]["seed"] == point.seed
    )
    control = next(
        r
        for r in groups[("cumulative", 4, "FCNN control")]
        if r.meta["config"]["seed"] == point.seed
    )
    assert point.ratio == pytest.approx(ps.get_final_accuracy(run) / ps.get_final_accuracy(control))
    assert point.inhibition == pytest.approx(ps.get_final_inhibition(run))


def test_ratio_points_errors(groups) -> None:
    groups[("cumulative", 2, "FCNN control")].pop()
    with pytest.raises(ValueError, match="No FCNN control"):
        ps.get_ratio_points(groups, "cumulative")


def test_ratio_points_zero_control(groups) -> None:
    groups[("cumulative", 2, "FCNN control")][0].meta["metrics"]["final_avg_accuracy"] = 0.0
    with pytest.raises(ValueError, match="is 0"):
        ps.get_ratio_points(groups, "cumulative")


def test_final_inhibition_of_control_raises(groups) -> None:
    with pytest.raises(ValueError, match="no inhibition"):
        ps.get_final_inhibition(groups[("cumulative", 2, "FCNN control")][0])


def test_correlation_rows_cover_widths_and_scopes(groups) -> None:
    rows = ps.get_correlations(ps.get_ratio_points(groups, "cumulative"), "cumulative")
    assert len(rows) == 5 * 3
    pooled = next(r for r in rows if r.width == 2 and r.scope == "all")
    assert pooled.n == 10
    assert next(r for r in rows if r.width is None and r.scope == "leaky ai2").n == 20


def test_train_activity_pools_stages(groups) -> None:
    run = groups[("cumulative", 2, "FCNN control")][0]
    train = ps.get_train_activity(run)
    assert list(train) == ["hidden_layers.0", "hidden_layers.1"]
    stage_means = run.array("activity/train_mean/hidden_layers.0").read()
    np.testing.assert_allclose(train["hidden_layers.0"], stage_means.mean(axis=0))


def test_histogram_figures_share_y_and_set_x_limits(groups) -> None:
    fig = ps.plot_layer_histograms(groups, "cumulative", 4)
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 4 * 2  # four networks, two layers each
    assert len({ax.get_ylim() for ax in visible}) == 1
    assert len({ax.get_xlim() for ax in visible}) == 1
    low, high = visible[0].get_xlim()
    assert 0.1 <= low < high <= 1.0
    fig = ps.plot_network_histograms(groups, "single_class", 8)
    assert len(fig.axes) == 4
    assert len({ax.get_ylim() for ax in fig.axes}) == 1
    assert len({ax.get_xlim() for ax in fig.axes}) == 1


def test_heatmap_tables(groups) -> None:
    table = ps.get_cell_values(groups, "cumulative", ps.get_final_accuracy)
    assert table.shape == (4, 4, 2)
    accuracies = [ps.get_final_accuracy(r) for r in groups[("cumulative", 2, "leaky ai2")]]
    assert table[0, 1, 0] == pytest.approx(np.mean(accuracies))
    assert table[0, 1, 1] == pytest.approx(np.var(accuracies))
    gini_table = ps.get_cell_values(groups, "cumulative", ps.get_pooled_gini("mean"))
    assert np.isfinite(gini_table).all() and (gini_table[..., 0] >= 0).all()
    ps.plot_heatmap(gini_table[..., 0], "t", "Gini")


def test_heatmap_with_missing_cell_does_not_crash() -> None:
    table = np.full((4, 4), np.nan)
    table[0, 0] = 0.5
    ps.plot_heatmap(table, "t", "x")


def test_search_sequence_missing_midpoint_raises() -> None:
    grid_only = {0.0: 0.1, 0.25: 0.3, 0.5: 0.5, 0.75: 0.4, 0.99: 0.2}
    with pytest.raises(ValueError, match="missing"):
        ps.get_search_sequence(grid_only, 1)


def test_search_sequence_rebuilds_midpoints() -> None:
    means = {0.0: 0.1, 0.25: 0.3, 0.5: 0.5, 0.75: 0.4, 0.99: 0.2}
    means.update({0.625: 0.45, 0.5625: 0.48, 0.53125: 0.49, 0.515625: 0.5, 0.5078125: 0.5})
    # Pair (0.5, 0.75): mid 0.625 (0.45) -> halves 0.5+0.45 >= 0.45+0.75? no: 0.95 vs 0.85, keep low.
    assert ps.get_search_sequence(means, 3) == [0.625, 0.5625, 0.53125]


def _open_interval_means() -> tuple[dict[float, float], list[float]]:
    """Means of the open-interval search: the best pair is (GRID[3], GRID[4]) and then bisected."""
    means = dict(zip(leakage_search.GRID, (0.1, 0.3, 0.5, 0.6, 0.55), strict=True))
    lo, hi = leakage_search.GRID[3], leakage_search.GRID[4]
    midpoints = []
    for _ in range(3):
        mid = leakage_search.get_midpoint(lo, hi)
        midpoints.append(mid)
        means[mid] = 0.7
        lo, hi = leakage_search.keep_half(lo, hi, mid, means)
    return means, midpoints


def test_search_sequence_replays_the_open_interval_search() -> None:
    means, midpoints = _open_interval_means()

    assert not ps.is_study_search(means)
    assert ps.get_search_sequence(means, 3) == midpoints


def test_search_sequence_of_the_open_interval_search_needs_its_midpoints() -> None:
    means, _ = _open_interval_means()
    del means[leakage_search.get_midpoint(leakage_search.GRID[3], leakage_search.GRID[4])]

    with pytest.raises(ValueError, match="missing"):
        ps.get_search_sequence(means, 1)


def test_open_interval_leakage_figures() -> None:
    means, _ = _open_interval_means()
    summary = {
        "best_decay": 0.97,
        "evaluated": {
            str(d): {"mean": m, "std": 0.01, "per_seed": [m] * 5} for d, m in means.items()
        },
    }

    steps, decays = ps.plot_leakage_search(summary, steps=3)

    assert steps.axes[0].get_xlim() == (1, 3)
    assert decays.axes[0].get_xlabel() == "decay"


def test_leakage_figures() -> None:
    means = {0.0: 0.1, 0.25: 0.3, 0.5: 0.5, 0.75: 0.4, 0.99: 0.2}
    means.update({0.625: 0.45, 0.5625: 0.48, 0.53125: 0.49, 0.515625: 0.5, 0.5078125: 0.5})
    summary = {
        "best_decay": 0.5,
        "evaluated": {
            str(d): {"mean": m, "std": 0.01, "per_seed": [m] * 5} for d, m in means.items()
        },
    }
    steps, decays = ps.plot_leakage_search(summary)
    assert steps.axes[0].get_xlim() == (1, 5)
    assert decays.axes[0].get_xlim() == (0.0, 0.99)


def test_main_writes_figures_and_refuses_existing_dir(
    launch: Launch, groups, tmp_path: Path
) -> None:
    del groups
    out = tmp_path / "plots"
    ps.main([launch.directory], None, out)
    assert (out / "cumulative_gini_mean.png").is_file()
    assert (out / "single_class_inhibition_correlation.pdf").is_file()
    assert (out / "completeness.txt").read_text() == "complete\n"
    assert len(json.loads((out / "correlations.json").read_text())) == 30
    with pytest.raises(FileExistsError):
        ps.main([launch.directory], None, out)

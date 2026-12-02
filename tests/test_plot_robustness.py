"""Tests for plot_robustness.py on synthetic run files (arrays written directly, no training)."""

import dataclasses
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from fakes import make_config, tiny_stage_builder

from lib.experiment_jobs import Job, run_job
from lib.incremental_scan import matched_channels
from lib.run_config import RunConfig
from lib.run_store import Launch, RunArray, write_run
from plot_utils import plotting_utils as pu
from plots import plot_robustness as pr

SEEDS = tuple(range(100, 110))
EPOCHS = 6


@pytest.fixture(autouse=True)
def _close_figures():
    pr._set_style()
    yield
    plt.close("all")


def _write(launch: Launch, width: int, network: str, seed: int, accuracy: float) -> None:
    rng = np.random.default_rng(seed + width)
    overrides: dict = {"hidden_sizes": (width, width)}
    if network == "leaky ai2":
        overrides.update(layer_kind="leaky", T=1, decay=pr.MAIN_DECAY)
    elif network == "FCNN control":
        overrides.update(T=1)
    else:
        overrides.update(T=5, ai2_variant="ai2_gate")
    name = f"w{width}_{network.replace(' ', '_')}_s{seed}"
    config = dataclasses.replace(make_config("x", **overrides), name=name, seed=seed)
    arrays = {
        "accuracy": RunArray(rng.uniform(0.0, 1.0, size=(EPOCHS, 20)), ("epoch", "class")),
        "params/hidden_layers.0.linear.weight": RunArray(
            rng.normal(size=(width, 784)), ("out", "in")
        ),
        "params/hidden_layers.1.linear.weight": RunArray(
            rng.normal(size=(width, width)), ("out", "in")
        ),
        "params/output.weight": RunArray(rng.normal(size=(20, width)), ("out", "in")),
    }
    for layer in ("hidden_layers.0", "hidden_layers.1"):
        for prefix in ("test_mean", "test_var"):
            arrays[f"activity/{prefix}/{layer}"] = RunArray(
                rng.uniform(0.1, 1.0, size=(3, width)), ("stage", "neuron")
            )
    write_run(
        launch, config, arrays, config_name=name,
        metrics={"final_avg_accuracy": accuracy}, started_at="now", device="cpu",
        extra_meta={"stage_digits": [[digit] for digit in reversed(range(20))]},
    )  # fmt: skip


def _accuracy(network: str, width: int, seed_index: int) -> float:
    """FCNN is worst and has one collapsing seed at width 6; ai2 gain is largest at width 9."""
    if network == "FCNN control":
        return 0.1 if (width == 6 and seed_index == 0) else 0.5
    return 0.5 + (0.3 if width == 9 else 0.05) + 0.001 * seed_index


@pytest.fixture
def groups(launch: Launch):
    for width in pr.WIDTHS:
        for network in pr.NETWORKS:
            for index, seed in enumerate(SEEDS):
                _write(launch, width, network, seed, _accuracy(network, width, index))
    return pr.group_main_runs(pu.load_runs(launch.directory))


def test_grouping_is_by_width_and_network_sorted_by_seed(groups) -> None:
    assert set(groups) == {(w, n) for w in pr.WIDTHS for n in pr.NETWORKS}
    assert [r.meta["config"]["seed"] for r in groups[(4, "leaky ai2")]] == list(SEEDS)
    assert pr.check_complete(groups) == []


def test_check_complete_reports_a_missing_seed_and_unpaired_seed_sets(groups) -> None:
    groups[(8, "leaky ai2")].pop()

    problems = pr.check_complete(groups)

    assert "W=8, leaky ai2: 9 runs, expected 10" in problems
    assert any("not paired" in p for p in problems)


def test_a_cnn_run_is_refused(launch: Launch) -> None:
    config = RunConfig(
        name="cnn", sweep_axis="base", model_kind="cnn", epochs_per_stage=1,
        channels=matched_channels(4),
    )  # fmt: skip
    write_run(
        launch, config, {"accuracy": RunArray(np.zeros((1, 1)), ("e", "c"))},
        config_name="cnn", metrics={"final_avg_accuracy": 0.0}, started_at="now", device="cpu",
    )  # fmt: skip

    with pytest.raises(ValueError, match="CNN control"):
        pr.group_main_runs(pu.load_runs(launch.directory))


def test_accuracy_table_has_widths_networks_seeds_axes(groups) -> None:
    table = pr.get_accuracy_table(groups, pr.WIDTHS)

    assert table.shape == (9, 3, 10)
    assert table[2, 0, 0] == 0.1  # W=6, FCNN, first seed
    assert table[2, 0, 1] == 0.5


def test_advantage_is_largest_at_width_9_and_ties_pick_the_smaller_width(groups) -> None:
    table = pr.get_accuracy_table(groups, pr.WIDTHS)

    advantage = pr.get_advantage(table)

    assert pr.choose_width(pr.WIDTHS, advantage) == 9
    assert pr.choose_width((4, 5), np.array([0.2, 0.2])) == 4


def test_underperformers_are_fcnn_runs_below_the_lowest_ai2_mean(groups) -> None:
    table = pr.get_accuracy_table(groups, pr.WIDTHS)

    result = pr.get_underperformers(groups, table, pr.WIDTHS)

    # FCNN runs are at most 0.5 and the lowest ai2 mean is at least 0.55 at every width, so all
    # FCNN runs are below the threshold, including the collapsed seed at width 6.
    assert set(result) == set(pr.WIDTHS)
    assert next(r.meta["config"]["seed"] for r in result[6]) == SEEDS[0]
    assert len(result[9]) == 10


def test_no_underperformers_when_fcnn_matches_ai2(groups) -> None:
    table = np.full((9, 3, 10), 0.5)

    assert pr.get_underperformers(groups, table, pr.WIDTHS) == {}


def test_drawn_seeds_are_reproducible_distinct_and_ascending() -> None:
    first = pr.draw_seeds(SEEDS)

    assert first == pr.draw_seeds(SEEDS)
    assert first == sorted(first)
    assert len(set(first)) == 5
    assert set(first) <= set(SEEDS)
    # Pinned: a change of the draw would change which seeds the published figures show.
    assert first == [102, 103, 104, 105, 107]


def test_drawing_more_seeds_than_exist_is_refused() -> None:
    with pytest.raises(ValueError, match="Cannot draw 5 of 3"):
        pr.draw_seeds((1, 2, 3))


def test_plateau_holds_the_decays_within_one_standard_error_of_the_best() -> None:
    evaluated = {
        "0.5": {"mean": 0.70, "std": 0.05, "per_seed": [0.7] * 5},
        "0.9": {"mean": 0.80, "std": 0.02, "per_seed": [0.8] * 5},
        "0.95": {"mean": 0.795, "std": 0.02, "per_seed": [0.8] * 5},
        "0.99": {"mean": 0.78, "std": 0.02, "per_seed": [0.8] * 5},
    }

    # standard error of the best is 0.02 / sqrt(5) = 0.0089, so only 0.9 and 0.95 are in
    assert pr.get_plateau(evaluated) == [0.9, 0.95]


def test_network_inputs_chain_into_a_drawable_network(groups) -> None:
    weights, mean, var = pr.get_network_inputs(groups[(7, "unrolled ai2")][0])

    assert [w.shape for w in weights] == [(7, 784), (7, 7), (20, 7)]
    assert mean[0] is None and mean[-1] is None
    assert len(mean) == len(var) == 4
    assert mean[1] is not None
    assert mean[1].shape == (7,)


def test_network_inputs_use_the_last_stage_of_the_test_pass(groups) -> None:
    run = groups[(7, "leaky ai2")][0]

    _, mean, _ = pr.get_network_inputs(run)

    np.testing.assert_array_equal(
        mean[1], run.array("activity/test_mean/hidden_layers.0").read()[-1]
    )


def _summary(best: float) -> dict:
    evaluated = {
        str(d): {"mean": 0.8 - abs(d - best), "std": 0.01, "per_seed": [0.8] * 5}
        for d in (0.5, 0.81197, 0.92929, 0.97341, 0.99)
    }
    return {"best_decay": best, "evaluated": evaluated}


def test_figures_build_and_keep_accuracy_on_the_unit_interval(groups) -> None:
    table = pr.get_accuracy_table(groups, pr.WIDTHS)
    summaries = {w: _summary(0.97341) for w in (7, 8)}

    fig1 = pr.plot_accuracy_vs_width(table, pr.WIDTHS)
    fig2 = pr.plot_variance_heatmap(table.var(axis=2), pr.WIDTHS)
    runs = groups[(6, "FCNN control")][:3]
    fig3 = pr.plot_underperformers(6, runs, [0.1, 0.2, 0.3])
    fig4 = pr.plot_leakage_accuracy(summaries, zoom=False)
    fig4z = pr.plot_leakage_accuracy(summaries, zoom=True)
    fig6 = pr.plot_best_leakage(summaries)
    cells = {n: groups[(7, n)][0] for n in pr.NETWORKS}
    fig5 = pr.plot_network_figure(100, cells, (0.0, 5.0), (3.0, 20.0), 7)

    assert fig1.axes[0].get_ylim() == (0.0, 1.0)
    assert fig4.axes[0].get_ylim() == (0.0, 1.0)
    assert fig4z.axes[0].get_ylim()[1] <= 1.0
    assert fig6.axes[0].get_ylim() == pytest.approx(pr.SCAN_MEMORY_RANGE)
    assert fig4.axes[0].get_xlim() == pytest.approx(pr.SCAN_MEMORY_RANGE)
    assert fig2.axes[1].get_ylim()[0] == 0.0  # the colour bar starts at variance 0
    assert len(fig3.axes) == 3 + 1 + 1  # 2x2 grid (one off) plus the colour bar
    assert len(fig5.axes) == 3 + 3  # three networks plus their colour bars


def test_text_in_every_figure_is_at_least_seven_points(groups) -> None:
    table = pr.get_accuracy_table(groups, pr.WIDTHS)
    cells = {n: groups[(7, n)][0] for n in pr.NETWORKS}
    figures = [
        pr.plot_accuracy_vs_width(table, pr.WIDTHS),
        pr.plot_variance_heatmap(table.var(axis=2), pr.WIDTHS),
        pr.plot_network_figure(100, cells, (0.0, 5.0), (3.0, 20.0), 7),
        pr.plot_underperformers(6, groups[(6, "FCNN control")][:3], [0.1, 0.2, 0.3]),
        pr.plot_leakage_accuracy({7: _summary(0.97341)}, zoom=False),
        pr.plot_best_leakage({7: _summary(0.97341), 8: _summary(0.99)}),
    ]

    sizes = {
        float(t.get_fontsize()) for fig in figures for t in fig.findobj(plt.Text) if t.get_text()
    }

    assert min(sizes) >= 7.0


def test_main_writes_figures_and_a_summary_and_refuses_an_existing_directory(
    groups, launch: Launch, tmp_path: Path
) -> None:
    leakage = []
    for width in (7, 8):
        path = tmp_path / f"leakage_search_open_interval_w{width}.json"
        path.write_text(json.dumps(_summary(0.97341)))
        leakage.append(path)
    out_dir = tmp_path / "plots"

    pr.main([launch.directory], leakage, out_dir)

    names = {p.name for p in out_dir.iterdir()}
    assert "goal1_accuracy_vs_width.png" in names
    assert "goal2_seed_variance.pdf" in names
    assert "goal6_best_leakage_vs_width.png" in names
    assert "goal3_fcnn_underperformers_w6.png" in names
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["chosen_width"] == 9
    assert len(summary["shown_seeds"]) == 5
    assert sum(n.startswith("goal5_network_w9_seed") and n.endswith(".png") for n in names) == 5
    assert summary["leakage"]["7"]["best_decay"] == 0.97341
    with pytest.raises(FileExistsError):
        pr.main([launch.directory], leakage, out_dir)


def test_main_refuses_incomplete_runs(launch: Launch, tmp_path: Path) -> None:
    _write(launch, 4, "leaky ai2", SEEDS[0], 0.5)

    with pytest.raises(ValueError, match="incomplete main runs"):
        pr.main([launch.directory], [], tmp_path / "plots")


def test_choose_width_warns_when_no_width_has_an_advantage() -> None:
    with pytest.warns(UserWarning, match="No width has an ai2 advantage"):
        assert pr.choose_width((4, 5), np.array([-0.1, -0.3])) == 4


def test_class_order_is_the_flattened_stage_digits(groups) -> None:
    run = groups[(4, "FCNN control")][0]

    assert pr.get_class_order(run) == list(reversed(range(20)))


def test_underperformer_heatmap_lists_classes_in_order_of_introduction(groups) -> None:
    run = groups[(6, "FCNN control")][0]

    fig = pr.plot_underperformers(6, [run], [0.1])

    shown = np.asarray(fig.axes[0].images[0].get_array())
    accuracy = run.array("accuracy").read()
    np.testing.assert_array_equal(shown[0], accuracy[:, 19])  # class 19 came first
    np.testing.assert_array_equal(shown[19], accuracy[:, 0])


def test_leakage_error_bars_are_the_population_sd_of_the_per_seed_accuracies() -> None:
    evaluated = {"0.5": {"mean": 0.5, "std": 99.0, "per_seed": [0.4, 0.6]}}

    _, mean, std = pr._sorted_points(evaluated)

    assert mean[0] == pytest.approx(0.5)
    assert std[0] == pytest.approx(0.1)  # ddof=0, not the stored sample sd


def test_a_trained_leaky_run_feeds_the_network_plot(launch: Launch) -> None:
    config = dataclasses.replace(
        make_config("real", layer_kind="leaky", T=1, hidden_sizes=(3, 3)), name="real"
    )
    job = Job(config, (0,), launch, stage_builder=tiny_stage_builder, verbose=False)
    assert run_job(job).error is None
    [run] = pu.load_runs(launch.directory)

    weights, mean, var = pr.get_network_inputs(run)

    assert [w.shape[0] for w in weights] == [3, 3, 10]
    assert len(mean) == len(var) == len(weights) + 1
    plt.close(pr.plot_network_figure(0, dict.fromkeys(pr.NETWORKS, run), (0.0, 1.0), (1.0, 5.0), 3))


def _rewrite_config(run, **changes) -> None:
    run.meta["config"].update(changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"protocol": "single_class"}, "protocol 'single_class'"),
        ({"examples_per_epoch": 6000}, "examples_per_epoch 6000"),
        ({"decay": 0.5}, "decay 0.5"),
    ],
)
def test_runs_that_are_not_main_runs_are_refused(groups, changes: dict, message: str) -> None:
    run = groups[(4, "leaky ai2")][0]
    _rewrite_config(run, **changes)

    with pytest.raises(ValueError, match=message):
        pr.group_main_runs([run])

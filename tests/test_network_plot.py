"""Tests for the network plot: relative values stay finite, and the drawing handles edge cases."""

from itertools import pairwise
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.patches import Circle

from lib.autapse import AutapticLayer, LeakyLayer
from lib.models import FCNN_AI2
from lib.run_store import RunArray
from plot_utils import plotting_utils as pu
from plot_utils.network_plot import (
    get_input_scale,
    get_relative_activity,
    get_squared_cv,
    get_weight_scale,
    plot_network,
)
from plots.plot_network import get_network_arrays


@pytest.fixture(autouse=True)
def _close_figures():
    pu.plot_setup()
    yield
    plt.close("all")


def _network(widths: tuple[int, ...], activity: float | None = 1.0):
    """Random weights for `widths` (input first) and constant activity on the hidden layers."""
    rng = np.random.default_rng(0)
    weights = [rng.normal(size=(out, inp)) for inp, out in pairwise(widths)]
    means: list[np.ndarray | None] = [None]
    variances: list[np.ndarray | None] = [None]
    for width in widths[1:-1]:
        means.append(None if activity is None else np.full(width, activity))
        variances.append(None if activity is None else np.full(width, 0.5 * (activity or 0)))
    return weights, [*means, None], [*variances, None]


def _discs(ax) -> list[Circle]:
    return [p for p in ax.patches if isinstance(p, Circle) and np.asarray(p.get_facecolor())[3] > 0]


def _outlines(ax) -> list[Circle]:
    return [
        p for p in ax.patches if isinstance(p, Circle) and np.asarray(p.get_facecolor())[3] == 0
    ]


def test_relative_activity_has_mean_one_and_keeps_none_layers() -> None:
    relative = get_relative_activity([None, np.array([1.0, 3.0]), np.array([2.0]), None])

    assert relative[0] is None
    assert relative[3] is None
    assert relative[1] is not None
    assert relative[2] is not None
    assert np.concatenate([relative[1], relative[2]]).mean() == pytest.approx(1.0)


def test_relative_activity_of_zero_activity_everywhere_is_zero_and_finite() -> None:
    relative = get_relative_activity([np.zeros(3), np.zeros(2)])

    assert all(r is not None and np.all(r == 0.0) for r in relative)


def test_relative_activity_of_constant_activity_is_one() -> None:
    relative = get_relative_activity([np.full(3, 0.4), np.full(2, 0.4)])

    assert all(r is not None and np.allclose(r, 1.0) for r in relative)


def test_relative_activity_of_nothing_recorded_is_empty_or_none() -> None:
    assert get_relative_activity([]) == []
    assert get_relative_activity([None, None]) == [None, None]
    assert get_relative_activity([np.array([])])[0].size == 0  # ty: ignore[unresolved-attribute]


def test_squared_cv_is_variance_over_squared_mean_and_zero_for_silent_neurons() -> None:
    cv = get_squared_cv([np.array([2.0, 0.0, 1.0])], [np.array([1.0, 0.0, 3.0])])

    assert cv[0] is not None
    assert cv[0].tolist() == [0.25, 0.0, 3.0]


def test_squared_cv_is_finite_for_constant_activity() -> None:
    cv = get_squared_cv([np.full(4, 0.7)], [np.zeros(4)])

    assert cv[0] is not None
    assert np.all(cv[0] == 0.0)


def test_squared_cv_refuses_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        get_squared_cv([np.zeros(3)], [np.zeros(2)])
    with pytest.raises(ValueError, match="layers"):
        get_squared_cv([np.zeros(3)], [])


def test_empty_network_draws_nothing_and_returns_the_axes() -> None:
    _, ax = plt.subplots()

    assert plot_network([], [], [], ax=ax) is ax
    assert len(ax.patches) == 0
    assert len(ax.lines) == 0


def test_single_layer_network_has_input_and_output_only() -> None:
    weights, mean, var = _network((5, 3))

    ax = plot_network(weights, mean, var)

    assert len(_outlines(ax)) == 5 + 3  # nothing recorded: grey outlines, no discs
    assert _discs(ax) == []
    assert len(ax.figure.axes) == 1  # no colour bar without recorded activity


def test_zero_activity_everywhere_keeps_every_neuron_visible() -> None:
    weights, mean, var = _network((4, 3, 2, 2), activity=0.0)

    ax = plot_network(weights, mean, var)

    assert _discs(ax) == []
    assert len(_outlines(ax)) == 4 + 3 + 2 + 2  # silent hidden neurons are outlines too


def test_constant_activity_gives_equal_discs_of_the_reference_radius() -> None:
    weights, mean, var = _network((4, 3, 2, 2), activity=0.6)

    ax = plot_network(weights, mean, var)
    radii = {round(c.get_radius(), 9) for c in _discs(ax)}

    assert len(_discs(ax)) == 3 + 2
    assert len(radii) == 1


def test_disc_area_is_proportional_to_relative_activity() -> None:
    weights, _, _ = _network((4, 3, 2))
    mean = [None, np.array([1.0, 3.0, 5.0]), None]
    var = [None, np.array([0.1, 0.1, 0.1]), None]

    ax = plot_network(weights, mean, var)
    areas = [
        c.get_radius() ** 2
        for c in sorted(_discs(ax), key=lambda c: float(np.asarray(c.center)[1]))
    ]

    assert [a / min(areas) for a in sorted(areas)] == pytest.approx([1, 3, 5])
    # the mean activity is 3, so the middle neuron has relative activity 1 (reference radius)
    spacing = 2.0 / 4
    assert sorted(a**0.5 for a in areas)[1] == pytest.approx(spacing / 4)


def test_neuron_with_zero_activity_among_active_ones_is_an_outline() -> None:
    weights, _, _ = _network((4, 3, 2))
    mean = [None, np.array([0.0, 1.0, 2.0]), None]
    var = [None, np.array([0.0, 0.1, 0.1]), None]

    ax = plot_network(weights, mean, var)

    assert len(_discs(ax)) == 2
    assert any(np.asarray(c.get_edgecolor())[3] > 0 for c in _outlines(ax))


def test_wide_input_is_drawn_as_a_block_and_colour_bar_uses_shared_limits() -> None:
    weights, mean, var = _network((784, 4, 3))

    ax = plot_network(weights, mean, var, cv_limits=(0.0, 10.0))

    assert len(_outlines(ax)) == 3  # output only: the input is a block, not 784 nodes
    assert len(ax.figure.axes) == 2
    assert ax.figure.axes[1].get_ylim() == (0.0, 10.0)


def test_edges_are_limited_and_negative_weights_are_dashed() -> None:
    weights, mean, var = _network((3, 6, 6, 2))

    ax = plot_network(weights, mean, var, max_edges=5)

    layer_edges = [ln for ln in ax.lines if np.asarray(ln.get_xdata())[0] >= 1.0]
    assert len(layer_edges) <= 5 * 2 + 5 * 1  # hidden 1 -> hidden 2 and hidden 2 -> output
    assert {ln.get_linestyle() for ln in ax.lines} <= {"-", (0, (2, 2)), "--"}


def test_mismatched_layers_are_refused() -> None:
    with pytest.raises(ValueError, match="inputs"):
        plot_network([np.zeros((3, 4)), np.zeros((2, 5))], [None] * 3, [None] * 3)
    with pytest.raises(ValueError, match="activity entries"):
        plot_network([np.zeros((3, 4))], [None], [None])


def test_example_script_takes_the_final_stage_of_the_stored_activity() -> None:
    model = FCNN_AI2(
        T=1, ai2_variant="ai2_gate", activation_scheme="relu_sigmoid", hidden_sizes=(3, 2)
    )
    activity = {
        f"activity/{kind}/hidden_layers.{k}": RunArray(
            np.stack([np.zeros(width), np.full(width, 1.0 + k)]), ("stage", "neuron")
        )
        for kind in ("train_mean", "train_var")
        for k, width in enumerate((3, 2))
    }

    weights, mean, var = get_network_arrays(model, activity)

    assert [w.shape for w in weights] == [(3, 784), (2, 3), (10, 2)]
    assert mean[0] is None
    assert mean[-1] is None
    assert np.all(mean[1] == 1.0)
    assert np.all(var[2] == 2.0)


def test_works_for_a_leaky_ai2_network_and_the_fcnn_control() -> None:
    for layer_kind in ("leaky", "unrolled"):
        model = FCNN_AI2(
            T=1,
            ai2_variant="ai2_gate",
            activation_scheme="relu_sigmoid",
            hidden_sizes=(5, 4),
            layer_kind=layer_kind,
        )
        torch.manual_seed(0)
        layers = [cast(AutapticLayer | LeakyLayer, layer) for layer in model.hidden_layers]
        weights = [layer.linear.weight.detach().numpy() for layer in layers]
        weights.append(model.output.weight.detach().numpy())
        mean = [None, np.full(5, 0.3), np.full(4, 0.3), None]
        var = [None, np.full(5, 0.05), np.full(4, 0.05), None]

        ax = plot_network(weights, mean, var)

        assert len(_discs(ax)) == 9
        plt.close("all")


def test_edge_line_width_is_proportional_to_the_weight_across_layers() -> None:
    first = np.array([[2.0, 0.0], [0.0, 1.0]])  # layer 1 to 2: largest |w| is 2
    second = np.array([[0.5, 0.0], [0.0, -0.25]])  # layer 2 to output
    first_in = np.ones((2, 2))  # input to layer 1, drawn as individual nodes
    means, variances = [None, np.ones(2), np.ones(2), None], [None, np.ones(2), np.ones(2), None]

    ax = plot_network([first_in, first, second], means, variances, input_nodes=4)

    widths = sorted(
        {round(float(ln.get_linewidth()), 6) for ln in ax.lines if ln.get_linewidth() > 0}
    )
    # |w| = 2 is the network-wide maximum, so 2 -> 1.2 pt, 1 -> 0.6, 0.5 -> 0.3, 0.25 -> 0.15
    assert widths == [0.15, 0.3, 0.6, 1.2]


def test_a_shared_weight_scale_makes_widths_comparable_across_networks() -> None:
    small = [np.ones((2, 2)), np.full((2, 2), 0.5)]
    big = [np.ones((2, 2)), np.full((2, 2), 2.0)]
    activity = [None, np.ones(2), np.ones(2)]

    def widths(weights, scale):
        ax = plot_network(weights, activity, activity, weight_scale=scale)
        return sorted({round(float(ln.get_linewidth()), 6) for ln in ax.lines})

    assert widths(small, 2.0) == [0.3, 0.6]  # |w| 0.5 and 1 against the shared maximum 2
    assert widths(big, 2.0) == [0.6, 1.2]
    assert get_weight_scale(big) == 2.0


def test_a_shared_input_scale_makes_input_edge_widths_comparable_across_networks() -> None:
    def edge_widths(scale_factor: float, input_scale: float | None) -> list[float]:
        weights = [np.full((2, 20), scale_factor), np.ones((2, 2))]
        activity = [None, np.ones(2), np.ones(2)]
        ax = plot_network(weights, activity, activity, input_scale=input_scale)
        return sorted({round(float(ln.get_linewidth()), 6) for ln in ax.lines})

    own = edge_widths(0.1, None)  # the thickest input edge is always the maximum width
    shared = edge_widths(0.1, get_input_scale(np.full((2, 20), 1.0)))

    assert max(own) == 1.2
    assert shared == [
        0.12,
        1.2,
    ]  # 0.1 / 1.0 of the maximum input width; the 1.0 edge is the maximum
    assert get_input_scale(np.array([[3.0, 4.0], [0.0, 1.0]])) == 5.0

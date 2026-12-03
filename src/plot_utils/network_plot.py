"""Draws a network layer by layer: disc area is relative activity, colour is relative variance.

Definitions, with $\\mu_i$ and $v_i$ the recorded mean and variance of neuron $i$'s output:

- Relative activity $\\rho_i = \\mu_i / \\bar\\mu$, where $\\bar\\mu$ is the mean of $\\mu$ over all drawn
  neurons that have a recorded activity (the whole network, not one layer).
  A neuron with exactly the mean activity has $\\rho_i = 1$ and gets the reference radius, and the
  disc area is proportional to $\\rho_i$.
  If $\\bar\\mu = 0$ every $\\rho_i$ is 0.
- Relative variance is the squared coefficient of variation $\\mathrm{CV}^2_i = v_i / \\mu_i^2$
  (the variance divided by the neuron's own squared mean), which colours the disc.
  It is 0 where $\\mu_i = 0$, because the outputs of the layers are non-negative, so a zero mean
  means a constant zero output with zero variance.
  The other candidate, $v_i$ divided by the mean variance over neurons, was not chosen.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, FancyBboxPatch

__all__ = [
    "INPUT_NODES",
    "get_input_scale",
    "get_relative_activity",
    "get_squared_cv",
    "get_weight_scale",
    "plot_network",
]

CMAP = "viridis"
INPUT_NODES = 16  # widest input still drawn as individual nodes
LABEL_FONTSIZE = 7  # points, readable in a single printed column
MAX_EDGE_WIDTH = 1.2  # line width in points of the network's largest |weight|
MIN_RADIUS_SHARE = 0.25  # of the reference radius: the smallest outline, so silent neurons show


def get_relative_activity(means: Sequence[np.ndarray | None]) -> list[np.ndarray | None]:
    """Each neuron's mean activity divided by the mean over all neurons that have one.

    `None` entries (layers without a recorded activity) stay `None` and do not enter the mean.
    All values are 0 if that mean is 0, so the result is always finite.
    """
    recorded = [np.asarray(m, dtype=float).ravel() for m in means if m is not None]
    overall = (
        float(np.concatenate(recorded).mean()) if recorded and sum(map(len, recorded)) else 0.0
    )
    return [
        None
        if m is None
        else (np.asarray(m, dtype=float) / overall if overall > 0.0 else np.zeros(len(m)))
        for m in means
    ]


def get_squared_cv(
    means: Sequence[np.ndarray | None], variances: Sequence[np.ndarray | None]
) -> list[np.ndarray | None]:
    """The squared coefficient of variation, variance over squared mean, per neuron.

    Neurons with a zero mean get 0 (a constant zero output has no variance).

    Raises:
        ValueError: if `means` and `variances` differ in length or in a layer's shape.
    """
    if len(means) != len(variances):
        raise ValueError(f"{len(means)} mean layers but {len(variances)} variance layers")
    out: list[np.ndarray | None] = []
    for m, v in zip(means, variances, strict=True):
        if m is None or v is None:
            out.append(None)
            continue
        m, v = np.asarray(m, dtype=float), np.asarray(v, dtype=float)
        if m.shape != v.shape:
            raise ValueError(f"mean shape {m.shape} differs from variance shape {v.shape}")
        out.append(np.divide(v, m * m, out=np.zeros_like(v), where=m > 0.0))
    return out


def plot_network(
    weights: Sequence[np.ndarray],
    activity_mean: Sequence[np.ndarray | None],
    activity_var: Sequence[np.ndarray | None],
    ax: Axes | None = None,
    *,
    cv_limits: tuple[float, float] | None = None,
    weight_scale: float | None = None,
    input_scale: float | None = None,
    cv_label: str = "squared CV of activity",
    input_nodes: int = INPUT_NODES,
    max_edges: int = 60,
) -> Axes:
    """Draws the network `weights` describe, with activity encoded in each neuron's disc.

    Layers run left to right: input, hidden layers, output.
    `weights[l]` has shape (out, in), as torch's `Linear.weight`; the input width is
    `weights[0].shape[1]`.
    `activity_mean` and `activity_var` have one entry per layer of nodes (`len(weights) + 1`),
    `None` where nothing was recorded, which is the input and the output of the stored run files.
    Such neurons are drawn as grey outlines.

    Encoding: disc area is proportional to the relative activity (`get_relative_activity`), the
    colour (viridis, with a colour bar) is the squared coefficient of variation
    (`get_squared_cv`), and a neuron with zero activity is an outline at 25 % of the reference
    radius so it is not mistaken for a missing neuron.
    The reference radius is a quarter of the node spacing, so discs of relative activity up to 4
    touch but do not overlap their vertical neighbours.

    Layout of the input: an input wider than `input_nodes` is a labelled block, and each hidden
    neuron gets one edge from it, drawn with a width proportional to the L2 norm of that neuron's
    incoming weights.
    Edges between neuron layers: only the `max_edges` strongest weights of a layer are drawn.
    The line width is proportional to |w|, with `weight_scale` (by default the largest |w| of the
    whole network) drawn at `MAX_EDGE_WIDTH`, so the widths compare across the layers of one
    network, and across networks when they share a `weight_scale`.
    The edges from an input block show the L2 norm of a neuron's incoming weights, not one weight,
    scaled by `input_scale`.
    Opacity grows with |w| too, positive weights are solid, and negative weights are dashed.

    Args:
        cv_limits: Colour limits; the default is the minimum and maximum over the drawn neurons
            (pass shared limits to compare several networks).
        cv_label: Label of the colour bar, e.g. to say that the limits clip the colours.
        weight_scale: The |w| drawn at `MAX_EDGE_WIDTH`; the default is the network's largest
            |w| (pass one shared value to compare the edge widths of several networks).
        input_scale: The row norm drawn at `MAX_EDGE_WIDTH` for the edges leaving an input block;
            the default is the network's largest row norm (pass one shared value to compare
            several networks).
        input_nodes: Largest input width still drawn as individual nodes.
        max_edges: Edges drawn per layer of weights.

    Raises:
        ValueError: if the layer shapes do not chain or the activity lists have the wrong length.
    """
    ax = ax if ax is not None else plt.subplots()[1]
    ax.axis("off")
    if len(weights) == 0:
        return ax
    sizes = _get_layer_sizes(weights)
    if len(activity_mean) != len(sizes) or len(activity_var) != len(sizes):
        raise ValueError(f"need {len(sizes)} activity entries, one per layer of nodes")
    relative = get_relative_activity(activity_mean)
    cv = get_squared_cv(activity_mean, activity_var)
    shown = [sizes[0] if sizes[0] <= input_nodes else 1, *sizes[1:]]
    spacing = 2.0 / max(shown)
    ys = [(np.arange(n) - (n - 1) / 2) * spacing for n in shown]
    radius = spacing / 4
    norm = _get_norm(cv, cv_limits)

    block = sizes[0] > input_nodes
    scale = weight_scale if weight_scale is not None else get_weight_scale(weights, block)
    for index, matrix in enumerate(weights):
        _draw_edges(ax, matrix, index, ys, block, max_edges, (scale, input_scale))
    for index, layer_ys in enumerate(ys):
        is_block = index == 0 and sizes[0] > input_nodes
        if is_block:
            _draw_input_block(ax, sizes[0])
        else:
            _draw_nodes(ax, index, layer_ys, relative[index], cv[index], radius, norm)
    _label_layers(ax, len(sizes))
    ax.set_xlim(-0.7, len(sizes) - 0.3)
    ax.set_ylim(-1.0 - 2 * radius - 0.35, 1.0 + 2 * radius)
    if any(c is not None for c in cv):
        ax.figure.colorbar(
            ScalarMappable(norm=norm, cmap=CMAP),
            ax=ax,
            label=cv_label,
            shrink=0.8,
        )
    return ax


def _get_layer_sizes(weights: Sequence[np.ndarray]) -> list[int]:
    sizes = [int(np.asarray(weights[0]).shape[1])]
    for matrix in weights:
        out_size, in_size = np.asarray(matrix).shape
        if in_size != sizes[-1]:
            raise ValueError(
                f"weight matrix expects {in_size} inputs but the layer has {sizes[-1]}"
            )
        sizes.append(int(out_size))
    return sizes


def _get_norm(cv: Sequence[np.ndarray | None], limits: tuple[float, float] | None) -> Normalize:
    if limits is not None:
        return Normalize(*limits)
    values = np.concatenate([c for c in cv if c is not None] or [np.zeros(1)])
    low, high = float(values.min()), float(values.max())
    return Normalize(low, high if high > low else low + 1.0)


def get_weight_scale(weights: Sequence[np.ndarray], block: bool = False) -> float:
    """The largest |w| among the weights drawn one by one, so one scale serves every layer.

    The input block's edges show a row norm, a different quantity, and scale on their own.
    `block` says whether the input is drawn as such a block, which is the case for an input
    wider than `plot_network`'s `input_nodes`.
    """
    drawn = weights[1:] if block else weights
    largest = max((float(np.abs(np.asarray(m)).max()) for m in drawn), default=0.0)
    return largest or 1.0


def get_input_scale(matrix: np.ndarray) -> float:
    """The largest L2 norm of a neuron's incoming weights, the scale of an input block's edges."""
    return float(np.linalg.norm(np.asarray(matrix, dtype=float), axis=1).max()) or 1.0


def _draw_edges(
    ax: Axes,
    matrix: np.ndarray,
    index: int,
    ys: Sequence[np.ndarray],
    block: bool,
    max_edges: int,
    scales: tuple[float, float | None],
) -> None:
    scale, input_scale = scales
    matrix = np.asarray(matrix, dtype=float)
    if index == 0 and block:
        strength = np.linalg.norm(matrix, axis=1)
        norm_scale = input_scale if input_scale is not None else get_input_scale(matrix)
        for j, value in enumerate(strength):
            _draw_line(ax, (0.12, 0.0), (1.0, ys[1][j]), value / norm_scale, solid=True)
        return
    flat = np.abs(matrix).ravel()
    for flat_index in np.argsort(-flat, kind="stable")[:max_edges]:
        j, i = divmod(int(flat_index), matrix.shape[1])
        _draw_line(
            ax,
            (float(index), ys[index][i]),
            (float(index + 1), ys[index + 1][j]),
            flat[flat_index] / scale,
            solid=matrix[j, i] >= 0.0,
        )


def _draw_line(
    ax: Axes, start: tuple[float, float], end: tuple[float, float], share: float, solid: bool
) -> None:
    ax.plot(
        [start[0], end[0]],
        [start[1], end[1]],
        color="black",
        alpha=0.1 + 0.6 * share,
        linewidth=MAX_EDGE_WIDTH * share,
        linestyle="-" if solid else (0, (2, 2)),
        zorder=1,
    )


def _draw_input_block(ax: Axes, size: int) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (-0.12, -1.0),
            0.24,
            2.0,
            boxstyle="round,pad=0.02",
            facecolor="none",
            edgecolor="grey",
            linewidth=0.6,
            zorder=2,
        )
    )
    ax.text(
        0.0, 0.0, f"{size} inputs", rotation=90, ha="center", va="center", fontsize=LABEL_FONTSIZE
    )


def _draw_nodes(
    ax: Axes,
    index: int,
    layer_ys: np.ndarray,
    relative: np.ndarray | None,
    cv: np.ndarray | None,
    radius: float,
    norm: Normalize,
) -> None:
    cmap = plt.get_cmap(CMAP)
    for j, y in enumerate(layer_ys):
        if relative is None or cv is None:
            ax.add_patch(_circle(index, y, radius, "none", "grey"))
            continue
        disc = radius * float(np.sqrt(relative[j]))
        if relative[j] > 0.0:
            ax.add_patch(_circle(index, y, disc, cmap(norm(cv[j])), "none"))
        if disc < radius * MIN_RADIUS_SHARE:
            ax.add_patch(_circle(index, y, radius * MIN_RADIUS_SHARE, "none", "grey"))


def _circle(x: float, y: float, radius: float, face: object, edge: str) -> Circle:
    return Circle((x, y), radius, facecolor=face, edgecolor=edge, linewidth=0.4, zorder=3)


def _label_layers(ax: Axes, count: int) -> None:
    names = ["input", *[f"hidden\n{k}" for k in range(1, count - 1)], "output"]
    for index, name in enumerate(names):
        ax.text(index, -1.0 - 0.3, name, ha="center", va="top", fontsize=LABEL_FONTSIZE)

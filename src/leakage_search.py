"""The leaky-decay search: grid, best-neighbour pair, then bisection inside that pair."""

from itertools import pairwise

__all__ = ["GRID", "best_neighbour_pair", "keep_half"]

# 0.99 stands in for n/4 = 1, because `LeakyLayer` requires decay < 1.
GRID = (0.0, 0.25, 0.5, 0.75, 0.99)


def best_neighbour_pair(grid: tuple[float, ...], means: dict[float, float]) -> tuple[float, float]:
    """The adjacent grid values with the highest summed mean accuracy (the first on ties).

    Raises:
        ValueError: if the grid has fewer than two values.
    """
    if len(grid) < 2:
        raise ValueError("Need at least two grid values.")
    sums = [means[lo] + means[hi] for lo, hi in pairwise(grid)]
    index = sums.index(max(sums))
    return grid[index], grid[index + 1]


def keep_half(lo: float, hi: float, mid: float, means: dict[float, float]) -> tuple[float, float]:
    """The sub-interval of `(lo, hi)` whose endpoints have the higher summed mean accuracy.

    The shared endpoint `mid` cancels, so this keeps the half next to the better of `lo` and `hi`;
    on a tie it keeps the lower half.
    """
    if means[lo] + means[mid] >= means[mid] + means[hi]:
        return lo, mid
    return mid, hi

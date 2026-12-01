"""The leaky-decay search on the open interval (0, 1): grid, best-neighbour pair, bisection.

The decay of `LeakyLayer` sets a memory of about `1 / (1 - decay)` samples.
`decay = 0` has a memory of one sample (the inhibition forgets at once), and `decay = 1` is
forbidden (it would freeze the inhibition at 0 and switch ai2 off), so the search stays strictly
inside (0, 1).
"""

import math
from itertools import pairwise

__all__ = [
    "GRID",
    "MEMORY_GRID",
    "best_neighbour_pair",
    "get_decay",
    "get_memory",
    "get_midpoint",
    "keep_half",
]


def get_memory(decay: float) -> float:
    """The memory length in samples, `1 / (1 - decay)`, of a decay in [0, 1)."""
    return 1.0 / (1.0 - decay)


def get_decay(memory: float) -> float:
    """The decay whose memory is `memory` samples, the inverse of `get_memory`."""
    return 1.0 - 1.0 / memory


# Geometrically spaced in memory length from 2 samples (decay 0.5) to 100 samples (decay 0.99), so
# short and long memories are both covered; equal steps in memory would put four of five points
# above decay 0.96. Memory 1 would be decay 0, and no finite memory reaches decay 1.
MEMORY_GRID = tuple(2.0 * 50.0 ** (k / 4) for k in range(5))
GRID = tuple(round(get_decay(memory), 5) for memory in MEMORY_GRID)


def best_neighbour_pair(grid: tuple[float, ...], means: dict[float, float]) -> tuple[float, float]:
    """The adjacent grid values with the highest summed mean accuracy (the first on ties).

    Raises:
        ValueError: if the grid has fewer than two values or a value is outside (0, 1).
    """
    if len(grid) < 2:
        raise ValueError("Need at least two grid values.")
    _check_open_interval(*grid)
    sums = [means[lo] + means[hi] for lo, hi in pairwise(grid)]
    index = sums.index(max(sums))
    return grid[index], grid[index + 1]


def keep_half(lo: float, hi: float, mid: float, means: dict[float, float]) -> tuple[float, float]:
    """The sub-interval of `(lo, hi)` whose endpoints have the higher summed mean accuracy.

    The shared endpoint `mid` cancels, so this keeps the half next to the better of `lo` and `hi`;
    on a tie it keeps the lower half.

    Raises:
        ValueError: if `lo`, `mid` or `hi` is outside (0, 1).
    """
    _check_open_interval(lo, mid, hi)
    if means[lo] + means[mid] >= means[mid] + means[hi]:
        return lo, mid
    return mid, hi


def get_midpoint(lo: float, hi: float) -> float:
    """The decay halfway between `lo` and `hi` in log memory length, where the grid is spaced.

    The midpoint in decay itself would sit far too close to the longer memory, because the
    memory `1 / (1 - decay)` grows steeply near 1.
    """
    return get_decay(math.sqrt(get_memory(lo) * get_memory(hi)))


def _check_open_interval(*decays: float) -> None:
    for decay in decays:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be strictly between 0 and 1, got {decay}")

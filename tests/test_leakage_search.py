"""Tests for the leakage search on the open interval (0, 1)."""

from itertools import pairwise

import pytest

from utils.leakage_search import (
    GRID,
    MEMORY_GRID,
    best_neighbour_pair,
    get_decay,
    get_memory,
    get_midpoint,
    keep_half,
)


def test_grid_is_strictly_inside_the_unit_interval_and_increasing() -> None:
    assert all(0.0 < decay < 1.0 for decay in GRID)
    assert list(GRID) == sorted(GRID)
    assert len(GRID) == 5


def test_grid_is_geometric_in_memory_length_from_2_samples_to_0_99() -> None:
    ratios = [b / a for a, b in pairwise(MEMORY_GRID)]

    assert ratios == pytest.approx([ratios[0]] * len(ratios))
    assert MEMORY_GRID[0] == 2.0
    assert all(m >= 2.0 for m in MEMORY_GRID)  # no memory shorter than 2 samples
    assert GRID[0] == 0.5
    assert GRID[-1] == 0.99
    assert [get_memory(decay) for decay in GRID] == pytest.approx(MEMORY_GRID, rel=1e-3)


def test_memory_and_decay_are_inverse() -> None:
    assert get_memory(0.0) == 1.0  # decay 0 remembers exactly one sample
    assert get_memory(0.99) == pytest.approx(100.0)
    assert get_decay(get_memory(0.37)) == pytest.approx(0.37)


def test_midpoint_is_halfway_in_log_memory_length() -> None:
    mid = get_midpoint(0.5, 0.9)

    assert get_memory(mid) == pytest.approx((2 * 10) ** 0.5)
    assert 0.5 < mid < 0.9


def test_best_neighbour_pair_picks_the_highest_adjacent_sum() -> None:
    means = dict(zip(GRID, (0.1, 0.5, 0.6, 0.2, 0.95), strict=True))

    assert best_neighbour_pair(GRID, means) == (GRID[3], GRID[4])


def test_best_neighbour_pair_takes_the_first_on_ties() -> None:
    means = dict.fromkeys(GRID, 0.5)

    assert best_neighbour_pair(GRID, means) == (GRID[0], GRID[1])


def test_best_neighbour_pair_needs_two_values() -> None:
    with pytest.raises(ValueError, match="at least two"):
        best_neighbour_pair((0.5,), {0.5: 1.0})


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_best_neighbour_pair_refuses_values_outside_the_open_interval(bad: float) -> None:
    grid = (0.5, bad)

    with pytest.raises(ValueError, match="strictly between"):
        best_neighbour_pair(grid, {0.5: 1.0, bad: 1.0})


def test_keep_half_follows_the_better_endpoint() -> None:
    assert keep_half(0.1, 0.9, 0.5, {0.1: 0.9, 0.5: 0.1, 0.9: 0.2}) == (0.1, 0.5)
    assert keep_half(0.1, 0.9, 0.5, {0.1: 0.2, 0.5: 0.1, 0.9: 0.9}) == (0.5, 0.9)


def test_keep_half_keeps_the_lower_half_on_a_tie() -> None:
    assert keep_half(0.1, 0.9, 0.5, {0.1: 0.4, 0.5: 0.9, 0.9: 0.4}) == (0.1, 0.5)


@pytest.mark.parametrize("bounds", [(0.0, 0.5, 0.9), (0.1, 0.5, 1.0)])
def test_keep_half_refuses_values_outside_the_open_interval(
    bounds: tuple[float, float, float],
) -> None:
    lo, mid, hi = bounds

    with pytest.raises(ValueError, match="strictly between"):
        keep_half(lo, hi, mid, {lo: 0.1, mid: 0.2, hi: 0.3})

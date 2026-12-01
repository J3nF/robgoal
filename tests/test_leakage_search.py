"""Tests for leakage_search.py."""

import pytest

from utils.leakage_search import GRID, best_neighbour_pair, keep_half


def test_best_neighbour_pair_picks_the_highest_adjacent_sum() -> None:
    means = dict(zip(GRID, (0.1, 0.5, 0.6, 0.2, 0.95)))
    assert best_neighbour_pair(GRID, means) == (0.75, 0.99)


def test_best_neighbour_pair_takes_the_first_on_ties() -> None:
    means = dict.fromkeys(GRID, 0.5)
    assert best_neighbour_pair(GRID, means) == (0.0, 0.25)


def test_best_neighbour_pair_needs_two_values() -> None:
    with pytest.raises(ValueError, match="two"):
        best_neighbour_pair((0.5,), {0.5: 1.0})


def test_keep_half_follows_the_better_endpoint() -> None:
    assert keep_half(0.0, 1.0, 0.5, {0.0: 0.9, 0.5: 0.1, 1.0: 0.2}) == (0.0, 0.5)
    assert keep_half(0.0, 1.0, 0.5, {0.0: 0.2, 0.5: 0.1, 1.0: 0.9}) == (0.5, 1.0)


def test_keep_half_keeps_the_lower_half_on_a_tie() -> None:
    assert keep_half(0.0, 1.0, 0.5, {0.0: 0.4, 0.5: 0.9, 1.0: 0.4}) == (0.0, 0.5)

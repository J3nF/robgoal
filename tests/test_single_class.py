"""Tests for the single-class protocol: stage k trains on the classes it introduces only."""

import dataclasses
from datetime import UTC, datetime

import pytest
import torch
from fakes import make_config
from test_data import FakeMNIST

from lib import run_experiments
from lib.data import build_stage_digits, build_stages, get_stage_digits, restrict_to_new_classes
from lib.experiment_jobs import build_seed_variant, get_seed_stages
from lib.run_experiments import LaunchRequest
from lib.run_store import GitInfo, LaunchSpec, _format_lab_book_entry


def _train_labels(stage, targets: torch.Tensor) -> set[int]:
    return {int(targets[i]) for i in stage.train_subset.indices}


def _cumulative(initial_classes: int = 1, classes_per_stage: int = 1):
    digits = build_stage_digits(10, initial_classes, classes_per_stage)
    data = FakeMNIST()
    return data, build_stages(data, FakeMNIST(), stage_digits=digits)


def test_stage_k_contains_only_class_k() -> None:
    data, stages = _cumulative()

    single = restrict_to_new_classes(stages)

    for k, stage in enumerate(single):
        assert _train_labels(stage, data.targets) == {k}
        assert len(stage.train_subset) == 2  # both FakeMNIST examples of class k


def test_evaluation_and_bookkeeping_are_unchanged() -> None:
    _, stages = _cumulative()

    single = restrict_to_new_classes(stages)

    assert [s.digits_seen for s in single] == [s.digits_seen for s in stages]
    assert [s.index for s in single] == [s.index for s in stages]
    assert all(s.test_data is t.test_data for s, t in zip(single, stages, strict=True))
    assert get_stage_digits(single) == get_stage_digits(stages)


def test_larger_initial_and_later_stages_train_on_their_new_classes_only() -> None:
    data, stages = _cumulative(initial_classes=3, classes_per_stage=4)  # [0-2], [3-6], [7-9]

    single = restrict_to_new_classes(stages)

    assert [_train_labels(s, data.targets) for s in single] == [{0, 1, 2}, {3, 4, 5, 6}, {7, 8, 9}]


def test_one_stage_covering_all_classes_equals_cumulative() -> None:
    data, stages = _cumulative(initial_classes=10)

    single = restrict_to_new_classes(stages)

    assert len(single) == 1
    assert _train_labels(single[0], data.targets) == set(range(10))


def test_cumulative_protocol_leaves_stages_alone() -> None:
    data, stages = _cumulative()

    seed_stages = get_seed_stages(stages, make_config("c", protocol="cumulative"))

    assert _train_labels(seed_stages[-1], data.targets) == set(range(10))


def test_single_class_with_shuffled_order_and_subsampling() -> None:
    data, stages = _cumulative()
    config = make_config(
        "s", protocol="single_class", shuffle_class_order=True, train_fraction=0.5, seed=7
    )

    seed_stages = get_seed_stages(stages, config)

    order = [min(digits) for digits in get_stage_digits(seed_stages)]
    assert sorted(order) == list(range(10))
    assert order != list(range(10))  # seed 7 shuffles
    for k, stage in enumerate(seed_stages):
        assert _train_labels(stage, data.targets) <= {order[k]}  # subsampling may empty a class


def test_unknown_protocol_is_refused() -> None:
    _, stages = _cumulative()

    with pytest.raises(ValueError, match="Unknown protocol"):
        get_seed_stages(stages, make_config("bad", protocol="replay"))


def test_run_names_carry_a_non_default_protocol_only() -> None:
    cumulative = build_seed_variant(make_config("run"), 3, 5)
    single = build_seed_variant(make_config("run", protocol="single_class"), 3, 5)

    assert cumulative.name == "run_seed3"
    assert single.name == "run_single_class_seed3"
    assert single.protocol == "single_class"


def test_plan_jobs_sets_the_protocol_on_every_config() -> None:
    request = LaunchRequest(
        goal="g", method="m", code_changes="c", protocol="single_class", seeds=(4, 9)
    )

    plan = run_experiments.plan_jobs([make_config("a"), make_config("b")], request)

    assert [config.protocol for config, _ in plan] == ["single_class"] * 2
    assert [seeds for _, seeds in plan] == [(4, 9)] * 2  # explicit seeds are used as given


def test_lab_book_entry_names_the_protocol() -> None:
    spec = LaunchSpec(
        goal="g",
        method="m",
        code_changes="c",
        command="cmd",
        scan="incremental",
        planned_runs=1,
        dataset="mixed",
        seeds_mode="x",
        protocol="single_class",
    )

    entry = _format_lab_book_entry(
        "id", datetime(2026, 1, 1, tzinfo=UTC), GitInfo("abc", "main"), spec
    )

    assert "**Protocol:** single_class" in entry
    assert "Protocol" not in _format_lab_book_entry(
        "id",
        datetime(2026, 1, 1, tzinfo=UTC),
        GitInfo("abc", "main"),
        dataclasses.replace(spec, protocol=None),
    )

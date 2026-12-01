"""Tests for the `mostly_new` and `spaced_new` protocols: shares, epoch draws and wiring."""

import dataclasses

import pytest
import torch
from fakes import PER_CLASS_DIGITS, DigitData, make_config, make_digit_stages

from lib import run_experiments
from lib.data import (
    apply_class_shares,
    draw_epoch,
    get_class_shares,
    subsample_stages,
)
from lib.experiment_jobs import get_seed_stages
from lib.run_experiments import LaunchRequest

DIGITS = [[0], [1], [2], [3], [4]]


def _shares(stage_index: int, protocol: str = "mostly_new", share: float = 0.8, decay: float = 0.5):
    return get_class_shares(DIGITS, stage_index, protocol, share, decay)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("protocol", ["mostly_new", "spaced_new"])
@pytest.mark.parametrize("stage_index", range(5))
def test_shares_sum_to_one(protocol: str, stage_index: int) -> None:
    assert sum(_shares(stage_index, protocol).values()) == pytest.approx(1.0)


@pytest.mark.parametrize("protocol", ["mostly_new", "spaced_new"])
def test_first_stage_has_no_old_classes_and_new_classes_take_everything(protocol: str) -> None:
    assert _shares(0, protocol) == {0: 1.0}
    two = get_class_shares([[0, 1], [2]], 0, protocol, 0.8, 0.5)  # ty: ignore[invalid-argument-type]
    assert two == {0: 0.5, 1: 0.5}


def test_mostly_new_old_share_matches_the_parameter_and_is_balanced() -> None:
    shares = _shares(4, share=0.7)

    assert shares[4] == pytest.approx(0.7)
    assert sum(shares[d] for d in range(4)) == pytest.approx(0.3)
    assert shares[0] == shares[1] == shares[2] == shares[3] == pytest.approx(0.075)


def test_default_split_is_80_20() -> None:
    shares = _shares(3)

    assert shares[3] == pytest.approx(0.8)
    assert sum(shares[d] for d in range(3)) == pytest.approx(0.2)


def test_new_classes_of_a_stage_split_their_share_evenly() -> None:
    shares = get_class_shares([[0], [1, 2]], 1, "mostly_new", 0.6, 0.5)

    assert shares == {1: pytest.approx(0.3), 2: pytest.approx(0.3), 0: pytest.approx(0.4)}


def test_a_new_class_share_of_one_leaves_nothing_to_old_classes() -> None:
    shares = _shares(2, share=1.0)

    assert shares == {2: 1.0, 0: 0.0, 1: 0.0}


def test_spaced_new_weights_decay_with_age() -> None:
    shares = _shares(4, "spaced_new", share=0.8, decay=0.5)

    assert shares[3] > shares[2] > shares[1] > shares[0]  # younger old classes appear more often
    assert shares[2] == pytest.approx(shares[3] / 2)
    assert shares[1] == pytest.approx(shares[3] / 4)
    assert shares[3] == pytest.approx(0.2 * 8 / 15)  # weights 1, 1/2, 1/4, 1/8 sum to 15/8


def test_spaced_new_keeps_the_old_budget() -> None:
    shares = _shares(4, "spaced_new", share=0.8)

    assert sum(shares[d] for d in range(4)) == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("protocol", "share", "decay", "message"),
    [
        ("cumulative", 0.8, 0.5, "no class shares"),
        ("mostly_new", 0.0, 0.5, "new_class_share"),
        ("mostly_new", 1.2, 0.5, "new_class_share"),
        ("spaced_new", 0.8, 1.0, "replay_decay"),
        ("spaced_new", 0.8, 0.0, "replay_decay"),
    ],
)
def test_bad_parameters_are_refused(
    protocol: str, share: float, decay: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        get_class_shares(DIGITS, 1, protocol, share, decay)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("protocol", ["mostly_new", "spaced_new"])
def test_sampled_epochs_have_equal_length_and_per_class_counts_within_rounding(
    protocol: str,
) -> None:
    stages = apply_class_shares(make_digit_stages(4), protocol, 0.8, 0.5)  # ty: ignore[invalid-argument-type]
    targets = DigitData().targets
    torch.manual_seed(0)

    for stage in stages:
        subset = draw_epoch(stage, 50)
        labels = [int(targets[i]) for i in subset.indices]
        assert len(labels) == 50
        assert stage.class_shares is not None
        for digit, share in stage.class_shares.items():
            assert abs(labels.count(digit) - share * 50) < 1


def test_epochs_draw_with_replacement_when_a_class_is_smaller_than_its_count() -> None:
    stage = apply_class_shares(make_digit_stages(2), "mostly_new", 0.8, 0.5)[1]
    torch.manual_seed(0)

    subset = draw_epoch(stage, 100)  # 80 examples of the one new class, which has only 30

    assert len(subset.indices) == 100
    assert len(set(subset.indices)) < 100


def test_stages_keep_their_data_and_subsampling_keeps_the_shares() -> None:
    cumulative = make_digit_stages(3)

    shared = apply_class_shares(cumulative, "mostly_new", 0.8, 0.5)
    thinned = subsample_stages(shared, 0.5, seed=1)

    assert [s.train_subset.indices for s in shared] == [s.train_subset.indices for s in cumulative]
    assert [s.class_shares for s in thinned] == [s.class_shares for s in shared]
    assert all(
        len(t.train_subset) < len(s.train_subset) for t, s in zip(thinned, shared, strict=True)
    )
    assert len(DigitData()) == 10 * PER_CLASS_DIGITS


def test_seed_stages_apply_the_protocol_and_need_a_fixed_epoch_length() -> None:
    config = make_config("a", protocol="spaced_new", examples_per_epoch=40, replay_decay=0.25)

    stages = get_seed_stages(make_digit_stages(3), config)

    assert stages[2].class_shares == get_class_shares([[0], [1], [2]], 2, "spaced_new", 0.8, 0.25)
    with pytest.raises(ValueError, match="examples_per_epoch"):
        get_seed_stages(make_digit_stages(3), dataclasses.replace(config, examples_per_epoch=None))


def test_launch_planning_refuses_a_share_protocol_with_the_legacy_epoch() -> None:
    request = LaunchRequest(
        goal="g", method="m", code_changes="c", protocol="mostly_new", seeds=(1,)
    )

    with pytest.raises(ValueError, match="examples_per_epoch"):
        run_experiments.plan_jobs([make_config("a")], request)


def test_plan_jobs_sets_the_share_parameters_on_every_config() -> None:
    request = LaunchRequest(
        goal="g",
        method="m",
        code_changes="c",
        protocol="spaced_new",
        examples_per_epoch=60,
        new_class_share=0.7,
        replay_decay=0.4,
        seeds=(1,),
    )

    ((config, _),) = run_experiments.plan_jobs([make_config("a")], request)

    assert (config.protocol, config.new_class_share, config.replay_decay) == (
        "spaced_new",
        0.7,
        0.4,
    )


def test_command_line_accepts_the_new_protocols_and_checks_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = ["x", "--goal", "g", "--method", "m", "--code-changes", "c"]
    monkeypatch.setattr("sys.argv", [*base, "--protocol", "mostly_new", "--new-class-share", "0.6"])

    args = run_experiments._parse_args()

    assert (args.protocol, args.new_class_share, args.replay_decay) == ("mostly_new", 0.6, 0.5)
    monkeypatch.setattr("sys.argv", [*base, "--replay-decay", "1.0"])
    with pytest.raises(SystemExit):
        run_experiments._parse_args()


def test_lab_book_text_names_the_share_parameters() -> None:
    def protocol_text(protocol: str) -> str | None:
        request = LaunchRequest(goal="g", method="m", code_changes="c", protocol=protocol)  # ty: ignore[invalid-argument-type]
        return run_experiments._make_spec(request, "sweep", planned_runs=1).protocol

    assert protocol_text("mostly_new") == "mostly_new (new_class_share 0.8)"
    assert protocol_text("spaced_new") == "spaced_new (new_class_share 0.8, replay_decay 0.5)"
    assert protocol_text("cumulative") == "cumulative"

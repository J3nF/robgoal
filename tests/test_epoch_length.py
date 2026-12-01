"""Tests for fixed-length epochs: counts, the epoch draw, the training loop and the launcher."""

import argparse
import dataclasses
from datetime import UTC, datetime

import pytest
import torch
from fakes import make_config, make_digit_stages
from torch import nn
from torch.utils.data import DataLoader

from lib import run_experiments
from lib.data import (
    draw_epoch,
    draw_epoch_indices,
    get_epoch_counts,
)
from lib.metrics import evaluate_per_digit_accuracy
from lib.run_config import RunConfig
from lib.run_experiments import LaunchRequest
from lib.run_store import GitInfo, LaunchSpec, _format_lab_book_entry
from lib.train import run_incremental_training, train_one_epoch

CPU = torch.device("cpu")
BATCH_SIZE = 8


def _batches_per_epoch(examples_per_epoch: int | None, seed: int = 0) -> list[int]:
    """Number of gradient steps of every epoch, over all stages in order."""
    torch.manual_seed(seed)
    steps: dict[tuple[int, int], int] = {}

    def on_batch_end(stage: int, epoch: int, batch: int) -> None:
        steps[(stage, epoch)] = batch + 1

    run_incremental_training(
        nn.Linear(1, 10),
        make_digit_stages(),
        CPU,
        epochs_per_stage=2,
        batch_size=BATCH_SIZE,
        examples_per_epoch=examples_per_epoch,
        on_batch_end=on_batch_end,
    )
    return list(steps.values())


@pytest.mark.parametrize(
    ("shares", "total", "expected"),
    [
        ([0.8, 0.2], 6000, [4800, 1200]),
        ([1 / 3] * 3, 10, [4, 3, 3]),
        ([1.0], 7, [7]),
        ([0.5, 0.5], 0, [0, 0]),
        ([0.29, 0.71], 100, [29, 71]),
    ],
)
def test_epoch_counts_sum_to_total(shares: list[float], total: int, expected: list[int]) -> None:
    counts = get_epoch_counts(shares, total)

    assert counts == expected
    assert sum(counts) == total


def test_epoch_counts_stay_within_one_of_the_exact_share() -> None:
    shares = [1 / 7] * 7

    counts = get_epoch_counts(shares, 1200)

    assert sum(counts) == 1200
    assert all(abs(c - 1200 / 7) < 1 for c in counts)


@pytest.mark.parametrize(("shares", "total"), [([0.5, 0.4], 10), ([1.5, -0.5], 10), ([1.0], -1)])
def test_epoch_counts_refuse_bad_input(shares: list[float], total: int) -> None:
    with pytest.raises(ValueError):
        get_epoch_counts(shares, total)


def test_draw_without_replacement_when_the_pool_is_large_enough() -> None:
    torch.manual_seed(0)

    drawn = draw_epoch_indices([list(range(100))], [60])

    assert len(drawn) == 60
    assert len(set(drawn)) == 60


def test_draw_with_replacement_when_the_pool_is_smaller() -> None:
    torch.manual_seed(0)

    drawn = draw_epoch_indices([[10, 11, 12]], [50])

    assert len(drawn) == 50
    assert set(drawn) == {10, 11, 12}


def test_draw_takes_counts_from_each_pool() -> None:
    drawn = draw_epoch_indices([[0, 1, 2, 3], [100, 101, 102, 103]], [3, 1])

    assert sum(i < 100 for i in drawn) == 3
    assert sum(i >= 100 for i in drawn) == 1


def test_draw_from_an_empty_pool_is_refused_unless_its_count_is_zero() -> None:
    assert draw_epoch_indices([[], [5]], [0, 1]) == [5]
    with pytest.raises(ValueError, match="empty pool"):
        draw_epoch_indices([[]], [1])


def test_draw_is_deterministic_per_seed_and_fresh_per_epoch() -> None:
    stage = make_digit_stages()[2]

    torch.manual_seed(5)
    first = [draw_epoch(stage, 20).indices for _ in range(2)]
    torch.manual_seed(5)
    again = [draw_epoch(stage, 20).indices for _ in range(2)]

    assert first == again
    assert first[0] != first[1]


def test_every_epoch_has_the_same_number_of_steps_in_every_stage() -> None:
    steps = _batches_per_epoch(20)

    assert steps == [3] * 6  # ceil(20 / 8) steps, stages with 30, 60 and 90 examples alike


def test_legacy_epochs_grow_with_the_stage() -> None:
    steps = _batches_per_epoch(None)

    assert steps == [4, 4, 8, 8, 12, 12]  # ceil(30 k / 8) for k = 1, 2, 3


def test_training_is_deterministic_per_seed() -> None:
    def final_weights(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        model = nn.Linear(1, 10)
        run_incremental_training(
            model,
            make_digit_stages(),
            CPU,
            epochs_per_stage=2,
            batch_size=BATCH_SIZE,
            examples_per_epoch=20,
        )
        return model.weight.detach().clone()

    assert torch.equal(final_weights(3), final_weights(3))
    assert not torch.equal(final_weights(3), final_weights(4))


def test_run_config_defaults_to_the_legacy_rule_and_records_the_field() -> None:
    config = make_config("a")

    assert config.examples_per_epoch is None
    assert dataclasses.asdict(config)["examples_per_epoch"] is None  # what the run file stores
    assert RunConfig.__dataclass_fields__["examples_per_epoch"].default is None


def test_plan_jobs_sets_the_epoch_length_on_every_config() -> None:
    request = LaunchRequest(
        goal="g", method="m", code_changes="c", examples_per_epoch=6000, seeds=(1,)
    )

    plan = run_experiments.plan_jobs([make_config("a"), make_config("b")], request)

    assert [config.examples_per_epoch for config, _ in plan] == [6000, 6000]
    legacy = run_experiments.plan_jobs(
        [make_config("a")], LaunchRequest(goal="g", method="m", code_changes="c", seeds=(1,))
    )
    assert legacy[0][0].examples_per_epoch is None


def test_command_line_value_is_an_integer_or_the_legacy_word() -> None:
    assert run_experiments._epoch_length("6000") == 6000
    assert run_experiments._epoch_length("full_pass") is None
    for bad in ("0", "-5", "many", "6000.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiments._epoch_length(bad)


def test_command_line_default_is_6000(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["x", "--goal", "g", "--method", "m", "--code-changes", "c"])

    args = run_experiments._parse_args()

    assert args.examples_per_epoch == run_experiments.DEFAULT_EXAMPLES_PER_EPOCH == 6000


def test_lab_book_entry_names_the_epoch_length() -> None:
    spec = LaunchSpec(
        goal="g",
        method="m",
        code_changes="c",
        command="cmd",
        scan="sweep",
        planned_runs=1,
        dataset="mnist",
        seeds_mode="x",
        examples_per_epoch="full_pass",
    )

    entry = _format_lab_book_entry(
        "id", datetime(2026, 1, 1, tzinfo=UTC), GitInfo("abc", "main"), spec
    )

    assert "**Examples per epoch:** full_pass" in entry


def test_legacy_default_trains_exactly_as_one_loader_per_stage_did() -> None:
    """`examples_per_epoch=None` must keep the old training path bit for bit."""

    def reference_weights(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        model = nn.Linear(1, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        criterion = nn.CrossEntropyLoss()
        for stage in make_digit_stages():
            loader = DataLoader(stage.train_subset, batch_size=BATCH_SIZE, shuffle=True)
            for _ in range(2):
                train_one_epoch(model, loader, optimizer, criterion, CPU)
            evaluate_per_digit_accuracy(model, stage.test_data, CPU)  # draws from the global RNG
        return model.weight.detach().clone()

    torch.manual_seed(7)
    model = nn.Linear(1, 10)
    run_incremental_training(
        model, make_digit_stages(), CPU, epochs_per_stage=2, batch_size=BATCH_SIZE
    )

    assert torch.equal(model.weight.detach(), reference_weights(7))


@pytest.mark.parametrize("function", ["main", "run_size_scan"])
def test_python_launch_calls_default_to_the_command_line_epoch_length(
    function: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[LaunchRequest] = []
    monkeypatch.setattr(
        run_experiments, "run_launch", lambda configs, request, scan, env: seen.append(request)
    )
    launch = getattr(run_experiments, function)

    launch(goal="g", method="m", code_changes="c")
    launch(goal="g", method="m", code_changes="c", examples_per_epoch=None)
    launch(goal="g", method="m", code_changes="c", examples_per_epoch=300)

    assert [r.examples_per_epoch for r in seen] == [6000, None, 300]

"""Training with always-on recording: what every run keeps, independent of MLflow.

`train_and_record` runs `train.run_incremental_training` and collects accuracy, per-epoch loss
and y_self, and (if the config asks) per-neuron y_self histories. `build_arrays` turns that
record into the datasets stored in the run's `.h5` file (see `run_store`). The optional MLflow
viewer plugs in through `TrainingHooks`; see `logged_training.py`.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from lib.activity_recording import ActivityRecord, ActivityRecorder, build_activity_arrays
from lib.data import LabeledDataset, Stage
from lib.dynamics_insights import get_y_self_absmeans, get_y_self_per_neuron
from lib.inhibition_recording import (
    InhibitionRecord,
    build_inhibition_arrays,
    record_test_stage,
    record_train_batch,
)
from lib.metrics import evaluate_per_digit_accuracy
from lib.run_config import RunConfig
from lib.run_store import RunArray
from lib.train import run_incremental_training

__all__ = ["NUM_DIGITS", "TrainingHooks", "TrainingRecord", "build_arrays", "train_and_record"]

NUM_DIGITS = 10

EpochCallback = Callable[[int, int, float], None]
StageCallback = Callable[[int, dict[int, float]], None]
BatchCallback = Callable[[int, int, int], None]


@dataclass(frozen=True)
class TrainingHooks:
    """Extra live callbacks (e.g. MLflow logging), called after the recorder's own.

    Same signatures as the `on_*` parameters of `train.run_incremental_training`.
    """

    on_epoch_end: EpochCallback | None = None
    on_stage_end: StageCallback | None = None
    on_batch_end: BatchCallback | None = None


@dataclass
class TrainingRecord:
    """Everything one training run produced.

    Attributes:
        accuracy_by_stage: One per-digit accuracy dict per stage, evaluated after its last epoch.
        accuracy_by_epoch: One per-digit accuracy dict per epoch, indexed by global epoch like
            `train_loss`; the last epoch of each stage equals that stage's `accuracy_by_stage`.
        train_loss: Mean loss per epoch, indexed by global epoch
            (`stage_index * epochs_per_stage + epoch_index`).
        y_self_absmean: Per AutapticLayer name, mean |y_self| after each epoch.
        y_self_per_neuron_epoch: Per layer name, one per-neuron row per epoch; empty unless
            `config.capture_y_self_per_epoch`.
        y_self_per_neuron_batch: Per layer name, one per-neuron row per training batch; empty
            unless `config.capture_y_self_per_batch`.
        inhibition: Per-layer inhibition scalars, see `inhibition_recording`.
        activity: Per-neuron activity rates of the hidden layers, see `activity_recording`.
        train_seconds: Wall-clock training time.
    """

    accuracy_by_stage: list[dict[int, float]] = field(default_factory=list)
    accuracy_by_epoch: list[dict[int, float]] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    y_self_absmean: dict[str, list[float]] = field(default_factory=dict)
    y_self_per_neuron_epoch: dict[str, list[list[float]]] = field(default_factory=dict)
    y_self_per_neuron_batch: dict[str, list[list[float]]] = field(default_factory=dict)
    inhibition: InhibitionRecord = field(default_factory=InhibitionRecord)
    activity: ActivityRecord = field(default_factory=ActivityRecord)
    train_seconds: float = 0.0


def train_and_record(
    config: RunConfig,
    model: nn.Module,
    stages: list[Stage],
    device: torch.device,
    hooks: TrainingHooks | None = None,
) -> TrainingRecord:
    """Trains `model` through `stages` and returns what happened; never touches MLflow.

    Args:
        hooks: Optional live callbacks, invoked after the recorder's own for each event.
    """
    hooks = hooks if hooks is not None else TrainingHooks()
    record = TrainingRecord()
    on_batch_end = _chain_batch(
        _chain_batch(
            _make_batch_recorder(model, record) if config.capture_y_self_per_batch else None,
            _make_inhibition_batch_recorder(model, record),
        ),
        hooks.on_batch_end,
    )
    activity_recorder = ActivityRecorder(model)
    start_time = time.perf_counter()
    try:
        run_incremental_training(
            model,
            stages,
            device,
            epochs_per_stage=config.epochs_per_stage,
            lr=config.lr,
            batch_size=config.batch_size,
            examples_per_epoch=config.examples_per_epoch,
            on_epoch_end=_chain_epoch(
                _chain_epoch(
                    _make_epoch_recorder(model, record, config.capture_y_self_per_epoch),
                    hooks.on_epoch_end,
                ),
                _make_epoch_evaluator(model, record, stages[0].test_data, device),
            ),
            on_stage_end=_chain_stage(
                _chain_stage(
                    _chain_stage(
                        _make_stage_recorder(record),
                        _make_inhibition_stage_recorder(
                            model, record, stages[0].test_data, device, config.num_classes
                        ),
                    ),
                    _make_activity_stage_recorder(activity_recorder, stages[0].test_data, device),
                ),
                hooks.on_stage_end,
            ),
            on_batch_end=on_batch_end,
        )
    finally:
        activity_recorder.close()
    record.activity = activity_recorder.record
    record.train_seconds = time.perf_counter() - start_time
    return record


def build_arrays(record: TrainingRecord, num_classes: int = NUM_DIGITS) -> dict[str, RunArray]:
    """The datasets a run file stores for `record`, keyed by dataset path.

    `accuracy` is (epoch, digit), evaluated on the full test set after every epoch; the per-layer
    datasets exist only for models with AutapticLayers (the CNN has none).
    """
    arrays = {
        "accuracy": RunArray(
            _to_accuracy_matrix(record.accuracy_by_epoch, num_classes), ("epoch", "digit")
        ),
        "train_loss": RunArray(np.asarray(record.train_loss, dtype=np.float64), ("epoch",)),
    }
    arrays.update(build_inhibition_arrays(record.inhibition))
    arrays.update(build_activity_arrays(record.activity))
    for layer, values in record.y_self_absmean.items():
        arrays[f"y_self_absmean/{layer}"] = RunArray(
            np.asarray(values, dtype=np.float64), ("epoch",)
        )
    for prefix, history, axis in (
        ("y_self_per_neuron_epoch", record.y_self_per_neuron_epoch, "epoch"),
        ("y_self_per_neuron_batch", record.y_self_per_neuron_batch, "batch"),
    ):
        for layer, rows in history.items():
            arrays[f"{prefix}/{layer}"] = RunArray(
                np.asarray(rows, dtype=np.float64), (axis, "neuron")
            )
    return arrays


def _to_accuracy_matrix(
    accuracy_by_epoch: list[dict[int, float]], num_classes: int = NUM_DIGITS
) -> np.ndarray:
    matrix = np.full((len(accuracy_by_epoch), num_classes), np.nan, dtype=np.float64)
    for epoch_index, per_digit in enumerate(accuracy_by_epoch):
        for digit, accuracy in per_digit.items():
            matrix[epoch_index, digit] = accuracy
    return matrix


def _make_epoch_recorder(
    model: nn.Module, record: TrainingRecord, capture_per_neuron: bool
) -> EpochCallback:
    """Callback appending loss and y_self summaries to `record` (mutates it) after each epoch.

    The y_self values are the last batch's snapshot, not an epoch-weighted average like the
    loss: averaging would need train.py to know AutapticLayer exists.
    """

    def on_epoch_end(stage_index: int, epoch_index: int, avg_loss: float) -> None:
        del stage_index, epoch_index
        record.train_loss.append(avg_loss)
        for layer, absmean in get_y_self_absmeans(model).items():
            record.y_self_absmean.setdefault(layer, []).append(absmean)
        if capture_per_neuron:
            _append_rows(record.y_self_per_neuron_epoch, get_y_self_per_neuron(model))

    return on_epoch_end


def _make_epoch_evaluator(
    model: nn.Module, record: TrainingRecord, test_data: LabeledDataset, device: torch.device
) -> EpochCallback:
    """Callback appending the per-digit test accuracy to `record` (mutates it) after each epoch.

    Chained after every other epoch callback: evaluating runs the model, which overwrites
    `AutapticLayer.last_y_self` that those callbacks read.
    The CPU RNG is forked because the evaluation `DataLoader` draws from the global RNG,
    which would change the shuffling of every later training epoch.
    """

    def on_epoch_end(stage_index: int, epoch_index: int, avg_loss: float) -> None:
        del stage_index, epoch_index, avg_loss
        with torch.random.fork_rng(devices=[]):
            record.accuracy_by_epoch.append(evaluate_per_digit_accuracy(model, test_data, device))

    return on_epoch_end


def _make_batch_recorder(model: nn.Module, record: TrainingRecord) -> BatchCallback:
    """Callback appending a per-neuron y_self row per training batch to `record` (mutates it)."""

    def on_batch_end(stage_index: int, epoch_index: int, batch_index: int) -> None:
        del stage_index, epoch_index, batch_index
        _append_rows(record.y_self_per_neuron_batch, get_y_self_per_neuron(model))

    return on_batch_end


def _make_inhibition_batch_recorder(model: nn.Module, record: TrainingRecord) -> BatchCallback:
    """Callback recording each inhibiting layer's batch mean and variance (mutates `record`)."""

    def on_batch_end(stage_index: int, epoch_index: int, batch_index: int) -> None:
        del epoch_index, batch_index
        record_train_batch(model, record.inhibition, stage_index)

    return on_batch_end


def _make_inhibition_stage_recorder(
    model: nn.Module,
    record: TrainingRecord,
    test_data: LabeledDataset,
    device: torch.device,
    num_classes: int,
) -> StageCallback:
    """Callback running the stage-end test pass of the inhibition signals (mutates `record`)."""

    def on_stage_end(stage_index: int, per_digit_accuracy: dict[int, float]) -> None:
        del stage_index, per_digit_accuracy
        record_test_stage(model, record.inhibition, test_data, device, num_classes)

    return on_stage_end


def _make_activity_stage_recorder(
    recorder: ActivityRecorder, test_data: LabeledDataset, device: torch.device
) -> StageCallback:
    """Callback closing the stage's training moments and running the stage-end test pass."""

    def on_stage_end(stage_index: int, per_digit_accuracy: dict[int, float]) -> None:
        del stage_index, per_digit_accuracy
        recorder.end_train_stage()
        recorder.record_test_stage(test_data, device)

    return on_stage_end


def _make_stage_recorder(record: TrainingRecord) -> StageCallback:
    """Callback appending each stage's per-digit accuracy to `record` (mutates it)."""

    def on_stage_end(stage_index: int, per_digit_accuracy: dict[int, float]) -> None:
        del stage_index
        record.accuracy_by_stage.append(per_digit_accuracy)

    return on_stage_end


def _append_rows(history: dict[str, list[list[float]]], snapshot: dict[str, list[float]]) -> None:
    """Appends each layer's per-neuron row of `snapshot` to `history` (mutates it)."""
    for layer, row in snapshot.items():
        history.setdefault(layer, []).append(row)


def _chain_epoch(first: EpochCallback, second: EpochCallback | None) -> EpochCallback:
    if second is None:
        return first

    def chained(stage_index: int, epoch_index: int, avg_loss: float) -> None:
        first(stage_index, epoch_index, avg_loss)
        second(stage_index, epoch_index, avg_loss)

    return chained


def _chain_stage(first: StageCallback, second: StageCallback | None) -> StageCallback:
    if second is None:
        return first

    def chained(stage_index: int, per_digit_accuracy: dict[int, float]) -> None:
        first(stage_index, per_digit_accuracy)
        second(stage_index, per_digit_accuracy)

    return chained


def _chain_batch(first: BatchCallback | None, second: BatchCallback | None) -> BatchCallback | None:
    """Combines optional batch callbacks; `None` when neither exists so training skips the hook."""
    if first is None or second is None:
        return first if first is not None else second

    def chained(stage_index: int, epoch_index: int, batch_index: int) -> None:
        first(stage_index, epoch_index, batch_index)
        second(stage_index, epoch_index, batch_index)

    return chained

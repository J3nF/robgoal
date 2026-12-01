"""Per-neuron activity rates: what every neuron forwards to the next layer, averaged over samples.

The activity rate of a neuron is the mean of its output after inhibition, i.e. the value the next
layer receives, so for the ai2 layers it is `y * (1 - weight * I)` and for the controls it is the
plain activation. Recorded for the hidden layers of all four model types:

- FCNN-type models (unrolled or leaky ai2 layers, FCNN controls): the output of every hidden
  layer (`hidden_layers.0`, ...), one neuron per unit.
- The CNN control: the output of each conv block after ReLU and pooling (`conv1`, `conv2`), which
  is what the next layer receives. Every channel at every spatial position is its own neuron,
  flattened channel-major (`c * H * W + h * W + w`). Per-position storage is small (a few
  thousand neurons at most), so channels are not averaged.

The output layer is not recorded. Two phases, each kept per stage as the per-neuron mean and
variance (ddof=0, over samples):

- train: all training batches of the stage, taken from the training forward passes themselves
  (so the weights change while they are collected);
- test: one pass over the full test set at each stage end, in test order with `TEST_BATCH_SIZE`,
  like `metrics.evaluate_per_digit_accuracy`.

The run-wide training estimate pools the stages with `pool_moments`.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.hooks import RemovableHandle

from lib.autapse import AutapticLayer, LeakyLayer, reset_inhibition_state
from lib.data import LabeledDataset
from lib.metrics import TEST_BATCH_SIZE
from lib.models import CNN
from lib.run_store import RunArray

__all__ = [
    "ActivityRecord",
    "ActivityRecorder",
    "build_activity_arrays",
    "get_activity_layers",
    "pool_moments",
]

CNN_FIRST_POOL_SIZE = 14  # spatial size after the first pool of a 28 x 28 input


@dataclass
class ActivityRecord:
    """Per-neuron activity statistics of one run, keyed by layer name; one row per stage.

    Attributes:
        train_mean: Per-neuron mean output over the stage's training batches, shape (neurons,).
        train_var: Per-neuron variance (ddof=0) of the output over the same batches.
        train_count: Number of training samples behind each stage's row.
        test_mean: Per-neuron mean output over the test set, evaluated at the stage end.
        test_var: Per-neuron variance (ddof=0) over the test set.
    """

    train_mean: dict[str, list[np.ndarray]] = field(default_factory=dict)
    train_var: dict[str, list[np.ndarray]] = field(default_factory=dict)
    train_count: list[int] = field(default_factory=list)
    test_mean: dict[str, list[np.ndarray]] = field(default_factory=dict)
    test_var: dict[str, list[np.ndarray]] = field(default_factory=dict)


class _Moments:
    """Running per-neuron sum and sum of squares over samples, in float64."""

    def __init__(self) -> None:
        self.total: torch.Tensor | None = None
        self.total_sq: torch.Tensor | None = None
        self.count = 0

    def add(self, output: torch.Tensor) -> None:
        values = output.detach().flatten(1).double().cpu()
        if self.total is None or self.total_sq is None:
            self.total = torch.zeros(values.shape[1], dtype=torch.float64)
            self.total_sq = torch.zeros(values.shape[1], dtype=torch.float64)
        self.total += values.sum(dim=0)
        self.total_sq += (values**2).sum(dim=0)
        self.count += values.shape[0]

    def mean_var(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.total is not None and self.total_sq is not None, "no samples were added"
        mean = self.total / self.count
        var = (self.total_sq / self.count - mean**2).clamp(min=0)
        return mean.numpy(), var.numpy()


def get_activity_layers(model: nn.Module) -> dict[str, nn.Module]:
    """The modules whose forward output is recorded, by name; see the module docstring."""
    if isinstance(model, CNN):
        return {"conv1": model.pool, "conv2": model.pool}
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, AutapticLayer | LeakyLayer)
    }


class ActivityRecorder:
    """Forward hooks that collect per-neuron moments during training and during test passes.

    Evaluation passes for accuracy (eval mode, no test pass active) are ignored, so the train
    moments hold training forward passes only.

    Attributes:
        record: What has been collected so far; rows are appended by `end_train_stage` and
            `record_test_stage`.
    """

    def __init__(self, model: nn.Module) -> None:
        self.record = ActivityRecord()
        self._model = model
        self._train: dict[str, _Moments] = {}
        self._test: dict[str, _Moments] | None = None
        self._handles: list[RemovableHandle] = []
        layers = get_activity_layers(model)
        if isinstance(model, CNN):
            self._handles.append(model.pool.register_forward_hook(self._on_pool))
        else:
            for name, module in layers.items():
                self._handles.append(module.register_forward_hook(self._make_hook(name)))
        self._names = list(layers)

    def close(self) -> None:
        """Removes the hooks from the model."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def end_train_stage(self) -> None:
        """Appends the stage's training moments to `record` and starts the next stage's."""
        count = max((moments.count for moments in self._train.values()), default=0)
        self.record.train_count.append(count)
        for name in self._names:
            moments = self._train.get(name)
            if moments is None:
                continue
            mean, var = moments.mean_var()
            self.record.train_mean.setdefault(name, []).append(mean)
            self.record.train_var.setdefault(name, []).append(var)
        self._train = {}

    @torch.no_grad()
    def record_test_stage(self, test_data: LabeledDataset, device: torch.device) -> None:
        """Appends one test pass to `record`: test order, `TEST_BATCH_SIZE`, leaky state cleared.

        The CPU RNG is forked because the `DataLoader` draws from the global RNG, which would
        change later training shuffles.
        """
        self._model.eval()
        reset_inhibition_state(self._model, training=False)
        self._test = {}
        loader = DataLoader(
            cast(Dataset[tuple[torch.Tensor, int]], test_data), batch_size=TEST_BATCH_SIZE
        )
        try:
            with torch.random.fork_rng(devices=[]):
                for images, _ in loader:
                    self._model(images.to(device))
            for name in self._names:
                mean, var = self._test[name].mean_var()
                self.record.test_mean.setdefault(name, []).append(mean)
                self.record.test_var.setdefault(name, []).append(var)
        finally:
            self._test = None

    def _make_hook(self, name: str) -> Callable[[nn.Module, tuple, torch.Tensor], None]:
        def hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            del module, inputs
            self._collect(name, output)

        return hook

    def _on_pool(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        del module, inputs
        name = "conv1" if output.shape[-1] == CNN_FIRST_POOL_SIZE else "conv2"
        self._collect(name, output)

    def _collect(self, name: str, output: torch.Tensor) -> None:
        if self._test is not None:
            target = self._test
        elif self._model.training:
            target = self._train
        else:
            return
        target.setdefault(name, _Moments()).add(output)


def pool_moments(
    means: np.ndarray, variances: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-neuron mean and variance over all samples of several stages (law of total variance).

    Args:
        means: Per-stage per-neuron means, shape (stages, neurons).
        variances: Per-stage per-neuron variances (ddof=0), same shape.
        counts: Samples behind each stage, shape (stages,).

    Raises:
        ValueError: if the total count is zero.
    """
    total = counts.sum()
    if total == 0:
        raise ValueError("Cannot pool stages without samples.")
    weights = (counts / total)[:, None]
    mean = (weights * means).sum(axis=0)
    var = (weights * (variances + means**2)).sum(axis=0) - mean**2
    return mean, np.maximum(var, 0.0)


def build_activity_arrays(record: ActivityRecord) -> dict[str, RunArray]:
    """The `activity/*` datasets of a run file, `(stage, neuron)` per layer."""
    arrays: dict[str, RunArray] = {}
    if record.train_count:
        arrays["activity/train_count"] = RunArray(
            np.asarray(record.train_count, dtype=np.int64), ("stage",)
        )
    for prefix, series in (
        ("train_mean", record.train_mean),
        ("train_var", record.train_var),
        ("test_mean", record.test_mean),
        ("test_var", record.test_var),
    ):
        for layer, rows in series.items():
            arrays[f"activity/{prefix}/{layer}"] = RunArray(
                np.stack(rows).astype(np.float64), ("stage", "neuron")
            )
    return arrays

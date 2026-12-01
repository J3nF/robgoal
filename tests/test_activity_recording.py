"""Tests for activity_recording.py: per-neuron rates of what each layer forwards."""

from typing import cast
from unittest import mock

import h5py
import numpy as np
import pytest
import torch
from fakes import make_cnn_config, make_config, make_stages

from lib import run_store, sweep
from lib.activity_recording import (
    ActivityRecord,
    ActivityRecorder,
    build_activity_arrays,
    get_activity_layers,
    pool_moments,
)
from lib.autapse import AutapticLayer, LayerKind, LeakyLayer
from lib.models import FCNN_AI2
from lib.recorded_training import build_arrays, train_and_record

CPU = torch.device("cpu")


def _model(T: int = 3, layer_kind: LayerKind = "unrolled", decay: float = 0.9) -> FCNN_AI2:
    torch.manual_seed(0)
    return FCNN_AI2(
        T=T,
        ai2_variant="ai2_gate",
        activation_scheme="relu_sigmoid",
        hidden_sizes=(5, 4),
        layer_kind=layer_kind,
        decay=decay,
    )


def _layer(model: FCNN_AI2, index: int) -> AutapticLayer | LeakyLayer:
    return cast(AutapticLayer | LeakyLayer, model.hidden_layers[index])


def _batch(n: int = 6) -> torch.Tensor:
    return torch.randn(n, 1, 28, 28, generator=torch.Generator().manual_seed(1))


def _train_forward(model: torch.nn.Module, recorder: ActivityRecorder, batches) -> None:
    model.train()
    for batch in batches:
        model(batch)
    recorder.end_train_stage()


def test_rate_is_the_mean_of_the_output_the_next_layer_receives() -> None:
    model = _model()
    recorder = ActivityRecorder(model)
    batches = [_batch(6), _batch(4)]
    seen: list[torch.Tensor] = []
    _layer(model, 1).register_forward_hook(lambda m, i, o: seen.append(o.detach()))

    _train_forward(model, recorder, batches)

    expected = torch.cat(seen).double()
    np.testing.assert_allclose(
        recorder.record.train_mean["hidden_layers.1"][0], expected.mean(0).numpy()
    )
    np.testing.assert_allclose(
        recorder.record.train_var["hidden_layers.1"][0], expected.var(0, unbiased=False).numpy()
    )
    assert recorder.record.train_count == [10]


def test_rate_of_an_ai2_layer_is_the_value_after_inhibition() -> None:
    model = _model(T=4)
    recorder = ActivityRecorder(model)
    x = _batch()

    _train_forward(model, recorder, [x])

    layer = cast(AutapticLayer, model.hidden_layers[0])
    uninhibited = torch.relu(layer.linear(x.view(6, -1))).mean(0)
    recorded = torch.from_numpy(recorder.record.train_mean["hidden_layers.0"][0]).float()
    assert not torch.allclose(recorded, uninhibited)  # inhibition lowers the forwarded output
    assert (recorded <= uninhibited + 1e-6).all()


def test_leaky_layers_and_controls_are_recorded() -> None:
    for model in (_model(layer_kind="leaky", decay=0.5), _model(T=1)):
        recorder = ActivityRecorder(model)
        _train_forward(model, recorder, [_batch()])
        assert sorted(recorder.record.train_mean) == ["hidden_layers.0", "hidden_layers.1"]


def test_cnn_records_every_channel_and_position_after_pooling() -> None:
    model = sweep.build_model(make_cnn_config("cnn"))
    recorder = ActivityRecorder(model)

    _train_forward(model, recorder, [_batch()])

    assert list(get_activity_layers(model)) == ["conv1", "conv2"]
    assert recorder.record.train_mean["conv1"][0].shape == (1 * 14 * 14,)
    assert recorder.record.train_mean["conv2"][0].shape == (1 * 7 * 7,)
    assert (recorder.record.train_mean["conv1"][0] >= 0).all()  # post-ReLU


def test_evaluation_passes_do_not_enter_the_training_moments() -> None:
    model = _model()
    recorder = ActivityRecorder(model)
    model.eval()
    model(_batch())

    recorder.end_train_stage()

    assert recorder.record.train_count == [0]
    assert recorder.record.train_mean == {}


def test_test_pass_covers_the_whole_test_set_and_leaves_the_rng_alone() -> None:
    model = _model(layer_kind="leaky", decay=0.9)
    recorder = ActivityRecorder(model)
    test_data = make_stages(1)[0].test_data
    torch.manual_seed(5)
    expected_next = torch.rand(1)
    torch.manual_seed(5)

    recorder.record_test_stage(test_data, CPU)
    recorder.record_test_stage(test_data, CPU)

    assert torch.rand(1) == expected_next
    first, second = recorder.record.test_mean["hidden_layers.0"]
    np.testing.assert_array_equal(first, second)  # leaky state is cleared before every pass
    assert recorder.record.test_var["hidden_layers.0"][0].shape == (5,)
    assert recorder.record.train_count == []
    assert (
        cast(LeakyLayer, model.hidden_layers[0])._states[True] is None
    )  # the training stream is not touched


def test_close_removes_the_hooks() -> None:
    model = _model()
    recorder = ActivityRecorder(model)
    recorder.close()

    _train_forward(model, recorder, [_batch()])

    assert recorder.record.train_mean == {}


def test_pool_moments_equals_the_statistics_of_all_samples() -> None:
    rng = np.random.default_rng(0)
    parts = [rng.normal(size=(n, 3)) for n in (5, 9, 2)]
    pooled_mean, pooled_var = pool_moments(
        np.stack([p.mean(0) for p in parts]),
        np.stack([p.var(0) for p in parts]),
        np.array([len(p) for p in parts]),
    )

    everything = np.concatenate(parts)
    np.testing.assert_allclose(pooled_mean, everything.mean(0))
    np.testing.assert_allclose(pooled_var, everything.var(0))


def test_pool_moments_without_samples_is_an_error() -> None:
    with pytest.raises(ValueError, match="without samples"):
        pool_moments(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros(2))


@pytest.mark.parametrize("config", [make_config("fcnn"), make_cnn_config("cnn")])
def test_training_a_run_stores_one_row_per_stage(config) -> None:
    model = sweep.build_model(config)
    record = train_and_record(config, model, make_stages(3), CPU)

    arrays = build_arrays(record)

    layers = [p for p in arrays if p.startswith("activity/train_mean/")]
    assert layers
    for path in layers:
        layer = path.rsplit("/", 1)[1]
        for phase in ("train_mean", "train_var", "test_mean", "test_var"):
            array = arrays[f"activity/{phase}/{layer}"]
            assert array.dims == ("stage", "neuron")
            assert array.data.shape[0] == 3
            assert np.isfinite(array.data).all()
    assert arrays["activity/train_count"].data.tolist() == [10, 10, 10]  # 1 epoch, 10 examples
    assert not any(m._forward_hooks for m in model.modules())  # hooks are removed after the run


def test_recording_does_not_change_training() -> None:
    config = make_config("same", epochs_per_stage=2)
    torch.manual_seed(3)
    with_recorder = train_and_record(config, sweep.build_model(config), make_stages(2), CPU)
    torch.manual_seed(3)
    with mock.patch("lib.recorded_training.ActivityRecorder.record_test_stage"):
        without = train_and_record(config, sweep.build_model(config), make_stages(2), CPU)

    assert with_recorder.train_loss == without.train_loss


def test_files_without_activity_arrays_still_load(tmp_path) -> None:
    path = tmp_path / "old.h5"
    run_store.write_run_file(
        path,
        {k: {} for k in run_store.REQUIRED_META_KEYS},
        {"accuracy": run_store.RunArray(np.zeros((2, 3)), ("epoch", "digit"))},
    )
    new = tmp_path / "new.h5"
    arrays = build_activity_arrays(_record_with_one_row())
    run_store.write_run_file(new, {k: {} for k in run_store.REQUIRED_META_KEYS}, arrays)

    assert not run_store.open_run(path).has_array("activity/test_mean/hidden_layers.0")
    assert run_store.open_run(new).has_array("activity/test_mean/hidden_layers.0")
    assert not run_store.open_run(new).has_array("meta_json")
    with h5py.File(new) as f:
        assert tuple(f["activity/test_mean/hidden_layers.0"].shape) == (1, 3)


def _record_with_one_row() -> ActivityRecord:
    return ActivityRecord(
        train_mean={"hidden_layers.0": [np.ones(3)]},
        train_var={"hidden_layers.0": [np.zeros(3)]},
        train_count=[4],
        test_mean={"hidden_layers.0": [np.ones(3)]},
        test_var={"hidden_layers.0": [np.zeros(3)]},
    )

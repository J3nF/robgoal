"""Tests for weight_recording.py: parameters of a trained model are stored and read back exactly."""

import numpy as np
import torch
from fakes import make_cnn_config, make_config, tiny_stage_builder

from lib import run_store
from lib.experiment_jobs import Job, run_job
from lib.models import FCNN_AI2
from lib.run_store import Launch
from lib.weight_recording import build_weight_arrays


def test_every_parameter_is_stored_as_float32_with_matrix_and_vector_dims() -> None:
    model = FCNN_AI2(
        T=2, ai2_variant="ai2_gate", activation_scheme="sigmoid", hidden_sizes=(3, 2), num_classes=4
    )

    arrays = build_weight_arrays(model)

    assert set(arrays) == {f"params/{name}" for name, _ in model.named_parameters()}
    weight = arrays["params/hidden_layers.0.linear.weight"]
    assert weight.data.shape == (3, 784)
    assert weight.data.dtype == np.float32
    assert weight.dims == ("out", "in")
    assert arrays["params/output.bias"].dims == ("out",)


def test_stored_values_equal_the_model_parameters() -> None:
    torch.manual_seed(0)
    model = FCNN_AI2(
        T=2, ai2_variant="ai2_gate", activation_scheme="sigmoid", hidden_sizes=(3,), num_classes=4
    )

    arrays = build_weight_arrays(model)

    expected = model.output.weight.detach().numpy()
    np.testing.assert_array_equal(arrays["params/output.weight"].data, expected)


def test_a_model_without_parameters_stores_nothing() -> None:
    assert build_weight_arrays(torch.nn.Identity()) == {}


def test_a_job_stores_the_weights_of_fcnn_and_cnn_runs(launch: Launch) -> None:
    for config in (make_config("fcnn_job"), make_cnn_config("cnn_job")):
        job = Job(config, (0,), launch, stage_builder=tiny_stage_builder, verbose=False)
        assert run_job(job).error is None

    runs = run_store.list_runs(launch.directory)

    assert len(runs) == 2
    for run in runs:
        assert run.has_array("params/output.weight")
        assert run.array("params/output.weight").dims == ("out", "in")
    cnn = next(run for run in runs if "cnn" in run.path.name)
    assert cnn.array("params/conv1.weight").dims == ("axis0", "axis1", "axis2", "axis3")

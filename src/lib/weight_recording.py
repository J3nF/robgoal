"""Stores a trained model's parameters in its run file, so a finished run can be drawn or probed.

Without stored parameters a run file holds only curves and activity.
A network plot would then need a fresh training run, which need not reproduce the recorded accuracy bit for bit.
"""

import numpy as np
from torch import nn

from lib.run_store import RunArray

__all__ = ["PARAMS_PREFIX", "build_weight_arrays"]

PARAMS_PREFIX = "params"
_MATRIX_DIMS = ("out", "in")
_VECTOR_DIMS = ("out",)


def build_weight_arrays(model: nn.Module) -> dict[str, RunArray]:
    """One `params/<parameter name>` dataset per parameter of `model`, as float32.

    float32 is the training precision, so nothing is lost, and it halves the file size.
    Linear weights are `(out, in)` and biases `(out,)`, the layout `plot_network` expects.
    Other shapes (convolutions) get generic axis names.
    """
    arrays = {}
    for name, parameter in model.named_parameters():
        data = parameter.detach().cpu().numpy().astype(np.float32)
        arrays[f"{PARAMS_PREFIX}/{name}"] = RunArray(data, _get_dims(data.ndim))
    return arrays


def _get_dims(ndim: int) -> tuple[str, ...]:
    if ndim == 2:
        return _MATRIX_DIMS
    if ndim == 1:
        return _VECTOR_DIMS
    return tuple(f"axis{k}" for k in range(ndim))

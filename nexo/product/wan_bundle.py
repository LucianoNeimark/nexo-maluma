"""Coalesce four Qwen 0.5B microbatches without changing stage math or Adam state."""
import math

import numpy as np

from nexo.pipeline.profile import MAX_STAGES, MVP
from nexo.pipeline.runtime import require, tensor, validate_batch
from nexo.pipeline.transport import identity

_MICROS = range(4)
_FORWARD = ("x", "last", "targets")
_HEAD = ("bundle_head", "bundle_grad")
_MIDDLE = ("bundle_forward", "bundle_backward")
_GRADS = ("bundle_grad", "bundle_backward")


def _validate(stage, meta, arrays):
    """Reject a malformed final microbatch before mutating any earlier ones."""
    require(identity(meta) == meta and isinstance(arrays, dict))
    op, index = meta["op"], meta["stage"]
    require(stage.model is not None and stage.layout == MVP)
    if stage.final:
        require(2 <= index < MAX_STAGES and op == "bundle_tail")
    elif index == 0:
        require(op in _HEAD)
    else:
        require(1 <= index < MAX_STAGES - 1 and op in _MIDDLE)
    require(stage.owner == (meta["run"], meta["attempt"], index) and stage.step == meta["step"])
    require(stage.count == 0)
    backward = op in _GRADS
    require(stage.pending.keys() == (set(_MICROS) if backward else set()))
    fields = ("dy",) if backward else _FORWARD
    require(arrays.keys() == {f"{field}{i}" for i in _MICROS for field in fields})
    for i in _MICROS:
        x = stage.pending[i][0] if backward else arrays[f"x{i}"]
        require(isinstance(x, np.ndarray) and x.ndim == (3 if index else 2))
        require(x.shape[0] == 2 and 1 <= x.shape[1] <= 128)
        if backward:
            tensor(arrays[f"dy{i}"], np.float32, (2, x.shape[1], MVP.hidden))
        else:
            validate_batch(index, x, arrays[f"last{i}"], arrays[f"targets{i}"], MVP)


def execute_bundle(stage, meta, arrays):
    """Use the regular Handler for each forward/backward in microbatch order."""
    _validate(stage, meta, arrays)
    op = meta["op"]
    totals = dict(compute_s=0., mlx_mib=0., rss_mib=0.)
    output = {}

    def call(command, data):
        info, result = stage.execute(command, data)
        totals["compute_s"] += info["compute_s"]
        for key in ("mlx_mib", "rss_mib"):
            totals[key] = max(totals[key], info[key])
        return info, result

    if op not in _GRADS:
        for i in _MICROS:
            inputs = {field: arrays[f"{field}{i}"] for field in _FORWARD}
            _, result = call(dict(meta, op="forward", train=True, micro=i), inputs)
            output[f"y{i}"] = result["y"]
    if op in _GRADS or op == "bundle_tail":
        losses = []
        for i in _MICROS:
            grad = {"dy": arrays[f"dy{i}"]} if op in _GRADS else {}
            info, result = call(dict(meta, op="backward", micro=i), grad)
            if op == "bundle_tail":
                loss = info["loss"]
                require(type(loss) is float and math.isfinite(loss) and loss >= 0)
                losses.append(loss)
            if op == "bundle_grad":
                require(not result)
            else:
                output[f"dx{i}"] = result["dx"]
        if losses:
            totals["losses"] = losses
    return totals, output

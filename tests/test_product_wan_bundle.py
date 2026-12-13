"""Exercise the real Handler state machine using only NumPy for stage math."""
from types import SimpleNamespace

import numpy as np
import pytest

from nexo.pipeline.profile import MVP
from nexo.pipeline.runtime import Handler
from nexo.pipeline.transport import pack, unpack
from nexo.product.wan_bundle import execute_bundle

WIDTHS = (2, 1, 128, 3)


def command(op):
    return dict(run="a" * 32, attempt="b" * 32, step=5,
                stage=2 if op == "bundle_tail" else 0, op=op)


def inputs(tail=False):
    arrays = {}
    for i, width in enumerate(WIDTHS):
        x = (np.full((2, width, MVP.hidden), i, np.float32) if tail else
             np.full((2, width), i, np.int32))
        arrays.update({f"x{i}": x, f"last{i}": np.full(2, width - 1, np.int32),
                       f"targets{i}": np.full(2, i, np.int32)})
    return arrays


class CpuStage(Handler):
    def __init__(self, tail=False):
        super().__init__(None)
        self.layout = MVP
        self.owner = ("a" * 32, "b" * 32, 2 if tail else 0)
        self.final, self.step = tail, 5
        self.calls = []
        self.model = SimpleNamespace(forward=self.forward, backward=self.backward)

    def forward(self, x, last, targets):
        shape = (2, 4) if self.final else (*x.shape, MVP.hidden)
        return np.full(shape, targets[0], np.float32)

    def backward(self, x, last, targets, dy):
        if self.final:
            assert dy is None
            return x.copy(), float(targets[0]) + 0.5
        assert np.all(dy == targets[0])
        return None, None

    def execute(self, meta, arrays):
        self.calls.append((meta["op"], meta["micro"]))
        info, result = self._execute(meta, arrays)
        n = len(self.calls)
        info.update(compute_s=n, rss_mib=100 - n, mlx_mib=n)
        return info, result


def test_head_and_gradient_keep_order_and_wait_for_update():
    stage = CpuStage()
    info, head = execute_bundle(stage, command("bundle_head"), inputs())
    assert stage.calls == [("forward", i) for i in range(4)]
    assert info == dict(compute_s=10, rss_mib=99, mlx_mib=4)
    assert head.keys() == {f"y{i}" for i in range(4)}
    dy = {f"dy{i}": head[f"y{i}"] for i in range(4)}
    info, out = execute_bundle(stage, command("bundle_grad"), dy)
    assert stage.calls[4:] == [("backward", i) for i in range(4)]
    assert info == dict(compute_s=26, rss_mib=95, mlx_mib=8)
    assert not out and not stage.pending and stage.count == 4 and stage.step == 5
    with pytest.raises(ValueError):
        execute_bundle(stage, command("bundle_grad"), dy)


def test_tail_logits_losses_and_gradients_roundtrip():
    stage = CpuStage(tail=True)
    batch = inputs(tail=True)
    info, out = unpack(pack(*execute_bundle(stage, command("bundle_tail"), batch)))
    assert stage.calls == [(op, i) for op in ("forward", "backward") for i in range(4)]
    assert info == dict(compute_s=36, rss_mib=99, mlx_mib=8, losses=[0.5, 1.5, 2.5, 3.5])
    assert out.keys() == {f"{k}{i}" for i in range(4) for k in ("y", "dx")}
    for i in range(4):
        np.testing.assert_array_equal(out[f"y{i}"], np.full((2, 4), i, np.float32))
        np.testing.assert_array_equal(out[f"dx{i}"], batch[f"x{i}"])
    assert not stage.pending and stage.count == 4 and stage.step == 5


@pytest.mark.parametrize("changes", [
    {"stage": 1}, {"stage": 2}, {"stage": False}, {"op": "forward"},
    {"step": 6}, {"run": "c" * 32}, {"train": True},
])
def test_reject_wrong_envelope(changes):
    stage = CpuStage()
    with pytest.raises(ValueError):
        execute_bundle(stage, dict(command("bundle_head"), **changes), inputs())
    assert not stage.calls


@pytest.mark.parametrize("field,invalid", [
    ("last3", None), ("x3", np.zeros((1, 3), np.int32)), ("extra", np.zeros(1)),
    ("x3", np.zeros((2, 129), np.int32)), ("x3", np.zeros((2, 0), np.int32)),
    ("last3", np.array([3, 0], np.int32)), ("targets3", np.array([0, -1], np.int32)),
])
def test_reject_bad_final_micro_before_any_forward(field, invalid):
    stage = CpuStage()
    batch = inputs()
    if invalid is None:
        del batch[field]
    else:
        batch[field] = invalid
    with pytest.raises(ValueError):
        execute_bundle(stage, command("bundle_head"), batch)
    assert not stage.calls and not stage.pending


def test_gradient_matches_original_widths_before_popping_pending():
    stage = CpuStage()
    _, out = execute_bundle(stage, command("bundle_head"), inputs())
    dy = {f"dy{i}": out[f"y{i}"] for i in range(4)}
    dy["dy3"] = dy["dy0"]
    with pytest.raises(ValueError):
        execute_bundle(stage, command("bundle_grad"), dy)
    assert len(stage.pending) == 4 and stage.count == 0 and len(stage.calls) == 4


def test_wrong_hidden_size_and_profile_rejected():
    stage = CpuStage(tail=True)
    batch = inputs(tail=True)
    with pytest.raises(ValueError):
        execute_bundle(stage, command("bundle_tail"), dict(batch, x3=batch["x3"][:, :, :-1]))
    stage.layout = None
    with pytest.raises(ValueError):
        execute_bundle(stage, command("bundle_tail"), batch)
    assert not stage.calls

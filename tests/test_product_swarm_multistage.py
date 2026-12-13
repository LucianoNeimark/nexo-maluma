"""CPU parity through the real Handler, session locks, and both Nexo frame codecs."""
import asyncio

import numpy as np
import pytest

from nexo.pipeline import session
from nexo.pipeline.profile import MVP
from nexo.pipeline.runtime import Handler
from nexo.pipeline.transport import pack_frame, unpack_frame
from nexo.product import wan_pipeline
from nexo.product.wan_bundle import execute_bundle


def _batch(rows):
    j = rows[0] // 2
    width = (5, 11, 2, 7)[j]
    return (np.full((2, width), j, np.int32), np.array([width - 2, width - 1], np.int32),
            np.full(2, j, np.int32))


class _Stage(Handler):
    """A stand-in for MLX with activation-dependent output and gradient-dependent state."""

    def __init__(self, pipe, i):
        super().__init__(None)
        self.layout, self.cuts, self.step = MVP, pipe.cuts, pipe.step
        self.owner = (pipe.run, pipe.attempt, i)
        self.model, self.final, self.index = self, i == pipe.size - 1, i
        self.order, self.gradients, self.state = [], [], None

    def forward(self, x, last, targets):
        if self.final:
            return x[np.arange(2), last, :4].copy()
        if self.index:
            return x + np.float32(self.index / 8)
        # Mixed BF16, FP16, signed zero and an uncompressible FP32 microbatch.
        y = np.repeat(x[..., None], MVP.hidden, axis=2).astype(np.float32)
        y[:, :, 1] = (-0., 1.0009765625, 0.125, 0.1)[targets[0]]
        return y

    def backward(self, x, last, targets, dy):
        if self.final:
            dy = x / np.float32(2.)
        self.gradients.append(dy[0, 0, :4].copy())
        return dy + np.float32(self.index / 8), float(dy.mean())

    def update(self, count):
        assert len(self.gradients) == count == 4
        self.state = np.array(self.gradients).tobytes()

    def execute(self, meta, arrays):
        self.order.append((meta["op"], meta.get("micro")))
        info, out = self._execute(meta, arrays)
        return dict(info, compute_s=0., rss_mib=10., mlx_mib=5.), out

    async def call(self, meta, arrays, timeout):
        return self.execute(meta, arrays)


class _Wire:
    transfer_bytes = 0

    def __init__(self, compact, failure=None):
        self.compact, self.failure = compact, failure
        self.calls, self.sessions = [], {}

    def session_id(self, name):
        return self.sessions[name]

    def exchange(self, meta, arrays):
        payload = pack_frame(meta, arrays, compact=self.compact)
        self.transfer_bytes += len(payload)
        return unpack_frame(payload, compact=self.compact)

    async def call(self, name, meta, arrays, timeout):
        await asyncio.sleep(0)  # Permit overlap in the stock microbatch scheduler.
        i, op = meta["stage"], meta["op"]
        self.calls.append((i, op))
        stage = self.stages[i]
        command, tensors = self.exchange(meta, arrays)
        dispatch = execute_bundle if op.startswith("bundle_") else _Stage.execute
        info, result = dispatch(stage, command, tensors)
        if op == "bundle_backward" and self.failure == "disconnect":
            self.sessions[name] = "new-session"
        if op == self.failure:
            result.pop(next(iter(result)))
        return self.exchange(info, result)


def _pipeline(monkeypatch, size, compact=False, standard=False, failure=None):
    monkeypatch.setattr(session, "batch", _batch)
    monkeypatch.setattr(wan_pipeline, "batch", _batch)
    nodes = [None if i == size // 2 else f"N-{i:08x}" for i in range(size)]
    wire = _Wire(compact, failure)
    cls = session.Pipeline if standard else wan_pipeline.BundledPipeline
    pipe = cls([24 * i // size for i in range(size + 1)], nodes=nodes, hub=wire)
    wire.stages = [_Stage(pipe, i) for i in range(size)]
    pipe.local[size // 2] = wire.stages[size // 2]
    pipe.sessions = {n: "session" for n in nodes if n}
    wire.sessions = pipe.sessions.copy()
    return pipe


@pytest.mark.parametrize("size", range(2, 10))
def test_same_outputs_gradients_and_barrier_with_fewer_rpcs(size, monkeypatch):
    ref = _pipeline(monkeypatch, size, standard=True)
    rows = list(range(8))
    expected = asyncio.run(ref.train_step(rows))
    byte_counts = []
    for compact in (False, True):
        pipe = _pipeline(monkeypatch, size, compact)
        actual = asyncio.run(pipe.train_step(rows))
        for key in ("logits", "loss"):
            assert actual[key].tobytes() == expected[key].tobytes()
        assert pipe.boundary_bytes == ref.boundary_bytes > 0
        assert pipe.step == ref.step == 1 and pipe.tokens == ref.tokens
        for i, (stage, baseline) in enumerate(zip(pipe.hub.stages, ref.hub.stages)):
            assert stage.state == baseline.state and stage.state
            assert stage.order == baseline.order
            assert stage.step == 1 and not stage.pending and stage.count == 0
            ops = [op for idx, op in pipe.hub.calls if i == idx]
            if i == size // 2:
                assert not ops
            elif i == 0:
                assert ops == ["bundle_head", "bundle_grad", "update"]
            elif i == size - 1:
                assert ops == ["bundle_tail", "update"]
            else:
                assert ops == ["bundle_forward", "bundle_backward", "update"]
        byte_counts.append(pipe.hub.transfer_bytes)
    assert byte_counts[1] < byte_counts[0]


@pytest.mark.parametrize("failure", ["bundle_forward", "bundle_backward", "disconnect"])
def test_failed_middle_never_updates_or_switches_to_standard(monkeypatch, failure):
    pipe = _pipeline(monkeypatch, 9, compact=True, failure=failure)
    with pytest.raises(ConnectionError if failure == "disconnect" else ValueError):
        asyncio.run(pipe.train_step(list(range(8))))
    assert pipe.step == pipe.tokens == 0
    assert all(op.startswith("bundle_") for _, op in pipe.hub.calls)
    assert all(s.state is None for s in pipe.hub.stages)


def test_bad_middle_gradient_is_checked_before_any_pending_input_is_consumed(monkeypatch):
    pipe = _pipeline(monkeypatch, 4)
    middle = pipe.hub.stages[1]
    meta = dict(run=pipe.run, attempt=pipe.attempt, stage=1, step=0, op="bundle_forward")
    xs = []
    for j in range(4):
        x, last, targets = _batch([j * 2])
        xs.append((np.zeros((*x.shape, MVP.hidden), np.float32), last, targets))
    _, output = execute_bundle(middle, meta, wan_pipeline._inputs(xs))
    bad = {f"dy{j}": output[f"y{j}"] for j in range(4)}
    bad["dy3"] = bad["dy0"]
    with pytest.raises(ValueError):
        execute_bundle(middle, dict(meta, op="bundle_backward"), bad)
    assert len(middle.pending) == 4 and middle.count == 0

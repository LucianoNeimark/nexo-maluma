"""CPU-only RPC contract tests. No sockets, MLX, tokens or cached model required."""
import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest

from nexo.pipeline.session import Pipeline
from nexo.product import wan_pipeline as wan


def _batch(rows):
    j = rows[0] // 2
    return (np.full((2, j + 3), j, np.int32), np.array([j + 1, j + 2], np.int32),
            np.full(2, j, np.int32))


def _hidden(j, value):
    return np.full((2, j + 3, 896), value, np.float32)


def _logits(j):
    return np.full((2, 4), j, np.float32)


def _driver(monkeypatch, count, damage=None):
    monkeypatch.setattr(wan, "batch", _batch)
    nodes = ["C", None, "A"][:count]
    cuts = [0, 11, 24] if count == 2 else [0, 8, 16, 24]
    pipe = wan.BundledPipeline(cuts, nodes=nodes)
    calls = []

    async def call(i, op, arrays, **meta):
        calls.append((i, op, meta))
        info, output = {"compute_s": .001}, {}
        if op in ("bundle_head", "bundle_tail"):
            assert i == (0 if op == "bundle_head" else 2) and not meta
            assert len(arrays) == 12
            for j in range(4):
                x, last, targets = _batch([j * 2])
                np.testing.assert_array_equal(arrays[f"x{j}"], x if i == 0 else _hidden(j, j + 2))
                np.testing.assert_array_equal(arrays[f"last{j}"], last)
                np.testing.assert_array_equal(arrays[f"targets{j}"], targets)
                output[f"y{j}"] = _hidden(j, j + 1) if i == 0 else _logits(j)
                if i == 2:
                    output[f"dx{j}"] = _hidden(j, j + 3)
            if i == 2:
                info["losses"] = [j + .25 for j in range(4)]
        elif op == "forward":
            j = meta["micro"]
            assert i == 1 and meta["train"] is True
            np.testing.assert_array_equal(arrays["x"], _hidden(j, j + 1))
            output["y"] = _logits(j) if count == 2 else _hidden(j, j + 2)
        elif op == "backward":
            j = meta["micro"]
            assert i == 1
            if count == 2:
                assert arrays == {}
                info["loss"] = j + .25
            else:
                np.testing.assert_array_equal(arrays["dy"], _hidden(j, j + 3))
            output["dx"] = _hidden(j, j + 4)
        elif op == "bundle_grad":
            assert i == 0 and not meta and len(arrays) == 4
            for j in range(4):
                np.testing.assert_array_equal(arrays[f"dy{j}"], _hidden(j, j + 4))
        else:
            assert op == "update" and meta == {"count": 4, "trace": False} and not arrays
            info["version"] = pipe.step + 1
        if damage:
            damage(op, info, output)
        return info, output

    monkeypatch.setattr(pipe, "call", call)
    return pipe, calls


@pytest.mark.parametrize("count", [2, 3])
def test_rpc_count_shapes_order_and_stats(monkeypatch, count):
    pipe, calls = _driver(monkeypatch, count)
    result = asyncio.run(pipe.train_step(list(range(8))))
    np.testing.assert_array_equal(result["logits"], np.vstack([_logits(j) for j in range(4)]))
    np.testing.assert_array_equal(result["loss"], np.arange(4, dtype=np.float32) + .25)
    assert pipe.step == 1 and pipe.tokens == sum(2 * j + 5 for j in range(4))
    assert pipe.boundary_bytes == 2 * (count - 1) * sum(_hidden(j, 0).nbytes for j in range(4))
    assert [op for _, op, _ in calls if op.startswith("bundle")] == (
        ["bundle_head", "bundle_tail", "bundle_grad"] if count == 3 else ["bundle_head", "bundle_grad"])
    for direction in ("forward", "backward"):
        assert [meta["micro"] for _, op, meta in calls if op == direction] == list(range(4))
    assert {i for i, op, _ in calls[-count:] if op == "update"} == set(range(count))
    assert pipe.stats[0]["compute_s"] == .002 and pipe.stats[0]["wait_s"] >= 0
    if count == 3:
        assert pipe.stats[2]["compute_s"] == .001


@pytest.mark.parametrize("bad_op,mutate", [
    ("bundle_head", lambda i, o: o.update(y0=o["y0"].astype(np.float16))),
    ("bundle_head", lambda i, o: i.update(compute_s=float("nan"))),
    ("bundle_tail", lambda i, o: o.update(dx1=o["dx1"][:1])),
    ("bundle_tail", lambda i, o: o["y3"].fill(np.inf)),
    ("bundle_tail", lambda i, o: i.update(losses=[float("nan")] * 4)),
    ("bundle_tail", lambda i, o: i.update(losses=[0.] * 3)),
    ("bundle_grad", lambda i, o: o.update(unexpected=np.zeros(1))),
    ("update", lambda i, o: i.update(version=7)),
])
def test_malformed_reply_never_advances_or_retries(monkeypatch, bad_op, mutate):
    def damage(op, info, output):
        if op == bad_op:
            mutate(info, output)

    pipe, calls = _driver(monkeypatch, 3, damage)
    with pytest.raises(ValueError):
        asyncio.run(pipe.train_step(list(range(8))))
    assert pipe.step == pipe.tokens == 0
    if bad_op != "update":
        assert all(op != "update" for _, op, _ in calls)


@pytest.mark.parametrize("nodes,length,trace,width", [
    ([None, None, None], 8, False, 16), (["A", None, "C"], 6, False, 16),
    (["A", None], 8, True, 16), (["A", None, "C"], 8, False, 129),
])
def test_unsupported_cases_delegate_before_sending(monkeypatch, nodes, length, trace, width):
    standard = AsyncMock(return_value={"standard": True})
    monkeypatch.setattr(Pipeline, "train_step", standard)
    monkeypatch.setattr(wan, "batch", lambda _: (np.zeros((2, width)), None, None))
    pipe = wan.BundledPipeline([0, 12, 24] if len(nodes) == 2 else [0, 8, 16, 24], nodes=nodes)
    monkeypatch.setattr(pipe, "call", AsyncMock())
    rows = list(range(length))
    assert asyncio.run(pipe.train_step(rows, trace=trace)) == {"standard": True}
    standard.assert_awaited_once_with(rows, trace=trace)
    pipe.call.assert_not_awaited()

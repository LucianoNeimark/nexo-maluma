"""Tiny causal target, no GPU. A proposal can never override a model decision."""
import asyncio
import random

import pytest

from nexo.pipeline.guide_decode import greedy


def run(words, guide, **kwargs):
    async def predict(ids, positions):
        assert 1 <= positions <= len(ids) <= kwargs.get("context", 384)
        # Each answer depends on the complete, causally visible prefix.
        # If the hint goes off track, the rest of that pass is invalid.
        out = []
        for length in range(len(ids) - positions + 1, len(ids) + 1):
            known = ids[1:length]
            if known != tuple(words[:len(known)]):
                out.append(99)
            else:
                out.append(words[len(known)] if len(known) < len(words) else 0)
        return out

    return asyncio.run(greedy(predict, [101], guide, eos=[0], **kwargs))


def test_guide_can_save_network_round_trips_only_if_target_agrees():
    guide = list(range(1, 25))
    fast = run(guide, guide)
    reference = run(guide, guide, window=0)
    assert fast.ids == reference.ids == tuple(guide)
    assert fast.finish_reason == "stop" and fast.accepted == fast.proposed == 24
    assert fast.passes == 1 and reference.passes == 25
    assert run([], guide).ids == ()


def test_wrong_hints_and_context_limits_respect_greedy_baseline():
    rng = random.Random(2026)
    for _ in range(150):
        guide = rng.choices(range(1, 10), k=rng.randrange(40))
        words = [rng.randint(1, 9), *guide[1:], 62]
        context, cap = rng.randrange(1, 50), rng.randrange(1, 50)
        ref = run(words, guide, context=context, max_new=cap, window=0)
        got = run(words, guide, context=context, max_new=cap)
        assert got.ids == ref.ids == tuple(words[:min(context, cap)])
        assert got.finish_reason == ref.finish_reason
        assert got.passes <= ref.passes
    assert run([1, 2, 3, 4], [1, 5, 6], max_new=2).finish_reason == "length"


@pytest.mark.parametrize("invalid", [[], [True], [0], [-1, 0], [0, 152064], [0, 1, 2]])
def test_rejects_incomplete_or_invalid_output(invalid):
    async def predict(*_):
        return invalid
    with pytest.raises(ValueError):
        asyncio.run(greedy(predict, [1], [2], eos=[0]))


def test_physical_draft_only_accepts_same_hosts_cut_budget_and_process():
    import numpy as np
    from nexo.pipeline.guide_decode import _prefix

    class Hub:
        transfer_bytes = 0

        def __init__(self, error):
            self.error = error
            self.machines = {"draft14-0": {"machine": "a" * 32}, "draft14-1": {"machine": "b" * 32}}
            self.calls = []

        def nodes(self):
            return self.machines

        async def call(self, node, meta, arrays, timeout):
            i, step = meta["stage"], meta["step"]
            assert node == f"draft14-{i}" and meta["op"] == "draft_forward"
            assert set(meta) == {"run", "attempt", "stage", "step", "op", "revision"}
            self.calls.append(meta)
            x = arrays["x"]
            if not i:
                assert x.dtype == np.int32 and x.ndim == 2
                y = np.zeros((1, x.shape[1], 5120), dtype=np.float32)
            else:
                assert x.shape == (1, x.shape[1], 5120) and x.dtype == np.float32
                y = x.copy()
            info = dict(stage=i, pid=17, revision="pinned", cuts=[0, 27, 31, 48],
                        peak_bytes=20, budget_bytes=100)
            if self.error == "host":
                self.machines[node]["machine"] = "d" * 32
            elif self.error == "pid":
                info["pid"] += step
            elif self.error == "activation":
                y[0, 0, 0] = np.nan
            elif self.error == "peak":
                info["peak_bytes"] = 101
            elif self.error == "cut":
                info["cuts"][1] -= 1
            self.transfer_bytes += y.nbytes
            return info, {"x": y}

    async def suffix(x, count):
        assert count == 1
        return ([3] if x.shape[1] == 1 else [0]), 30

    def generate(hub, host="c", cap=2):
        return asyncio.run(_prefix(hub, host * 32, "pinned", suffix, [4], [], [0],
                                   window=0, max_passes=cap))

    good = Hub(None)
    output, peaks, traffic = generate(good)
    assert output.ids == (3,) and peaks == [20, 20, 30] and traffic == 6 * 5120 * 4
    assert [(m["step"], m["stage"]) for m in good.calls] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert len({(m["attempt"], m["run"]) for m in good.calls}) == 1
    for bad in ("pid", "cut", "activation", "peak"):
        with pytest.raises(ValueError):
            generate(Hub(bad))
    for host in ("a", "0", "c"):
        with pytest.raises(ConnectionError):
            generate(Hub("host"), host=host)
    with pytest.raises(TimeoutError):
        generate(Hub(None), cap=1)

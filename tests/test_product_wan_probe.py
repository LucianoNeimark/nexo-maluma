"""Probe the in-memory worker protocol without sockets, a model or Metal."""
import asyncio
from unittest.mock import Mock

import numpy as np
import pytest

from nexo.pipeline.transport import Hub, identity, pack, unpack
from nexo.product import wan_probe as probe

PROFILE = dict(name="A", coordinator=False, protocol="v1", peak_mib=510, ram_mib=16384,
               first_capacity=20, capacity=24, forward_ms=1.4, backward_ms=3)
META = dict(run="a" * 32, attempt="b" * 32, step=0, stage=0, op="probe")
SIZE = 512 * 1024


def test_probe_delegates_normal_commands():
    stage = Mock()
    worker = probe.ProbeHandler(stage, PROFILE)
    meta = dict(META, op="init")
    assert worker.execute(meta, {}) is stage.execute.return_value
    stage.execute.assert_called_once_with(meta, {})


@pytest.mark.parametrize("direction,payload", [
    ("arbitrary", {}), ("ping", {"other": np.zeros(1)}), ("down", {}),
    ("down", {"data": np.zeros(SIZE, np.int32)}),
    ("down", {"data": np.zeros((SIZE, 1), np.uint8)}),
    ("down", {"data": np.zeros(SIZE + 1, np.uint8)}),
    ("up", {"data": np.zeros(SIZE, np.uint8)}),
])
def test_only_fixed_payloads(direction, payload):
    worker = probe.ProbeHandler(None, PROFILE)
    with pytest.raises(ValueError):
        worker.execute(dict(META, direction=direction), payload)
    with pytest.raises(ValueError):
        worker.execute(dict(META, direction="up", size=42), {})


def test_disallow_extra_metadata():
    with pytest.raises(ValueError):
        probe.ProbeHandler(None, dict(PROFILE, hostname="not-shared"))


def test_latency_goodput_and_poll_turnaround(monkeypatch):
    # One warmup, then three empty/up/down cycles. One high ping outlier.
    times = iter([1, 0.04, 0.08, 0.12, 0.04, 0.09, 0.11, 0.05, 0.07, 0.13])
    clock = 0
    monkeypatch.setattr(probe, "perf_counter", lambda: clock)
    worker = probe.ProbeHandler(None, PROFILE)

    async def call(name, meta, arrays, timeout):
        nonlocal clock
        clock += next(times)
        return worker.execute(meta, arrays)

    profile, result = asyncio.run(probe.measure(Mock(call=call), "A", samples=3))
    assert profile == PROFILE
    assert result == pytest.approx(dict(samples=3, rtt_ms=20, p95_ms=25,
                                        up_mbps=SIZE * 8 / 40000, down_mbps=SIZE * 8 / 80000))


def test_noisy_link_uses_whole_payload_duration(monkeypatch):
    clock = iter(range(8))
    monkeypatch.setattr(probe, "perf_counter", lambda: next(clock))
    worker = probe.ProbeHandler(None, PROFILE)

    async def call(name, meta, arrays, timeout):
        return worker.execute(meta, arrays)

    _, result = asyncio.run(probe.measure(Mock(call=call), "A", samples=1))
    assert result["up_mbps"] == result["down_mbps"] == SIZE * 8 / 1e6


@pytest.mark.parametrize("samples", [0, 21, 1.5, True])
def test_bound_trial(samples):
    with pytest.raises(ValueError):
        asyncio.run(probe.measure(None, "A", samples))


def test_wrong_worker_is_rejected():
    async def call(*args, **kwargs):
        return {"profile": PROFILE}, {}

    with pytest.raises(ValueError):
        asyncio.run(probe.measure(Mock(call=call), "C"))


def test_hub_round_trip():
    async def exercise():
        hub = Hub("test")
        handler = probe.ProbeHandler(None, PROFILE)
        peer = dict(name="A", machine="a" * 32, session="b" * 32)

        async def worker():
            completed = 0
            while completed < 4:
                poll = await hub._route(dict(peer, kind="poll"), {})
                if poll.status_code == 204:
                    await asyncio.sleep(0)  # Let the hub clear its previous command.
                    continue
                completed += 1
                job, arrays = unpack(poll.body)
                key = dict(identity(job["input"]), id=job["id"])
                output, result = handler.execute(job["input"], arrays)
                envelope = dict(peer, kind="result", key=key, output=output)
                await hub._route(*unpack(pack(envelope, result)))

        running = asyncio.create_task(worker())
        await asyncio.sleep(0)
        profile, metrics = await probe.measure(hub, "A", samples=1)
        await running
        assert profile == PROFILE and metrics["samples"] == 1
        assert metrics["rtt_ms"] > 0 and min(metrics["up_mbps"], metrics["down_mbps"]) > 0

    asyncio.run(asyncio.wait_for(exercise(), timeout=4))

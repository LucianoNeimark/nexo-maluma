"""Benchmark contracts on CPU. No worker process, open port, model or GPU."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from examples.product import swarm_bench as bench

DIGEST = "a" * 64
LOSSES = [1.25, 1.125]


def report():
    return dict(mode="local_processes", verified=True, steps=2, reuses=1,
                losses=LOSSES, state_sha256=DIGEST, transport="bundled", cuts=[0, 12, 24],
                events=[dict(event="plan", stages=["remote", "B"]),
                        dict(event="commit", step_ms=32), dict(event="commit", step_ms=28)],
                secret="not-for-output")


def test_default_and_custom_matrix():
    defaults = bench.arguments([])
    assert (defaults.workers, defaults.rtt_ms, defaults.steps, defaults.quantum) == ([1, 3], [0, 37, 176], 2, 2)
    args = bench.arguments("--workers 1 3 --rtt-ms 0 37 --steps 4 --quantum 1".split())
    assert (args.workers, args.rtt_ms, args.steps, args.quantum) == ([1, 3], [0, 37], 4, 1)


@pytest.mark.parametrize("args", ["--workers 0", "--workers 9", "--rtt-ms -1",
                                  "--rtt-ms 501", "--steps 21", "--host remote"])
def test_bounded_and_loopback_only(args):
    with pytest.raises(SystemExit):
        bench.arguments(args.split())


def test_adds_half_rtt_to_both_http_legs(monkeypatch):
    sequence = []

    async def route(self, meta, arrays):
        assert self.demo and meta == {"kind": "result"}
        sequence.append("dispatch")
        return "next poll"

    async def sleep(value):
        sequence.append(value)

    monkeypatch.setattr(bench.SwarmHub, "_route", route)
    monkeypatch.setattr(bench, "asyncio", SimpleNamespace(sleep=sleep))
    for ms in (0, 37, 176):
        hub = bench.DelayedHub("test", ms)
        sequence.clear()
        assert asyncio.run(hub._route({"kind": "result"}, {})) == "next poll"
        assert sequence == ([ms / 2000, "dispatch", ms / 2000] if ms else ["dispatch"])


@pytest.mark.parametrize("bad", [{"steps": 1}, {"verified": False}, {"events": []},
                                 {"mode": "physical_macs"}])
def test_refuses_partial_or_wrong_placement(bad):
    with pytest.raises(RuntimeError):
        bench._summary(dict(report(), **bad), 1, 37, (LOSSES, DIGEST))
    with pytest.raises(RuntimeError):
        bench._summary(report(), 3, 37, (LOSSES, DIGEST))


@pytest.mark.parametrize("failure", [False, True])
def test_fixed_participants_and_cleanup_on_failure(tmp_path, monkeypatch, failure):
    events = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("socket closed")

        def bind(self, pair):
            assert pair == ("127.0.0.1", 0)

        def getsockname(self):
            return "127.0.0.1", 9999

    class Server:
        started = should_exit = False

        def __init__(self, config):
            assert not config.proxy_headers and not config.access_log

        async def serve(self, sockets):
            self.started = True
            while not self.should_exit:
                await asyncio.sleep(.001)
            events.append("server stopped")

    class Children:
        def __init__(self, port, token, local, folder):
            assert port == 9999 and folder == tmp_path

        async def add(self):
            events.append("add")

        async def close(self):
            events.append("children closed")

    async def finish(hub):
        events.append("finish")

    async def train(hub, local, folder, **kwargs):
        assert kwargs == dict(policy="dynamic", min_stages=2, max_stages=2, steps=2,
                              quantum=1, min_peers=1, demo=True, progress=None)
        if failure:
            raise RuntimeError("planned failure")
        return report()

    monkeypatch.setattr(bench, "socket", SimpleNamespace(socket=Socket))
    monkeypatch.setattr(bench.uvicorn, "Server", Server)
    monkeypatch.setattr(bench, "Rehearsal", Children)
    monkeypatch.setattr(bench, "train", train)
    monkeypatch.setattr(bench.DelayedHub, "finish", finish)
    monkeypatch.setattr(bench.DelayedHub, "available", lambda h: {"a": ({}, {"rtt_ms": 38, "fast": True})})
    trial = bench.trial(tmp_path, {}, 1, 37, bench.arguments(["--quantum", "1"]), (LOSSES, DIGEST))
    if failure:
        with pytest.raises(RuntimeError, match="planned failure"):
            asyncio.run(trial)
    else:
        result = asyncio.run(trial)
        assert result["step_ms"] == [32, 28] and result["reuses"] == 1
        assert result["state_exact"] and result["losses_exact"] and result["fast"]
        assert result["median_rtt_ms"] == 38 and "not-for-output" not in json.dumps(result)
    assert events == ["add", "finish", "server stopped", "children closed", "socket closed"]


@pytest.mark.parametrize("change", [{}, {"losses": [1., 1.]}, {"state_sha256": "b" * 64}])
def test_matrix_compares_every_arm_to_monolithic(monkeypatch, capsys, change):
    calls = []

    async def reference(stages, cuts, hub, folder, task, steps, progress):
        assert stages == ["B"] and cuts == [0, 24] and hub is None
        return dict(losses=LOSSES, task_sha256="c" * 64, seed=2026), None

    async def trial(folder, local, workers, rtt_ms, args, ref):
        calls.append((workers, rtt_ms))
        sample = dict(report(), **change)
        sample["events"][0]["stages"] = ["role"] * (workers + 1)
        return bench._summary(sample, workers, rtt_ms, ref)

    monkeypatch.setattr(bench, "ready", lambda: True)
    monkeypatch.setattr(bench, "calibration", lambda *args: {})
    monkeypatch.setattr(bench, "_run", reference)
    monkeypatch.setattr(bench.tasks, "load", lambda *args: None)
    monkeypatch.setattr(bench, "state_digest", lambda saved: DIGEST)
    monkeypatch.setattr(bench, "trial", trial)
    experiment = bench.benchmark(bench.arguments("--workers 1 3 --rtt-ms 0 37".split()))
    if change:
        with pytest.raises(RuntimeError, match="diverged"):
            asyncio.run(experiment)
        assert len(calls) == 1
    else:
        asyncio.run(experiment)
        assert calls == [(1, 0), (1, 37), (3, 0), (3, 37)]
    output = capsys.readouterr().out
    assert "not-for-output" not in output and output.count("BENCH ") == len(calls) + 1

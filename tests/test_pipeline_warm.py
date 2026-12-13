"""Inference lifetime and remote ownership without sockets, MLX or weights."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nexo.pipeline import api, checkpoint, engine
from nexo.pipeline.session import Pipeline


def saved(key="a", cuts=None):
    plan = dict(run=key * 32, step=1, round=1, rounds=1, cuts=cuts or [0, 24])
    return checkpoint.Checkpoint(key * 64, plan, [{}], [])


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.delenv("NEXO_SPLIT_14B", raising=False)
    monkeypatch.delenv("NEXO_SPLIT_CUTS", raising=False)
    monkeypatch.setenv("NEXO_SPLIT_NODES", "local")
    monkeypatch.setattr(engine, "machine_id", lambda: "b" * 32)
    sessions = {"A": "one", "C": "two"}
    hub = SimpleNamespace(transfer_bytes=0, session_id=sessions.get,
                          nodes=lambda: {n: {"machine": n.lower() * 32} for n in sessions})
    state = SimpleNamespace(saved=saved(), valid=True, opened=[], closed=[], requests=[],
                            reads=[], gate=None, lock=None, fail=False, sessions=sessions)

    def load(folder, key):
        state.reads.append(key)
        if not state.valid:
            raise ValueError("Corrupted checkpoint")
        assert key == state.saved.key
        return state.saved

    async def enter(pipe):
        assert state.opened == state.closed
        pipe.sessions = {n: pipe.hub.session_id(n) for n in pipe.nodes if n}
        state.opened.append(pipe.attempt)
        return pipe

    async def leave(pipe, *args):
        await asyncio.sleep(0)
        state.closed.append(pipe.attempt)

    async def forward(pipe, text):
        if state.lock is not None:
            assert state.lock.locked()
        state.requests.append(text)
        if state.gate:
            await state.gate.wait()
        if state.fail:
            raise ConnectionError
        return np.array([[0, 3, 0, 0]], np.float32)

    monkeypatch.setattr(checkpoint, "latest", lambda *a, **kw: state.saved)
    monkeypatch.setattr(checkpoint, "load", load)
    monkeypatch.setattr(engine, "batch", lambda rows: rows[0]["text"])
    monkeypatch.setattr(Pipeline, "__aenter__", enter)
    monkeypatch.setattr(Pipeline, "__aexit__", leave)
    monkeypatch.setattr(Pipeline, "forward", forward)
    state.engine = engine.Engine(tmp_path, hub)
    return state


def test_warm_threshold_revalidation_and_rollover(fake):
    async def check():
        owner = fake.engine
        first = await owner.classify("one", .25)
        assert first["label"] == "pagos"
        assert (await owner.classify("two", 1.))["route"] == "fallback"
        assert (await owner.classify("three", first["confidence"])) == first
        assert fake.requests == ["one", "two", "three"] and len(fake.opened) == 1
        assert fake.reads == [fake.saved.key] * 3
        fake.saved = owner.last = saved("d")
        assert (await owner.classify("next", .25))["run"] == "d" * 32
        assert len(fake.closed) == 1 and len(fake.opened) == 2
        fake.valid = False
        assert (await owner.classify("bad", .25))["run"] is None
        assert fake.closed == fake.opened
        fake.valid, fake.fail = True, True
        assert (await owner.classify("broken", .25))["route"] == "fallback"
        assert len(fake.opened) == 3 and fake.closed == fake.opened

    asyncio.run(check())


def test_peer_replaced_or_lost_while_warm(fake):
    async def check():
        owner = fake.engine
        owner.nodes, owner.cuts = ["A", None], [0, 12, 24]
        fake.saved = owner.last = saved(cuts=owner.cuts)
        assert (await owner.classify("one", .25))["route"] == "local"
        fake.sessions["A"] = "replacement"
        assert (await owner.classify("two", .25))["route"] == "local"
        assert len(fake.opened) == 2 and fake.closed == fake.opened[:1]
        del fake.sessions["A"]
        assert (await owner.classify("offline", .25))["route"] == "fallback"
        assert fake.requests == ["one", "two"] and fake.closed == fake.opened

    asyncio.run(check())


def test_session_changed_before_close_and_during_rpc():
    events = []
    session = ["old"]

    async def call(node, meta, arrays, timeout):
        events.append(meta["op"])
        session[0] = "replacement"
        return {}, {}

    hub = SimpleNamespace(transfer_bytes=0, session_id=lambda _: session[0], call=call)
    pipe = Pipeline([0, 12, 24], hub=hub, nodes=["A", None])
    pipe.sessions = {"A": "old"}

    async def check():
        with pytest.raises(ConnectionError, match="vencida"):
            await pipe.call(0, "forward", {})
        assert not pipe.sessions_current()
        await pipe.close()
        assert events == ["forward"]  # no close for a different worker

    asyncio.run(check())


@pytest.mark.parametrize("cause", ["timeout", "training"])
def test_release_idle_stage(fake, monkeypatch, cause):
    async def check():
        owner = fake.engine
        owner.training_lock = asyncio.Lock()
        if cause == "timeout":
            monkeypatch.setattr(engine, "IDLE_SECONDS", .01)
        await owner.classify("one", .25)
        if cause == "training":
            await owner.training_lock.acquire()
        assert not fake.closed
        await asyncio.wait_for(owner._watcher, 2)
        assert fake.closed == fake.opened
        assert owner.training_lock.locked() == (cause == "training")

    asyncio.run(check())


def test_no_idle_14b_reservation(fake):
    async def check():
        owner = fake.engine
        owner.nodes, owner.cuts = ["A", None, "C"], [0, 14, 31, 48]
        fake.saved = owner.last = saved(cuts=owner.cuts)
        assert (await owner.classify("one", .25))["route"] == "local"
        assert fake.closed == fake.opened

    asyncio.run(check())


def test_cancelled_or_draining_request_cannot_strand_or_reuse_stages(fake):
    async def check():
        owner = fake.engine
        fake.gate = asyncio.Event()
        request = asyncio.create_task(owner.classify("wait", .25))
        while not fake.requests:
            await asyncio.sleep(.001)
        assert (await owner.classify("another", .25))["route"] == "fallback"
        stop = asyncio.create_task(owner.close_inference())
        await asyncio.sleep(0)
        assert not stop.done() and not fake.closed
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await stop
        assert fake.closed == fake.opened and not owner.serving

    asyncio.run(asyncio.wait_for(check(), 2))


def test_api_serializes_active_forward_and_drains_on_stop_and_shutdown(fake, tmp_path):
    admin = FastAPI()
    fake.lock = admin.state.training_lock = asyncio.Lock()
    api.install(admin, runs=tmp_path, token="test")
    with TestClient(admin, headers={"X-Nexo": "1"}) as client:
        def query():
            return client.post("/api/pipeline/classify", json={"text": "one", "threshold": .25}).json()

        assert query()["route"] == "local" and not fake.lock.locked()
        assert query()["route"] == "local" and len(fake.opened) == 1
        assert client.post("/api/pipeline/stop", json={}).is_success
        assert fake.closed == fake.opened
        client.portal.call(fake.lock.acquire)
        assert query()["route"] == "fallback" and fake.lock.locked()
        client.portal.call(fake.lock.release)
        assert query()["route"] == "local" and len(fake.opened) == 2
    assert fake.closed == fake.opened and not fake.lock.locked()


@pytest.mark.parametrize("action", ["start", "resume"])
def test_admin_retires_warm_stages_before_opening_training(fake, monkeypatch, tmp_path, action):
    data = engine.tasks.load(tmp_path, None)
    fake.saved.plan.update(rounds=2, digest=data.digest, task_id=None, rows=len(data.train))
    started = asyncio.Event()

    async def epochs(owner, pipe):
        assert fake.lock.locked() and fake.closed == fake.opened[:1]
        assert len(fake.opened) == 2 and (pipe.saved is not None) == (action == "resume")
        started.set()

    monkeypatch.setattr(engine.Engine, "_epochs", epochs)
    admin = FastAPI()
    fake.lock = admin.state.training_lock = asyncio.Lock()
    api.install(admin, runs=tmp_path, token="test")
    with TestClient(admin, headers={"X-Nexo": "1"}) as client:
        result = client.post("/api/pipeline/classify", json={"text": "one", "threshold": .25})
        assert result.json()["route"] == "local"
        payload = {"checkpoint_id": fake.saved.key} if action == "resume" else {"rounds": 2}
        assert client.post("/api/pipeline/" + action, json=payload).is_success
        client.portal.call(asyncio.wait_for, started.wait(), 2)
    assert fake.closed == fake.opened and not fake.lock.locked()

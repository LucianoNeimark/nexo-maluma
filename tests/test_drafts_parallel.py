"""Exercise the sharded draft protocol entirely in memory, without MLX or sockets."""
import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nexo import coordinator
from nexo.drafts import parallel, service, shard
from nexo.drafts.weights import REVISION, digest
from nexo.pipeline import transport
from test_coordinator import A, B, C, ADMIN, Engine, TOKEN, TRAIN, local
from test_drafts_api import Source


START = "/api/drafts/train"
STATE = "/api/drafts/training"
ROWS = [([31, 32], [32, 99]), ([15], [99])]


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("NEXO_DRAFT_REPO", str(tmp_path))
    monkeypatch.delenv("NEXO_DRAFT_SHARE_SHA256", raising=False)
    monkeypatch.setattr(coordinator, "optional_api", lambda name: None)
    monkeypatch.setattr(service, "Knowledge", Source)
    monkeypatch.setattr(transport, "machine_id", lambda: A)
    monkeypatch.setattr(parallel.ft, "RUNS", tmp_path.resolve())


@pytest.mark.parametrize("peer", [None, A, B, "0" * 32])
def test_physical_requires_opt_in_and_distinct_verified_ids(tmp_path, monkeypatch, peer):
    if peer is not None:
        monkeypatch.setenv("NEXO_DRAFT_SHARE_SHA256", "c" * 64)
    nodes = {"draft-0": {"machine": B}, "draft-1": {"machine": peer}}
    monkeypatch.setattr(transport.Hub, "nodes", lambda self: nodes)
    send = AsyncMock()
    monkeypatch.setattr(transport.Hub, "call", send)
    panel = coordinator.create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(panel) as api, TestClient(coordinator.worker_app(panel)) as vpn:
        assert not api.get(STATE).json()["physical_ready"]
        response = api.post(START, json={"mode": "physical_macs"}, headers=ADMIN)
        assert response.status_code == (403 if peer is None else 409)
        assert api.get(STATE).json()["status"] == "idle"
        assert vpn.post(START, json={}, headers=ADMIN).status_code == 404
        assert vpn.get(STATE).status_code == 404
        assert vpn.post("/drafts/pipeline/v1").status_code == (404 if peer is None else 401)
        assert not panel.state.training_lock.locked()
    send.assert_not_called()


@pytest.mark.parametrize("changed", ["train.jsonl", "valid.jsonl", "source.json"])
def test_remote_permission_is_bound_to_exact_manifest_and_splits(tmp_path, changed):
    data = tmp_path / "data"
    data.mkdir()
    receipt = dict(source=Source.sha, revision=REVISION)
    for part in ("train", "valid"):
        path = data / (part + ".jsonl")
        path.write_text(json.dumps({"fixture": part}))
        receipt[part + "_sha256"] = digest(path)
    manifest = data / "source.json"
    manifest.write_text(json.dumps(receipt))
    share = digest(manifest)
    assert parallel.corpus(tmp_path, Source.sha, share=share) == receipt
    with pytest.raises(ValueError):
        parallel.corpus(tmp_path, "d" * 40, share=share)
    with (data / changed).open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError):
        parallel.corpus(tmp_path, Source.sha, share=share)


class Hub:
    def __init__(self, bad_shape=False):
        self.bad_shape = bad_shape
        self.transfer_bytes = 100
        self.calls = [[], []]

    def nodes(self):
        return {"draft-0": {"machine": B}, "draft-1": {"machine": C}}

    async def call(self, node, meta, arrays, timeout):
        i = meta["stage"]
        assert node == f"draft-{i}" and meta["op"] == "draft_forward"
        assert meta["revision"] == REVISION and set(arrays) == {"x"}
        self.calls[i].append(meta["step"])
        x = arrays["x"]
        if i == 0:
            assert x.dtype == np.int32
            y = np.repeat(x.astype(np.float32)[:, :, None], 2560, axis=2)
        else:
            assert x.dtype == np.float32
            y = x + 1
            if self.bad_shape:
                y = y[:, :, :-1]
        await asyncio.sleep(0)
        self.transfer_bytes += 20
        return dict(stage=i, pid=os.getpid()+i+1, peak_bytes=10+i, revision=REVISION), {"x": y}


@pytest.mark.parametrize("remote", [False, True])
def test_stages_preserve_feature_and_target_order(remote):
    hub, state = Hub(), {}
    result = asyncio.run(parallel.prefixes(hub, ROWS, A, state, remote))
    assert hub.calls == [[0, 1], [0, 1]]
    assert state["prefix_0"] == state["prefix_1"] == 2
    assert state["prefix_peak_bytes"] == [10, 11] and state["transfer_bytes"] == 80
    for (features, targets), (tokens, expected) in zip(result, ROWS, strict=True):
        assert targets == expected
        np.testing.assert_array_equal(features[0, :, 0], np.array(tokens) + 1)


def test_stage_rejects_wrong_hidden_width():
    with pytest.raises(ExceptionGroup) as exc:
        asyncio.run(parallel.prefixes(Hub(bad_shape=True), ROWS, A, {}, True))
    assert exc.value.subgroup(ValueError) is not None


def test_training_holds_shared_lock_and_keeps_previous_adapter_on_error(tmp_path, monkeypatch):
    folder = tmp_path / "drafts"
    folder.mkdir()
    previous = folder / "active-split"
    previous.write_text(B)
    entered, resume, closed = threading.Event(), threading.Event(), threading.Event()

    @asynccontextmanager
    async def cluster():
        try:
            yield Hub()
        finally:
            closed.set()

    def fail(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        raise ValueError("private corpus detail")

    monkeypatch.setattr(parallel, "prepare", lambda desk, share: ({}, ROWS[:1], ROWS[1:]))
    monkeypatch.setattr(parallel, "local_cluster", cluster)
    monkeypatch.setattr(shard, "load_tail", lambda _: object())
    monkeypatch.setattr(parallel.ft, "fit", fail)
    panel = coordinator.create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(panel) as api:
        settings = {"mode": "local_processes", "steps": 1}
        assert api.post(START, json=settings).status_code == 403
        assert api.post(START, json=dict(settings, steps=True), headers=ADMIN).status_code == 422
        assert api.post(START, json=settings, headers=ADMIN).status_code == 202
        try:
            assert entered.wait(3) and closed.is_set()
            assert api.get(STATE).json()["status"] == "training"
            assert api.post(START, json=settings, headers=ADMIN).status_code == 409
            assert api.post("/api/drafts/reply", json={"text":"hola"}, headers=ADMIN).status_code == 409
        finally:
            resume.set()
        async def wait_for_release():
            async with asyncio.timeout(3):
                async with panel.state.training_lock:
                    pass
        api.portal.call(wait_for_release)
        result = api.get(STATE)
        assert result.json()["status"] == "failed" and "private corpus detail" not in result.text
        assert previous.read_text() == B
    assert not panel.state.training_lock.locked()


@pytest.mark.parametrize("nodes", [[], [A], ["0" * 32], [B, B], [B, C]])
def test_pair_requires_exactly_one_verified_remote(tmp_path, monkeypatch, nodes):
    monkeypatch.setenv("NEXO_DRAFT_SHARE_SHA256", "a" * 64)
    peers = {f"draft-{i}": {"machine": value} for i, value in enumerate(nodes)}
    monkeypatch.setattr(transport.Hub, "nodes", lambda self: peers)
    panel = coordinator.create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(panel) as api:
        assert api.post(START, headers=ADMIN, json={"mode":"physical_pair"}).status_code == 409
        assert not panel.state.training_lock.locked()
        assert api.get(STATE).json()["status"] == "idle"


@pytest.mark.parametrize("index", [0, 1])
def test_two_macs_explicitly_select_just_the_missing_stage(monkeypatch, index):
    remote, local_hub = Hub(), Hub()
    remote.nodes = lambda: {f"draft-{index}": {"machine": B}}
    local_hub.nodes = lambda: {f"draft-{1-index}": {"machine": A}}
    closed = []
    @asynccontextmanager
    async def local_prefix(indices):
        assert indices == (1-index,)
        try:
            yield local_hub
        finally:
            closed.append(True)
    monkeypatch.setattr(parallel, "local_cluster", local_prefix)

    async def start():
        async with parallel.pair_cluster(remote, parallel.placement(remote)) as hub:
            assert not parallel.physical(hub)
            assert parallel.remote_stages(hub) == [index]
            with pytest.raises(ConnectionError):
                await parallel.prefixes(hub, ROWS, C, {"mode":"physical_macs"}, True)
            state = {"mode": "physical_pair"}
            rows = await parallel.prefixes(hub, ROWS, C, state, True)
            assert len(rows) == len(ROWS)
            assert state["transfer_bytes"] == 80
            assert state["prefix_1"] == state["prefix_0"] == 2
    asyncio.run(start())
    assert closed == [True]
    assert remote.calls[index] == local_hub.calls[1-index] == [0, 1]
    assert remote.calls[1-index] == local_hub.calls[index] == []


def test_reject_new_identity_during_pair_startup(monkeypatch):
    remote = Hub()
    remote.nodes = lambda: {"draft-1": {"machine": B}}
    @asynccontextmanager
    async def local_prefix(indices):
        remote.nodes = lambda: {"draft-1": {"machine": C}}
        yield Hub()
    monkeypatch.setattr(parallel, "local_cluster", local_prefix)
    async def start():
        async with parallel.pair_cluster(remote, parallel.placement(remote)):
            pytest.fail("No se puede cambiar de nodo durante la conexión.")
    with pytest.raises(ConnectionError):
        asyncio.run(start())


@pytest.mark.parametrize("mode", ["physical_pair","physical_macs"])
def test_reject_peer_changes_during_dataset_preparation(monkeypatch, tmp_path, mode):
    folder = tmp_path / "drafts"
    folder.mkdir()
    (folder / "active-split").write_text(C)
    monkeypatch.setenv("NEXO_DRAFT_SHARE_SHA256", "d" * 64)
    nodes = {"draft-1": {"machine": B}}
    if mode == "physical_macs":
        nodes["draft-0"] = {"machine": C}
    monkeypatch.setattr(transport.Hub, "nodes", lambda self: nodes)
    send = AsyncMock()
    monkeypatch.setattr(transport.Hub, "call", send)
    prepared = threading.Event()

    def change_placement(desk, share):
        nodes.clear()
        nodes["draft-0"] = {"machine": B}
        if mode == "physical_macs":
            nodes["draft-1"] = {"machine": C}
        prepared.set()
        return {}, ROWS[:1], ROWS[1:]

    monkeypatch.setattr(parallel, "prepare", change_placement)
    panel = coordinator.create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(panel) as api:
        assert api.post(START, headers=ADMIN, json=dict(mode=mode)).status_code == 202
        assert prepared.wait(3)

        async def wait():
            async with asyncio.timeout(3):
                async with panel.state.training_lock:
                    pass
        api.portal.call(wait)
        status = api.get(STATE)
        assert status.json()["status"] == "failed"
        assert A not in status.text and B not in status.text and C not in status.text
        assert (folder / "active-split").read_text() == C
        send.assert_not_called()

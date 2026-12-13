import asyncio
import hashlib
import json
import os
import secrets
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nexo.pipeline.api import install
from nexo.pipeline.tasks import FILES, LABELS, load

PREFIX = "/api/pipeline"
TASK_ID = "a" * 32


def publish(runs, *, rows=None, **metadata):
    folder = runs / "tasks" / TASK_ID
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        data = rows if name == "train.jsonl" and rows is not None else [
            {"text": f"Consulta {name}", "label": "pagos"}
        ]
        raw = b"".join(json.dumps(row).encode() + b"\n" for row in data)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        (folder / name).write_bytes(raw)
    manifest = dict(schema="nexo.task.v1", task_id=TASK_ID, kind="support_classification",
                    labels=LABELS, sha256=hashes)
    (folder / "task.json").write_text(json.dumps({**manifest, **metadata}))
    return folder


def test_task_digest_covers_exact_split_bytes(tmp_path):
    mvp = load(tmp_path, None)
    assert (len(mvp.train), len(mvp.eval), mvp.test) == (160, 40, [])
    folder = publish(tmp_path)
    task = load(tmp_path, TASK_ID)
    assert task.task_id == TASK_ID and len(task.digest) == 64
    assert task.train != task.eval != task.test
    for name in FILES:
        path = folder / name
        original = path.read_bytes()
        path.write_bytes(original.replace(b"Consulta", b"consulta"))
        with pytest.raises(ValueError):
            load(tmp_path, TASK_ID)
        path.write_bytes(original)
    publish(tmp_path, rows=[{"text": "Otra consulta", "label": "pagos"}])
    assert load(tmp_path, TASK_ID).digest != task.digest


def test_reject_invalid_manifest_rows_and_paths(tmp_path):
    for task_id in ("../x", "", "A" * 32, "a" * 31, 12):
        with pytest.raises(ValueError):
            load(tmp_path, task_id)
    for invalid in ({"schema": "nexo.task.v2"}, {"task_id": "b" * 32}, {"labels": LABELS[::-1]},
                    {"kind": "other"}, {"sha256": {}}, {"rows": []},
                    {"rows": [{"text": "X" * 301, "label": "pagos"}]},
                    {"rows": [{"text": "X", "label": "cobros"}]},
                    {"rows": [{"text": " ", "label": "envios"}]}):
        publish(tmp_path, **invalid)
        with pytest.raises(ValueError):
            load(tmp_path, TASK_ID)
    folder = publish(tmp_path)
    for path in (folder / "test.jsonl", folder, folder.parent):
        actual = path.rename(tmp_path / "original")
        path.symlink_to(actual)
        with pytest.raises(ValueError):
            load(tmp_path, TASK_ID)
        path.unlink()
        actual.rename(path)


class FakeEngine:
    def __init__(self, lock):
        self.lock = lock
        self.status = "idle"
        self.task_id = None
        self.closed = 0

    def state(self):
        return {"status": self.status, "task_id": self.task_id, "stages": [], "metrics": {}}

    def prepare(self, data, rounds):
        assert self.lock.locked()
        self.task_id = data.task_id
        self.rounds = rounds
        self.status = "training"
        self.stopping = asyncio.Event()

    def resume(self, checkpoint_id):
        assert self.lock.locked()
        if checkpoint_id != "last":
            raise RuntimeError("Checkpoint vencido.")
        self.status = "training"
        self.stopping = asyncio.Event()

    def stop(self):
        self.stopping.set()

    async def train(self):
        try:
            await self.stopping.wait()
            self.status = "stopped"
        finally:
            await asyncio.sleep(0)
            assert self.lock.locked()
            self.closed += 1

    async def classify(self, text, threshold):
        assert text == "Consulta"
        serve = threshold <= 0.8
        return dict(route="local" if serve else "fallback",
                    label="pagos" if serve else None, confidence=0.8, run="run")


@pytest.fixture
def panel(monkeypatch, tmp_path):
    admin = FastAPI()
    admin.state.training_lock = asyncio.Lock()
    engine = FakeEngine(admin.state.training_lock)
    vpn = FastAPI()
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "nexo.pipeline.engine",
                      SimpleNamespace(Engine=lambda runs, hub: engine))
        vpn.mount("/pipeline", install(admin, runs=tmp_path, token="fixture"))
    with TestClient(vpn) as worker:
        assert worker.post("/pipeline/v1").status_code == 401
        assert worker.get(PREFIX + "/state").status_code == 404
        assert worker.get("/pipeline" + PREFIX + "/state").status_code == 404
    return TestClient(admin, headers={"X-Nexo": "1"}), engine


def test_shared_lock_and_shutdown(panel, tmp_path):
    client, engine = panel
    publish(tmp_path)
    with client:
        assert client.get(PREFIX + "/state").json() == engine.state()
        start, resume, stop = (PREFIX + "/" + action for action in ("start", "resume", "stop"))
        checkpoint = {"checkpoint_id": "last"}
        assert client.post(start, json={"task_id": "b" * 32}).status_code == 422
        assert not engine.lock.locked()
        assert client.post(resume, json={"checkpoint_id": "old"}).status_code == 409
        assert not engine.lock.locked()
        # The other engine owns the lock. An idle pipeline stop must leave it alone.
        asyncio.run(engine.lock.acquire())
        assert client.post(start, json={}).status_code == 409
        assert client.post(resume, json=checkpoint).status_code == 409
        assert client.post(stop, json={}).status_code == 200
        assert engine.lock.locked()
        engine.lock.release()

        started = client.post(start, json={"task_id": TASK_ID, "rounds": 3})
        assert started.json()["task_id"] == TASK_ID and engine.rounds == 3
        assert client.post(start, json={}).status_code == 409
        assert client.post(resume, json=checkpoint).status_code == 409
        assert client.post(stop, json={}).json()["status"] == "stopped"
        assert engine.closed == 1 and not engine.lock.locked()
        assert client.post(resume, json=checkpoint).json()["status"] == "training"
        assert client.post(start, json={}).status_code == 409
        assert engine.lock.locked()
    assert engine.closed == 2 and not engine.lock.locked()


def test_admin_json_and_classify(panel):
    client, _ = panel
    with client:
        start, classify = PREFIX + "/start", PREFIX + "/classify"
        assert client.post(start, json={}, headers={"X-Nexo": "0"}).status_code == 403
        assert client.post(start, json={}, headers={"Origin": "http://other"}).status_code == 403
        assert client.post(start, content=b"{}").status_code == 415
        assert client.post(start, json={"x": "x" * 8192}).status_code == 413
        for body in ({"task_id": "../x"}, {"rounds": True}, {"rounds": 13}, {"extra": 1}):
            assert client.post(start, json=body).status_code == 422
        for body in ({"text": " "}, {"text": "x" * 301}, {"text": "X", "threshold": 1.1}):
            assert client.post(classify, json=body).status_code == 422
        assert client.post(classify, json={"text": "Consulta"}).json()["route"] == "fallback"
        query = {"text": "Consulta", "threshold": 0.8}
        assert client.post(classify, json=query).json()["label"] == "pagos"


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="NEXO_E2E=1 habilita los procesos MLX.")
def test_real_admin_trains_and_serves_from_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("NEXO_SPLIT_NODES", "local,local,local")
    messages = ("¿Cuándo llega?", "Me cobraron dos veces", "Quiero devolverlo", "Olvidé la clave")
    publish(tmp_path, rows=[dict(text=t, label=k) for t, k in zip(messages, LABELS)])

    def create_panel():
        admin = FastAPI()
        admin.state.training_lock = asyncio.Lock()
        install(admin, runs=tmp_path, token=secrets.token_urlsafe(32))
        return TestClient(admin, headers={"X-Nexo": "1"})

    query = {"text": "¿Me pueden enviar la factura de mi compra?", "threshold": 0.25}
    with create_panel() as client:
        assert client.post(PREFIX + "/classify", json=query).json()["route"] == "fallback"
        start = client.post(PREFIX + "/start", json={"task_id": TASK_ID, "rounds": 2})
        assert start.status_code == 200
        assert client.post(PREFIX + "/start", json={}).status_code == 409
        deadline = time.monotonic() + 120
        while True:
            state = client.get(PREFIX + "/state").json()
            if state["status"] not in ("training", "evaluating"):
                break
            assert time.monotonic() < deadline, state
            time.sleep(0.05)
        assert state["status"] == "completed", state
        assert state["task_id"] == TASK_ID
        assert len(state["history"]) == 2
        assert not any("test" in entry for entry in state["history"])
        assert state["checkpoint"]["round"] == state["round"] == 2
        assert not state["checkpoint"]["resumable"]
        assert len(state["stages"]) == 3 and state["metrics"]["mode"] == "local_processes"
        assert state["metrics"]["step"] == 2 and state["metrics"]["transfer_bytes"] > 0
        assert not client.app.state.training_lock.locked()
        answer = client.post(PREFIX + "/classify", json=query).json()
        assert answer["route"] == "local" and answer["label"] in LABELS
        assert 0.25 <= answer["confidence"] <= 1 and answer["run"] == state["run"]

    with create_panel() as restarted:
        restored = restarted.post(PREFIX + "/classify", json=query)
        assert restored.json() == answer

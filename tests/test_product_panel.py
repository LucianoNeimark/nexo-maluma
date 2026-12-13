"""Exercise the product through both real ASGI listeners without loading weights."""

import re
import time

import numpy as np
from fastapi.testclient import TestClient
from starlette.routing import Mount

from nexo.coordinator import create_app, worker_app
from nexo.product.api import install
from nexo.product.datasets import LABELS, load_split
from nexo.weights import REVISION
from nexo.worker import Job

ADMIN = {"X-Nexo": "1"}
TOKEN = "panel-test"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
POLL = {"id": "a" * 32, "name": "worker-test", "chip": "CPU", "revision": REVISION}


class Engine:
    initial = np.zeros(3, dtype="<f4")

    def __init__(self):
        self.rows = []

    async def evaluate_rows(self, weights, rows):
        self.rows = rows
        return await self.evaluate(weights)

    async def evaluate(self, weights):
        return dict(accuracy=0, correct=0, total=len(self.rows), loss=1, scores=[])


def local(app):
    return TestClient(app, base_url="http://127.0.0.1:8876", client=("127.0.0.1", 42780))


def product_app(tmp_path):
    app = create_app(Engine(), [], TOKEN, tmp_path)
    if not any(r.path == "/api/product" for r in app.routes):
        install(app, runs=tmp_path)
    return app


def post(client, path, **fields):
    return client.post("/api/" + path, headers=ADMIN, json=fields)


def test_product_precedes_static_and_stays_off_worker_listener(tmp_path):
    app = product_app(tmp_path)
    mounts = [r.path for r in app.routes if isinstance(r, Mount)]
    assert mounts.index("/api/product") < mounts.index("")
    with local(app) as client:
        assert client.get("/").status_code == 200
        scan = post(client, "product/scan", kind="sample")
        assert scan.status_code == 200 and scan.headers["cache-control"] == "no-store"
        top = scan.json()["candidates"][0]
        assert top["provider"] == "openai" and top["task"] == "support_classification"
        assert top["priority"] == 2 and top["dynamic"] is False
        assert re.fullmatch("[0-9a-f]{64}", scan.json()["sha"])
        task = post(client, "product/tasks/demo").json()
        assert task["counts"] == {"train": 160, "eval": 40, "test": 40}
        assert len(load_split(tmp_path, task["task_id"], "test")) == 40
    with TestClient(worker_app(app), client=("100.87.0.1", 8800)) as vpn:
        assert vpn.post("/worker/poll", headers=AUTH, json=POLL).status_code == 204
        for path in ("/api/product/scan", "/api/product/tasks/demo", "/api/start", "/api/stop"):
            assert vpn.post(path, headers={**ADMIN, **AUTH}, json={}).status_code == 404
        assert vpn.get("/api/state", headers=AUTH).status_code == 404


def test_mounted_guard_rejects_unauthorized_or_invalid_input(tmp_path):
    with local(product_app(tmp_path)) as client:
        path = "/api/product/tasks/demo"
        assert client.post(path, json={}).status_code == 403
        headers = {**ADMIN, "Origin": "https://elsewhere.invalid"}
        assert client.post(path, json={}, headers=headers).status_code == 403
        assert client.post(path, content="{}", headers=ADMIN).status_code == 415
        assert post(client, "product/tasks/demo", padding="x" * 8192).status_code == 413
        response = post(client, "product/scan", kind="sample", token="private-test-value")
        assert response.status_code == 422 and "private-test-value" not in response.text
        assert not (tmp_path / "tasks").exists()


def poll(client):
    return client.post("/worker/poll", headers=AUTH, json=POLL)


def next_task(client):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        response = poll(client)
        if response.status_code == 200:
            return response.json()
        assert response.status_code == 204
        time.sleep(0.01)
    raise AssertionError(client.get("/api/state").json())


def upload(client, train_size=len(LABELS)):
    uid = post(client, "product/uploads", authorized=True, source="panel-test").json()["upload_id"]
    path = "product/uploads/" + uid
    for split in ("train", "eval", "test"):
        size = train_size if split == "train" else len(LABELS)
        rows = [dict(text=f"Consulta {split} {i}", label=LABELS[i % len(LABELS)]) for i in range(size)]
        for i in range(0, size, 80):
            assert post(client, path + "/batch", split=split, rows=rows[i:i+80]).status_code == 200
    return post(client, path + "/finish").json()["task_id"]


def test_launcher_protects_v1_calls_without_interfering_with_workers(tmp_path):
    from examples.product.serve import make_panel

    with local(make_panel(Engine(), TOKEN, tmp_path)) as client:
        assert poll(client).status_code == 204
        for path in ("/api/start", "/api/stop"):
            assert client.post(path, json={}).status_code == 403
            alien = {**ADMIN, "Origin": "http://127.0.0.1:8877"}
            assert client.post(path, headers=alien, json={}).status_code == 403
            assert client.post(path, headers=ADMIN, content="{}").status_code == 415
            assert client.post(path, headers=ADMIN, json={"x": "x" * 8192}).status_code == 413
        assert client.get("/api/state").json()["status"] == "idle"
        same = {**ADMIN, "Origin": "http://127.0.0.1:8876"}
        assert client.post("/api/start", headers=same, json={"rounds": 1}).status_code == 200
        assert next_task(client)["round"] == 1
        assert client.post("/api/stop", headers=same, json={}).json()["status"] == "stopped"


def test_standalone_panel_validates_selection_and_switches_back_to_v1(tmp_path):
    from examples.product.serve import make_panel

    engine = Engine()
    with local(make_panel(engine, TOKEN, tmp_path)) as client:
        state = client.get("/api/state").json()
        assert state["status"] == "idle" and state["task_id"] is None
        assert state["capabilities"]["product"] is True
        assert state["samples"] == 160
        task_id = upload(client)
        # No node is ready. The failed selection may not replace the v1 dataset.
        assert post(client, "start", task_id=task_id).status_code == 409
        assert not engine.rows and client.get("/api/state").json()["samples"] == 160
        assert poll(client).status_code == 204
        assert client.post("/api/start", json={}).status_code == 403
        assert post(client, "start", task_id="../other").status_code == 422
        assert post(client, "start", task_id="0" * 32).status_code == 422
        assert post(client, "start", rounds=13).status_code == 422

        started = post(client, "start", rounds=2, task_id=task_id).json()
        assert started["task_id"] == task_id and started["samples"] == 4
        assert started["rounds"] == 2 and started["status"] in ("training", "evaluating")
        job = next_task(client)
        assert engine.rows == load_split(tmp_path, task_id, "eval")
        if state["capabilities"].get("resume"):
            # In the recovery coordinator each lease has a distinct job ID.
            assert re.fullmatch("[0-9a-f]{32}", job["run"])
        else:
            assert job["run"] == started["run"]
        assert sorted(r["text"] for r in job["rows"]) == sorted(
            r["text"] for r in load_split(tmp_path, task_id, "train"))
        assert post(client, "start", rounds=1).status_code == 409
        assert client.get("/api/state").json()["task_id"] == task_id
        assert post(client, "stop").json()["status"] == "stopped"

        # A task missing the held-out split is incomplete, even if train and eval are intact.
        (tmp_path / "tasks" / task_id / "test.jsonl").unlink()
        assert post(client, "start", task_id=task_id).status_code == 422
        assert client.get("/api/state").json()["status"] == "stopped"
        assert poll(client).status_code == 204
        legacy = post(client, "start", rounds=1).json()
        assert legacy["task_id"] is None and legacy["samples"] == 160
        assert len(next_task(client)["rows"]) == 160
        if not state["capabilities"].get("resume"):
            assert len(engine.rows) == 40
        assert post(client, "stop").json()["status"] == "stopped"


def test_v1_per_worker_limit_preserves_previous_selection(tmp_path, monkeypatch):
    from examples.product.serve import make_panel

    engine = Engine()
    with local(make_panel(engine, TOKEN, tmp_path)) as client:
        first = upload(client)
        at_limit = upload(client, 480)
        too_many = upload(client, 481)
        for name in "abcd":
            worker = {**POLL, "id": name * 32, "name": name}
            assert client.post("/worker/poll", headers=AUTH, json=worker).status_code == 204
        assert post(client, "start", task_id=first).status_code == 200
        assert post(client, "stop").status_code == 200
        before = engine.rows
        # A stale node still appears in /state but is pruned before dispatch.
        monkeypatch.setattr("nexo.coordinator.Node.online", lambda node: node.name != "d")
        response = post(client, "start", task_id=too_many)
        if client.get("/api/state").json()["capabilities"].get("resume"):
            # The integrated coordinator already partitions larger tasks into wire batches.
            assert response.status_code == 200 and response.json()["samples"] == 481
            assert len(Job.model_validate(next_task(client), strict=True).rows) <= 160
            assert post(client, "stop").status_code == 200
            return
        assert response.status_code == 422 and "480" in response.json()["detail"]
        state = client.get("/api/state").json()
        assert state["task_id"] == first and state["samples"] == 4 and state["status"] == "stopped"
        assert engine.rows is before

        started = post(client, "start", task_id=at_limit).json()
        assert started["task_id"] == at_limit
        assert [n["samples"] for n in started["workers"]] == [160, 160, 160]
        assert len(Job.model_validate(next_task(client), strict=True).rows) == 160
        assert post(client, "stop").status_code == 200


def test_separate_identifiers_for_two_calls_on_one_line(tmp_path, monkeypatch):
    from nexo.product import api

    def scan(files):
        return [dict(path="example.ts", line=1, dynamic=False, task="classification",
                     confidence="medium") for _ in range(2)]

    monkeypatch.setattr(api, "scan_files", scan)
    candidates = api.analyze(api.Source(kind="sample"))["candidates"]
    assert candidates[0]["id"] != candidates[1]["id"]
    assert candidates == api.analyze(api.Source(kind="sample"))["candidates"]

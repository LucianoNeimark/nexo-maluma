import asyncio
import base64
import json
import time
from collections import Counter

import numpy as np
from fastapi.testclient import TestClient

from nexo.coordinator import create_app, split_rows, worker_app
from nexo.weights import REVISION

TOKEN = "private"
ADMIN = {"X-Nexo": "1"}
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TRAIN = [{"text": str(i), "label": str(i % 4)} for i in range(13)]
A, B, C = ("a" * 32, "b" * 32, "c" * 32)


class Engine:
    initial = np.zeros(3, dtype="<f4")

    async def evaluate(self, weights):
        await asyncio.sleep(0)
        score = float(weights.mean() / 10)
        return {"accuracy": score, "correct": 0, "total": 1, "loss": 1, "scores": []}

    async def predict(self, weights, text):
        return {"label": "cuenta", "confidence": float(weights.mean() / 10)}

    def save(self, weights, path):
        path.write_bytes(weights.tobytes())

    def load(self, path):
        return np.fromfile(path, dtype="<f4")


def local(app):
    return TestClient(app, base_url="http://localhost:8765", client=("127.0.0.1", 65432))


def poll(client, uid=A, **kwargs):
    payload = dict(id=uid, name=uid[0], chip="Apple M2", revision=REVISION)
    return client.post("/worker/poll", json={**payload, **kwargs}, headers=AUTH)


def result(client, job, uid, val, **kwargs):
    adapter = base64.b64encode(np.full(3, val, dtype="<f4").tobytes()).decode("ascii")
    payload = dict(id=uid, run=job["run"], round=job["round"], adapter=adapter,
                   loss=1.5, seconds=0.2)
    return client.post("/worker/result", json={**payload, **kwargs}, headers=AUTH)


def wait_for(client, status):
    start = time.monotonic()
    while True:
        state = client.get("/api/state").json()
        if state["status"] == status:
            return state
        assert time.monotonic() - start < 2, state
        time.sleep(0.005)


def test_partitions():
    for count in range(1, 9):
        parts = split_rows(TRAIN, count)
        assert parts == split_rows(TRAIN, count)
        assert sorted(int(row["text"]) for part in parts for row in part) == list(range(len(TRAIN)))
        assert max(map(len, parts)) - min(map(len, parts)) <= 1
        labels = [Counter(r["label"] for r in part) for part in parts]
        for label in "0123":
            totals = [counts[label] for counts in labels]
            assert max(totals) - min(totals) <= 1


def test_network_boundaries(tmp_path):
    url = "http://100.88.0.1:8766"
    app = create_app(Engine(), TRAIN, TOKEN, tmp_path, vpn_url=url)
    with local(app) as client:
        state = client.get("/api/state").json()
        assert state["mode"] == "vpn" and state["vpn_url"] == url
        assert state["rounds"] == 8
        assert client.get("/api/state", headers={"Host": "another.site"}).status_code == 403
        assert client.post("/api/start", json={}).status_code == 403
        assert client.post("/api/start", json={}, headers=ADMIN).status_code == 409
        assert client.post("/api/start", json={"rounds": 13}, headers=ADMIN).status_code == 422
        assert client.post("/worker/poll", json={}).status_code == 401
        assert client.post("/worker/result", json={"adapter": "x" * 12000}, headers=AUTH).status_code == 413
        assert client.get("/api/adapter").status_code == 404
        assert poll(client, revision="wrong").status_code == 409
        assert poll(client, name="<b>").status_code == 422
        vpn_ip = ("100.88.0.4", 10010)
        with TestClient(app, base_url="http://localhost", client=vpn_ip) as remote:
            assert remote.get("/api/state").status_code == 403
        with TestClient(worker_app(app), client=vpn_ip) as vpn:
            for route in ("/", "/api/state", "/api/adapter", "/docs", "/openapi.json"):
                assert vpn.get(route, headers=AUTH).status_code == 404
            assert vpn.post("/api/start", headers=ADMIN, json={}).status_code == 404
            assert vpn.post("/worker/poll", headers={"Authorization": "Bearer oops"}).status_code == 401
            assert poll(vpn).status_code == 204
        assert client.get("/api/state").json()["workers"][0]["id"] == A


def test_fedavg_freezes_roster_rejects_stale_and_restores(tmp_path):
    app = create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(app) as client:
        assert poll(client, A).status_code == poll(client, B).status_code == 204
        assert client.post("/api/start", headers=ADMIN, json={"rounds": 2}).status_code == 200
        assert client.post("/api/start", headers=ADMIN, json={}).status_code == 409
        assert wait_for(client, "training")["history"][0]["round"] == 0
        first, second = poll(client, A).json(), poll(client, B).json()
        assert poll(client, A).json() == first
        assert poll(client, C).status_code == 204
        assert len(first["rows"]) == 7 and len(second["rows"]) == 6
        assert result(client, first, C, 1).status_code == 409
        assert result(client, first, A, 1, round=2).status_code == 409
        assert result(client, first, A, 1, run=C).status_code == 409
        for val in (float("nan"), float("inf")):
            assert result(client, first, A, val).status_code == 422
        for adapter in ("notbase64", "AAAA"):
            assert result(client, first, A, 1, adapter=adapter).status_code == 422
        assert result(client, first, A, 1).status_code == 200
        assert result(client, first, A, 1).status_code == 409
        assert poll(client, A).status_code == 204
        assert result(client, second, B, 3).status_code == 200
        assert wait_for(client, "training")["round"] == 2
        third, fourth = poll(client, A).json(), poll(client, B).json()
        assert third["rows"] == first["rows"] and fourth["rows"] == second["rows"]
        assert third["adapter"] == fourth["adapter"]
        average = np.frombuffer(base64.b64decode(third["adapter"]), dtype="<f4")
        np.testing.assert_allclose(average, (7 + 6 * 3) / 13)
        assert result(client, first, A, 1).status_code == 409
        assert result(client, third, A, 4).status_code == 200
        assert result(client, fourth, B, 4).status_code == 200
        completed = wait_for(client, "completed")
        assert completed["available"] and completed["available_run"] == first["run"]
        assert [item["round"] for item in completed["history"]] == [0, 1, 2]
        folder = tmp_path / first["run"]
        assert json.loads((folder / "report.json").read_text())["history"] == completed["history"]
        binary = client.get("/api/adapter").content
        np.testing.assert_allclose(np.frombuffer(binary, dtype="<f4"), 4)
    with local(create_app(Engine(), TRAIN, TOKEN, tmp_path)) as client:
        restored = wait_for(client, "completed")
        assert restored["available_run"] == completed["run"]
        assert restored["history"] == completed["history"]
        assert 0 < restored["elapsed"] == completed["elapsed"]
        assert restored["mode"] == "local" and restored["vpn_url"] is None
        assert restored["workers"] == []
        assert poll(client).status_code == 204
        assert client.post("/api/start", headers=ADMIN, json={}).json()["rounds"] == 8
        assert wait_for(client, "training")["run"] != first["run"]
        job = poll(client).json()
        stopped = client.post("/api/stop", headers=ADMIN, json={}).json()
        assert stopped["status"] == "stopped"
        assert result(client, job, A, 1).status_code == 409
        assert client.get("/api/adapter").content == binary
        query = client.post("/api/predict", headers=ADMIN, json={"text": "Ingreso"}).json()
        assert query["base"]["confidence"] == 0
        assert np.isclose(query["tuned"]["confidence"], .4)
        assert query["available_run"] == first["run"]


def test_timeout_and_retry(tmp_path):
    with local(create_app(Engine(), TRAIN, TOKEN, tmp_path, timeout=0.15)) as client:
        assert poll(client).status_code == 204
        assert client.post("/api/start", headers=ADMIN, json={"rounds": 1}).status_code == 200
        assert wait_for(client, "failed")["error"]
        assert not list(tmp_path.iterdir())
        assert client.post("/api/start", headers=ADMIN, json={"rounds": 1}).status_code == 200
        wait_for(client, "training")
        job = poll(client).json()
        assert result(client, job, A, 3).status_code == 200
        assert wait_for(client, "completed")["available"]


def test_stale_workers_release_capacity(monkeypatch, tmp_path):
    from nexo import coordinator

    with local(create_app(Engine(), TRAIN, TOKEN, tmp_path)) as client:
        for i in range(coordinator.MAX_NODES):
            assert poll(client, str(i) * 32).status_code == 204
        assert poll(client, C).status_code == 409
        monkeypatch.setattr(coordinator, "IDLE_TTL", 0)
        assert all(w["status"] == "offline" for w in client.get("/api/state").json()["workers"])
        assert poll(client, C).status_code == 204
        monkeypatch.setattr(coordinator, "IDLE_TTL", 5)
        assert client.post("/api/start", headers=ADMIN, json={"rounds": 1}).status_code == 200
        wait_for(client, "training")
        assert len(poll(client, C).json()["rows"]) == len(TRAIN)


def test_nonfinite_evaluation_cannot_replace_available_model(tmp_path):
    class Corrupt(Engine):
        broken = False

        async def evaluate(self, weights):
            return {"loss": float("nan")} if self.broken else await super().evaluate(weights)

    engine = Corrupt()
    with local(create_app(engine, TRAIN, TOKEN, tmp_path)) as client:
        assert poll(client).status_code == 204
        assert client.post("/api/start", headers=ADMIN, json={"rounds": 1}).status_code == 200
        wait_for(client, "training")
        assert result(client, poll(client).json(), A, 2).status_code == 200
        previous = wait_for(client, "completed")
        engine.broken = True
        assert client.post("/api/start", headers=ADMIN, json={}).status_code == 200
        failed = wait_for(client, "failed")
        assert failed["history"] == []
        assert failed["available_run"] == previous["run"]
        assert len(list(tmp_path.glob("*/report.json"))) == 1


def test_local_routing_only_when_ready_and_confident(tmp_path):
    with local(create_app(Engine(), TRAIN, TOKEN, tmp_path)) as client:
        def classify(threshold):
            return client.post("/api/classify", headers=ADMIN,
                               json={"text": "Acceso al perfil", "threshold": threshold})

        assert classify(.8).json()["route"] == "fallback"
        assert classify(1.01).status_code == 422
        assert poll(client).status_code == 204
        assert client.post("/api/start", headers=ADMIN, json={"rounds": 1}).status_code == 200
        wait_for(client, "training")
        assert result(client, poll(client).json(), A, 8).status_code == 200
        wait_for(client, "completed")
        response = classify(.75).json()
        assert response["route"] == "local" and response["label"] == "cuenta"
        response = classify(.9).json()
        assert response["route"] == "fallback" and response["label"] is None

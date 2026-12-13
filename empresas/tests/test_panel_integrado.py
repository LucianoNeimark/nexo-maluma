"""The primary UI shares its MLX queue but never publishes the pilot to workers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest


def test_mounted_panel_lock_and_artifacts(tmp_path):
    if not (Path(__file__).resolve().parents[2] / "nexo/coordinator.py").is_file():
        pytest.skip("Solo para el checkout integrado.")
    from nexo.coordinator import create_app, worker_app

    class Model:
        initial = np.zeros(65536, dtype="<f4")

        def train(self, weights, rows, step):
            time.sleep(.03)
            return weights, 0.1

        def evaluate(self, weights, rows):
            return {"correct":1,"total":1,"scores":[{"correct":True,"confidence":.92}]}

        def save(self, weights, path):
            path.write_bytes(weights.tobytes())

        def load(self, path):
            return np.fromfile(path, dtype="<f4")

    with ThreadPoolExecutor(max_workers=1) as pool:
        engine = SimpleNamespace(pool=pool, model=Model(), initial=Model.initial)
        app = create_app(engine, [], "test", tmp_path, business_port=8877)
        with TestClient(app, base_url="http://127.0.0.1:8877", client=("127.0.0.1", 65432)) as c:
            assert c.get("/api/state").json()["capabilities"]["business"]
            assert c.get("/empresas/", follow_redirects=False).headers["location"] == "/#comunidad"
            assert c.get("/red/api/state").json() == c.get("/empresas/api/state").json()
            assert c.get("/empresas/api/state").json()["repo"]["name"] == "Tienda Sur"
            payload = {"mode":"community","rounds":1}
            headers = {"X-Nexo":"1"}
            r = c.post("/red/api/start", json=payload, headers=headers)
            uid = r.json()["active"]["id"]
            assert c.post("/api/start", json={"rounds":1}, headers=headers).status_code == 409
            for _ in range(200):
                state = c.get("/empresas/api/state").json()
                if state["active"] is None:
                    break
                time.sleep(.01)
            assert state["runs"][0]["status"] == "completed"
            assert "balance" not in state and "accounts" not in state
            assert not app.state.training_lock.locked()
            patch = c.get(f"/empresas/api/runs/{uid}/patch").text
            assert "/red/api/predict" in patch and uid in patch
        with TestClient(worker_app(app)) as vpn:
            assert vpn.get("/empresas/api/state").status_code == 404
            assert vpn.get("/red/api/state").status_code == 404

"""Contracts exercised before either companion checkout is present."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nexo import coordinator as api
from test_coordinator import ADMIN, Engine, TOKEN, TRAIN, local, poll, result, wait_for


@pytest.mark.parametrize("product,pipeline", [(False, False), (True, False), (False, True), (True, True)])
def test_combinations(tmp_path, monkeypatch, product, pipeline):
    enabled = {}

    def attach_product(admin, *, runs):
        assert runs == tmp_path
        assert isinstance(admin.state.training_lock, asyncio.Lock)

        @admin.post("/api/product/example")
        async def example():
            return {"source": "example"}

    def attach_pipeline(admin, *, runs, token):
        assert runs == tmp_path and token == TOKEN
        vpn = FastAPI()

        @vpn.get("/v1")
        async def worker():
            return {"protocol": 1}

        @admin.get("/api/pipeline/state")
        async def state():
            return {"busy": admin.state.training_lock.locked()}

        return vpn

    if product:
        enabled["product"] = SimpleNamespace(install=attach_product)
    if pipeline:
        enabled["pipeline"] = SimpleNamespace(install=attach_pipeline)
    monkeypatch.setattr(api, "optional_api", enabled.get)
    app = api.create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(app) as client, TestClient(api.worker_app(app)) as vpn:
        caps = client.get("/api/state").json()["capabilities"]
        assert caps["product"] is product and caps["pipeline"] is pipeline
        assert vpn.get("/api/product/example").status_code == 404
        assert vpn.get("/api/pipeline/state").status_code == 404
        assert vpn.get("/pipeline/v1").status_code == (200 if pipeline else 404)
        assert client.get("/pipeline/v1").status_code == 404
        if product:
            assert client.post("/api/product/example", json={}).status_code == 403
            assert client.post("/api/product/example", headers=ADMIN, json={}).json()["source"] == "example"
        if pipeline:
            assert not client.get("/api/pipeline/state").json()["busy"]
            assert poll(client).status_code == 204
            assert client.post("/api/start", json={}, headers=ADMIN).is_success
            assert client.get("/api/pipeline/state").json()["busy"]
            assert client.post("/api/stop", json={}, headers=ADMIN).is_success
            assert not client.get("/api/pipeline/state").json()["busy"]


def test_missing_dependency_fails(monkeypatch):
    def broken(name):
        raise ModuleNotFoundError(name="dependency")
    monkeypatch.setattr(api.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError):
        api.optional_api("product")


def test_lock_busy_and_release(tmp_path):
    app = api.create_app(Engine(), TRAIN, TOKEN, tmp_path)
    lock = app.state.training_lock
    with local(app) as client:
        def start():
            return client.post("/api/start", headers=ADMIN, json={"rounds": 1})
        assert start().status_code == 409
        assert not lock.locked()
        assert poll(client).is_success
        client.portal.call(lock.acquire)
        try:
            assert start().status_code == 409
            assert client.post("/api/stop", headers=ADMIN, json={}).is_success
            assert lock.locked()
        finally:
            client.portal.call(lock.release)
        assert start().is_success
        wait_for(client, "training")
        assert lock.locked()
        assert result(client, poll(client).json(), "a"*32, 3).is_success
        wait_for(client, "completed")
        assert not lock.locked()

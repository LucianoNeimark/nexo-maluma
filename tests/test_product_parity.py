"""Local parity is evidence for exactly one stage layout during one session."""
import asyncio
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from nexo.product import parity, planner
from nexo.product.api import install


def split():
    return dict(status="idle", metrics=dict(mode="local_processes", parity_passed=None),
                stages=[dict(index=i, node=f"local-{i}", status="ready", to=i*12+11, **{"from":i*12})
                        for i in range(2)],
                workers=[dict(name=f"local-{i}", status="ready") for i in range(2)])


def test_check_is_local_and_topology_specific():
    state = split()
    proof = {"cuts": (0, 12, 24)}
    state["status"] = "completed"
    for section in ("workers", "stages"):
        for node in state[section]:
            node["status"] = "stopped"
    candidate = parity.for_planning(state, proof)
    assert candidate["local_check"]
    assert candidate["stages"][0]["status"] == "ready"
    assert state["stages"][0]["status"] == "stopped"
    assert state["metrics"]["parity_passed"] is None
    for mode in (None, "physical_macs"):
        assert not parity.local_layout(dict(state, metrics=dict(mode=mode)))
    assert not parity.local_layout(dict(state, status="training"))
    assert not parity.for_planning(state, {"cuts": (0, 8, 16, 24)}).get("local_check")
    state["metrics"]["parity_passed"] = False
    assert not parity.for_planning(state, proof).get("local_check")
    state = split()
    state["stages"][0]["node"] = "remote"
    assert not parity.local_layout(state)


def test_panel_uses_local_check_without_pretending_to_verify_a_run(monkeypatch, tmp_path):
    app = FastAPI()
    lock = app.state.training_lock = asyncio.Lock()
    pipe = split()
    started = []

    @app.get("/api/state")
    async def state():
        return {"status":"idle", "capabilities":{"pipeline":True,"product":True},
                "workers":[{"id":"1","status":"ready"}]}

    @app.get("/api/pipeline/state")
    async def pipeline():
        return pipe

    @app.post("/api/pipeline/start")
    async def begin(body: dict):
        started.append(body)
        pipe.update(body, status="training", run="new", round=0)
        return pipe

    async def fake(cuts):
        assert lock.locked()
        return {"cuts": cuts, "steps":2, "mode":"local_processes"}

    monkeypatch.setattr(parity, "verify", fake)
    monkeypatch.setattr(planner, "POLL_SECONDS", .01)
    install(app, runs=tmp_path)
    with TestClient(app,base_url="http://localhost",client=("127.0.0.1",8765),
                    headers={"X-Nexo":"1"}) as api:
        def call(path, **data):
            return api.post("/api/product/"+path,json=data)
        task_id = call("tasks/demo").json()["task_id"]
        assert call("play", task_id=task_id,measure_pipeline=True).status_code == 409
        assert not started
        assert call("plan").json()["can_verify"]
        assert call("verify-pipeline",steps=2000).status_code == 422
        assert call("verify-pipeline").status_code == 200
        assert not lock.locked()
        preview = call("plan").json()
        assert not preview["can_verify"] and preview["options"][1]["eligible"]
        result = call("play",task_id=task_id,measure_pipeline=True).json()
        assert result["plan"]["engine"] == "pipeline"
        assert started == [{"task_id":task_id,"rounds":8}]
        assert call("verify-pipeline").status_code == 409
        pipe.update(status="completed",round=8)
        end = time.monotonic()+2
        while time.monotonic() < end:
            opt = call("plan").json()["options"][1]
            if opt["seen"]:
                break
            time.sleep(.02)
        assert opt["seen"] == 1
        assert pipe["metrics"]["parity_passed"] is None
        assert "elapsed" not in pipe


def test_no_proof_on_partial_result(monkeypatch):
    runner = pytest.importorskip("scripts.split_parity")

    async def incomplete(steps):
        return dict(steps=steps, comparisons=[], parity_passed=True, mode="local_processes")
    monkeypatch.setattr(runner, "run", incomplete)
    with pytest.raises(parity.HTTPException, match="Could not verify"):
        asyncio.run(parity.verify((0, 12, 24)))

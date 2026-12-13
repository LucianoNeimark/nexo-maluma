"""Community training without a budget, legacy reports and project isolation."""
import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import HTTPException

import plataforma
import red

SAMPLE = Path(__file__).resolve().parents[1] / "tienda"


class FakeModel:
    def __init__(self):
        self.model = self
        self.initial = np.zeros(red.SIZE, dtype="<f4")

    def evaluate(self, weights, step):
        return dict(round=step, total=40, correct=step)

    def train(self, weights, rows, step):
        return weights, 0.2

    def save(self, weights, path):
        path.write_bytes(weights.tobytes())


def make_platform(root, repo=SAMPLE, vpn=None):
    p = plataforma.Platform(repo, root, 8790, "http://127.0.0.1:8791", vpn)
    p.engine = FakeModel()
    return p


def test_exhausted_legacy_balance_never_blocks_training(tmp_path):
    async def scenario():
        original = make_platform(tmp_path)
        # Four ten-round runs used to consume the entire initial balance.
        for i in range(4):
            run = dict(id=str(i)*32, started=i+1, status="completed", mode="community",
                       rounds=10, credits=30, budget=30, project=original.repo["revision"],
                       nodes=[dict(round=10, credits=10) for _ in red.SHARDS])
            if i:
                run.update(sponsor="project", project_key=original.project_key)
                for index, node in enumerate(run["nodes"], 1):
                    node["account"] = f"node{index}"
            original.commit(run)
        archived = {f: f.read_bytes() for f in original.home.glob("*/report.json")}
        assert len(archived) == 4
        p = make_platform(tmp_path)
        app, _ = plataforma.apps(p)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8790",
                headers={"X-Nexo":"1"}) as client:
            initial = (await client.get("/api/state")).json()
            assert len(initial["runs"]) == 4
            assert all("credits" not in run and "sponsor" not in run for run in initial["runs"])
            assert all("account" not in node and "credits" not in node
                       for run in initial["runs"] for node in run["nodes"])
            for job in (dict(mode="community", rounds=1),
                        dict(mode="community", rounds=1, budget=0, sponsor="node2")):
                response = await client.post("/api/start", json=job)
                assert response.is_success
                active = response.json()["active"]
                assert {"credits", "budget", "sponsor"}.isdisjoint(active)
                await p.task
                uid = active["id"]
                run = (await client.get(f"/api/runs/{uid}/report")).json()
                assert run == p.runs[0] and run["status"] == "completed"
                assert [n["name"] for n in run["nodes"]] == list(red.NAMES["community"])
                assert all({"credits", "account"}.isdisjoint(n) for n in run["nodes"])
                assert {"credits", "budget", "sponsor"}.isdisjoint(run)
            p.start(plataforma.Start(mode="community", rounds=12))
            p.cancel()
            await p.task
            assert p.runs[0]["status"] == "stopped"
            state = (await client.get("/api/state")).json()
            assert {"accounts", "balance"}.isdisjoint(state)
            assert len(state["runs"]) == 7
            assert make_platform(tmp_path).state()["runs"] == state["runs"]
            for path, data in archived.items():
                assert path.read_bytes() == data
                assert (await client.get(f"/api/runs/{path.parent.name}/report")).json() == json.loads(data)

    asyncio.run(scenario())


def test_project_and_vpn_isolation(tmp_path):
    source = make_platform(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "support.py").write_bytes((SAMPLE / "support.py").read_bytes())
    separate = make_platform(tmp_path, other)
    assert not separate.state()["runs"]
    request = plataforma.Start(mode="community", rounds=1)
    for revision, key in [(source.repo["revision"], source.project_key), ("changed", separate.project_key)]:
        separate.runs = [dict(id="a"*32, status="completed", project=revision, project_key=key)]
        for call in (separate.state, lambda: separate.start(request), lambda: separate.completed("a"*32)):
            with pytest.raises(HTTPException) as bad:
                call()
            assert bad.value.status_code == 409
        assert separate.task is None
    vpn = make_platform(tmp_path, vpn="federated")
    with pytest.raises(HTTPException) as bad:
        vpn.start(request)
    assert bad.value.status_code == 409

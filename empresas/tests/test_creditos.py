"""Local community credit transfers, legacy receipts and project isolation."""
import asyncio
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import HTTPException

import plataforma
import red

SAMPLE = Path(__file__).resolve().parents[1] / "tienda"


def receipt(uid, rounds, sponsor="project", started=1):
    return dict(id=uid, started=started, status="completed", mode="community", sponsor=sponsor,
                rounds=rounds, credits=3 * rounds, nodes=[
                    dict(round=rounds, credits=rounds, account=key)
                    for key in red.providers(sponsor)])


def test_legacy_reports_and_reversed_roles():
    old = receipt("old", 8)
    del old["sponsor"]
    for n in old["nodes"]:
        del n["account"]
    second = receipt("new", 2, "node2", started=2)
    assert red.providers("node2") == ("node1", "project", "node3")
    history = [second, old, deepcopy(second), deepcopy(old)]
    book = red.accounts(history)
    assert red.ledger(history) == book["project"]["balance"] == 98
    assert book["project"] == dict(id="project", name="Project", balance=98, earned=2, spent=24, rounds=2)
    assert book["node2"] == dict(id="node2", name="Node 2", balance=2, earned=8, spent=6, rounds=8)
    assert book["node1"]["earned"] == book["node3"]["earned"] == 10
    assert sum(p["balance"] for p in book.values()) == 120
    assert sum(p["earned"] for p in book.values()) == sum(p["spent"] for p in book.values()) == 30


def test_invalid_transfers():
    original = receipt("first", 4)
    with pytest.raises(ValueError):
        red.accounts([original, receipt("first", 1)])
    with pytest.raises(ValueError):
        red.accounts([receipt("too-early", 1, "node1", started=0), original])
    with pytest.raises(ValueError):
        red.accounts([original, {**receipt("vpn", 1, "node2", started=2), "transport":"vpn"}])
    for bad in [{"credits":13}, {"rounds":0}, {"sponsor":"unknown"}, {"id":""},
                {"nodes":original["nodes"][:2]}]:
        with pytest.raises(ValueError):
            red.accounts([{**original, **bad}])
    for patch in [{"account":"project"}, {"account":"node2"}, {"credits":5}, {"round":1}]:
        bad = deepcopy(original)
        bad["nodes"][0].update(patch)
        with pytest.raises(ValueError):
            red.accounts([bad])
    for field in ("credits", "account"):
        bad = deepcopy(original)
        del bad["nodes"][0][field]
        with pytest.raises(ValueError):
            red.accounts([bad])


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


def test_api_charge_reuse_cancel_and_persistence(tmp_path):
    async def scenario():
        p = make_platform(tmp_path)
        app, _ = plataforma.apps(p)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8790",
                headers={"X-Nexo":"1"}) as client:
            job = dict(mode="community", rounds=3, budget=9)
            assert (await client.post("/api/start", json=job)).is_success
            await p.task
            first = (await client.get("/api/state")).json()
            assert first["balance"] == 111
            assert first["runs"][0]["sponsor"] == "project"
            assert [a["balance"] for a in first["accounts"]] == [111,3,3,3]
            for other in (dict(sponsor="unknown"), dict(sponsor="node1"),
                          dict(sponsor="node1", mode="federated"), dict(sponsor="node1", mode="private")):
                assert (await client.post("/api/start", json={**job, **other})).status_code == 422
            assert p.state()["accounts"] == first["accounts"]
            alternate = dict(mode="community", rounds=1, budget=3, sponsor="node2")
            p.start(plataforma.Start(**alternate))
            p.cancel()
            await p.task
            assert p.runs[0]["status"] == "stopped"
            assert p.state()["accounts"] == first["accounts"]
            res = await client.post("/api/start", json=alternate)
            assert res.is_success
            await p.task
            state = (await client.get("/api/state")).json()
            assert state["runs"][0]["sponsor"] == "node2"
            assert [n["account"] for n in state["runs"][0]["nodes"]] == ["node1", "project", "node3"]
            assert [n["name"] for n in state["runs"][0]["nodes"]] == ["Node 1", "Project", "Node 3"]
            assert [a["balance"] for a in state["accounts"]] == [112,4,0,4]
            assert (await client.post("/api/start", json=alternate)).status_code == 422
            assert p.state()["balance"] == 112

        restored = make_platform(tmp_path)
        assert restored.state()["accounts"] == state["accounts"]
        other = tmp_path / "other"
        other.mkdir()
        (other / "support.py").write_bytes((SAMPLE / "support.py").read_bytes())
        separate = make_platform(tmp_path, other)
        assert separate.state()["balance"] == 120
        separate.runs = restored.runs
        with pytest.raises(HTTPException) as bad:
            separate.state()
        assert bad.value.status_code == 409
        vpn = make_platform(tmp_path, vpn="community")
        with pytest.raises(HTTPException) as bad:
            vpn.start(plataforma.Start(mode="community", rounds=1, budget=3, sponsor="node1"))
        assert bad.value.status_code == 422

    asyncio.run(scenario())

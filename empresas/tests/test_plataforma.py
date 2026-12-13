"""Exercise the HTTP boundary and the round lifecycle without GPU or provider calls."""
import asyncio
from pathlib import Path
import httpx
import numpy as np

import plataforma as demo
import red

ROOT = Path(__file__).resolve().parents[1]
LOCAL = "http://127.0.0.1:8790"
HEADERS = {"X-Nexo": "1"}


class Stub:
    def __init__(self):
        self.model = self
        self.initial = np.zeros(red.SIZE, dtype="<f4")

    def train(self, weights, rows, step):
        return weights + 0.01, 0.2

    def evaluate(self, weights, step):
        return dict(round=step, correct=step, total=40)

    def save(self, weights, path):
        path.write_bytes(weights.tobytes())

    def predict(self, path, text):
        return {"label": "pagos", "confidence": 0.94}


def build(tmp_path, vpn=None, local=False):
    p = demo.Platform(ROOT / "tienda", tmp_path, 8790, "http://127.0.0.1:8791", vpn,
                      require_local_data=local)
    p.engine = Stub()
    return p


def test_admin_local_lifecycle(tmp_path):
    async def scenario():
        p = build(tmp_path)
        app, _ = demo.apps(p)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=LOCAL) as client:
            job = {"mode":"community", "rounds":2}
            assert (await client.post("/api/start", json=job)).status_code == 403
            assert (await client.get("/api/state", headers={"host": "otro"})).status_code == 403
            assert (await client.post("/api/start", json=job,
                                      headers={**HEADERS,"Origin":"https://otro"})).status_code == 403
            client.headers.update(HEADERS)
            for bad in ({"mode":"public"}, {"rounds":0}, {"rounds":13}, {"rounds":True}):
                assert (await client.post("/api/start", json={**job, **bad})).status_code == 422
            bad = await client.post("/api/start", json={**job,"rows":"no devolver"})
            assert bad.status_code == 422 and "no devolver" not in bad.text
            for mode in red.NAMES:
                assert (await client.post("/api/start", json={**job,"mode":mode})).status_code == 200
                await p.task
                run = p.runs[0]
                assert run["status"] == "completed" and len(run["history"]) == 3
                assert {"budget", "sponsor", "credits"}.isdisjoint(run)
                assert len(run["nodes"]) == 3 and all(
                    {"account", "credits"}.isdisjoint(node) and node["round"] == 2 for node in run["nodes"]
                )
                uid = run["id"]
                for file in ("report", "adapter", "patch"):
                    result = await client.get(f"/api/runs/{uid}/{file}")
                    assert result.is_success and "attachment" in result.headers["content-disposition"]
                query = {"id":uid,"text":"Me cobraron dos veces"}
                assert (await client.post("/api/predict", json=query)).json()["label"] == "pagos"
                p.adapter(uid).write_bytes(b"changed")
                assert (await client.post("/api/predict", json=query)).status_code == 409
            assert "balance" not in p.state() and "accounts" not in p.state()
            assert build(tmp_path).state()["runs"] == p.state()["runs"]
    asyncio.run(scenario())


def test_federation_slots_replay_stop_and_no_raw_rows(tmp_path):
    async def scenario():
        p = build(tmp_path, "federated", local=True)
        admin, worker = demo.apps(p)
        async with admin.router.lifespan_context(admin), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=worker), base_url=LOCAL) as node:
            assert (await node.post("/worker/poll", json={})).status_code == 401
            auth = [{"Authorization":"Bearer "+token} for token in p.tokens]
            assert (await node.post("/api/start", headers=auth[0], json={})).status_code == 404
            for bad in ({}, {"local_data":True,"slot":2}, {"local_data":True,"mode":"private"}):
                r = await node.post("/worker/poll", headers=auth[0], json=bad)
                assert r.status_code == 422 and not any(p.state()["online"])
            req = demo.Start(mode="federated", rounds=1)
            p.start(req)
            while not p.pending:
                await asyncio.sleep(0.01)
            for slot, key in enumerate(auth):
                config = {"local_data":True, "slot":slot,"mode":"federated"}
                job = (await node.post("/worker/poll", json=config, headers=key)).json()
                assert set(job) == {"id","slot","mode","round","adapter"}
                msg = dict(slot=slot,id=job["id"],round=1,samples=5+slot,adapter=job["adapter"])
                for k, status in ((auth[(slot+1)%3],409),(key,200),(key,409)):
                    r = await node.post("/worker/result", json=msg, headers=k)
                    assert r.status_code == status
            await asyncio.wait_for(p.task, 3)
            assert p.runs[0]["status"] == "completed"
            assert p.runs[0]["data_source"] == "local_files"
            assert [n["samples"] for n in p.runs[0]["nodes"]] == [5,6,7]
            p.start(req)
            p.cancel()
            await p.task
            assert p.runs[0]["status"] == "stopped" and "credits" not in p.runs[0]
    asyncio.run(scenario())

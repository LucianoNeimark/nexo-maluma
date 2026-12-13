"""Integration against both coordinator shapes using in-memory ASGI contracts."""

import json
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from examples.product.sample import support
from nexo.product import evaluation as ev

ID = "1" * 32
RUN = "2" * 32
BODY = {"run": RUN, "task_id": ID, "engine": "fedavg"}
SAMPLE = {"envios": "Entrega demorada", "pagos": "Me cobraron dos veces",
          "devoluciones": "Quiero devolver el producto", "cuenta": "No puedo abrir mi perfil"}


@pytest.fixture
def panel(tmp_path, monkeypatch):
    admin = FastAPI()
    events = []
    faults = {}

    def split(runs, task_id, name):
        assert runs == tmp_path and task_id == ID
        events.append(name)
        return [{"text": name + " " + text, "label": label} for label, text in SAMPLE.items()]

    monkeypatch.setattr(ev, "load_split", split)

    @admin.get("/api/state")
    @admin.get("/api/pipeline/state")
    async def state():
        versions = {"candidate_run": RUN, "available_run": "f" * 32} if faults.get("v2") else {}
        return {"status": faults.get("status", "completed"), "task_id": ID, "run": RUN, **versions}

    @admin.post("/api/promote")
    async def forbidden_promotion():
        events.append("promote")
        raise HTTPException(403)

    def check_version(body, path):
        extra = {k: v for k, v in body.items() if k not in ("text", "threshold")}
        if faults.get("v2"):
            assert extra == {"candidate_run": RUN, "task_id": ID}
            faults.setdefault("calls", []).append(path)
        else:
            assert not extra

    @admin.post("/api/predict")
    async def predict(request: Request, body: dict):
        check_version(body, request.url.path)
        if faults.get("missing_base"):
            raise HTTPException(404)
        return {"base": {"label": "envios", "confidence": .9}, "available_run": RUN}

    @admin.post("/api/classify")
    @admin.post("/api/pipeline/classify")
    async def classify(body: dict, request: Request):
        check_version(body, request.url.path)
        assert request.headers["X-Nexo"] == "1"
        assert request.client.host == request.headers["host"] == "127.0.0.1"
        text = body["text"]
        events.append((request.url.path, body["threshold"], text))
        label = next((k for k, v in SAMPLE.items() if text.endswith(v)), "cuenta")
        confidence = .93
        run = RUN
        if text.startswith("eval"):
            if label == "cuenta":
                label, confidence = "pagos", .86
        elif text.startswith("test"):
            if faults.get("stale"):
                run = "stale"
            if faults.get("bad_class") and label == "pagos":
                label = "cuenta"
            if faults.get("invalid"):
                label = "invalid"
            if faults.get("low"):
                confidence = .85
        elif faults.get("outage"):
            raise HTTPException(503)
        take = confidence >= body["threshold"]
        return dict(route="local" if take else "fallback", label=label if take else None,
                    confidence=confidence, run=run)

    admin.include_router(ev.router(admin, tmp_path), prefix="/api/product")
    with TestClient(admin, base_url="http://127.0.0.1/api/product") as client:
        yield client, events, faults


@pytest.mark.parametrize("engine", ["fedavg", "pipeline"])
def test_independent_calibration_gates_and_artifacts(panel, tmp_path, engine):
    client, events, faults = panel
    assert client.get("evaluation").json() is None
    assert client.post("replacement", json={"mode": "active"}).status_code == 409
    faults["missing_base"] = engine == "pipeline"
    result = client.post("evaluate", json={**BODY, "engine": engine, "costs": {"tuned": .12}})
    assert result.status_code == 200, result.text
    report = result.json()
    assert report["passed"] and report["reasons"] == []
    assert report["threshold"] == .9 and report["calibration"]["coverage"] == .75
    assert events[0] == "eval" and events[5] == "test"
    path = "/api/classify" if engine == "fedavg" else "/api/pipeline/classify"
    assert all(row[:2] == (path, .25) for row in events[1:5])
    assert all(row[:2] == (path, .9) for row in events[6:])
    assert report["metrics"]["original"]["cost_per_correct_usd"] is None
    assert report["metrics"]["original"]["mock_provider_calls"] == 4
    base = report["metrics"]["base"]
    assert base["accuracy"] == (.25 if engine == "fedavg" else None)
    assert base["available"] == (engine == "fedavg")
    tuned = report["metrics"]["tuned"]
    assert tuned["correct"] == 4 and tuned["coverage"] == 1
    assert tuned["cost_per_correct_usd"] == .03 and tuned["p95_ms"] >= 0
    assert all(row["accuracy"] == 1 for row in tuned["by_class"].values())
    assert not any(text in json.dumps(report, ensure_ascii=False) for text in SAMPLE.values())
    folder = tmp_path / report["artifact"]
    assert (folder / "PR.md").read_text() == report["pr_text"]
    assert (folder / "replacement.diff").read_text() == report["diff"]
    original = Path(support.__file__).read_bytes()
    assert (folder / "support.py").read_bytes() == original
    assert client.post("replacement", json={"mode": "active", "run": "other"}).status_code == 409
    ticket = {"text": "Pagué con tarjeta"}
    assert client.post("replacement", json={"mode": "shadow"}).status_code == 200
    shadow = client.post("resolve", json=ticket).json()
    assert shadow["label"] == "pagos" and shadow["shadow_label"] == "cuenta"
    assert client.post("replacement", json={"mode": "active", "percent": 100}).status_code == 200
    assert client.post("resolve", json=ticket).json()["label"] == "cuenta"
    assert (folder / "support.py").read_bytes() != original
    faults.update(outage=True, status="failed")
    assert client.post("resolve", json=ticket).json()["route"] == "fallback"
    assert client.post("replacement", json={"mode": "off"}).status_code == 200
    assert client.post("resolve", json=ticket).json()["route"] == "original"
    assert (folder / "support.py").read_bytes() == original == Path(support.__file__).read_bytes()
    assert client.get("evaluation").json()["mode"] == "off"


@pytest.mark.parametrize("fault", ["low", "bad_class", "invalid"])
def test_final_test_never_recalibrates_or_permits_unfit_model(panel, fault):
    client, _, faults = panel
    faults[fault] = True
    report = client.post("evaluate", json=BODY).json()
    assert report["threshold"] == .9 and report["reasons"] and not report["passed"]
    assert client.post("replacement", json={"mode": "active"}).status_code == 409
    assert client.post("replacement", json={"mode": "shadow"}).status_code == 200


def test_wrong_version_or_malformed_input_rejected_before_promotion(panel):
    client, events, faults = panel
    for bad in [{"run": "stale"}, {"task_id": "a" * 32}]:
        assert client.post("evaluate", json={**BODY, **bad}).status_code == 409
    for bad in [{"engine": "other"}, {"costs": {"original": -1}}, {"threshold": 0}, {"task_id": ".."}]:
        assert client.post("evaluate", json={**BODY, **bad}).status_code == 422
    assert not events
    faults["stale"] = True
    assert client.post("evaluate", json=BODY).status_code == 409
    assert client.get("evaluation").json() is None


def test_p95_nearest_rank_includes_timeout_and_zero_hit_cost_is_unknown():
    stats = ev.summarize([("cuenta", dict(label="envios", route="local", latency_ms=ms))
                          for ms in range(1, 21)], 12.0)
    assert stats["p95_ms"] == 19 and stats["correct"] == 0
    assert stats["cost_per_correct_usd"] is None
    assert stats["by_class"]["pagos"]["accuracy"] is None


def test_pinned_candidate_never_promotes_or_replaces_already_approved_run(panel):
    client, events, faults = panel
    faults["v2"] = True
    result = client.post("evaluate", json=BODY)
    assert result.status_code == 200, result.text
    assert result.json()["passed"] and result.json()["metrics"]["base"]["available"]
    assert client.post("replacement", json={"mode": "active", "run": RUN}).status_code == 200
    assert client.post("resolve", json={"text": "Ejemplo"}).json()["route"] == "local"
    assert faults["calls"].count("/api/classify") == 9
    assert faults["calls"].count("/api/predict") == 4
    assert "promote" not in events

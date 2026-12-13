"""In-process checks for optional, anonymous desktop telemetry. No GPU or sockets."""
import base64
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nexo import desktop, worker
from nexo.coordinator import create_app, worker_app
from nexo.scheduler import Round


HEADER = "X-Nexo-Contributions"
AUTH = {"Authorization": "Bearer mock-key"}
OPT_IN = {**AUTH, HEADER: "1"}
NODE = dict(slot=1, mine=True, status="ready", samples=0, seconds=0.0)
IDLE = dict(phase="idle", round=0, rounds=8, nodes=[NODE])
A, B, C = ("a" * 32, "b" * 32, "c" * 32)
TRAIN = [{"text": "synthetic input", "label": "pagos"}]
WEIGHTS = np.zeros(2, dtype="<f4")
ADAPTER = base64.b64encode(WEIGHTS.tobytes()).decode()


@pytest.fixture
def vpn(tmp_path, monkeypatch):
    monkeypatch.delenv("NEXO_REQUIRE_NODE_KEYS", raising=False)
    app = create_app(SimpleNamespace(initial=WEIGHTS), TRAIN, "mock-key", tmp_path)
    with TestClient(worker_app(app)) as client:
        yield client, app.state.cluster


def poll(client, uid=A, headers=OPT_IN, **kwargs):
    body = dict(id=uid, name="private name", chip="private chip", revision=worker.REVISION)
    return client.post("/worker/poll", json=body | kwargs, headers=headers)


def snapshot(reply, code=204):
    assert reply.status_code == code
    raw = reply.headers[HEADER]
    assert raw.isascii() and raw.isprintable() and len(raw) <= worker.MAX_CONTRIBUTIONS_BYTES
    return json.loads(raw)


def test_only_authenticated_opted_in_successful_poll_returns_data(vpn):
    client, cluster = vpn
    assert HEADER not in poll(client, headers={HEADER: "1"}).headers
    assert HEADER not in poll(client, revision="different").headers
    assert HEADER not in poll(client, headers=AUTH).headers
    assert HEADER not in poll(client, headers={**AUTH, HEADER: "2"}).headers
    reply = poll(client)
    assert reply.content == b"" and snapshot(reply) == IDLE
    cluster.nodes[A].principal = "another"
    rejected = poll(client)
    assert rejected.status_code == 403 and HEADER not in rejected.headers


def test_unrelated_departure_preserves_slots_and_never_exposes_identity(vpn):
    client, cluster = vpn
    poll(client)
    assert snapshot(poll(client, B))["nodes"] == [NODE | {"mine": False}, NODE | {"slot": 2}]
    cluster.nodes[A].seen -= 30
    assert snapshot(poll(client, B))["nodes"][0]["status"] == "offline"
    nodes = snapshot(poll(client, C))["nodes"]
    assert sorted(nodes, key=lambda n: n["slot"]) == [NODE, NODE | {"slot": 2, "mine": False}]
    for i in range(3, 9):
        assert len(snapshot(poll(client, f"{i:032x}"))["nodes"]) == i
    full = poll(client)
    assert full.status_code == 409 and HEADER not in full.headers


def test_only_accepted_contributions_count_and_job_payload_is_unchanged(vpn):
    client, cluster = vpn
    poll(client)
    cluster.status, cluster.round = "training", 1
    cluster.parts, cluster.encoded = [[0]], ADAPTER
    cluster.work = Round(cluster.parts, [A], C, time.monotonic(), 10, 60, resumed=False)
    reply = poll(client)
    assert snapshot(reply, 200)["nodes"] == [NODE | {"status": "training"}]
    assert reply.json() == dict(run=C, round=1, rows=TRAIN, adapter=ADAPTER)
    result = dict(run=C, round=1, id=A, adapter=ADAPTER, seconds=1.75, loss=0.3)
    for code in (200, 409):
        reply = client.post("/worker/result", json=result, headers=OPT_IN)
        assert reply.status_code == code and HEADER not in reply.headers
    assert snapshot(poll(client, B))["nodes"][0] == dict(
        slot=1, mine=False, status="done", samples=1, seconds=1.75)
    cluster.nodes[A].seconds = 1e100
    reply = poll(client)
    assert reply.status_code == 204 and HEADER not in reply.headers


@pytest.mark.parametrize("patch", [
    {"phase": "private"}, {"round": 9}, {"rounds": 13}, {"url": "private"},
    {"nodes": []}, {"nodes": [NODE, NODE | {"slot": 2}]},
    {"nodes": [NODE, NODE | {"mine": False}]},
    *({"nodes": [NODE | update]} for update in (
        {"slot": 0}, {"slot": 9}, {"name": "private"}, {"mine": False}, {"mine": 1},
        {"status": "private"}, {"samples": True}, {"samples": -1}, {"samples": 1_000_001},
        {"seconds": 604_801}, {"seconds": float("nan")}, {"seconds": float("inf")},
    )),
])
def test_untrusted_fields_never_reach_desktop(patch):
    assert worker.read_contributions(json.dumps(IDLE | patch)) is None


@pytest.mark.parametrize("desktop_enabled", [True, False])
def test_previous_server_and_malformed_header_still_allow_training(monkeypatch, capsys, desktop_enabled):
    monkeypatch.setattr(worker.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(worker, "chip_name", lambda: "test")
    model = Mock(initial=WEIGHTS)
    model.train.return_value = WEIGHTS, 0.25
    requests = []

    def handle(request):
        requests.append(request.url.path)
        expected = "1" if desktop_enabled and request.url.path == "/worker/poll" else None
        assert request.headers.get(HEADER) == expected
        match len(requests):
            case 1:
                return httpx.Response(204)
            case 2:
                return httpx.Response(204, headers={HEADER: json.dumps(IDLE)})
            case 3:
                return httpx.Response(204, headers={HEADER: json.dumps(IDLE) + " " * 1536})
            case 4:
                job = dict(run=C, round=1, rows=TRAIN, adapter=ADAPTER)
                return httpx.Response(200, json=job, headers={HEADER: "{broken"})
            case 5:
                return httpx.Response(200, json={"ok": True}, headers={HEADER: json.dumps(IDLE)})
            case _:
                return httpx.Response(401, headers={HEADER: json.dumps(IDLE)})

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(worker.WorkerError, match="Clave"):
            worker.run(model, client, "mock", notify=lambda *_: None,
                       on_snapshot=desktop.emit_network if desktop_enabled else None)
    model.train.assert_called_once()
    assert requests == ["/worker/poll"] * 4 + ["/worker/result", "/worker/poll"]
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines == ([dict(event="network", message="", snapshot=IDLE)] if desktop_enabled else [])

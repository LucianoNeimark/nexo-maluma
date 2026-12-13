"""Status bridge contracts over real ephemeral loopback sockets."""
import http.client
import json
import re
from concurrent.futures import ThreadPoolExecutor

import pytest

from nexo.product import swarm_monitor as monitor

A, C = "N-abcdef12", "N-00000002"
SECRET = "private-test-value"
ORIGIN = "https://nexo-rondas.vercel.app"
GET = {"Origin": ORIGIN, "X-Nexo-Monitor": "1"}
OPTIONS = {"Origin": ORIGIN, "Access-Control-Request-Method": "GET",
           "Access-Control-Request-Headers": "x-nexo-monitor"}


def request(view, method="GET", path="/status", headers=GET, extra=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", view.port, timeout=2)
    try:
        conn.putrequest(method, path, skip_host="Host" in headers)
        for key, value in headers.items():
            conn.putheader(key, value)
        if extra:
            conn.putheader(*extra)
        conn.endheaders(body)
        with conn.getresponse() as response:
            return response.status, response.headers, response.read()
    finally:
        conn.close()


def snapshot(view):
    status, headers, payload = request(view)
    assert status == 200 and headers["Content-Type"] == "application/json"
    assert headers["Access-Control-Allow-Origin"] == ORIGIN
    assert headers["Cache-Control"] == "no-store"
    assert "Access-Control-Allow-Credentials" not in headers
    assert SECRET.encode() not in payload and b"127.0.0.1" not in payload
    return json.loads(payload)


def test_lifecycle_filters_payload_and_uses_uncommitted_plan():
    with monitor.monitor(port=0) as view:
        assert view.enabled and view.port
        available = {A: ({"address": SECRET}, {"rtt_ms": 17.5, "token": SECRET}),
                     "127.0.0.1": (None, {}), SECRET: (None, {})}
        view.update(None, available, target=5)
        waiting = snapshot(view)
        assert re.fullmatch(r"[0-9a-f]{16}", waiting["id"])
        assert waiting["target"] == 5 and waiting["status"] == "waiting"
        assert waiting["nodes"] == [
            dict(name="B", start=None, end=None, active=True, contributions=0, rtt_ms=None),
            dict(name=A, start=None, end=None, active=True, contributions=0, rtt_ms=17.5)]
        report = dict(steps=1, target_steps=5, stages=[A, "B"], cuts=[0, 12, 24],
                      contributions={A: 1, SECRET: 1}, losses=[1.3], checkpoint=SECRET,
                      events=[dict(event="commit", checkpoint=SECRET)])
        view.update(report, available)
        observed = snapshot(view)
        assert observed.keys() == {"id", "status", "steps", "target", "nodes", "loss",
                                   "recoveries", "replicas", "peer_pieces"}
        assert observed["id"] == waiting["id"] and observed["status"] == "training"
        assert observed["loss"] == 1.3 and observed["steps"] == 1
        assert [node["end"] for node in observed["nodes"]] == [12, 24]
        report["events"].append(dict(event="recovery", departed=[A]))
        available = {C: ({}, {"rtt_ms": 5.5})}
        view.update(report, available)
        observed = snapshot(view)
        assert observed["status"] == "recovering" and observed["recoveries"] == 1
        assert observed["nodes"][0]["active"] is False
        report["events"].extend([dict(event="plan", stages=[C, "B"], cuts=[0, 10, 24]),
                                 dict(event="repartition")])
        view.update(report, available)
        observed = snapshot(view)
        assert observed["status"] == "training"
        assert [(n["name"], n["start"], n["end"]) for n in observed["nodes"]] == [
            (C, 0, 10), ("B", 10, 24), (A, None, None)]
        report.update(steps=5, distribution=dict(complete=[C, C, SECRET], peer_pieces=7, url=SECRET))
        report["events"].append(dict(event="complete"))
        view.update(report, available)
        observed = snapshot(view)
        assert observed["status"] == "complete"
        assert observed["replicas"] == 1 and observed["peer_pieces"] == 7
        view.update(report, available, stopped=True)
        assert snapshot(view)["status"] == "stopped"
    assert not view.enabled


def test_metadata_cannot_escape_allowed_types():
    with monitor.monitor(0) as view:
        report = dict(steps=True, target_steps=SECRET, losses=[float("nan")],
                      stages=[SECRET, "B"], cuts=[0, 4, 24], contributions={C: SECRET},
                      distribution=dict(peer_pieces=SECRET, complete=SECRET))
        view.update(report, {C: ({}, {"rtt_ms": float("inf")})})
        observed = snapshot(view)
        assert observed["loss"] is None and observed["peer_pieces"] is None
        assert observed["replicas"] is None and observed["steps"] == 0
        assert all(n["start"] is None and n["rtt_ms"] is None for n in observed["nodes"])


def test_cors_preflight_with_and_without_private_network_access():
    with monitor.monitor(0) as view:
        for pna in (False, True):
            headers = dict(OPTIONS)
            if pna:
                headers["Access-Control-Request-Private-Network"] = "true"
            status, h, body = request(view, "OPTIONS", headers=headers)
            assert status == 204 and not body
            assert h["Access-Control-Allow-Origin"] == ORIGIN
            assert h["Access-Control-Allow-Methods"] == "GET"
            assert h["Access-Control-Allow-Headers"].lower() == "x-nexo-monitor"
            assert h.get("Access-Control-Allow-Private-Network") == ("true" if pna else None)
            assert "Access-Control-Allow-Credentials" not in h


def test_strict_origin_host_method_and_headers(capsys):
    with monitor.monitor(0) as view:
        cases = [
            dict(headers={}), dict(headers={"Origin": ORIGIN}),
            dict(headers=dict(GET, Origin=ORIGIN + ".invalid")), dict(headers=dict(GET, Host="localhost")),
            dict(method="POST"), dict(method="HEAD"), dict(path="/status?view=1"),
            dict(path="//status"), dict(path="/status/"), dict(path="/"),
            dict(method="OPTIONS", headers=dict(OPTIONS, **{"Access-Control-Request-Method": "POST"})),
            dict(method="OPTIONS", headers=dict(OPTIONS, **{"Access-Control-Request-Headers": "cookie"})),
            dict(headers=dict(GET, **{"Content-Length": "1"}), body=b"x"),
        ]
        for header in ("Origin", "Host", "X-Nexo-Monitor", "Cookie", "Authorization",
                       "Proxy-Authorization", "Transfer-Encoding", "X-Forwarded-For", "Forwarded"):
            cases.append(dict(extra=(header, SECRET)))
        for case in cases:
            status, h, body = request(view, **case)
            assert status >= 400 and not body and "Access-Control-Allow-Origin" not in h, case
    assert not any(capsys.readouterr())


def test_busy_port_is_optional_but_training_failures_propagate(monkeypatch):
    def occupied(endpoint, handler):
        assert endpoint == ("127.0.0.1", 18969)
        raise OSError("already in use")

    monkeypatch.setattr(monitor, "_Server", occupied)
    with pytest.raises(OSError, match="training"):
        with monitor.monitor() as view:
            assert not view.enabled
            view.update(None, {}, target=2)
            raise OSError("training failed")


def test_snapshot_is_detached_and_replaced_atomically():
    with monitor.monitor(0) as view, ThreadPoolExecutor(max_workers=3) as pool:
        report = dict(steps=1, losses=[1.0])
        view.update(report, {})
        report["losses"][0] = 2
        assert snapshot(view)["loss"] == 1
        readers = [pool.submit(snapshot, view) for _ in range(10)]
        for n in range(1, 5):
            view.update(dict(steps=n, losses=[n]), {})
        for reader in readers:
            info = reader.result()
            assert info["steps"] == info["loss"]

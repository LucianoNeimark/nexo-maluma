"""Status bridge contracts over real ephemeral loopback sockets."""
import http.client
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
                                   "recoveries", "replicas", "peer_pieces", "estimate_ms",
                                   "transport", "clusters"}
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


@pytest.mark.parametrize("size", range(2, 10))
def test_dynamic_layout_at_every_supported_depth(size):
    workers = [f"N-{i:08x}" for i in range(size - 1)]
    names = workers.copy()
    names.insert(size // 2, "B")
    cuts = [i * 24 // size for i in range(size + 1)]
    plan = dict(stages=names, cuts=cuts, transport="standard", estimate_ms=217.25)
    available = {name: ({}, {"rtt_ms": 2.25}) for name in workers}
    with monitor.monitor(0) as view:
        view.update(dict(events=[dict(plan, event="plan", clusters=[plan])]), available)
        data = snapshot(view)
        assert data["clusters"] == [plan]
        assert data["transport"] == "standard" and data["estimate_ms"] == 217.25
        assert [node["name"] for node in data["nodes"]] == names
        assert [(n["start"], n["end"]) for n in data["nodes"]] == list(zip(cuts, cuts[1:]))
        assert sum(n["end"] - n["start"] for n in data["nodes"]) == 24
        assert all(n["rtt_ms"] == (None if n["name"] == "B" else 2.25) for n in data["nodes"])


def test_latest_plan_distinguishes_standby_from_actual_assignments():
    active = dict(stages=[A, "B"], cuts=[0, 9, 24], transport="bundled", estimate_ms=301.)
    standby = dict(stages=[C, "B"], cuts=[0, 11, 24], transport="standard", estimate_ms=371.)
    events = [dict(event="plan", **active, clusters=[active, dict(standby, private=SECRET)],
                   links={A: {"rtt_ms": 21}, C: {"rtt_ms": 0, "private": SECRET}})]
    with monitor.monitor(0) as view:
        view.update(dict(events=events), {A: ({}, {"rtt_ms": 7.5})})
        data = snapshot(view)
        assert data["clusters"] == [active, standby]
        assert data["nodes"][0]["rtt_ms"] == 7.5
        assert data["nodes"][-1] == dict(name=C, start=None, end=None, active=False,
                                         rtt_ms=0., contributions=0)
        events.extend([dict(event="plan", **standby, clusters=[standby]), dict(event="repartition")])
        view.update(dict(active, events=events), {A: ({}, {}), C: ({}, {})})
        data = snapshot(view)
        assert data["clusters"] == [standby] and data["estimate_ms"] == 371.
        assert [n["name"] for n in data["nodes"]] == [C, "B", A]
        assert data["nodes"][-1]["start"] is None
        assert all(n["rtt_ms"] is None for n in data["nodes"])


def test_reject_bad_layout_without_reverting_to_an_old_plan():
    layout = dict(stages=[A, "B"], cuts=[0, 9, 24])
    bad = [
        dict(stages=["B"], cuts=[0, 24]),
        dict(stages=["B", A], cuts=[0, 10, 24]),
        dict(stages=[A, "B", A], cuts=[0, 8, 16, 24]),
        dict(stages=[A, "B"], cuts=[0, True, 24]),
        dict(stages=[A, "B"], cuts=[0, 24, 24]),
        dict(stages=[SECRET, "B"], cuts=[0, 8, 24]),
        dict(stages=[f"N-{i:08x}" if i != 5 else "B" for i in range(10)],
             cuts=[*range(10), 24]),
    ]
    with monitor.monitor(0) as view:
        for invalid in bad:
            view.update(dict(layout, events=[dict(event="plan", **invalid)]), {})
            data = snapshot(view)
            assert data["clusters"] == [] and all(n["start"] is None for n in data["nodes"])
        plan = dict(layout, transport=SECRET, estimate_ms=float("inf"))
        view.update(dict(events=[dict(event="plan", **plan, clusters=[plan, *bad])]), {})
        data = snapshot(view)
        assert data["clusters"] == [dict(layout, transport=None, estimate_ms=None)]
        assert data["estimate_ms"] is None and data["transport"] is None


def test_reserves_share_only_the_coordinator():
    first = dict(stages=[A, "B"], cuts=[0, 4, 24])
    other = dict(stages=[C, "B"], cuts=[0, 16, 24])
    with monitor.monitor(0) as view:
        view.update(dict(events=[dict(event="plan", clusters=[
            first, dict(first, cuts=[0, 8, 24]), other, other])]), {})
        data = snapshot(view)
        assert [item["stages"] for item in data["clusters"]] == [[A, "B"], [C, "B"]]
        assert [item["end"] for item in data["nodes"]] == [4, 24, None]


@pytest.mark.skipif(not shutil.which("node"), reason="Node is required to check the monitor client")
def test_browser_accepts_monitor_contract_and_rejects_bad_groups():
    script = Path(__file__).resolve().parents[1] / "examples/product/cloud/session.js"
    names = [f"N-{i:08x}" for i in range(8)]
    names.insert(4, "B")
    layout = dict(stages=names, cuts=[0, 2, 5, 7, 9, 12, 15, 18, 21, 24],
                  transport="bundled", estimate_ms=1250)
    view = monitor._View(0)
    view.update(dict(events=[dict(event="plan", **layout)]), {})
    # Exercise the same payload the loopback bridge publishes. No browser
    # permission, actual network calls or credentials are involved.
    js = """
import assert from "node:assert/strict"
globalThis.fetch = () => assert.fail("monitor must start only after user input")
globalThis.window = {addEventListener(){}}
globalThis.document = {getElementById: () => ({addEventListener(){}})}
""" + script.read_text() + "\nconst snapshot = " + view.body.decode() + """
assert.equal(valid(snapshot),true)
assert.equal(layerRange(0,1),"Capa 1")
assert.equal(layerRange(21,24),"Capas 22–24")
assert.match(description(snapshot.clusters[0]),/1,25 s estimados por paso/)
const primary = snapshot.clusters[0]
assert.equal(valid({...snapshot, clusters:[primary,primary]}),false)
assert.equal(valid({...snapshot, clusters:[{...primary, transport:"unrecognized"}]}),false)
assert.equal(valid({...snapshot, clusters:[{...primary, cuts:[0,24]}]}),false)
delete snapshot.clusters
assert.equal(valid(snapshot),true)
"""
    subprocess.run(["node", "--input-type=module"], input=js, text=True, check=True, timeout=10)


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

"""No listeners, external network or model runtime required."""
import asyncio
import json

import httpx
import pytest

from nexo.product.remote import Gateway

BASE = "http://127.0.0.1:18965"
UID = "a" * 32
RUN = "/red/api/runs/" + UID + "/"
UPLOAD = "/api/product/uploads/" + UID + "/"


def call(handler, method="GET", path="/api/state", body=b"", **options):
    async def run():
        async with httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(handler),
                                     trust_env=False, **options) as client:
            return await Gateway(client).request(method, path, body)
    return asyncio.run(run())


def unexpected(request):
    pytest.fail("Rejected requests must never reach the coordinator")


def test_dashboard_contract():
    posts = {
        "/api/": "start stop resume predict",
        "/api/pipeline/": "start stop resume",
        "/api/product/": ("estimate tasks/demo plan play forecast verify-pipeline uploads "
                          "evaluate replacement resolve"),
        UPLOAD: "batch finish",
        "/red/api/": "start stop predict",
    }
    paths = ["/api/state", "/api/pipeline/state", "/api/product/evaluation", "/red/api/state"]
    requests = [("GET", path, b"") for path in paths]
    requests += [("POST", base + path, b"{}") for base, names in posts.items() for path in names.split()]
    requests.append(("POST", "/api/product/scan", b'{"kind":"sample","repo":"","ref":"HEAD"}'))
    requests.append(("POST", UPLOAD + "batch", b"{}" + b" " * 8190))
    for method, path, body in requests:
        def handler(req):
            assert req.method == method and str(req.url) == BASE + path
            assert req.content == body
            assert req.headers["x-nexo"] == "1"
            assert not {"authorization", "cookie", "origin", "x-secret"} & set(req.headers)
            if method == "POST":
                assert req.headers["content-type"] == "application/json"
                assert int(req.headers["content-length"]) == len(body)
            return httpx.Response(200, json={"ok": True})

        result = call(handler, method, path, body, cookies={"session": "sensitive"},
                      auth=("private", "password"), headers={"X-Secret": "sensitive"},
                      params={"token": "sensitive"})
        assert result == (200, "application/json", b'{"ok":true}')


@pytest.mark.parametrize("path", [
    "/worker/poll", "/worker/result", "/pipeline/state", "/api/classify", "/api/participation",
    "/api/promote", "/api/pipeline/classify", "/api/product", "/empresas/api/start",
    "/api/drafts/train", "/bandeja", "/api/start/", "/api/start?token=x", "/api/../api/start",
    "/api/product/scan#local", "//localhost/api/state", BASE + "/api/start", "/api/%73tart",
    "/api/start\n", "/api/start\\", UPLOAD + "other", UPLOAD + "batch/../finish",
    RUN + "adapter?x", RUN + "manifest", "/red/api/runs/123/report", "/red/api/runs/../patch",
])
def test_exact_paths_only(path):
    for method in ("GET", "POST"):
        assert call(unexpected, method, path)[0] == 403


@pytest.mark.parametrize(("method", "path", "body", "code"), [
    ("GET", "/api/start", b"", 405), ("POST", "/api/state", b"{}", 405),
    ("post", "/api/stop", b"{}", 405), ("HEAD", "/api/adapter", b"", 405),
    ("GET", "/api/state", b"{}", 400), ("POST", "/api/start", b"", 400),
    ("POST", "/api/stop", b"{}" + b" " * 8191, 413),
    ("POST", "/api/predict", b'{"text":"\xff"}', 400),
    ("POST", "/api/start", b'{"rounds":NaN}', 400),
    ("POST", "/api/start", b'{"rounds":1e999}', 400),
    ("POST", "/api/product/scan", b'{"kind":"local","kind":"sample"}', 400),
    ("POST", "/api/product/scan", b'{"kind":"github"}', 403),
    ("POST", "/api/product/scan", b'{"kind":"local"}', 403),
    ("POST", "/api/product/scan", b'{}', 403),
    ("POST", "/api/start", b'{"Authorization":"user-secret"}', 400),
    ("POST", "/api/start", b'[]', 400), ("POST", "/api/start", b"null", 400),
])
def test_invalid_payloads_and_methods(method, path, body, code):
    status, mime, content = call(unexpected, method, path, body)
    assert status == code and mime == "application/json"
    assert "detail" in json.loads(content) and b"user-secret" not in content


def test_aliases_survive_worker_reordering_and_nested_state():
    one = dict(id="private1", name="private-name", device_id="private-device", local=True,
               chip="Apple M3 Pro", status="ready", location={"lat": 43.53, "lon": -2.07})
    two = dict(id="private2", name="private", chip="private-host", status="offline")
    state = dict(workers=[one, two], history=[dict(contributions=[dict(worker="private1")])],
                 vpn_url="http://100.85.12.91:8766", stages=[dict(node="private2")],
                 available_scores=[dict(tokens=42)], token="private-token")

    def handler(request):
        if request.method == "POST":
            return httpx.Response(200, json={"state": state, "plan": {"workers": 2}})
        return httpx.Response(200, json=state)

    async def scenario():
        async with httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(handler),
                                     trust_env=False) as client:
            gateway = Gateway(client)
            _, _, raw = await gateway.request("POST", "/api/product/play", b"{}")
            assert not any(text in raw for text in (b"private", b"100.85", b"43.53"))
            data = json.loads(raw)
            assert data["plan"]["workers"] == 2
            assert data["state"]["available_scores"] == state["available_scores"]
            a, b = data["state"]["workers"]
            assert a["name"] != b["name"] and a["chip"] == "Apple M3 Pro"
            assert data["state"]["history"][0]["contributions"][0]["worker"] == a["id"]
            assert data["state"]["stages"][0]["node"] == b["id"]
            state["workers"].reverse()
            _, _, raw = await gateway.request("GET", "/api/state")
            assert json.loads(raw)["workers"] == [b, a]

    asyncio.run(scenario())


def test_only_ui_downloads_and_expected_media():
    for path, mime in (("/api/adapter", "application/octet-stream"),
                       (RUN + "adapter", "application/octet-stream"), (RUN + "patch", "text/plain")):
        data = b"--- a/support.py" if mime == "text/plain" else b"\xff\x00binary"
        result = call(lambda req: httpx.Response(200, content=data, headers={"Content-Type": mime}),
                      path=path)
        assert result[0] == 200 and result[1].startswith(mime) and result[2] == data
    report = {"id": UID, "nodes": [{"name": "private", "account": "node2", "samples": 53}]}
    status, mime, content = call(lambda req: httpx.Response(200, json=report), path=RUN + "report")
    assert (status, mime) == (200, "application/json") and b"private" not in content
    assert json.loads(content)["nodes"][0]["samples"] == 53


def test_empty_evaluation_is_a_valid_response():
    def empty(request):
        return httpx.Response(200, content="null", headers={"Content-Type": "application/json"})
    assert call(empty, path="/api/product/evaluation") == (200, "application/json", b"null")
    assert call(empty)[0] == 502


def test_no_redirects_raw_errors_or_html():
    def redirect(request):
        assert request.url.path == "/api/state"
        return httpx.Response(307, headers={"Location": "/api/adapter"})

    assert call(redirect, follow_redirects=True)[0] == 502
    for path in ("/api/state", "/api/adapter", RUN + "patch", RUN + "report"):
        assert call(lambda req: httpx.Response(200, html="private"), path=path)[0] == 502
    status, _, raw = call(lambda req: httpx.Response(409, json={"detail": "private"}))
    assert status == 409 and b"private" not in raw

    def timeout(request):
        raise httpx.ReadTimeout("private")

    status, _, raw = call(timeout)
    assert status == 504 and b"private" not in raw


@pytest.mark.parametrize("base", ["https://example.org", "http://100.80.10.1:8766",
                                  BASE + "/api/", "http://user:token@127.0.0.1:18965"])
def test_fixed_loopback_only(base):
    async def scenario():
        async with httpx.AsyncClient(base_url=base, transport=httpx.MockTransport(unexpected),
                                     trust_env=False) as client:
            with pytest.raises(ValueError):
                Gateway(client)
    asyncio.run(scenario())


def test_lab_get_keeps_fixed_stage_roles_aligned_with_link_endpoints():
    measured = {"measurement": {
        "links": [{"from": "A", "to": "B", "rtt_ms": 1.25}],
        "stages": [{"node": "A", "from": 0, "to": 9}, {"node": "B", "from": 10, "to": 23}],
    }}
    route = "/api/product/distribution"
    status, _, raw = call(lambda request: httpx.Response(200, json=measured), path=route)
    assert status == 200 and json.loads(raw) == measured
    assert call(unexpected, path=route + "/report.json")[0] == 403

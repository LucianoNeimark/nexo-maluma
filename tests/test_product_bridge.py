"""Exercise both ASGI listeners, an in-memory coordinator, and a fake tunnel."""
import asyncio
import base64
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

pytest.importorskip("cryptography", reason="Install requirements-coordinator.txt for the bridge")
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from nexo.product import bridge
from nexo.product.remote import Gateway

pytestmark = pytest.mark.anyio
MIME = "application/octet-stream"
HEADERS = {"Origin": bridge.ORIGIN, "X-Nexo-Bridge": "1", "Content-Type": MIME}
NOW = 1_800_000_000
CONSENT = '{"consent":true}'


@pytest.fixture
def anyio_backend():
    return "asyncio"


def browser(service, local, addr="127.0.0.1"):
    port = bridge.LOCAL_PORT if local else bridge.SEALED_PORT
    transport = httpx.ASGITransport(app=bridge.listener(service, local=local), client=(addr, 42123))
    return httpx.AsyncClient(transport=transport, base_url=f"http://127.0.0.1:{port}", trust_env=False)


@pytest.fixture
async def panel(monkeypatch):
    calls = []
    clock = SimpleNamespace(now=NOW)
    monkeypatch.setattr(bridge, "time", SimpleNamespace(
        time=lambda: clock.now, monotonic=lambda: clock.now))

    def respond(request):
        calls.append(request.url.path)
        assert request.headers["x-nexo"] == "1"
        assert not {"cookie", "authorization", "origin", "x-nexo-bridge"} & set(request.headers)
        if request.url.path == "/api/adapter":
            return httpx.Response(200, content=b"\x00\xffadapter", headers={"Content-Type": MIME})
        return httpx.Response(200, json={"status": "idle", "vpn_url": "hidden", "token": "hidden"})

    tunnel = SimpleNamespace(open=AsyncMock(return_value="https://example.trycloudflare.com"),
                             close=AsyncMock())
    async with httpx.AsyncClient(base_url="http://127.0.0.1:18965", trust_env=False,
                                 transport=httpx.MockTransport(respond)) as upstream:
        service = bridge.Bridge(Gateway(upstream), tunnel)
        async with browser(service, True) as owner, browser(service, False) as sealed:
            yield SimpleNamespace(owner=owner, sealed=sealed, service=service, tunnel=tunnel,
                                  clock=clock, calls=calls)


def decode(text):
    material = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    assert len(material) == 48
    return material


async def pair(panel):
    response = await panel.owner.post("/pair", headers=HEADERS)
    assert response.status_code == 200 and response.headers["content-type"] == MIME
    assert response.headers["cache-control"] == "no-store"
    return decode(response.text)


def packet(key, path="/api/state", body="", *, at=NOW, nonce=None):
    ident, cipher = key[:16], AESGCM(key[16:])
    nonce = nonce or os.urandom(12)
    data = dict(method="POST" if body else "GET", path=path, body=body, at=at)
    raw = json.dumps(data).encode()
    return ident + nonce + cipher.encrypt(nonce, raw, b"Nexo/request/" + ident)


def unpack(key, sent, reply):
    assert reply.status_code == 200 and reply.headers["content-type"] == MIME
    assert reply.headers["cache-control"] == "no-store"
    data = reply.content
    plain = AESGCM(key[16:]).decrypt(data[:12], data[12:], b"Nexo/response/" + sent[:28])
    header, payload = plain.split(b"\n", 1)
    status, mime = header.split(b" ", 1)
    return int(status), mime, payload


async def rpc(client, key, path, body="", *, at=NOW, expected=200):
    sent = packet(key, path, body, at=at)
    response = await client.post("/rpc", content=sent, headers=HEADERS)
    status, mime, payload = unpack(key, sent, response)
    assert (status, mime) == (expected, b"application/json")
    return json.loads(payload)


async def invite(panel, owner):
    data = await rpc(panel.owner, owner, "/invite", CONSENT)
    host, secret = data["code"].split(".")
    assert host == "example"
    return decode(secret)


async def denied(client, sent):
    response = await client.post("/rpc", content=sent, headers=HEADERS)
    assert response.status_code == 401 and not response.content


async def test_cors_and_local_pairing_boundary(panel):
    preflight = {"Origin": bridge.ORIGIN, "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "content-type,x-nexo-bridge",
                 "Access-Control-Request-Private-Network": "true"}
    for client, path in [(panel.owner, "/pair"), (panel.owner, "/rpc"), (panel.sealed, "/rpc")]:
        r = await client.options(path, headers=preflight)
        assert r.status_code == 204 and not r.content
        assert r.headers["access-control-allow-origin"] == bridge.ORIGIN
        assert r.headers["access-control-allow-methods"] == "POST"
        assert r.headers["access-control-allow-private-network"] == "true"
        assert "access-control-allow-credentials" not in r.headers
        allowed = {v.strip().lower() for v in r.headers["access-control-allow-headers"].split(",")}
        assert allowed == {"x-nexo-bridge", "content-type"}
        for origin in ("null", "https://other.invalid", bridge.ORIGIN + ".invalid"):
            r = await client.options(path, headers={**preflight, "Origin": origin})
            assert r.status_code == 403 and "access-control-allow-origin" not in r.headers
        for headers in ({}, {"Origin": bridge.ORIGIN}, {**HEADERS, "Content-Type": "text/plain"},
                        {**HEADERS, "X-Nexo-Bridge": "0"}, {**HEADERS, "Origin": "null"}):
            assert (await client.post(path, headers=headers)).status_code == 403
        assert (await client.post(path + "?extra=1", headers=HEADERS)).status_code == 403
        assert (await client.get(path, headers=HEADERS)).status_code == 405
    for path in ("/pair", "/rpc"):
        headers = {**HEADERS, "Host": "localhost:9999"}
        assert (await panel.owner.post(path, headers=headers)).status_code == 403
    for local in (True, False):
        async with browser(panel.service, local, addr="192.0.2.1") as client:
            assert (await client.post("/rpc", headers=HEADERS)).status_code == 403
            assert (await client.post("/pair", headers=HEADERS)).status_code == 403
    assert (await panel.sealed.post("/pair", headers=HEADERS)).status_code == 403
    assert (await panel.sealed.options("/pair", headers=preflight)).status_code == 403
    assert (await panel.owner.post("/pair", headers=HEADERS, content=b"unexpected")).status_code == 401
    response = await panel.owner.post("/rpc", headers=HEADERS, content=bytes(bridge.MAX_PACKET + 1))
    assert response.status_code == 413
    assert not panel.calls and not panel.service.sessions
    panel.tunnel.open.assert_not_awaited()


async def test_authenticated_response_binding_and_no_credential_forwarding(panel):
    owner = await pair(panel)
    sent = packet(owner)
    headers = {**HEADERS, "Cookie": "fixture=browser", "Authorization": "Bearer fixture"}
    reply = await panel.owner.post("/rpc", headers=headers, content=sent)
    assert b"idle" not in reply.content
    status, mime, content = unpack(owner, sent, reply)
    assert (status, mime) == (200, b"application/json")
    assert json.loads(content) == {"status": "idle", "vpn_url": None}
    assert "set-cookie" not in reply.headers
    another = packet(owner, "/api/adapter")
    download = await panel.owner.post("/rpc", headers=HEADERS, content=another)
    assert unpack(owner, another, download) == (200, MIME.encode(), b"\x00\xffadapter")
    with pytest.raises(InvalidTag):
        unpack(owner, another, reply)
    await rpc(panel.owner, owner, "/api/start", '{"token":"fixture"}', expected=400)
    await rpc(panel.owner, owner, "/api/product/scan", '{"kind":"local"}', expected=403)
    assert panel.calls == ["/api/state", "/api/adapter"]


async def test_nonce_window_tampering_misrouted_and_expired_sessions(panel):
    key = await pair(panel)
    sent = packet(key)
    await denied(panel.sealed, sent)
    await denied(panel.owner, packet(os.urandom(48)))
    await denied(panel.owner, packet(key[:16] + os.urandom(32)))
    await denied(panel.owner, sent[:-1] + bytes([sent[-1] ^ 1]))
    for invalid in (NOW-91, NOW+91, str(NOW), False):
        await denied(panel.owner, packet(key, at=invalid))
    assert not panel.calls
    replies = await asyncio.gather(*(panel.owner.post("/rpc", headers=HEADERS, content=sent)
                                     for _ in range(2)))
    assert sorted(r.status_code for r in replies) == [200, 401]
    await denied(panel.owner, packet(key, "/api/adapter", nonce=sent[16:28]))
    panel.clock.now += 8 * 3600
    await denied(panel.owner, packet(key, at=panel.clock.now))
    assert panel.calls == ["/api/state"]


async def test_single_use_consent_guest_scope_and_revocation(panel):
    owner = await pair(panel)
    for body in ("{}", '{"consent":false}'):
        await rpc(panel.owner, owner, "/invite", body, expected=403)
    panel.tunnel.open.assert_not_awaited()
    grant = await invite(panel, owner)
    panel.tunnel.open.assert_awaited_once()
    await denied(panel.owner, packet(grant, "/claim", "{}"))
    await rpc(panel.sealed, grant, "/api/state", expected=403)
    a, b = packet(grant, "/claim", "{}"), packet(grant, "/claim", "{}")
    results = await asyncio.gather(*(panel.sealed.post("/rpc", content=data, headers=HEADERS)
                                     for data in (a, b)))
    assert sorted(r.status_code for r in results) == [200, 401]
    i = next(i for i, reply in enumerate(results) if reply.status_code == 200)
    guest = decode(json.loads(unpack(grant, (a, b)[i], results[i])[2])["key"])
    await denied(panel.owner, packet(guest))
    for op in ("/invite", "/unshare", "/claim"):
        await rpc(panel.sealed, guest, op, CONSENT, expected=403)
    for _ in range(2):
        assert (await rpc(panel.sealed, guest, "/api/state"))["status"] == "idle"
    assert panel.calls == ["/api/state"] * 2
    pending = await invite(panel, owner)
    await rpc(panel.owner, owner, "/unshare", "{}")
    panel.tunnel.close.assert_awaited_once()
    await denied(panel.sealed, packet(pending, "/claim", "{}"))
    await denied(panel.sealed, packet(guest))
    assert (await rpc(panel.owner, owner, "/api/state"))["status"] == "idle"


async def test_invitation_and_guest_expiry(panel):
    owner = await pair(panel)
    expired = await invite(panel, owner)
    active = await invite(panel, owner)
    guest = decode((await rpc(panel.sealed, active, "/claim", "{}"))["key"])
    panel.clock.now += 180
    await denied(panel.sealed, packet(expired, "/claim", "{}", at=panel.clock.now))
    await rpc(panel.sealed, guest, "/api/state", at=panel.clock.now)
    panel.clock.now = NOW + 3600
    await denied(panel.sealed, packet(guest, at=panel.clock.now))


async def test_guest_and_owner_disconnect(panel):
    owner = await pair(panel)
    for disconnect_owner in (False, True):
        invite_key = await invite(panel, owner)
        guest = decode((await rpc(panel.sealed, invite_key, "/claim", "{}"))["key"])
        client, key = (panel.owner, owner) if disconnect_owner else (panel.sealed, guest)
        await rpc(client, key, "/disconnect", "{}")
        await denied(panel.sealed, packet(guest))
    await denied(panel.owner, packet(owner))


async def test_unavailable_tunnel_never_issues_a_grant(panel):
    owner = await pair(panel)
    panel.tunnel.open.side_effect = TimeoutError
    await rpc(panel.owner, owner, "/invite", CONSENT, expected=503)
    panel.tunnel.open.side_effect = None
    panel.tunnel.open.return_value = "https://not-the-tunnel.invalid"
    await rpc(panel.owner, owner, "/invite", CONSENT, expected=503)
    assert len(panel.service.sessions) == 1 and not panel.calls


async def test_owner_expiring_during_tunnel_start_cannot_issue_an_invitation(panel):
    owner = await pair(panel)
    panel.clock.now += 8 * 3600 - 1

    async def open_after_expiry():
        panel.clock.now += 2
        return "https://example.trycloudflare.com"

    panel.tunnel.open.side_effect = open_after_expiry
    result = await rpc(panel.owner, owner, "/invite", CONSENT, at=panel.clock.now, expected=403)
    assert "code" not in result
    assert all(s.role == "local" for s in panel.service.sessions.values())

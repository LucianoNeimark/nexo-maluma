"""Owner's browser connector. Both listeners bind to loopback only.

The local endpoint pairs only the configured production web origin. A separate
endpoint accepts encrypted packets only, even when sharing is enabled manually.
"""
import argparse
import asyncio
import base64
import json
import re
import secrets
import time
from contextlib import suppress
from dataclasses import dataclass, field

import httpx
import uvicorn
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import FastAPI, Request
from fastapi.responses import Response

from .remote import Gateway

ORIGIN = "https://nexo-rondas.vercel.app"
LOCAL_PORT, SEALED_PORT = 18967, 18968
MAX_PACKET = 20_000


def encode(b):
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


@dataclass
class Session:
    role: str
    expires: float
    key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    seen: dict = field(default_factory=dict)


class Bridge:
    def __init__(self, gateway, tunnel):
        self.gateway = gateway
        self.tunnel = tunnel
        self.sessions = {}
        self.sharing = asyncio.Lock()

    def issue(self, role, ttl):
        self.expire()
        if len(self.sessions) >= 48:
            raise ValueError("Close unused browser sessions.")
        ident = secrets.token_bytes(16)
        session = Session(role, time.monotonic() + ttl)
        self.sessions[ident] = session
        return encode(ident + session.key)

    def expire(self):
        now = time.monotonic()
        self.sessions = {key: s for key, s in self.sessions.items() if s.expires > now}

    async def reap(self):
        while True:
            await asyncio.sleep(15)
            async with self.sharing:
                self.expire()
                if all(s.role == "local" for s in self.sessions.values()):
                    await self.tunnel.close()

    async def unshare(self):
        async with self.sharing:
            self.sessions = {k: s for k, s in self.sessions.items() if s.role == "local"}
            await self.tunnel.close()

    async def operate(self, ident, session, method, path, body):
        def reply(data, status=200):
            return status, "application/json", json.dumps(data).encode()

        if session.role == "invite":
            if (method, path) != ("POST", "/claim"):
                return reply({}, 403)
            del self.sessions[ident]  # one redemption, even for concurrent requests
            return reply({"key": self.issue("guest", 3600)})
        if path == "/disconnect" and method == "POST":
            del self.sessions[ident]
            if session.role == "local":
                await self.unshare()
            return reply({})
        if session.role == "local" and method == "POST":
            if path == "/unshare":
                await self.unshare()
                return reply({})
            if path == "/invite" and body == b'{"consent":true}':
                async with self.sharing:
                    try:
                        origin = await self.tunnel.open()
                    except (RuntimeError, OSError, TimeoutError):
                        return reply({"detail": "No se pudo abrir el enlace temporal."}, 503)
                    if not re.fullmatch(r"https://[a-z0-9-]+\.trycloudflare\.com", origin):
                        return reply({}, 503)
                    self.expire()
                    if ident not in self.sessions:
                        return reply({}, 403)
                    host = origin[8:].split(".")[0]
                    return reply({"code": host + "." + self.issue("invite", 180)})
        return await self.gateway.request(method, path, body)

    async def handle(self, packet, local):
        # The session id selects a random in-memory key. The request nonce
        # also binds its response, so concurrent requests cannot be swapped.
        if not 44 < len(packet) <= MAX_PACKET:
            raise ValueError
        self.expire()
        ident, nonce = packet[:16], packet[16:28]
        session = self.sessions.get(ident)
        if not session or local != (session.role == "local"):
            raise ValueError
        cipher = AESGCM(session.key)
        plain = cipher.decrypt(nonce, packet[28:], b"Nexo/request/" + ident)
        data = json.loads(plain.decode("utf-8"))
        now = time.time()
        if (not isinstance(data, dict) or type(data.get("at")) is not int
                or abs(data["at"] - now) > 90
                or not all(isinstance(data.get(k), str) for k in ("method", "path", "body"))):
            raise ValueError
        session.seen = {n: expiry for n, expiry in session.seen.items() if expiry >= now}
        if nonce in session.seen or len(session.seen) >= 4096:
            raise ValueError
        session.seen[nonce] = data["at"] + 91
        status, mime, body = await self.operate(ident, session, data["method"], data["path"],
                                                data["body"].encode())
        payload = str(status).encode() + b" " + mime.encode("ascii") + b"\n" + body
        iv = secrets.token_bytes(12)
        return iv + cipher.encrypt(iv, payload, b"Nexo/response/" + packet[:28])


def listener(bridge, *, local):
    app = FastAPI(docs_url=None, openapi_url=None, redoc_url=None, redirect_slashes=False)
    headers = {"Access-Control-Allow-Origin": ORIGIN, "Cache-Control": "no-store",
               "Access-Control-Allow-Methods": "POST", "Access-Control-Allow-Private-Network": "true",
               "Access-Control-Allow-Headers": "content-type, x-nexo-bridge",
               "Access-Control-Max-Age": "300", "X-Content-Type-Options": "nosniff"}

    @app.api_route("/{route}", methods=["POST", "OPTIONS"])
    async def endpoint(route: str, request: Request):
        if (request.headers.get("origin") != ORIGIN or request.url.query
                or (local and request.headers.get("host") != f"127.0.0.1:{LOCAL_PORT}")
                or not request.client or request.client.host != "127.0.0.1"
                or not (route == "rpc" or (local and route == "pair"))):
            return Response(status_code=403)
        if request.method == "OPTIONS":
            return Response(status_code=204, headers=headers)
        if (request.headers.get("x-nexo-bridge") != "1"
                or request.headers.get("content-type") != "application/octet-stream"):
            return Response(status_code=403, headers=headers)
        packet = bytearray()
        async for chunk in request.stream():
            if len(packet) + len(chunk) > MAX_PACKET:
                return Response(status_code=413, headers=headers)
            packet.extend(chunk)
        try:
            if route == "pair":
                if packet:
                    raise ValueError
                result = bridge.issue("local", 8 * 3600).encode()
            else:
                result = await bridge.handle(bytes(packet), local)
        except (InvalidTag, ValueError, RecursionError, OverflowError):
            return Response(status_code=401, headers=headers)
        return Response(result, media_type="application/octet-stream", headers=headers)

    return app


async def run(port):
    from .share import TemporaryTunnel

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=125,
                                 trust_env=False, follow_redirects=False) as client:
        bridge = Bridge(Gateway(client), TemporaryTunnel(SEALED_PORT))
        def config(local, number):
            return uvicorn.Config(listener(bridge, local=local), host="127.0.0.1", port=number,
                                  proxy_headers=False, access_log=False, log_level="warning")
        private = uvicorn.Server(config(True, LOCAL_PORT))
        sealed = uvicorn.Server(config(False, SEALED_PORT))
        # Only the primary listener owns signal handling.
        from contextlib import nullcontext
        sealed.capture_signals = nullcontext
        cleaner = asyncio.create_task(bridge.reap())
        auxiliary = asyncio.create_task(sealed.serve())
        try:
            print(f"Nexo en {ORIGIN} · panel local {port} · Ctrl+C para desvincular", flush=True)
            await private.serve()
        finally:
            sealed.should_exit = True
            cleaner.cancel()
            await bridge.unshare()
            with suppress(asyncio.CancelledError):
                await cleaner
            await auxiliary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=int, default=18965)
    args = parser.parse_args()
    if not 1024 <= args.panel <= 65535 or args.panel in {LOCAL_PORT, SEALED_PORT}:
        parser.error("Invalid local coordinator port.")
    asyncio.run(run(args.panel))

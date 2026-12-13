"""Exercise the real split_worker loop and mounted Hub in memory, without MLX."""
import asyncio

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from nexo.pipeline.transport import FAST_WIRE, MIME, Hub, pack_frame, unpack_frame
from scripts import split_worker

PATH = "/pipeline/v1"
HEADERS = {"Authorization": "Bearer fixture", "Content-Type": MIME}
RPC = dict(run="1" * 32, attempt="2" * 32, stage=0, step=1, op="forward")
PEER = dict(name="A", machine="3" * 32, session="4" * 32)
X = np.tile(np.array([-0., 1., 3., 2.], np.float32), (1, 4, 640))


def mounted(hub):
    app = FastAPI()
    app.mount("/pipeline", hub.app)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), headers=HEADERS,
                             base_url="http://127.0.0.1:8766", trust_env=False)


@pytest.mark.parametrize("server_fast,client_fast", [(True, True), (False, True), (True, False)])
def test_worker_and_hub_over_asgi(monkeypatch, server_fast, client_fast):
    # Capture the server's setting at startup, then configure the independent client.
    monkeypatch.setenv("NEXO_SPLIT_WIRE", "auto" if server_fast else "legacy")
    hub = Hub("fixture")
    monkeypatch.setenv("NEXO_SPLIT_WIRE", "auto" if client_fast else "legacy")
    monkeypatch.setattr(split_worker, "machine_id", lambda: PEER["machine"])
    fast = server_fast and client_fast
    records, executed = [], []
    operations = ("forward", "backward", "probe", "finish")

    class Handler:
        def execute(self, meta, arrays):
            executed.append(meta["op"])
            if len(executed) <= 2:
                assert arrays["x"].tobytes() == X.tobytes()
                return {"ok": True}, {"y": arrays["x"]}
            assert not arrays
            return {"ok": True}, {}

    async def exercise():
        loop = asyncio.get_running_loop()
        async with mounted(hub) as server:
            def post(request):
                # Bridge the worker's synchronous HTTP client to the same loop
                # as Hub.call, preserving actual request and response bytes.
                assert request.method == "POST" and request.url.path == PATH
                frame = request.content
                meta, _ = unpack_frame(frame, compact=True)
                kind = meta["kind"]
                if kind == "poll" and len(executed) == len(operations):
                    return httpx.Response(401)  # end the CLI loop after 'finish'
                pending = asyncio.run_coroutine_threadsafe(server.post(PATH, content=frame), loop)
                reply = pending.result(timeout=5)
                records.append((kind, frame, reply.content))
                return httpx.Response(reply.status_code, headers=reply.headers, content=reply.content)

            def worker():
                with httpx.Client(transport=httpx.MockTransport(post),
                                  base_url="http://127.0.0.1", trust_env=False) as client:
                    with pytest.raises(ConnectionError, match="401"):
                        split_worker.serve(client, "A", Handler())

            child = asyncio.create_task(asyncio.to_thread(worker))
            while "A" not in hub.nodes():
                if child.done():
                    await child
                    pytest.fail("El cliente terminó antes de registrarse.")
                await asyncio.sleep(0.001)
            for i, op in enumerate(operations):
                info, arrays = await hub.call("A", dict(RPC, op=op), {"x": X} if i < 2 else {},
                                              timeout=3)
                assert info == {"ok": True}
                if i < 2:
                    assert arrays["y"].tobytes() == X.tobytes()
                else:
                    assert not arrays
            await child

    asyncio.run(asyncio.wait_for(exercise(), 10))
    assert not hub.nodes() and executed == list(operations)
    # Two consecutive result POSTs carry new jobs. Probe and finish still ACK.
    expected = ["poll", "result", "result", "result", "poll", "result", "leave"]
    assert [r[0] for r in records] == (expected if fast else ["poll", "result"] * 4 + ["leave"])
    assert hub.transfer_bytes == sum(len(req) + len(reply) for _, req, reply in records)
    for kind, req, reply in records:
        meta, arrays = unpack_frame(req, compact=True)
        if kind == "poll":
            assert ("wire" in meta) == client_fast
        if kind == "result":
            assert ("wire" in meta) == fast
        assert req.startswith(b"NXC1") == (fast and bool(arrays))
        if reply:
            envelope, arrays = unpack_frame(reply, compact=True)
            assert (envelope.get("wire") == FAST_WIRE) == fast
            assert reply.startswith(b"NXC1") == (fast and bool(arrays))


@pytest.mark.parametrize("negotiated", [True, False])
def test_replay_late_reply_and_unsolicited_compact_frame(negotiated):
    async def exercise():
        hub = Hub("fixture", fast=True)
        async with mounted(hub) as server:
            wire = {"wire": FAST_WIRE} if negotiated else {}
            register = pack_frame(dict(PEER, kind="poll", **wire), {})
            pending = asyncio.create_task(server.post(PATH, content=register))
            while not hub.nodes():
                await asyncio.sleep(0)
            call = asyncio.create_task(hub.call("A", RPC, {}))
            first = unpack_frame((await pending).content)[0]
            key = dict(RPC, id=first["id"])
            reply = dict(PEER, kind="result", key=key, output={}, wire=FAST_WIRE)
            compact = pack_frame(reply, {"y": X}, compact=True)
            assert compact.startswith(b"NXC1")
            if not negotiated:
                assert (await server.post(PATH, content=compact)).status_code == 400
                assert not call.done()
                plain = pack_frame(reply, {"y": X})
                assert (await server.post(PATH, content=plain)).status_code == 204
                await call
                return
            waiting = asyncio.create_task(server.post(PATH, content=compact))
            await call
            assert not waiting.done()
            assert (await server.post(PATH, content=compact)).status_code == 409
            later = asyncio.create_task(hub.call("A", RPC, {}, timeout=0.05))
            second = unpack_frame((await waiting).content)[0]
            assert second["id"] != first["id"]
            assert (await server.post(PATH, content=compact)).status_code == 409
            with pytest.raises(TimeoutError):
                await later
            key["id"] = second["id"]
            late = pack_frame(reply, {"y": X}, compact=True)
            assert (await server.post(PATH, content=late)).status_code in (400, 409)
            assert (await server.post(PATH, content=pack_frame(reply, {}))).status_code == 409
            assert not hub.nodes()

    asyncio.run(asyncio.wait_for(exercise(), 5))


def test_client_rejects_compact_before_offer():
    payload = pack_frame({"id": "9" * 32, "input": RPC, "wire": FAST_WIRE}, {"x": X},
                         compact=True)
    assert payload.startswith(b"NXC1")

    def unsolicited(request):
        return httpx.Response(200, headers={"Content-Type": MIME}, content=payload)

    with httpx.Client(transport=httpx.MockTransport(unsolicited),
                      base_url="http://127.0.0.1", trust_env=False) as client:
        with pytest.raises(ValueError):
            split_worker.exchange(client, dict(PEER, kind="poll"), {})


@pytest.mark.parametrize("confirmation", [{}, {"wire": "unknown"}])
def test_client_rejects_compact_without_server_confirmation(confirmation):
    payload = pack_frame({"id": "9" * 32, "input": RPC, **confirmation}, {"x": X},
                         compact=True)
    assert payload.startswith(b"NXC1")

    def unconfirmed(request):
        assert unpack_frame(request.content)[0]["wire"] == FAST_WIRE
        return httpx.Response(200, headers={"Content-Type": MIME}, content=payload)

    with httpx.Client(transport=httpx.MockTransport(unconfirmed),
                      base_url="http://127.0.0.1", trust_env=False) as client:
        with pytest.raises(ValueError, match="sin confirmación"):
            split_worker.exchange(client, dict(PEER, kind="poll", wire=FAST_WIRE), {})

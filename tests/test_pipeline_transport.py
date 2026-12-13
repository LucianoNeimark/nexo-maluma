"""Binary protocol boundaries, mounted worker API and single-use stage commands."""
import asyncio
import json
import struct
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from nexo.pipeline.transport import MAX_FRAME, MIME, Hub, identity, pack, unpack
from scripts import split_worker

PEER = {"name": "A", "session": "a" * 32, "machine": "b" * 32}
META = {"run": "1" * 32, "stage": 0, "attempt": "2" * 32, "step": 2, "op": "forward"}
ENDPOINT = "/pipeline/v1"
HEADERS = {"Authorization": "Bearer test", "Content-Type": MIME}
ARRAYS = {"x": np.arange(12, dtype=np.float32).reshape((3, 4)).T, "step": np.array(2)}


def test_codec():
    meta, arrays = unpack(pack(META, ARRAYS))
    assert meta == META
    for name, array in ARRAYS.items():
        np.testing.assert_array_equal(arrays[name], array, strict=True)
    for invalid in [np.array([np.inf], np.float32), np.array([None]), np.zeros((1,) * 5, np.int32)]:
        with pytest.raises(ValueError):
            pack(META, {"x": invalid})
    with pytest.raises(ValueError):
        pack({"loss": float("nan")}, {})


@pytest.mark.parametrize("header,data", [
    ([{}, [["x", "<f4", [True]]]], bytes(4)),
    ([{}, [["x", "<f4", [0]]]], b""),
    ([{}, [["x", "<f4", [100000, 100000]]]], b""),
    ([{}, [["x", "<f4", [1]]]], struct.pack("<f", float("nan"))),
    ([{}, [["x", "<i8", []]]], bytes(7)),
    ([{}, [["x", "<f4", []], ["x", "<f4", []]]], bytes(8)),
    ([{}, [["x", "|O", []]]], bytes(8)),
    ([{}, []], b"x"),
    ('[{"loss":1e999},[]]', b""),
    ('[{"stage":1,"stage":2},[]]', b""),
])
def test_invalid_frame(header, data):
    raw = (header if isinstance(header, str) else json.dumps(header)).encode()
    with pytest.raises(ValueError):
        unpack(b"NXP1" + struct.pack("!I", len(raw)) + raw + data)


def test_mount_and_rpc():
    async def exercise():
        app = FastAPI()
        hub = Hub("test")
        app.mount("/pipeline", hub.app)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://127.0.0.1:8766") as client:
            async def send(kind, arrays=None, **extra):
                body = pack({**PEER, "kind": kind, **extra}, arrays or {})
                return await client.post(ENDPOINT, headers=HEADERS, content=body)

            async def poll():
                task = asyncio.create_task(send("poll"))
                while not hub.nodes() and not task.done():
                    await asyncio.sleep(0)
                assert "A" in hub.nodes()
                return task

            assert (await client.post("/v1")).status_code == 404
            assert (await client.post(ENDPOINT)).status_code == 401
            assert (await client.post(ENDPOINT, headers=HEADERS, content=b"bad")).status_code == 400
            too_large = {**HEADERS, "Content-Length": str(MAX_FRAME + 1)}
            assert (await client.post(ENDPOINT, headers=too_large)).status_code == 413
            pending = await poll()
            assert (await send("poll", session="e" * 32)).status_code == 409
            command = asyncio.create_task(hub.call("A", META, ARRAYS))
            req, arrays = unpack((await pending).content)
            assert req["input"] == META
            key = {**identity(META), "id": req["id"]}
            for field, value in dict(run="3" * 32, stage=1, step=3, attempt="4" * 32,
                                     op="update", id="5" * 32).items():
                reply = await send("result", key={**key, field: value}, output={})
                assert reply.status_code == 409
                assert not command.done()
            assert (await send("result", key={**key, "stage": False}, output={})).status_code == 400
            assert (await send("result", arrays, key=key, output={"ok": True})).status_code == 204
            assert (await send("result", key=key, output={})).status_code == 409
            output, returned = await command
            assert output == {"ok": True}
            np.testing.assert_array_equal(returned["x"], ARRAYS["x"])
            assert hub.transfer_bytes > 2 * ARRAYS["x"].nbytes
            pending = await poll()
            expired = asyncio.create_task(hub.call("A", META, {}, timeout=0.05))
            key["id"] = unpack((await pending).content)[0]["id"]
            assert key["id"] != req["id"]
            with pytest.raises(TimeoutError):
                await expired
            assert (await send("result", key=key, output={})).status_code == 409
            assert not hub.nodes()
            pending = await poll()
            command = asyncio.create_task(hub.call("A", META, {}))
            await pending
            assert (await send("leave")).status_code == 204
            with pytest.raises(ConnectionError):
                await command
            assert not hub.nodes()

    asyncio.run(asyncio.wait_for(exercise(), 5))


def test_worker_initiates_every_request():
    calls = []

    def coordinator(request):
        assert request.url.path == ENDPOINT and request.method == "POST"
        meta, arrays = unpack(request.content)
        calls.append(meta["kind"])
        if calls == ["poll"]:
            command = pack({"id": "7" * 32, "input": META}, ARRAYS)
            return httpx.Response(200, content=command, headers={"Content-Type": MIME})
        if meta["kind"] == "poll":
            return httpx.Response(401)
        if meta["kind"] == "result":
            assert meta["key"] == {**META, "id": "7" * 32}
            assert meta["output"] == {"done": 1}
            np.testing.assert_array_equal(arrays["x"], ARRAYS["x"])
        return httpx.Response(204)

    handler = Mock()
    handler.execute.return_value = ({"done": 1}, ARRAYS)
    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(coordinator)) as c:
        with pytest.raises(ConnectionError, match="401"):
            split_worker.serve(c, "A", handler)
    assert calls == ["poll", "result", "poll", "leave"]
    assert handler.execute.call_count == 1

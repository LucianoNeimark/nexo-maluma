"""Opt-in: a real outbound TCP client and an MLX shard in a separate process."""
import asyncio
import os
import secrets
import socket
import sys

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI

from nexo.pipeline.checkpoint import fingerprint
from nexo.pipeline.manifest import build
from nexo.pipeline.transport import Hub, machine_id
from nexo.weights import ROOT


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="NEXO_E2E=1 habilita TCP y Metal.")
def test_real_worker_via_mounted_listener(tmp_path):
    async def exercise(sock):
        token = secrets.token_urlsafe(32)
        hub = Hub(token)
        vpn = FastAPI()
        vpn.mount("/pipeline", hub.app)
        server = uvicorn.Server(uvicorn.Config(vpn, access_log=False, log_level="warning"))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        proc = None
        try:
            while not server.started:
                assert not serving.done()
                await asyncio.sleep(0.02)
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "scripts.split_worker", "--name", "A",
                "--url", f"http://127.0.0.1:{sock.getsockname()[1]}",
                "--replica-dir", str(tmp_path), cwd=ROOT,
                env={**os.environ, "NEXO_TOKEN": token, "HF_HUB_OFFLINE": "1"},
            )
            while "A" not in hub.nodes():
                assert proc.returncode is None
                await asyncio.sleep(0.05)
            assert hub.nodes()["A"]["machine"] == machine_id()
            meta = dict(run=secrets.token_hex(16), attempt=secrets.token_hex(16), step=0, stage=0)
            cuts = [0, 8, 16, 24]
            base = fingerprint(build(cuts))
            await hub.call("A", dict(meta, op="init", cuts=cuts, base=base), {})
            batch = {"x": np.array([[32, 33, 34]], np.int32), "last": np.array([2], np.int32),
                     "targets": np.array([0], np.int32)}
            _, result = await hub.call("A", dict(meta, op="forward", train=False), batch)
            y = result["y"]
            assert y.shape == (1, 3, 896) and y.dtype == np.float32 and np.isfinite(y).all()
            _, again = await hub.call("A", dict(meta, op="forward", train=True, micro=0), batch)
            np.testing.assert_array_equal(y, again["y"])
            await hub.call("A", dict(meta, op="backward", micro=0), {"dy": np.ones_like(y) * 1e-4})
            out, trace = await hub.call("A", dict(meta, op="update", count=1, trace=True), {})
            assert out["version"] == 1 and np.any(trace["grad"]) and np.any(trace["adapter"])
            await hub.call("A", dict(meta, op="close", step=1), {})
            assert hub.transfer_bytes > 3 * y.nbytes
            server.should_exit = True
            await serving
            # Losing the listener terminates the worker instead of retaining stale state.
            assert await asyncio.wait_for(proc.wait(), 25) != 0
        finally:
            server.should_exit = True
            if proc and proc.returncode is None:
                proc.terminate()
                await proc.wait()
            await serving

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        asyncio.run(asyncio.wait_for(exercise(sock), 120))

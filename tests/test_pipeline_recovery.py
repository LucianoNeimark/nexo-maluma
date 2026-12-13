"""A checkpoint in the middle of an epoch must reproduce the next permutation."""
import asyncio
import os
import secrets

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nexo.pipeline import checkpoint, tasks
from nexo.pipeline.engine import Engine
from nexo.pipeline.session import Pipeline
from nexo.pipeline.transport import Hub
from scripts.split_server import apps


def test_standalone_isolates_control_plane(tmp_path, monkeypatch):
    monkeypatch.delenv("NEXO_SPLIT_14B", raising=False)
    monkeypatch.setenv("NEXO_SPLIT_NODES", "local,local,local")
    admin, vpn = apps(tmp_path, secrets.token_urlsafe(32))
    path = "/api/pipeline/state"
    with TestClient(admin, base_url="http://localhost") as client:
        assert client.get(path).json()["status"] == "idle"
        assert client.get(path, headers={"Host": "outside.invalid"}).status_code == 400
        assert client.post("/pipeline/v1").status_code == 404
    with TestClient(vpn) as worker:
        assert worker.get(path).status_code == 404
        assert worker.post("/pipeline/v1").status_code == 401


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="NEXO_E2E=1 habilita Metal.")
def test_failed_replication_mid_epoch_and_exact_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXO_SPLIT_NODES", "local,local")
    monkeypatch.delenv("NEXO_SPLIT_CUTS", raising=False)
    monkeypatch.delenv("NEXO_SPLIT_14B", raising=False)
    mvp = tasks.load(tmp_path, None)
    task = tasks.Task(None, mvp.train[:11], mvp.eval[:3], [], mvp.digest)
    monkeypatch.setattr(tasks, "load", lambda *_: task)
    hub = Hub(secrets.token_urlsafe(32))

    async def exercise():
        uninterrupted = Engine(tmp_path / "ref", hub)
        uninterrupted.prepare(task, rounds=2)
        await uninterrupted.train()
        assert uninterrupted.status == "completed"
        failed = Engine(tmp_path, hub)
        failed.prepare(task, rounds=2)
        real_call = Pipeline.call

        async def fail_at_replica(pipe, i, op, arrays, **kwargs):
            if op == "replica" and pipe.step == 2:
                raise ConnectionError("falta confirmación")
            return await real_call(pipe, i, op, arrays, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Pipeline, "call", fail_at_replica)
            await failed.train()
        state = failed.state()
        assert state["status"] == "failed"
        assert state["round"] == 0 and state["metrics"]["step"] == 1
        assert failed.saved.plan["cursor"] == 8
        assert len(list(failed.folder.glob("*.nexo"))) == 1

        # Transfer only the confirmed replica. No private training rows are embedded.
        key = failed.saved.key
        recovered = tmp_path / "new-leader"
        source = tmp_path / "pipeline-replica" / f"{key}.nexo"
        checkpoint.save(recovered / "pipeline/checkpoints", source.read_bytes(), key)
        replacement = Engine(recovered, hub)
        with monkeypatch.context() as patch:
            changed = tasks.Task(None, task.train, task.eval, [], "f" * 64)
            patch.setattr(tasks, "load", lambda *_: changed)
            with pytest.raises(ValueError):
                replacement.resume(key)
        replacement.resume(key)
        await replacement.train()
        assert replacement.status == "completed" and replacement.metrics["step"] == 4
        assert replacement.history == uninterrupted.history
        for a, b in zip(replacement.saved.states, uninterrupted.saved.states, strict=True):
            for k in a:
                np.testing.assert_array_equal(a[k], b[k], strict=True)
        with pytest.raises(RuntimeError):
            replacement.resume(key)

    asyncio.run(exercise())


def test_local_timeout_poison_and_drain():
    import sys
    from nexo.pipeline.session import Process

    async def exercise():
        stage = Process()
        stage.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c",
            "import sys,time; time.sleep(.1); sys.stdout.buffer.write(bytes(2**20))",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        stage.usable = True
        with pytest.raises(TimeoutError):
            await stage.call({}, {}, .01)
        with pytest.raises(ConnectionError):
            await stage.call({}, {}, .1)
        await asyncio.wait_for(stage.close(), 5)
        assert stage.proc.returncode == 0

    asyncio.run(exercise())

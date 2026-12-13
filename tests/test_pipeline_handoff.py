"""Fail a live worker, restore its shard on a new process and compare every Adam slot."""
import asyncio
import hashlib
import json
import os
import secrets
import socket
import sys

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI

from nexo.pipeline import checkpoint, tasks
from nexo.pipeline.engine import Engine
from nexo.pipeline.session import Pipeline
from nexo.pipeline.transport import Hub
from nexo.weights import ROOT


def publish(runs):
    task_id = secrets.token_hex(16)
    folder = runs / "tasks" / task_id
    folder.mkdir(parents=True)
    train = ["¿Cuándo llega?", "Me cobraron dos veces", "Quiero devolverlo", "Olvidé la clave"]
    rows = [dict(text=text, label=label) for text, label in zip(train, tasks.LABELS)]
    splits = [rows, [dict(text="¿Ya lo enviaron?", label="envios")],
              [dict(text="Necesito la factura", label="pagos")]]
    hashes = {}
    for name, split in zip(tasks.FILES, splits):
        raw = b"".join(json.dumps(row).encode() + b"\n" for row in split)
        (folder / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    manifest = dict(task_id=task_id, schema="nexo.task.v1", kind="support_classification",
                    labels=tasks.LABELS, sha256=hashes)
    (folder / "task.json").write_text(json.dumps(manifest))
    return tasks.load(runs, task_id)


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="NEXO_E2E=1 habilita TCP y Metal.")
def test_handoff_after_first_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("NEXO_SPLIT_CUTS", raising=False)
    data = publish(tmp_path)

    async def exercise(sock):
        token = secrets.token_urlsafe(32)
        hub = Hub(token)
        vpn = FastAPI()
        vpn.mount("/pipeline", hub.app)
        server = uvicorn.Server(uvicorn.Config(vpn, access_log=False, log_level="warning"))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        clients = {}

        async def connect(name):
            clients[name] = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "scripts.split_worker", "--name", name,
                "--url", f"http://127.0.0.1:{sock.getsockname()[1]}",
                "--replica-dir", str(tmp_path / name), cwd=ROOT,
                env={**os.environ, "NEXO_TOKEN": token},
            )
            while name not in hub.nodes():
                assert clients[name].returncode is None
                await asyncio.sleep(0.05)

        try:
            while not server.started:
                assert not serving.done()
                await asyncio.sleep(0.05)
            monkeypatch.setenv("NEXO_SPLIT_NODES", "A,local,C")
            await asyncio.gather(connect("A"), connect("C"))
            engine = Engine(tmp_path, hub)
            engine.prepare(data, rounds=2)
            train_step = Pipeline.train_step

            async def fail_a(pipe, *args, **kwargs):
                if pipe.step == 1:
                    # A hard kill sends no 'leave'. Shorten only the dead worker's deadline.
                    clients["A"].kill()
                    await clients["A"].wait()
                    pipe.timeout = 1
                return await train_step(pipe, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(Pipeline, "train_step", fail_a)
                await engine.train()

            state = engine.state()
            assert state["status"] == "failed" and state["metrics"]["step"] == 1, state
            assert state["stages"][0]["status"] == "offline"
            assert state["round"] == 1 and state["checkpoint"]["resumable"]
            assert "test" not in state["history"][0]
            key = state["checkpoint"]["id"]
            assert list(engine.folder.glob("*.nexo")) == [engine.folder / f"{key}.nexo"]
            assert checkpoint.load(tmp_path / "A", key).plan == engine.saved.plan
            text = "Me falta la factura del pedido"
            unavailable = await engine.classify(text, 0.25)
            assert unavailable["route"] == "fallback" and unavailable["label"] is None

            await connect("D")
            monkeypatch.setenv("NEXO_SPLIT_NODES", "D,local,C")
            resumed = Engine(tmp_path, hub)
            resumed.resume(key)
            await resumed.train()
            done = resumed.state()
            assert done["status"] == "completed" and done["metrics"]["step"] == 2, done
            assert done["metrics"]["mode"] == "local_processes"
            assert done["run"] == state["run"] and not done["checkpoint"]["resumable"]
            assert resumed.saved.plan["attempt"] != engine.saved.plan["attempt"]
            replica = checkpoint.load(tmp_path / "D", done["checkpoint"]["id"])
            assert replica.plan == resumed.saved.plan
            prediction = await resumed.classify(text, 0.25)
            assert prediction["route"] == "local" and prediction["label"] in tasks.LABELS
            assert prediction["run"] == done["run"]
        finally:
            server.should_exit = True
            for proc in clients.values():
                if proc.returncode is None:
                    proc.terminate()
                await proc.wait()
            await serving

        monkeypatch.setenv("NEXO_SPLIT_NODES", "local,local,local")
        reference = Engine(tmp_path / "uninterrupted", Hub(token))
        reference.prepare(data, rounds=2)
        await reference.train()
        assert reference.status == "completed", reference.error
        assert reference.history == replica.history
        for name in ("cursor", "rng", "step", "round", "digest"):
            assert reference.saved.plan[name] == replica.plan[name]
        for expected, actual in zip(reference.saved.states, replica.states, strict=True):
            assert expected.keys() == actual.keys()
            for key in expected:
                np.testing.assert_array_equal(expected[key], actual[key], strict=True)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        asyncio.run(asyncio.wait_for(exercise(sock), 180))

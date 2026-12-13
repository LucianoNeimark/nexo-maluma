"""A real standby, separate stores and an abrupt leader loss on one Apple GPU."""
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx
import pytest

from nexo.weights import ROOT


@contextmanager
def server(folder, registry, replicas, key, *, standby):
    # Neither coordinator can discover an existing session or use a real VPN.
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEXO_")}
    env.update(NEXO_RUNS=str(folder), NEXO_REGISTRY=str(registry),
               NEXO_REPLICA_DIR=str(replicas), NEXO_REPLICA_KEY=str(key),
               NEXO_STANDBY=str(int(standby)), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-B", "-m", "nexo", "--port", str(port),
               "--nodes", "2" if standby else "3"]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-Nexo": "1"},
                      trust_env=False, timeout=30) as api:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
        try:
            yield api, proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def wait(api, proc, condition):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"Coordinator exited ({proc.returncode})"
        try:
            state = api.get("/api/state").raise_for_status().json()
        except httpx.ConnectError:
            time.sleep(0.1)
            continue
        assert state["status"] != "failed", state["error"]
        if condition(state):
            return state
        time.sleep(0.04)
    pytest.fail("Coordinator did not reach expected state")


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="Opt-in MLX con relevo cifrado.")
def test_mlx_automatic_takeover_encrypted_replica(tmp_path):
    pytest.importorskip("cryptography", reason="Requiere requirements-coordinator.txt")
    registry, replicas = tmp_path / "registry", tmp_path / "replicas"
    primary, standby = tmp_path / "first", tmp_path / "second"
    for folder in (registry, replicas):
        folder.mkdir(mode=0o700)
    key = tmp_path / "replica.key"
    with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(os.urandom(32))
    record = registry / ".nexo-leader.json"

    with server(primary, registry, replicas, key, standby=False) as (a, leader):
        initial = wait(a, leader, lambda s: len(s["workers"]) == 3)
        assert initial["generation"] == 1
        with server(standby, registry, replicas, key, standby=True) as (b, candidate):
            # The second process has reached election but cannot take work yet.
            wait(a, leader, lambda _: (standby / ".nexo.lock").exists())
            assert candidate.poll() is None
            with pytest.raises(httpx.ConnectError):
                b.get("/api/state")
            assert json.loads(record.read_bytes())["generation"] == 1
            run = a.post("/api/start", json={"rounds": 8}).raise_for_status().json()["run"]
            interrupted = wait(a, leader, lambda s: s["round"] >= 4 and s["status"] == "training")
            leader.kill()  # SIGKILL this child, no opportunity for shutdown hooks.
            assert leader.wait(timeout=10) == -signal.SIGKILL
            checkpoint = interrupted["checkpoint"]
            assert interrupted["round"] == 4 and checkpoint["round"] == 3
            checkpoint_id = checkpoint["id"]
            assert not (primary / run / "report.json").exists()

            recovered = wait(b, candidate, lambda s: len(s["workers"]) == 2)
            assert recovered["status"] == "stopped"
            assert recovered["generation"] == json.loads(record.read_bytes())["generation"] == 2
            assert recovered["run"] == run
            assert recovered["history"] == interrupted["history"]
            assert recovered["checkpoint"] == {**checkpoint, "resumable": True}
            source = next((primary / "checkpoints").glob("*-" + checkpoint_id))
            target = next((standby / "checkpoints").glob("*-" + checkpoint_id))
            encrypted = (replicas / (checkpoint_id + ".nexo")).read_bytes()
            for name in ("manifest.json", "adapter.safetensors"):
                original = (source / name).read_bytes()
                assert original == (target / name).read_bytes()
                assert original not in encrypted
            assert not list(replicas.glob("*.json"))
            assert not list(replicas.glob("*.safetensors"))

            # The lock elects automatically. Starting the computation is explicit.
            body = {"checkpoint_id": checkpoint_id}
            resumed = b.post("/api/resume", json=body).raise_for_status().json()
            assert resumed["run"] == run
            assert b.post("/api/resume", json=body).status_code == 409
            final = wait(b, candidate, lambda s: s["status"] == "completed")
            assert final["run"] == final["available_run"] == run
            assert final["history"][:4] == recovered["history"]
            assert [row["round"] for row in final["history"]] == list(range(9))
            for row in final["history"][1:]:
                assert row["partitions"] == 3 and row["samples"] == 160
            assert final["checkpoint"]["round"] == 8 and not final["checkpoint"]["resumable"]
            assert json.loads(record.read_bytes())["checkpoints"][0] == final["checkpoint"]["id"]
            saved = json.loads((standby / run / "report.json").read_bytes())
            assert saved["generation"] == 2
            adapter = b.get("/api/adapter").raise_for_status().content
            assert hashlib.sha256(adapter).hexdigest() == saved["adapter_sha256"]
            prediction = b.post("/api/predict", json={"text": "Me cobraron dos veces"}).raise_for_status().json()
            assert prediction["available_run"] == run
            assert prediction["base"]["probabilities"] != prediction["tuned"]["probabilities"]
            print("MLX · generación 1→2 · checkpoint 3→8 · aciertos",
                  final["history"][-1]["correct"], "/40")

"""Opt-in test using two independent MLX processes and real local TCP."""
import os
import secrets
import socket
import subprocess
import sys
import time

import httpx
import pytest

from nexo.weights import ROOT


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.skipif(not os.getenv("NEXO_E2E"), reason="Activá NEXO_E2E=1 para usar la GPU.")
def test_two_listeners_real_mlx(tmp_path):
    panel, workers = free_port(), free_port()
    assert panel != workers
    env = {**os.environ, "NEXO_TOKEN":secrets.token_urlsafe(32),
           "HF_HUB_OFFLINE":"1", "NEXO_RUNS":str(tmp_path)}
    admin_url = f"http://127.0.0.1:{panel}"
    worker_url = f"http://127.0.0.1:{workers}"
    local = ["-m", "nexo", "--port", str(panel), "--nodes", "1",
             "--vpn-ip", "127.0.0.1", "--vpn-port", str(workers)]
    remote = ["-m", "nexo.worker", "--name", "Externo", "--url", worker_url]
    procs = []
    def launch(args):
        proc = subprocess.Popen([sys.executable, *args], env=env, cwd=ROOT)
        procs.append(proc)
        return proc

    def wait_for(check):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            assert all(proc.poll() is None for proc in procs)
            try:
                state = api.get("/api/state").json()
                if check(state):
                    return state
            except httpx.TransportError:
                pass
            time.sleep(.3)
        raise AssertionError("El coordinador no llegó al estado esperado.")

    try:
        launch(local)
        launch(remote)
        with httpx.Client(base_url=admin_url, headers={"X-Nexo":"1"}, trust_env=False, timeout=30) as api:
            wait_for(lambda s: len(s["workers"])==2)
            assert api.get(worker_url + "/api/state").status_code == 404
            assert api.post(worker_url + "/worker/poll", json={}).status_code == 401
            assert api.post("/api/start", json={"rounds":2}).status_code == 200
            state = wait_for(lambda s:s["status"] in ("completed", "failed"))
            assert state["status"] == "completed", state["error"]
            assert len(state["history"]) == 3
            assert {w["name"] for w in state["workers"]} == {"Nodo-01","Externo"}
            assert all(w["samples"]==80 and w["loss"] is not None for w in state["workers"])
            result = api.post("/api/predict", json={"text":"Me cobraron dos veces el mismo pedido"}).json()
            assert result["tuned"]["probabilities"] != result["base"]["probabilities"]
            assert api.get("/api/adapter").content == (tmp_path/state["run"]/"adapter.safetensors").read_bytes()
            print("Validación con dos procesos en", state["elapsed"], "s")
    finally:
        for proc in reversed(procs):
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

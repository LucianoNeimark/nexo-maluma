"""Opt-in: 3 independent trainers, private per-slot fixtures and two TCP listeners."""
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


def wait_for_state(api, predicate, processes, timeout=150):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            pytest.fail("Terminó un proceso antes de completar la prueba.")
        try:
            state = api.get("/api/state").raise_for_status().json()
            if predicate(state):
                return state
        except httpx.ConnectError:
            pass
        time.sleep(.2)
    pytest.fail("Venció el tiempo de espera del panel de prueba.")


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="Requiere Qwen y tres procesos MLX.")
def test_three_local_files_round_trip(tmp_path):
    with socket.socket() as a, socket.socket() as b:
        for s in (a, b):
            s.bind(("127.0.0.1", 0))
        port, worker_port = a.getsockname()[1], b.getsockname()[1]
    admin = f"http://127.0.0.1:{port}"
    peers = f"http://127.0.0.1:{worker_port}"
    env = {k:v for k,v in os.environ.items() if not k.startswith("NEXO_")}
    env["HF_HUB_OFFLINE"] = "1"
    output = tmp_path / "training"
    processes = []
    try:
        coordinator = subprocess.Popen(
            [sys.executable, "-B", "iniciar.py", "--vpn-ip", "127.0.0.1",
             "--vpn-mode", "federated", "--require-local-data", "--port", str(port),
             "--worker-port", str(worker_port), "--output", str(output)],
            env=env, cwd=ROOT, stdout=subprocess.PIPE, text=True,
        )
        processes.append(coordinator)
        keys = queue.Queue()

        def read_keys():
            for line in coordinator.stdout:
                if line.startswith("Clave efímera del puesto "):
                    keys.put(line.split()[-1])

        threading.Thread(target=read_keys, daemon=True).start()
        with httpx.Client(base_url=admin, headers={"X-Nexo":"1"}, trust_env=False, timeout=30) as api:
            wait_for_state(api, lambda s:s["require_local_data"], processes)
            for slot in range(1, 4):
                token = keys.get(timeout=5)
                with httpx.Client(base_url=peers, trust_env=False) as worker:
                    headers = {"Authorization":"Bearer "+token}
                    response = worker.post("/worker/poll", headers=headers, json={
                        "mode":"federated","slot":slot-1,"local_data":False})
                    assert response.status_code == 422
                rows = [{"text":f"CASO_FICTICIO_{slot}_{i} Revisá el cobro.", "label":"pagos"}
                        for i in range(slot + 1)]
                local_path = tmp_path / f"participante-{slot}.jsonl"
                local_path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                processes.append(subprocess.Popen(
                    [sys.executable, "-B", "nodo.py", "--url", peers, "--slot", str(slot),
                     "--mode", "federated", "--local-data", str(local_path), "--once"],
                    cwd=ROOT, env={**env, "NEXO_NODE_TOKEN":token}, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL))
            wait_for_state(api, lambda s:all(s["online"]), processes)
            job = {"mode":"federated","rounds":2,"budget":0}
            uid = api.post("/api/start", json=job).raise_for_status().json()["active"]["id"]
            state = wait_for_state(api, lambda s:s["active"] is None, [coordinator], 300)
            assert "CASO_FICTICIO_" not in json.dumps(state)
            report = api.get(f"/api/runs/{uid}/report").raise_for_status()
            assert b"CASO_FICTICIO_" not in report.content
            run = report.json()
            assert run["status"] == "completed" and run["credits"] == 0
            assert run["data_source"] == "local_files"
            assert [n["samples"] for n in run["nodes"]] == [2,3,4]
            assert all(n["round"] == 2 for n in run["nodes"])
            assert all(p.wait(timeout=20) == 0 for p in processes[1:])
            assert api.get(f"/api/runs/{uid}/adapter").is_success
    finally:
        for p in reversed(processes):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()

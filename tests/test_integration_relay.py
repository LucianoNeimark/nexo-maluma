"""Opt-in real MLX recovery. The coordinators run sequentially on one GPU."""
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx
import numpy as np
import pytest
from safetensors.numpy import load

from nexo.weights import ROOT


def wait_for(api, proc, condition, *, timeout=180):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"El coordinador terminó con código {proc.returncode}.")
        try:
            state = api.get("/api/state").raise_for_status().json()
        except httpx.ConnectError:
            time.sleep(0.1)
            continue
        last = state["status"], state["round"], len(state["workers"])
        if state["status"] == "failed":
            pytest.fail(f"Falló el entrenamiento en la ronda {state['round']}.")
        if condition(state):
            return state
        time.sleep(0.05)
    pytest.fail(f"No se observó el estado esperado. Último estado, ronda y nodos {last}.")


@contextmanager
def coordinator(folder, nodes):
    # In particular, don't inherit credentials, shared registries or failover
    # configuration from a live coordinator on the developer's machine.
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEXO_")}
    env.update(NEXO_RUNS=str(folder), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    folder.mkdir(exist_ok=True, mode=0o700)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [sys.executable, "-m", "nexo", "--nodes", str(nodes), "--port", str(port)]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-Nexo": "1"},
                      trust_env=False, timeout=30) as api:
        proc = subprocess.Popen(args, env=env, cwd=ROOT, stdout=subprocess.DEVNULL)
        try:
            initial = wait_for(api, proc, lambda s: len(s["workers"]) == nodes)
            yield api, proc, initial
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def start(api):
    return api.post("/api/start", json={"rounds": 8}).raise_for_status().json()["run"]


def resume(api, initial, checkpoint, run_id):
    assert initial["checkpoint"]["id"] == checkpoint["id"]
    assert initial["checkpoint"]["resumable"]
    assert initial["checkpoint"]["partitions"] == 3
    body = {"checkpoint_id": checkpoint["id"]}
    state = api.post("/api/resume", json=body).raise_for_status().json()
    assert state["run"] == run_id
    assert api.post("/api/resume", json=body).status_code == 409


def in_round(number):
    def check(state):
        assert state["round"] <= number, "Se perdió la ventana para interrumpir la ronda."
        return (state["status"] == "training" and state["round"] == number
                and state["checkpoint"]["round"] == number - 1)
    return check


def final_result(api, proc, run_id):
    state = wait_for(api, proc, lambda s: s["status"] == "completed")
    assert state["run"] == state["available_run"] == run_id
    assert state["round"] == state["rounds"] == 8
    history = state["history"]
    assert [item["round"] for item in history] == list(range(9))
    for item in history[1:]:
        assert item["samples"] == 160 and item["partitions"] == 3
    adapter = load(api.get("/api/adapter").raise_for_status().content)
    weights = np.concatenate([adapter[k].ravel() for k in sorted(adapter) if k.endswith(".lora_b")])
    assert np.isfinite(weights).all() and np.any(weights)
    query = {"text": "Me cobraron dos veces el mismo pedido"}
    predicted = api.post("/api/predict", json=query).raise_for_status().json()
    assert predicted["available_run"] == run_id
    assert predicted["tuned"]["probabilities"] != predicted["base"]["probabilities"]
    return history, weights, predicted["tuned"]


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="Opt-in de entrenamiento y recuperación MLX.")
def test_real_mlx_sigkill_relay_3_2_3(tmp_path):
    with coordinator(tmp_path / "control", 3) as (api, proc, _):
        reference, expected, prediction = final_result(api, proc, start(api))

    folder = tmp_path / "relay"
    with coordinator(folder, 3) as (api, proc, _):
        run_id = start(api)
        interrupted = wait_for(api, proc, in_round(4))
        proc.kill()  # SIGKILL this child only, no shutdown hook or graceful checkpoint.
        assert proc.wait(timeout=10) == -signal.SIGKILL
        third = interrupted["checkpoint"]
        assert third["round"] == 3

    with coordinator(folder, 2) as (api, proc, initial):
        resume(api, initial, third, run_id)
        running = wait_for(api, proc, in_round(6))
        assert running["history"][:4] == interrupted["history"]
        assert len(running["workers"]) == 2
        api.post("/api/stop", json={}).raise_for_status()
        stopped = wait_for(api, proc, lambda s: s["status"] == "stopped")
        fifth = stopped["checkpoint"]
        assert fifth["round"] == 5
        assert api.post("/api/resume", json={"checkpoint_id": third["id"]}).status_code == 409

    with coordinator(folder, 3) as (api, proc, initial):
        resume(api, initial, fifth, run_id)
        history, actual, tuned = final_result(api, proc, run_id)
        assert history[:6] == stopped["history"]

    # Use identical logical shards even when only two processes are available.
    # Permit FP32 rounding, but not a changed classification or missing round.
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-4)
    for metric in ("loss", "accuracy"):
        np.testing.assert_allclose([item[metric] for item in history],
                                   [item[metric] for item in reference], atol=1e-6, rtol=1e-4)
    assert tuned["label"] == prediction["label"]
    assert tuned["probabilities"] == pytest.approx(prediction["probabilities"], abs=1e-6, rel=1e-4)
    print("MLX 3→2→3 · 8 rondas · aciertos", history[-1]["correct"], "/40 · error máximo LoRA B",
          float(np.max(np.abs(actual - expected))))

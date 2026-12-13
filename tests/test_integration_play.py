"""Opt-in offline product flow on real MLX with three workers sharing one GPU."""
import json
import os

import pytest

from nexo.weights import ROOT
from test_integration_relay import coordinator, in_round, resume, wait_for


def post(api, path, **body):
    response = api.post("/api/" + path, json=body, timeout=120)
    assert response.status_code == 200, response.text
    return response.json()


def check_private(api, task, run):
    state = api.get("/api/state").raise_for_status().json()
    assert state["task_id"] == task and state["candidate_run"] == run
    assert state["available_run"] is None
    assert api.get("/api/adapter").status_code == 404
    query = {"text": "Pagué con tarjeta", "task_id": task}
    assert post(api, "classify", **query)["reason"] == "no_adapter"
    other = dict(query, candidate_run=run, task_id="0" * 32)
    assert api.post("/api/predict", json=other).status_code == 409


@pytest.mark.skipif(os.getenv("NEXO_E2E") != "1", reason="Opt-in de entrenamiento real MLX.")
@pytest.mark.skipif(not (ROOT / "nexo/product/api.py").is_file(), reason="Producto opcional ausente.")
def test_real_mlx_product_play_resume_and_rollback(tmp_path):
    sample = ROOT / "examples/product/sample/support.py"
    original = sample.read_bytes()
    with coordinator(tmp_path, 3) as (api, proc, initial):
        assert initial["capabilities"]["product"]
        call = post(api, "product/scan", kind="sample")["candidates"][0]
        assert call["provider"] == "openai" and call["task"] == "support_classification"
        demo = post(api, "product/tasks/demo")
        assert demo["counts"] == {"train": 160, "eval": 40, "test": 40}
        task = demo["task_id"]
        run = post(api, "start", task_id=task, rounds=8)["run"]
        interrupted = wait_for(api, proc, in_round(4))
        post(api, "stop")
        stopped = wait_for(api, proc, lambda s: s["status"] == "stopped")
        assert stopped["task_id"] == task and stopped["checkpoint"]["round"] == 3
        resume(api, stopped, interrupted["checkpoint"], run)
        done = wait_for(api, proc, lambda s: s["status"] == "completed")
        assert done["run"] == run and done["history"][:4] == stopped["history"]
        assert [h["round"] for h in done["history"]] == list(range(9))
        assert all(h["samples"] == 160 and h["partitions"] == 3 for h in done["history"][1:])
        check_private(api, task, run)
        assert api.post("/api/promote", json={"run": run}).status_code == 409

        report = post(api, "product/evaluate", task_id=task, run=run, engine="fedavg")
        assert report["run"] == run and report["task_id"] == task
        assert report["calibration"]["split"] == "eval" and report["calibration"]["samples"] == 40
        assert report["threshold"] == report["calibration"]["threshold"]
        assert report["split"] == "test" and report["simulated_provider"]
        assert report["passed"] == (not report["reasons"])
        metrics = report["metrics"]
        for name in ("original", "base", "tuned"):
            row = metrics[name]
            assert row["available"] and row["samples"] == 40 and row["provider_charged_usd"] == 0
        tuned = metrics["tuned"]
        assert metrics["original"]["mock_provider_calls"] == 40 and tuned["errors"] == 0
        assert tuned["coverage"] == (40 - tuned["mock_provider_calls"]) / 40
        folder = tmp_path / report["artifact"]
        copy = folder / "support.py"
        assert report["mode"] == "off" and copy.read_bytes() == original
        assert report["diff"] and (folder / "replacement.diff").read_text() == report["diff"]

        shadow = post(api, "product/replacement", mode="shadow", run=run)
        assert shadow["mode"] == "shadow" and copy.read_bytes() != original == sample.read_bytes()
        ticket = "Pagué con tarjeta"
        result = post(api, "product/resolve", text=ticket)
        assert result["route"] == "shadow" and result["label"] == "pagos"
        assert result["run"] == run and result["telemetry"][0]["simulated"]
        candidate = post(api, "classify", text=ticket, task_id=task, candidate_run=run,
                         threshold=report["threshold"])
        assert result["confidence"] == pytest.approx(candidate["confidence"])
        assert result["shadow_label"] == candidate["label"]

        active = {"run": run, "mode": "active", "percent": 100}
        if report["passed"]:
            assert post(api, "product/replacement", **active)["mode"] == "active"
            # Calibration passed, so at least one eval ticket must route locally.
            evaluation = tmp_path / "tasks" / task / "eval.jsonl"
            for line in evaluation.read_text().splitlines():
                local = post(api, "product/resolve", text=json.loads(line)["text"])
                if local["route"] == "local":
                    assert not local["telemetry"] and local["confidence"] >= report["threshold"]
                    break
                assert local["route"] == "fallback" and local["reason"] == "low_confidence"
            else:
                pytest.fail("Ningún ejemplo de calibración se resolvió localmente.")
        else:
            assert api.post("/api/product/replacement", json=active).status_code == 409
            assert api.post("/api/promote", json={"run": run}).status_code == 409
        check_private(api, task, run)
        assert post(api, "product/replacement", mode="off")["mode"] == "off"
        restored = post(api, "product/resolve", text=ticket)
        assert restored["route"] == "original" and restored["label"] == "pagos"
        assert copy.read_bytes() == original == sample.read_bytes()
        check_private(api, task, run)
        print("MLX · aciertos /40", {k: v["correct"] for k, v in metrics.items()},
              "· cobertura local", tuned["coverage"], "· aprobado", report["passed"],
              "· motivos", report["reasons"])

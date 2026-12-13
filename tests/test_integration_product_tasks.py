"""Real task files and HTTP boundaries, with a deterministic stand-in for MLX."""
import base64
from collections import Counter

import numpy as np
import pytest

from nexo import coordinator, weights
from test_coordinator import A, ADMIN, TOKEN, TRAIN, Engine, local, poll, result, wait_for
from test_integration_tasks import EVAL, ID, TEST, publish

OTHER = "b" * 32
QUERY = {"text": "No puedo entrar", "threshold": 0.5}


class ProductEngine(Engine):
    def __init__(self):
        self.holdouts = []

    async def evaluate_rows(self, flat, rows):
        self.holdouts.append(list(rows))
        score = float(flat.mean() / 10)
        return {"accuracy": score, "correct": 0, "total": len(rows), "loss": 1,
                "scores": [{"confidence": score, "correct": False, "tokens": 1} for _ in rows]}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(weights, "WEIGHTS", tmp_path / "model")
    # Only the task publication contract crosses into this test.
    monkeypatch.setattr(coordinator, "optional_api", lambda name: None)


def panel(root, engine=None):
    return local(coordinator.create_app(engine or ProductEngine(), TRAIN, TOKEN, root))


def post(client, path, **body):
    return client.post("/api/" + path, json=body, headers=ADMIN)


def start(client, uid=ID, rounds=1):
    assert poll(client).status_code == 204
    response = post(client, "start", task_id=uid, rounds=rounds)
    assert response.status_code == 200
    assert response.json()["task_id"] == uid
    return wait_for(client, "training")


def train_one(client, uid, value):
    state = start(client, uid)
    job = poll(client).json()
    assert job["run"] == state["run"]
    assert result(client, job, A, value).status_code == 200
    return wait_for(client, "completed")["run"]


def test_v1_multi_batch_validation_promotion_and_restart(tmp_path):
    rows = [{"text": f"Pago #{i}", "label": "pagos"} for i in range(321)]
    validation = EVAL + [{"text": "Mi paquete", "label": "envios"}]
    publish(tmp_path, train=rows, evaluation=validation)
    engine = ProductEngine()
    with panel(tmp_path, engine) as client:
        active = start(client)
        run = active["run"]
        assert active["samples"] == len(rows)
        assert post(client, "promote", run=run).status_code == 409
        seen, jobs = [], set()
        for _ in range(3):
            job = poll(client).json()
            assert 1 <= len(job["rows"]) <= 160
            assert job["round"] == 1 and job["run"] not in jobs
            jobs.add(job["run"])
            seen.extend(job["rows"])
            # Each batch starts at the same adapter, not at a partial update.
            assert base64.b64decode(job["adapter"]) == engine.initial.tobytes()
            assert result(client, job, A, 8).status_code == 200
            assert result(client, job, A, 7).status_code == 409
        assert Counter(r["text"] for r in seen) == Counter(r["text"] for r in rows)
        done = wait_for(client, "completed")
        assert engine.holdouts == [validation, validation]
        assert done["history"][-1]["total"] == len(validation)
        assert done["history"][-1]["partitions"] == 3
        assert done["history"][-1]["samples"] == len(rows)
        assert done["candidate_run"] == run and not done["available"]
        assert post(client, "classify", task_id=ID, **QUERY).json()["route"] == "fallback"
        assert client.get("/api/adapter").status_code == 404
        candidate = post(client, "classify", task_id=ID, candidate_run=run, **QUERY).json()
        assert candidate["route"] == "local" and candidate["confidence"] == pytest.approx(.8)
        assert post(client, "promote", run=OTHER).status_code == 409
        assert post(client, "promote", run=run).json()["available_run"] == run
    with panel(tmp_path) as client:
        restored = wait_for(client, "completed")
        assert restored["history"] == done["history"]
        assert restored["task_id"] == ID and restored["available_run"] == run
        assert post(client, "classify", task_id=ID, **QUERY).json() == candidate
        np.testing.assert_array_equal(np.frombuffer(client.get("/api/adapter").content, "<f4"), [8] * 3)


def test_new_candidate_does_not_replace_previous_approval_or_leak_between_tasks(tmp_path):
    publish(tmp_path)
    publish(tmp_path, OTHER, train=[{"text": "Reembolso", "label": "devoluciones"}],
            evaluation=[{"text": "Cambio", "label": "devoluciones"}])
    with panel(tmp_path) as client:
        primary = train_one(client, ID, 9)
        assert post(client, "promote", run=primary).status_code == 200
        pending = train_one(client, ID, 2)
    with panel(tmp_path) as client:
        restored = wait_for(client, "completed")
        assert restored["candidate_run"] == pending and restored["available_run"] == primary
        assert post(client, "classify", task_id=ID, **QUERY).json()["run"] == primary
        shadow = post(client, "classify", candidate_run=pending, task_id=ID, **QUERY).json()
        assert shadow["run"] == pending and shadow["route"] == "fallback"
        other = train_one(client, OTHER, 7)
        assert post(client, "classify", task_id=OTHER, **QUERY).json()["route"] == "fallback"
        assert post(client, "classify", task_id=ID, **QUERY).status_code == 409
        assert post(client, "predict", task_id=OTHER, candidate_run=pending, text="C").status_code == 409
        assert post(client, "promote", run=pending).status_code == 409
        assert client.get("/api/adapter").status_code == 404
        assert post(client, "promote", run=other).status_code == 200
        new = post(client, "classify", task_id=OTHER, **QUERY).json()
        assert new["run"] == other and new["confidence"] == pytest.approx(.7)
        previous = start(client)
        assert previous["available_run"] == primary and previous["task_id"] == ID
        assert post(client, "stop").status_code == 200


def test_same_length_republication_blocks_resume_and_restoration(tmp_path):
    folder = publish(tmp_path)
    with panel(tmp_path) as client:
        run = start(client, rounds=2)["run"]
        assert result(client, poll(client).json(), A, 6).status_code == 200
        assert wait_for(client, "training")["round"] == 2
        checkpoint = post(client, "stop").json()["checkpoint"]
        assert checkpoint["resumable"] and checkpoint["round"] == 1
    with panel(tmp_path) as client:
        assert wait_for(client, "stopped")["task_id"] == ID
        assert poll(client).status_code == 204
        path = folder / "eval.jsonl"
        size = path.stat().st_size
        publish(tmp_path, evaluation=[dict(EVAL[0], text="Llega Hoy")])
        assert path.stat().st_size == size
        assert post(client, "resume", checkpoint_id=checkpoint["id"]).status_code == 409
        publish(tmp_path)
        assert post(client, "resume", checkpoint_id=checkpoint["id"]).status_code == 200
        resumed = wait_for(client, "training")
        assert resumed["round"] == 2 and resumed["run"] == run
        job = poll(client).json()
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(job["adapter"]), "<f4"), [6] * 3)
        assert result(client, job, A, 8).status_code == 200
        assert [step["round"] for step in wait_for(client, "completed")["history"]] == [0, 1, 2]
        publish(tmp_path, test=[dict(TEST[0], text=TEST[0]["text"].upper())])
        assert post(client, "promote", run=run).status_code == 409
    with panel(tmp_path) as client:
        state = client.get("/api/state").json()
        assert state["candidate_run"] is None and state["checkpoint"] is None
        assert state["available_run"] is None
        assert start(client)["candidate_run"] is None


def test_modified_file_rejected_before_start_and_can_retry(tmp_path):
    folder = publish(tmp_path)
    (folder / "train.jsonl").write_bytes((folder / "train.jsonl").read_bytes().replace(b"Pagos", b"PAGOS"))
    with panel(tmp_path) as client:
        assert poll(client).status_code == 204
        assert post(client, "start", task_id=ID).status_code == 422
        assert client.get("/api/state").json()["status"] == "idle"
        publish(tmp_path)
        assert train_one(client, ID, 9)


def test_promotion_checks_server_verdict_and_candidate_version(tmp_path, monkeypatch):
    from types import SimpleNamespace

    publish(tmp_path)
    verdict = {}

    def install(admin, *, runs):
        @admin.get("/api/product/evaluation")
        async def evaluation():
            assert admin.state.training_lock.locked()
            return verdict

    monkeypatch.setattr(coordinator, "optional_api",
                        {"product": SimpleNamespace(install=install)}.get)
    with panel(tmp_path) as client:
        run = train_one(client, ID, 9)
        expected = dict(passed=True, engine="fedavg", split="test", run=run, task_id=ID)
        for invalid in [dict(passed=False), dict(engine="pipeline"), dict(split="eval"),
                        dict(run=OTHER), dict(task_id=OTHER)]:
            verdict.update({**expected, **invalid})
            assert post(client, "promote", run=run).status_code == 409
            assert client.get("/api/adapter").status_code == 404
        verdict.update(expected)
        assert post(client, "promote", run=run).json()["available_run"] == run

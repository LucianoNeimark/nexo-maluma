import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from nexo.product.api import install
from nexo.product import planner
from nexo.product.planner import Group, Memory


def panel(runs, *, pipeline=False):
    app = FastAPI()
    app.state.log = []
    main = dict(status="idle", mode="local", history=[], samples=160,
                workers=[dict(id="private", name="personal", chip="CPU", status="ready")],
                capabilities=dict(product=True, resume=True, pipeline=pipeline))
    app.state.main = main

    @app.get("/api/state")
    async def state():
        return main

    @app.get("/api/pipeline/state")
    async def split_state():
        return dict(status="idle", stages=[dict(node="X", status="ready")],
                    metrics=dict(parity_passed=True))

    @app.post("/api/start")
    @app.post("/api/pipeline/start")
    async def start(body: dict):
        app.state.log.append(("start", body))
        main.update(body, status="training", run="sensitive-run")
        return main

    @app.post("/api/resume")
    async def resume(body: dict):
        app.state.log.append(("resume", body))
        main.update(status="training")
        return main

    install(app, runs=runs)
    return app


def local(app):
    return TestClient(app, base_url="http://localhost:8455", client=("127.0.0.1", 1234),
                      headers={"X-Nexo": "1"})


def call(client, method, **kwargs):
    return client.post("/api/product/" + method, json=kwargs)


def test_play_rechecks_resources_and_rejects_replay(tmp_path):
    app = panel(tmp_path)
    with local(app) as client:
        assert call(client, "plan").json()["engine"] == "fedavg"
        assert not app.state.log
        assert call(client, "play", task_id="x").status_code == 422
        assert call(client, "play", task_id="0"*32).status_code == 422
        task = call(client, "tasks/demo").json()["task_id"]
        app.state.main["workers"][0]["enabled"] = False
        assert call(client, "play", task_id=task).status_code == 409
        assert not app.state.log
        app.state.main["workers"][0]["enabled"] = True
        assert call(client, "play", task_id=task).json()["plan"]["engine"] == "fedavg"
        assert call(client, "play", task_id=task).status_code == 409
        app.state.main.update(status="completed", round=8, elapsed=19.5)
        assert call(client, "play", task_id=task).status_code == 409
        assert app.state.log == [("start", dict(rounds=8, task_id=task))]
        for _ in range(3):
            estimate = call(client, "plan").json()["options"][0]
            assert estimate["seconds"] == 19.5 and estimate["seen"] == 1
    saved = Memory(tmp_path)
    assert len(saved.rows) == 1
    assert not any(word in saved.path.read_text() for word in [task, "sensitive", "private", "personal"])
    with local(panel(tmp_path)) as client:
        assert call(client, "plan").json()["options"][0]["seconds"] == 19.5


def test_can_select_confirmed_pipeline(tmp_path):
    app = panel(tmp_path, pipeline=True)
    app.state.main["workers"] = []
    with local(app) as client:
        task = call(client, "tasks/demo").json()["task_id"]
        result = call(client, "play", task_id=task, rounds=2).json()
        assert result["plan"]["engine"] == "pipeline"
        assert result["state"]["task_id"] == task


def test_external_training_lock_blocks_both_engines_until_released(tmp_path):
    app = panel(tmp_path, pipeline=True)
    lock = app.state.training_lock = asyncio.Lock()
    with local(app) as client:
        task = call(client, "tasks/demo").json()["task_id"]
        asyncio.run(lock.acquire())
        try:
            result = call(client, "plan").json()
            assert result["engine"] is None
            assert not any(option["eligible"] for option in result["options"])
            assert call(client, "play", task_id=task).status_code == 409
            assert app.state.log == []
        finally:
            lock.release()
        assert call(client, "play", task_id=task).status_code == 200


def test_replay_after_an_intervening_run_does_not_train_twice(tmp_path):
    app = panel(tmp_path)
    with local(app) as client:
        first, second = (call(client, "tasks/demo").json()["task_id"] for _ in range(2))
        for task in (first, second):
            assert call(client, "play", task_id=task).status_code == 200
            app.state.main.update(status="completed", round=8, elapsed=19.5)
        assert call(client, "play", task_id=first).status_code == 409
        assert [body["task_id"] for _, body in app.state.log] == [first, second]


@pytest.mark.parametrize("change", ["none", "stopped", "run", "task_id", "checkpoint", "lock", "offline"])
def test_resume_rechecks_failed_job_after_waiting_for_play(tmp_path, monkeypatch, change):
    async def scenario():
        app = panel(tmp_path)
        app.state.training_lock = asyncio.Lock()
        group = Group(app, tmp_path)
        group.last = dict(engine="fedavg", run="r", task_id="t", retried=False, interrupted=False)
        state = app.state.main
        state.update(status="failed", run="r", task_id="t", checkpoint=dict(id="cp3", resumable=True))
        read = asyncio.Event()
        resumes = []

        async def exchange(client, engine, route="state", body=None):
            if route == "resume":
                resumes.append(body)
                # A second failure after the retry should end monitoring.
                return dict(state, status="training")
            read.set()
            return dict(state)

        monkeypatch.setattr(planner, "exchange", exchange)
        monkeypatch.setattr(planner, "POLL_SECONDS", 0)
        async with group.gate:
            monitor = asyncio.create_task(group.follow(group.last))
            await asyncio.wait_for(read.wait(), 3)
            # The monitor saw the failure but cannot dispatch until the gate opens.
            if change == "lock":
                await app.state.training_lock.acquire()
            elif change in {"run", "task_id"}:
                state[change] = "other"
            elif change == "checkpoint":
                state["checkpoint"] = dict(id="cp4", resumable=True)
            elif change == "offline":
                state["workers"] = []
            elif change == "stopped":
                state["status"] = "stopped"
        await asyncio.wait_for(monitor, 3)
        assert resumes == ([{"checkpoint_id": "cp3"}] if change == "none" else [])
        assert group.last["retried"] is (change == "none")

    asyncio.run(scenario())


def test_malformed_history_never_overwrites_file(tmp_path):
    path = tmp_path / ".nexo-timings.json"
    path.write_text("broken")
    with local(panel(tmp_path)) as client:
        result = call(client, "plan").json()
        assert not result["saved"] and result["engine"] == "fedavg"
        assert path.read_text() == "broken"


def test_rounds_learn_only_from_stable_completed_play(tmp_path, monkeypatch):
    from nexo.product import transitions

    app = panel(tmp_path)
    group = Group(app, tmp_path)
    main = dict(app.state.main, revision="v1", task_id="private-task", rounds=2)
    current = {}
    monkeypatch.setattr(transitions, "profile", lambda *args: "a" * 64)
    monkeypatch.setattr(transitions, "read_checkpoint", lambda *args: current.copy())
    monkeypatch.setattr(planner, "POLL_SECONDS", 0)
    forecasts = []

    async def run(uid, case):
        state = dict(main, run=uid)
        job = dict(engine="fedavg", task_id=main["task_id"], run=uid, retried=False)
        group.last = job
        steps = iter([1, 1, 2])

        async def exchange(*args):
            step = next(steps)
            if step == 2:
                forecasts.append((job.get("dynamics") or {}).get("next"))
            history = [dict(round=0, correct=13, total=40)]
            for i in range(1, step+1):
                attempts = 2 if case == "retry" else 1
                history.append(dict(round=i, samples=160, total=40, correct=15+i,
                                    contributions=[dict(worker="private", attempts=attempts)]))
            current.update(state, round=step, history=history, elapsed=step*3)
            if case == "other":
                current["task_id"] = "other"
            result = dict(state, status="completed" if step == 2 else "training",
                          round=step, checkpoint=dict(round=step, id="mock"))
            if case == "drop":
                result["workers"] = []
            if case == "gap":
                result["checkpoint"]["round"] = 2
            return result

        monkeypatch.setattr(planner, "exchange", exchange)
        await group.follow(job, monitor=transitions.Monitor(tmp_path, state))

    async def scenario():
        for case in ("retry", "other", "drop", "gap"):
            await run(case, case)
            assert not group.traces.rows
        for uid in ("one", "two", "three"):
            await run(uid, "ok")
        assert all(p is None for p in forecasts[:-1])
        assert forecasts[-1]["round"] == 2 and forecasts[-1]["correct"] == 17
        assert group.last["dynamics"] == dict(
            next=None, scored=1, seconds_mae=0, pace_mae=0, correct_mae=0,
            steps=[dict(round=2, before=16, total=40, seen=2, correct=17, seconds=3,
                        actual=17, actual_seconds=3)])
        assert len(planner.RoundMemory(tmp_path).rows) == 3
        raw = group.traces.path.read_text()
        assert all(s not in raw for s in ("private", "personal", "task_id", "one", "three"))

    asyncio.run(scenario())


def test_forecast_is_read_only_and_survives_damaged_history(tmp_path):
    path = tmp_path / ".nexo-dynamics.json"
    path.write_text('[{"run":"invalid"}]')
    app = panel(tmp_path)
    with local(app) as client:
        assert call(client, "forecast").json() == {"run": None, "dynamics": None}
        assert call(client, "plan").json()["engine"] == "fedavg"
        assert not call(client, "plan").json()["saved"]
        assert path.read_text() == '[{"run":"invalid"}]'
        assert app.state.log == []


def test_projection_profile_uses_bound_manifest_without_examples(tmp_path):
    import hashlib
    import json

    from nexo.product.transitions import profile
    from nexo.tasks import _fingerprint

    def key(uid, train="x", validation="y", test="z", change=False):
        task_id = uid * 32
        folder = tmp_path / "tasks" / task_id
        folder.mkdir(parents=True)
        raw = json.dumps(dict(task_id=task_id, sha256={
            "train.jsonl": train, "eval.jsonl": validation, "test.jsonl": test})).encode()
        (folder / "task.json").write_bytes(raw + (b" " if change else b""))
        meta = dict(fingerprint=_fingerprint(hashlib.sha256(raw).hexdigest()), partition_indices=[[0]])
        return profile(tmp_path, meta, dict(task_id=task_id, rounds=3, samples=1, workers=[]))

    reference = key("a")
    assert key("b", test="different") == reference
    assert key("c", validation="different") != reference
    assert key("d", train="different") != reference
    with pytest.raises(ValueError):
        key("e", change=True)

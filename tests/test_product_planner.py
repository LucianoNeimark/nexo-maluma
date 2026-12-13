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

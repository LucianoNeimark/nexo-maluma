import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from nexo.product.api import install
from nexo.product.planner import Memory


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


@pytest.mark.parametrize("status,changed", [("stopped", False), ("failed", True), ("failed", False)])
def test_one_resume_only_for_the_same_failed_job(tmp_path, status, changed):
    app = panel(tmp_path)
    with local(app) as client:
        task = call(client, "tasks/demo").json()["task_id"]
        assert call(client, "play", task_id=task).status_code == 200
        app.state.main.update(status=status, checkpoint=dict(id="cp3", resumable=True))
        if changed:
            app.state.main["run"] = "other"
        time.sleep(.9)
        if status == "failed" and not changed:
            assert app.state.log[-1] == ("resume", {"checkpoint_id": "cp3"})
            app.state.main.update(status=status)
            time.sleep(.9)
            assert len(app.state.log) == 2
        else:
            assert len(app.state.log) == 1


def test_malformed_history_never_overwrites_file(tmp_path):
    path = tmp_path / ".nexo-timings.json"
    path.write_text("broken")
    with local(panel(tmp_path)) as client:
        result = call(client, "plan").json()
        assert not result["saved"] and result["engine"] == "fedavg"
        assert path.read_text() == "broken"

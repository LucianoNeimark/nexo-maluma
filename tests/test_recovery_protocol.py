"""Workers keep their v1 payloads even when their logical partitions move."""
from collections import Counter
import time

import numpy as np
from fastapi.testclient import TestClient

from nexo.coordinator import create_app, worker_app
from nexo.scheduler import Round
from nexo.weights import REVISION
from nexo.worker import NodeCredentials
from test_coordinator import A, B, C, ADMIN, AUTH, Engine, TOKEN, TRAIN, local, poll, result, wait_for


def admin(client, action, **body):
    return client.post("/api/" + action, headers=ADMIN, json=body)


def test_lease_renewal_and_expired_attempts():
    r = Round([[0], [1, 2]], [A, B], C, 0, 3, 10, resumed=False)
    a, b = r.poll(A, 0), r.poll(B, 0)
    assert r.heartbeat(A, a.job, 2)
    assert not r.heartbeat(B, b.job, 3)
    assert r.accept(A, a.job, np.array([1]), 4) == 0
    replacement = r.poll(A, 4)
    assert replacement.index == b.index and replacement.job != b.job
    assert r.accept(B, b.job, np.array([99]), 4) is None
    assert r.accept(A, a.job, np.array([99]), 4) is None
    assert r.accept(A, replacement.job, np.array([4]), 4) == 1
    np.testing.assert_array_equal(r.aggregate(), [3])
    assert r.attempts == [1, 2]
    stale = Round([[0]], [A], C, 0, 3, 10, resumed=False)
    for t in range(0, 10, 3):
        stale.poll(A, t)
    assert stale.idle_deadline == 10


def test_heartbeats_without_results_eventually_free_the_partition():
    work = Round([[0]], [A], C, 0, 3, 10, resumed=False)
    first = work.poll(A, 0)
    for t in range(2, 20, 2):
        assert work.heartbeat(A, first.job, t)
    assert not work.heartbeat(A, first.job, 20)
    second = work.poll(B, 20)
    assert second.index == first.index and second.job != first.job
    for t in range(22, 30, 2):
        assert work.heartbeat(B, second.job, t)
    assert work.idle_deadline == 30


def test_three_to_two_reassign_after_expiry_then_rejoin(tmp_path):
    app = create_app(Engine(), TRAIN, TOKEN, tmp_path, lease_seconds=.15)
    with local(app) as client:
        for uid in (A, B, C):
            assert poll(client, uid).status_code == 204
        run = admin(client, "start", rounds=2).json()["run"]
        wait_for(client, "training")
        first = [poll(client, uid).json() for uid in (A, B, C)]
        for i, uid in enumerate((A, B)):
            assert result(client, first[i], uid, i + 1).is_success
        time.sleep(.17)
        new = poll(client, A).json()
        assert new["run"] != run and new["adapter"] == first[2]["adapter"]
        assert new["rows"] == first[2]["rows"]
        assert result(client, first[2], C, 90).status_code == 409
        assert result(client, new, A, 3).is_success
        state = wait_for(client, "training")
        assert state["round"] == 2
        assert state["history"][1]["attempts"] == 4
        seen = []
        for uid in (A, B, C):
            job = poll(client, uid).json()
            seen.extend(row["text"] for row in job["rows"])
            assert result(client, job, uid, 1).is_success
        assert Counter(seen) == Counter(row["text"] for row in TRAIN)
        state = wait_for(client, "completed")
        assert state["run"] == run and state["history"][-1]["partitions"] == 3
        assert not state["checkpoint"]["resumable"]


def test_stop_resume_old_result_and_bad_checkpoint(tmp_path):
    def app():
        return create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(app()) as client:
        poll(client)
        run = admin(client, "start", rounds=4).json()["run"]
        for r in range(1, 4):
            wait_for(client, "training")
            job = poll(client).json()
            assert job["round"] == r
            assert result(client, job, A, r).is_success
        wait_for(client, "training")
        stale = poll(client).json()
        stopped = admin(client, "stop").json()
        cp = stopped["checkpoint"]
        assert cp["round"] == 3 and cp["resumable"]
        assert not stopped["available"]
        assert admin(client, "resume", checkpoint_id=cp["id"]).is_success
        wait_for(client, "training")
        assert poll(client).json()["run"] != run
        assert result(client, stale, A, 4).status_code == 409
        assert admin(client, "resume", checkpoint_id=cp["id"]).status_code == 409
        admin(client, "stop")
    last = sorted((tmp_path / "checkpoints").glob("*/adapter.safetensors"))[-1]
    last.write_bytes(b"broken")
    with local(app()) as client:
        poll(client)
        restored = client.get("/api/state").json()
        assert restored["checkpoint"]["round"] == 2
        assert admin(client, "resume", checkpoint_id=cp["id"]).status_code == 409
        assert admin(client, "resume", checkpoint_id=restored["checkpoint"]["id"]).is_success
        for r in (3, 4):
            wait_for(client, "training")
            job = poll(client).json()
            assert job["round"] == r and result(client, job, A, r).is_success
        completed = wait_for(client, "completed")
        assert completed["available_run"] == run
        assert admin(client, "resume", checkpoint_id=completed["checkpoint"]["id"]).status_code == 409
    (tmp_path / run / "report.json").write_text('{"history":[]}')
    with local(app()) as client:
        assert wait_for(client, "completed")["available_run"] == run


def test_vpn_credential_binding_heartbeat_and_drain(monkeypatch, tmp_path):
    monkeypatch.setenv("NEXO_REQUIRE_NODE_KEYS", "1")
    registry = NodeCredentials(tmp_path, TOKEN)
    node_id = registry.issue(tmp_path / "key")
    auth = {"Authorization": "Bearer " + (tmp_path / "key").read_text().strip()}
    app = create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(app) as client, TestClient(worker_app(app)) as vpn:
        payload = dict(id=B, name="B", chip="M5", revision=REVISION)
        def remote():
            return vpn.post("/worker/poll", json=payload, headers=auth)
        assert vpn.post("/worker/poll", json=payload, headers=AUTH).status_code == 401
        assert remote().status_code == 204
        assert poll(client, B).status_code == 403
        assert poll(client, A).status_code == 204
        assert admin(client, "start", rounds=1).is_success
        wait_for(client, "training")
        job = remote().json()
        hb = dict(id=B, run=job["run"], round=job["round"])
        assert vpn.post("/worker/heartbeat", json=hb, headers=auth).status_code == 204
        assert client.post("/worker/heartbeat", json=hb, headers=AUTH).status_code == 409
        assert admin(client, "participation", id=B, enabled=False).is_success
        assert remote().status_code == 204
        assert vpn.post("/worker/heartbeat", json=hb, headers=auth).status_code == 409
        assert vpn.post("/api/participation", json={}, headers=auth).status_code == 404
        registry.revoke(node_id)
        assert remote().status_code == 401
        for _ in range(2):
            assert result(client, poll(client).json(), A, 2).is_success
        assert wait_for(client, "completed")["history"][1]["attempts"] == 3


def test_poll_arrival_order_does_not_choose_shards(tmp_path):
    def assigned(folder, order):
        with local(create_app(Engine(), TRAIN, TOKEN, folder)) as client:
            for uid in order:
                assert poll(client, uid).status_code == 204
            assert admin(client, "start", rounds=1).is_success
            wait_for(client, "training")
            return [poll(client, uid).json()["rows"] for uid in (A, B, C)]

    assert assigned(tmp_path / "first", [A, B, C]) == assigned(tmp_path / "second", [C, A, B])

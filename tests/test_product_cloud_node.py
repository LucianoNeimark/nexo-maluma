"""In-memory MLX stand-in and HTTP transport. Never contact a coordinator."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import warnings

import httpx
import numpy as np
import pytest

from nexo.product import cloud_node as node

CODE = "nxw_" + "x" * 41 + "_-"
UID = "b" * 32
LEASE = "a" * 32
TRAIN = [dict(text=f"private-train-{i}", label="pagos") for i in range(160)]
EVAL = [dict(text=f"private-eval-{i}", label="envios") for i in range(40)]
BASE = np.zeros(65536, dtype="<f4")
UPDATED = np.linspace(-.125, .125, 65536, dtype="<f4")
ENCODED = base64.b64encode(UPDATED.tobytes()).decode("ascii")
SCRIPT = Path(node.__file__).parents[2] / "examples/product/Aportar-en-Nexo.command"


def digests():
    return {split: hashlib.sha256(json.dumps(node.read_rows(split), sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            for split in ("train", "eval")}


class Model:
    initial = BASE

    def __init__(self):
        self.jobs = []

    def train(self, adapter, rows, step):
        self.jobs.append((adapter, rows, step))
        return UPDATED.astype(">f4"), .25

    def evaluate(self, adapter, rows):
        self.jobs.append((adapter, rows))
        return dict(loss=.1, correct=37, total=40, scores=["private"])


def assignment(**fields):
    return dict(dict(kind="train", lease=LEASE, round=1, indices=[12, 0, 159], adapter=None), **fields)


def waiting(state="idle", delay=1):
    return dict(job=None, status=state, run=None, wait=delay)


def exercise(handler, *, idle_timeout=300):
    with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False,
                      follow_redirects=True) as client:
        return node.run(client, Model(), TRAIN, EVAL, idle_timeout=idle_timeout)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("NEXO_JOIN_CODE", raising=False)
    monkeypatch.delenv("NEXO_VERIFY_TEAM", raising=False)
    monkeypatch.setattr(node, "Model", Model)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda *args: pytest.fail("External network attempt"))
    monkeypatch.setattr(node, "time", Clock())


class Clock:
    now = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_preflight_pins_corpus_weights_and_adapter(monkeypatch):
    monkeypatch.setattr(node.weights, "ready", lambda: True)
    monkeypatch.setattr(node, "verify_config", lambda: None)
    _, train, evaluation = node._prepare()
    assert (len(train), len(evaluation)) == (160, 40)
    with monkeypatch.context() as invalid:
        invalid.setattr(Model, "initial", np.zeros(3, dtype="<f4"))
        with pytest.raises(node.NodeError):
            node._prepare()
    with monkeypatch.context() as invalid:
        invalid.setattr(node, "read_rows", lambda split: TRAIN if split == "train" else EVAL)
        with pytest.raises(node.NodeError, match="ejemplos"):
            node._prepare()
    monkeypatch.setattr(node.weights, "ready", lambda: False)
    with pytest.raises(node.NodeError, match="modelo"):
        node._prepare()


@pytest.mark.parametrize("validation", [None, "1", "true", "0", "1 "])
def test_one_session_uses_fixed_origin_and_only_aggregate_results(monkeypatch, capsys, validation):
    if validation is not None:
        monkeypatch.setenv("NEXO_VERIFY_TEAM", validation)
    model, log = Model(), []
    monkeypatch.setenv("NEXO_JOIN_CODE", CODE)
    monkeypatch.setattr(node, "_prepare", lambda: (model, TRAIN, EVAL))
    jobs = iter([waiting(), {"job": assignment()},
                 {"job": dict(kind="evaluate", lease=UID, round=1, adapter=ENCODED)},
                 waiting("completed")])

    def handler(request):
        assert str(request.url) == "https://nexo-rondas.vercel.app/api/nexo"
        assert request.method == "POST"
        assert request.headers["authorization"] == "Bearer " + CODE
        assert request.headers.get("x-nexo-validation") == ("1" if validation == "1" else None)
        assert "NEXO_VERIFY_TEAM" not in os.environ
        assert CODE.encode() not in request.content and b"private" not in request.content
        body = json.loads(request.content)
        log.append(body)
        if body["op"] == "poll":
            return httpx.Response(200, json=next(jobs))
        return httpx.Response(200, json={"accepted": True})

    factory = httpx.Client

    def client(**kwargs):
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        assert "NEXO_JOIN_CODE" not in os.environ
        return factory(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(node.httpx, "Client", client)
    assert node.main([]) == "completed"
    uid = log[0]["id"]
    assert re.fullmatch("[0-9a-f]{32}", uid)
    assert [m["op"] for m in log] == ["poll", "poll", "result", "poll", "result", "poll", "leave"]
    expected = digests()
    assert all(m == dict(op="poll", id=uid, revision=node.weights.REVISION, corpus=expected,
                         maxPasses=5, heartbeat=True)
               for m in log if m["op"] == "poll")
    assert log[2] == dict(op="result", id=uid, adapter=ENCODED, lease=LEASE, seconds=0, loss=.25)
    assert log[4] == dict(op="result", id=uid, lease=UID, seconds=0, loss=.1, correct=37)
    assert log[-1] == dict(op="leave", id=uid)
    assert np.array_equal(model.jobs[0][0], BASE)
    assert model.jobs[0][1:] == ([TRAIN[12], TRAIN[0], TRAIN[159]], 1)
    assert np.array_equal(model.jobs[1][0], UPDATED) and model.jobs[1][1] == EVAL
    assert CODE not in capsys.readouterr().out


def test_baseline_evaluation_and_last_round():
    job = dict(kind="evaluate", lease=LEASE, round=0, adapter=None)
    model = Model()
    assert node.compute(model, TRAIN, EVAL, job)["correct"] == 37
    assert np.array_equal(model.jobs[0][0], BASE)
    assert node.compute(model, TRAIN, EVAL, assignment(round=8))["adapter"] == ENCODED


def test_model_revision_and_corpus_checked_before_training_or_evaluation():
    expected = digests()
    for kind in ("train", "evaluate"):
        model = Model()
        job = assignment(kind=kind, indices=[0] if kind == "train" else None)
        for bad in (None, {}, dict(train=expected["train"]), dict(expected, train="0" * 64),
                    dict(expected, eval=expected["eval"].upper()), dict(expected, other="private")):
            with pytest.raises(node.NodeError, match="ejemplos"):
                node.compute(model, TRAIN, EVAL, dict(job, corpus=bad))
        with pytest.raises(node.NodeError, match="modelo"):
            node.compute(model, TRAIN, EVAL, dict(job, revision="old"))
        assert model.jobs == []
        node.compute(model, TRAIN, EVAL, dict(job, corpus=expected, revision=node.weights.REVISION))
        assert len(model.jobs) == 1


def test_model_and_corpus_load_errors_are_actionable_and_redacted(monkeypatch):
    def broken(*args):
        raise ValueError("private")

    monkeypatch.setattr(node.weights, "ready", lambda: True)
    monkeypatch.setattr(node, "verify_config", broken)
    with pytest.raises(node.NodeError, match="tokenizador") as error:
        node._prepare()
    assert "private" not in str(error.value)
    monkeypatch.setattr(node, "verify_config", lambda: None)
    monkeypatch.setattr(node, "read_rows", broken)
    with pytest.raises(node.NodeError, match="ejemplos") as error:
        node._prepare()
    assert "private" not in str(error.value)


@pytest.mark.parametrize("change", [
    {"round": 0}, {"round": 9}, {"round": True}, {"lease": "L" * 32}, {"kind": "predict"},
    {"indices": []}, {"indices": [True]}, {"indices": [1.0]}, {"indices": [-1]},
    {"indices": [160]}, {"indices": [1,1]}, {"indices": ["secret"]},
    {"indices": None}, {"adapter": "bad"}, {"adapter": "*" * len(ENCODED)},
    {"adapter": base64.b64encode(np.full(65536, np.nan, "<f4").tobytes()).decode("ascii")},
    {"kind": "evaluate", "indices": [0]},
], ids=lambda d: next(iter(d)))
def test_invalid_task_never_reaches_model(change):
    model = Model()
    with pytest.raises(node.NodeError):
        node.compute(model, TRAIN, EVAL, assignment(**change))
    assert model.jobs == []


@pytest.mark.parametrize("out", [(BASE, float("inf")), (BASE, -1), (BASE[:2], .2), (BASE * np.nan, .2)])
def test_invalid_updates_are_never_posted(monkeypatch, out):
    monkeypatch.setattr(Model, "train", lambda *args: out)
    with pytest.raises(node.NodeError):
        node.compute(Model(), TRAIN, EVAL, assignment())


def test_reuse_result_after_timeout_and_discard_expired_lease():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(200, json={"job": assignment()})
        if len(calls) == 2:
            raise httpx.ReadTimeout("private")
        if len(calls) == 3:
            return httpx.Response(409)
        return httpx.Response(200, json=waiting("stopped"))

    assert exercise(handler) == "stopped"
    assert calls[1] == calls[2] and calls[1]["op"] == "result"
    assert calls[-1]["op"] == "leave"


def test_lost_receipt_and_duplicate_ack_do_not_repeat_compute(capsys):
    calls = []
    model = Model()

    def handler(req):
        calls.append(json.loads(req.content))
        if len(calls) == 1:
            return httpx.Response(200, json={"job": assignment(corpus=digests())})
        if len(calls) == 2:
            raise httpx.ReadTimeout("private")
        if len(calls) == 3:
            return httpx.Response(200, json={"accepted": True, "duplicate": True})
        return httpx.Response(200, json=waiting("completed"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert node.run(client, model, TRAIN, EVAL) == "completed"
    assert len(model.jobs) == 1 and calls[1] == calls[2]
    assert [item["op"] for item in calls] == ["poll", "result", "result", "poll", "leave"]
    assert "una sola vez" in capsys.readouterr().out


def test_capacity_conflicts_and_idle_polls_are_staggered(monkeypatch):
    polls = []
    monkeypatch.setattr(node.secrets, "randbelow", lambda n: n - 1)

    def handler(req):
        if json.loads(req.content)["op"] == "leave":
            return httpx.Response(204)
        polls.append((node.time.now, req.content))
        if len(polls) <= 2:
            return httpx.Response(409)
        return httpx.Response(200, json=waiting(delay=1.5) if len(polls) == 3 else waiting("completed"))

    assert exercise(handler) == "completed"
    assert [t for t, _ in polls] == pytest.approx([0, 1.1, 3.3, 4.95])
    assert len({body for _, body in polls}) == 1


def test_capacity_retries_bound_by_deadline_and_attempts():
    calls = []

    def handler(req):
        calls.append(json.loads(req.content)["op"])
        return httpx.Response(409)

    assert exercise(handler, idle_timeout=.2) == "timeout"
    assert node.time.now == .2 and calls == ["poll", "leave"]
    calls.clear()
    with pytest.raises(node.NodeError, match="completo"):
        exercise(handler)
    assert calls == ["poll"] * 7 + ["leave"]


def test_incompatible_poll_explains_without_exposing_server_text():
    with pytest.raises(node.NodeError, match="modelo o los ejemplos") as error:
        exercise(lambda req: httpx.Response(422, text="private"))
    assert "private" not in str(error.value)


def test_deadline_and_interrupt_reliably_leave():
    calls = []

    def wait(req):
        calls.append(json.loads(req.content)["op"])
        return httpx.Response(200, json=waiting("evaluating", 6))

    assert exercise(wait, idle_timeout=10) == "timeout"
    assert node.time.now == 10 and calls == ["poll", "poll", "leave"]

    def interrupt(req):
        calls.append(json.loads(req.content)["op"])
        if calls[-1] == "poll":
            raise KeyboardInterrupt
        return httpx.Response(204)

    with pytest.raises(KeyboardInterrupt):
        exercise(interrupt)
    assert calls[-2:] == ["poll", "leave"]


@pytest.mark.parametrize("status", [302, 307, 401, 403, 409, 422])
def test_reject_redirects_and_errors_without_displaying_secrets(status, capsys):
    def handler(req):
        assert str(req.url) == node.ENDPOINT
        return httpx.Response(status, headers={"Location":"https://elsewhere.example"}, text="private")

    with pytest.raises(node.NodeError) as error:
        exercise(handler)
    assert "private" not in str(error.value) + capsys.readouterr().out


@pytest.mark.parametrize("code", ["", "nxw_"+"x"*42, "nxw_"+"x"*44, "nxw_"+"x"*42+"/", "nexo-vpn"])
def test_wrong_credential_rejected_before_prepare(monkeypatch, code):
    monkeypatch.setenv("NEXO_JOIN_CODE", code)
    monkeypatch.setattr(node, "_prepare", lambda: pytest.fail("invalid credential"))
    with pytest.raises(node.NodeError):
        node.main([])


def test_getpass_must_be_hidden(monkeypatch):
    monkeypatch.setattr(node.getpass, "getpass", lambda prompt: CODE)
    assert node._invitation() == CODE

    def insecure(prompt):
        warnings.warn("echo enabled", node.getpass.GetPassWarning)
        return CODE

    monkeypatch.setattr(node.getpass, "getpass", insecure)
    with pytest.raises(node.NodeError):
        node._invitation()


def test_launcher_uses_checkout_python_and_never_accepts_credentials_as_arguments():
    subprocess.run(["/bin/bash", "-n", SCRIPT], check=True)
    text = SCRIPT.read_text()
    assert "exec .venv/bin/python -B -u -m nexo.product.cloud_node" in text
    assert "NEXO_JOIN_CODE" not in text and '"$@"' not in text
    assert os.access(SCRIPT, os.X_OK)


@pytest.mark.parametrize(("passes", "size"), [(5, 8), (2, 8), (2, 16), (2, 24)])
def test_local_passes_reuse_cached_batches_once(passes, size):
    class Cached:
        def training_order(self, rows):
            assert rows == TRAIN[:size]
            return rows

        def batches(self, rows):
            self.inputs = [object() for _ in range(0, len(rows), 8)]
            return self.inputs

        def train_batches(self, adapter, batches, step):
            assert np.array_equal(adapter, BASE)
            assert batches == self.inputs * passes
            return UPDATED, .25

    job = assignment(indices=list(range(size)), revision=node.weights.REVISION, corpus=digests(), passes=passes)
    result = node.compute(Cached(), TRAIN, EVAL, job)
    assert result["adapter"] == ENCODED and result["passes"] == passes


@pytest.mark.parametrize(("passes", "size"), [(True, 8), (0, 8), (2, 1), (2, 32), (5, 16), (10, 8)])
def test_invalid_passes_are_refused_before_loading_batches(passes, size):
    with pytest.raises(node.NodeError):
        node.compute(Model(), TRAIN, EVAL, assignment(indices=list(range(size)), passes=passes,
                     revision=node.weights.REVISION, corpus=digests()))


@pytest.fixture
def pulse_clock(monkeypatch):
    """Release each tick explicitly, with a real thread but no multi-second sleeps."""
    tick = threading.Semaphore(0)
    events, periods = [], []

    class ManualEvent(threading.Event):
        def __init__(self):
            super().__init__()
            events.append(self)

        def wait(self, timeout=None):
            if threading.current_thread().name != "nexo-cloud-heartbeat":
                return super().wait(timeout)
            if not tick.acquire(timeout=2) or self.is_set():
                return True
            periods.append(timeout)
            node.time.sleep(timeout)
            return False

        def set(self):
            super().set()
            tick.release()

    monkeypatch.setattr(node, "Event", ManualEvent)
    yield tick.release, events, periods
    assert not any(t.name == "nexo-cloud-heartbeat" for t in threading.enumerate())


def test_heartbeat_during_compute_and_upload_survives_missed_pulses(monkeypatch, pulse_clock):
    tick, events, periods = pulse_clock
    done = threading.Semaphore(0)
    heartbeats, results = [], []
    jobs = iter([{"job": assignment(pulse=4)}, waiting("completed")])

    def train(*args):
        for _ in range(4):
            tick()
            assert done.acquire(timeout=2)
        return UPDATED, .25

    def handler(req):
        body = json.loads(req.content)
        if body["op"] == "poll":
            assert body["heartbeat"] is True
            return httpx.Response(200, json=next(jobs))
        if body["op"] == "heartbeat":
            heartbeats.append((body, str(req.url), req.extensions["timeout"]["read"]))
            done.release()
            if len(heartbeats) == 1:
                raise httpx.ReadTimeout("temporary")
            if len(heartbeats) == 2:
                return httpx.Response(503)
            if len(heartbeats) == 3:
                return httpx.Response(200, json={"accepted": False})
        if body["op"] == "result":
            tick()
            assert done.acquire(timeout=2)
            results.append(body)
        if body["op"] == "leave":
            assert events[0].is_set()
        return httpx.Response(200, json={"accepted": True})

    monkeypatch.setattr(Model, "train", train)
    assert exercise(handler) == "completed"
    assert len(results) == 1 and results[0]["adapter"] == ENCODED
    beat = {"op":"heartbeat", "id":results[0]["id"], "lease":LEASE}
    assert heartbeats == [(beat, node.ENDPOINT, 2)] * 5
    assert periods == [4] * 5


@pytest.mark.parametrize("during_upload", [False, True])
def test_heartbeat_conflict_prevents_stale_result_and_retries(monkeypatch, pulse_clock, during_upload):
    tick, events, _ = pulse_clock
    jobs = iter([{"job": dict(kind="evaluate", round=0, lease=UID, adapter=None, pulse=3)},
                 waiting("stopped")])
    operations = []

    def expire():
        tick()
        assert events[1].wait(2)

    def evaluate(*args):
        if not during_upload:
            expire()
        return dict(correct=27, total=40, loss=.4)

    def handler(req):
        body = json.loads(req.content)
        operations.append(body["op"])
        if body["op"] == "poll":
            return httpx.Response(200, json=next(jobs))
        if body["op"] == "heartbeat":
            assert body["lease"] == UID
            return httpx.Response(409)
        if body["op"] == "result":
            expire()
            raise httpx.ReadTimeout("late reply")
        return httpx.Response(204)

    monkeypatch.setattr(Model, "evaluate", evaluate)
    assert exercise(handler) == "stopped"
    assert operations == ["poll"] + (["result"] if during_upload else []) + ["heartbeat", "poll", "leave"]


def test_accepted_heartbeats_do_not_extend_two_minute_cap(monkeypatch, pulse_clock):
    tick, events, periods = pulse_clock
    sent = threading.Semaphore(0)
    jobs = iter([{"job": assignment(pulse=15)}, waiting("completed")])
    at = []

    def train(*args):
        for _ in range(7):
            tick()
            assert sent.acquire(timeout=2)
        node.time.sleep(15)
        return UPDATED, .25

    def handler(req):
        body = json.loads(req.content)
        if body["op"] == "poll":
            return httpx.Response(200, json=next(jobs))
        if body["op"] == "heartbeat":
            at.append(node.time.monotonic())
            sent.release()
        assert body["op"] != "result"
        return httpx.Response(200, json={"accepted": True})

    monkeypatch.setattr(Model, "train", train)
    assert exercise(handler) == "completed"
    assert at == list(range(15, 120, 15))
    assert periods == [15] * 7 and events[0].is_set()


@pytest.mark.parametrize("pulse", [True, 2, 16, 4.0, "4", None])
def test_invalid_pulse_never_starts_thread(pulse, pulse_clock):
    def handler(req):
        if json.loads(req.content)["op"] == "leave":
            return httpx.Response(204)
        return httpx.Response(200, json={"job": assignment(pulse=pulse)})

    with pytest.raises(node.NodeError, match="reserva"):
        exercise(handler)
    assert not pulse_clock[1]


def test_interrupt_joins_heartbeat_before_leave(monkeypatch, pulse_clock):
    _, events, _ = pulse_clock
    operations = []

    def interrupt(*args):
        raise KeyboardInterrupt

    def handler(req):
        operations.append(json.loads(req.content)["op"])
        if operations[-1] == "leave":
            assert events[0].is_set()
            assert not any(t.name == "nexo-cloud-heartbeat" for t in threading.enumerate())
        return httpx.Response(200, json={"job": assignment(pulse=4)})

    monkeypatch.setattr(Model, "train", interrupt)
    with pytest.raises(KeyboardInterrupt):
        exercise(handler)
    assert operations == ["poll", "leave"]


def test_verified_five_pass_job_renews_and_retries_the_same_receipt(monkeypatch, pulse_clock):
    tick, events, periods = pulse_clock
    pulse_seen = threading.Event()
    uploads = []
    job = assignment(indices=list(range(8)), revision=node.weights.REVISION, corpus=digests(),
                     passes=5, pulse=4)
    jobs = iter([{"job": job}, waiting("completed")])

    def simulate_backoff(seconds):
        assert 1 <= seconds <= 1.1
        node.time.sleep(seconds)
        return False

    class Cached(Model):
        def training_order(self, rows):
            return rows

        def batches(self, rows):
            assert rows == TRAIN[:8]
            return [object()]

        def train_batches(self, adapter, batches, step):
            self.jobs.append(step)
            assert len(batches) == 5 and all(b is batches[0] for b in batches)
            tick()
            assert pulse_seen.wait(2)
            monkeypatch.setattr(events[1], "wait", simulate_backoff)
            return UPDATED, .25

    def handler(req):
        body = json.loads(req.content)
        if body["op"] == "poll":
            assert body["heartbeat"] is True and body["maxPasses"] == 5 and body["corpus"] == job["corpus"]
            return httpx.Response(200, json=next(jobs))
        if body["op"] == "heartbeat":
            assert body == {"op": "heartbeat", "id": body["id"], "lease": LEASE}
            pulse_seen.set()
            return httpx.Response(200, json={"accepted": True})
        if body["op"] == "result":
            uploads.append(body)
            if len(uploads) == 1:
                raise httpx.ReadTimeout("lost receipt")
            return httpx.Response(200, json={"accepted": True, "duplicate": True})
        assert body["op"] == "leave"
        return httpx.Response(204)

    model = Cached()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert node.run(client, model, TRAIN, EVAL) == "completed"
    assert model.jobs == [1] and periods == [4]
    assert len(uploads) == 2 and uploads[0] == uploads[1]
    assert uploads[0]["passes"] == 5 and uploads[0]["seconds"] == 4

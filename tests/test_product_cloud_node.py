"""In-memory MLX stand-in and HTTP transport. Never contact a coordinator."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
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


def test_one_session_uses_fixed_origin_and_only_aggregate_results(monkeypatch, capsys):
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
    assert all(m == dict(op="poll", id=uid, revision=node.weights.REVISION)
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

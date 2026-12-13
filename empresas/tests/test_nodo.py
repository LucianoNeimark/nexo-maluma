"""Offline worker tests. The model and coordinator are doubles."""
import argparse
import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

import nodo
import red


def task(mode="federated", slot=0):
    return red.job({"id": "a" * 32, "mode": mode, "round": 1}, slot, np.zeros(red.SIZE))


def model():
    return Mock(train=Mock(return_value=(np.full(red.SIZE, 0.125), 1.2)))


def test_modes():
    for mode in red.NAMES:
        worker = model()
        job = task(mode, 2)
        result = nodo.train(worker, job, 2, mode)
        assert set(result) == {"id", "round", "slot", "adapter", "samples"}
        assert result["slot"] == 2 and result["samples"] == red.SHARDS[2]
        assert np.all(red.decode(result["adapter"]) == 0.125)
        assert worker.train.call_args.args[1] == red.shard(2)
    job = task("private")
    job["rows"] = [{"text": "Una muestra local", "label": "pagos"}]
    assert nodo.train(model(), job, 0, "private")["samples"] == 1


def test_reject_jobs_before_training():
    worker = model()
    job = task("community")
    for override in ({"slot": 1}, {"slot": False}, {"mode": "private"}, {"id": "bad"},
                     {"round": True}, {"round": 13}, {"digest": red.DIGESTS[1]},
                     {"rows": red.shard(0)}, {"adapter": "bad"},
                     {"adapter": red.encode(np.full(red.SIZE, np.nan))}):
        with pytest.raises(ValueError):
            nodo.train(worker, {**job, **override}, 0, "community")
    with pytest.raises(ValueError):
        nodo.train(worker, job, 0, "community", local=red.shard(1))
    with pytest.raises(ValueError):
        nodo.train(worker, {**task(), "rows": []}, 0, "federated")
    worker.train.assert_not_called()


def test_local_data(tmp_path):
    data = tmp_path / "examples.jsonl"
    row = {"text": "ejemplo confidencial", "label": "envios"}
    data.write_text(json.dumps(row))
    for mode in ("community", "private"):
        with pytest.raises(ValueError):
            nodo.local_data(data, mode)
    loaded = nodo.local_data(data, "federated")
    worker = model()
    result = nodo.train(worker, task(), 0, "federated", loaded)
    assert worker.train.call_args.args[1] == [row]
    assert result["samples"] == 1 and row["text"] not in json.dumps(result)
    for bad in ([], [row] * 161, [dict(row, text="")], [dict(row, label="otro")],
                [dict(row, text="a" * 301)], [dict(row, extra=1)]):
        data.write_text("\n".join(map(json.dumps, bad)))
        with pytest.raises(ValueError) as err:
            nodo.local_data(data, "federated")
        assert row["text"] not in str(err.value)


def test_retries_do_not_retrain(monkeypatch):
    monkeypatch.setattr(nodo.time, "sleep", lambda _: None)
    worker = model()
    replies = iter([410, 204, 200, 503, None, 409, 410])
    submissions = []

    def handle(request):
        status = next(replies)
        assert request.method == "POST"
        if request.url.path == "/worker/result":
            submissions.append(request.content)
        else:
            assert request.url.path == "/worker/poll" and json.loads(request.content) == {
                "slot":0, "mode":"federated", "local_data":False}
        if status is None:
            raise httpx.ReadTimeout("test")
        if status == 200:
            return httpx.Response(status, json=task())
        return httpx.Response(status)

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)) as client:
        nodo.run(client, worker, 0, "federated", once=True)
    assert len(submissions) == 3 and len(set(submissions)) == 1
    worker.train.assert_called_once()


def test_private_url(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    if not (root / "nexo/worker.py").is_file():
        root = root / "Nexo Nodo.app/Contents/Resources/project"
    monkeypatch.syspath_prepend(str(root))
    for ip in ["127.0.0.1", "10.2.3.4", "100.90.0.1", "172.16.5.9", "192.168.0.2"]:
        url = f"http://{ip}:8791"
        assert nodo.private_url(url) == url
    for url in ("http://localhost", "http://1.2.3.4", "http://127.0.0.1/private",
                "http://[::1]", "https://foo@10.0.0.2", "http://10.0.0.1?token=bad"):
        with pytest.raises((argparse.ArgumentTypeError, ValueError)):
            nodo.private_url(url)


def test_cli_uses_only_its_token(monkeypatch):
    url = "http://127.0.0.1:8791"
    monkeypatch.setenv("NEXO_NODE_TOKEN", "a" * 35)
    monkeypatch.setattr(sys, "argv", ["nodo.py", "--url", url, "--slot", "2",
                                    "--mode", "community", "--once"])
    monkeypatch.setitem(sys.modules, "motor", SimpleNamespace(prepare=lambda: None))
    monkeypatch.setitem(sys.modules, "nexo.model", SimpleNamespace(Model=model))
    monkeypatch.setattr(nodo, "private_url", lambda value: value)
    connect, run = Mock(), Mock()
    connect.return_value = httpx.Client(trust_env=False)
    monkeypatch.setattr(nodo.httpx, "Client", connect)
    monkeypatch.setattr(nodo, "run", run)
    nodo.main()
    assert "NEXO_NODE_TOKEN" not in os.environ
    assert connect.call_args.kwargs == {
        "base_url": url, "trust_env": False, "follow_redirects": False, "timeout": 10,
        "headers": {"Authorization": "Bearer " + "a" * 35, "Accept-Encoding": "identity"},
    }
    assert run.call_args.args[2:] == (1, "community")
    assert run.call_args.kwargs == {"local": None, "once": True}

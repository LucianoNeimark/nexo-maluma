import argparse
import base64
import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from nexo import worker


@pytest.mark.parametrize("url", [
    "https://127.0.0.1:8000", "http://[::1]", "http://[fd7a::1]:80",
    "http://100.110.112.112:8766", "http://172.27.4.2", "http://192.168.0.1",
])
def test_local_or_vpn_literal_only(url):
    assert worker.coordinator_url(url).startswith("http")


@pytest.mark.parametrize("url", [
    "http://example.org", "http://100.128.5.8", "http://8.8.8.8",
    "http://user@127.0.0.1", "http://127.0.0.1:80/?bad=1",
    "https://127.0.0.1/path", "file:///etc/hosts", "http://0.0.0.0",
    "http://169.254.169.254", "http://[2001:4860:4860::8888]",
])
def test_reject_non_vpn_or_ambiguous_url(url):
    with pytest.raises(argparse.ArgumentTypeError):
        worker.coordinator_url(url)


def encode(numbers):
    return base64.b64encode(np.array(numbers, dtype="<f4").tobytes()).decode()


JOB = {
    "run": "a" * 32, "round": 2, "adapter": encode([1, 2]),
    "rows": [{"text": "¿Dónde está mi pedido?", "label": "envios"}],
}


@pytest.mark.parametrize("invalid", [
    {"rows": []}, {"rows": JOB["rows"] * 161}, {"round": True}, {"round": 0},
    {"rows": [{"text": "a" * 301, "label": "cuenta"}]},
    {"rows": [{"text": "hola", "label": "desconocido"}]},
    {"adapter": "##"}, {"adapter": encode([1])}, {"adapter": encode([1, np.nan])},
])
def test_invalid_job_never_trains(invalid):
    model = Mock(initial=np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError):
        worker.train(model, json.dumps(JOB | invalid).encode(), "b" * 32)
    model.train.assert_not_called()


@pytest.mark.parametrize("weights,loss", [
    ([1], 0.25), ([1, np.inf], 0.25), ([1, 2], float("nan")), ([1, 2], -1),
])
def test_invalid_update_never_sent(weights, loss):
    model = Mock(initial=np.zeros(2, dtype=np.float32))
    model.train.return_value = weights, loss
    with pytest.raises(ValueError):
        worker.train(model, json.dumps(JOB).encode(), "b" * 32)


@pytest.mark.parametrize("result_status", [200, 409])
def test_worker_flow_and_network_recovery(monkeypatch, result_status):
    sleeps = []
    monkeypatch.setattr(worker.time, "sleep", sleeps.append)
    monkeypatch.setattr(worker, "chip_name", lambda: "Apple M5")
    model = Mock(initial=np.zeros(2, dtype=np.float32))
    model.train.return_value = np.array([3.0, 4.0]), 0.5
    requests = []

    def handle(request):
        requests.append((request.url.path, json.loads(request.content)))
        match len(requests):
            case 1:
                return httpx.Response(204)
            case 2:
                return httpx.Response(200, json=JOB)
            case 3:
                raise httpx.ReadTimeout("timeout")
            case 4:
                return httpx.Response(503)
            case 5:
                return httpx.Response(result_status, json={"ok": True})
            case _:
                return httpx.Response(307, headers={"Location": "https://example.org"})

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ValueError, match="307"):
            worker.run(model, client, "Nodo-01")

    path, meta = requests[0]
    assert path == "/worker/poll" and re.fullmatch("[a-f0-9]{32}", meta["id"])
    assert meta["chip"] == "Apple M5" and meta["revision"] == worker.REVISION
    assert requests[0] == requests[1] == requests[5]
    assert sleeps == [0.65, 0.65, 1.3]
    assert requests[2] == requests[3] == requests[4]
    path, update = requests[2]
    assert path == "/worker/result" and update["seconds"] >= 0
    assert update["id"] == meta["id"] and update["run"] == JOB["run"]
    assert update["adapter"] == encode([3, 4]) and update["loss"] == 0.5
    assert model.train.call_count == 1
    weights, rows, round_no = model.train.call_args.args
    np.testing.assert_array_equal(weights, [1, 2])
    assert rows == JOB["rows"] and round_no == update["round"] == 2


def test_cli_auth_and_transport_settings(monkeypatch, capsys):
    monkeypatch.setenv("NEXO_TOKEN", "local-private-test-secret")
    monkeypatch.setattr(sys, "argv", ["worker", "--name", "Nodo-02"])
    model = object()
    monkeypatch.setitem(sys.modules, "nexo.model", SimpleNamespace(Model=lambda: model))
    client = Mock(wraps=httpx.Client)
    monkeypatch.setattr(worker.httpx, "Client", client)
    entry = Mock()
    monkeypatch.setattr(worker, "run", entry)
    worker.main()
    options = client.call_args.kwargs
    assert options["base_url"] == "http://127.0.0.1:8765"
    assert not options["trust_env"] and not options["follow_redirects"]
    assert options["headers"]["Authorization"] == "Bearer local-private-test-secret"
    assert entry.call_args.args[0] is model and entry.call_args.args[2] == "Nodo-02"
    assert "local-private-test-secret" not in str(capsys.readouterr())

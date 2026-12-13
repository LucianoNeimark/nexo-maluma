"""Exercise the draft RPC with an in-memory transport and a NumPy stage."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from nexo.drafts import worker
from nexo.pipeline.transport import MIME, identity, pack, unpack
from scripts import split_worker

TOKEN = "x" * 24
URL = "http://127.0.0.1:8766"
META = dict(run="a" * 32, attempt="b" * 32, step=0, stage=0,
            op="draft_forward", revision=worker.REVISION)
IDS = np.array([[0, 151935]], np.int32)


@pytest.fixture(autouse=True)
def stage(monkeypatch):
    def forward(x):
        return np.ones((1, x.shape[1], 2560), np.float32)

    factory = Mock(return_value=Mock(side_effect=forward))
    mx = SimpleNamespace(get_peak_memory=lambda: np.int64(1234), set_memory_limit=lambda _: None,
                         get_memory_limit=lambda: 1 << 31)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "nexo.drafts.shard", SimpleNamespace(FrozenStage=factory))
    return factory


@pytest.mark.parametrize("index", [0, 1])
def test_validated_forward_uses_cached_stage(index, stage):
    handler = worker.Handler(index)
    stage.assert_not_called()
    for step, length in [(0, 1), (1, 2), (2047, 2048)]:
        ids = np.resize(IDS, (1, length))
        x = ids if index == 0 else np.zeros((1, length, 2560), np.float32)
        info, arrays = handler.execute(dict(META, stage=index, step=step), {"x": x})
        assert info == dict(stage=index, revision=worker.REVISION, pid=os.getpid(), peak_bytes=1234)
        assert type(info["peak_bytes"]) is int
        assert arrays.keys() == {"x"} and arrays["x"].shape == (1, length, 2560)
        assert arrays["x"].dtype == np.float32 and np.all(arrays["x"] == 1)
        assert stage.return_value.call_args.args[0] is x
    stage.assert_called_once_with(worker.WEIGHTS, index)


@pytest.mark.parametrize("index", [-1, 2, 0.0, True, None, "1"])
def test_invalid_local_stage(index):
    with pytest.raises(ValueError):
        worker.Handler(index)


@pytest.mark.parametrize("update", [
    {"op": "forward"}, {"op": "backward"}, {"op": "load"}, {"weights": "other"},
    {"revision": "wrong"}, {"stage": 1}, {"stage": False}, {"step": True},
    {"step": -1}, {"step": 2048}, {"step": 1.0}, {"attempt": "short"}, {"run": None},
])
def test_only_pinned_forward_allowed(stage, update):
    with pytest.raises(ValueError):
        worker.Handler(0).execute({**META, **update}, {"x": IDS})
    stage.assert_not_called()


@pytest.mark.parametrize("key", list(META))
def test_missing_metadata(stage, key):
    meta = META.copy()
    del meta[key]
    with pytest.raises(ValueError):
        worker.Handler(0).execute(meta, {"x": IDS})
    stage.assert_not_called()


@pytest.mark.parametrize("index,arrays", [
    (0, None), (0, {}), (0, {"x": IDS, "y": IDS}), (0, {"x": [[1]]}),
    (0, {"x": IDS[0]}), (0, {"x": IDS.T}), (0, {"x": IDS[:, :, None]}),
    (0, {"x": IDS.astype(np.int64)}), (0, {"x": IDS.astype(np.float32)}),
    (0, {"x": np.array([[-1]], np.int32)}), (0, {"x": np.array([[151936]], np.int32)}),
    (0, {"x": np.zeros((1, 0), np.int32)}), (0, {"x": np.zeros((1, 2049), np.int32)}),
    (1, {"x": IDS}), (1, {"x": np.zeros((1, 1, 2560), np.float16)}),
    (1, {"x": np.zeros((1, 1, 2559), np.float32)}),
    (1, {"x": np.zeros((2, 1, 2560), np.float32)}),
    (1, {"x": np.full((1, 2, 2560), np.nan, np.float32)}),
    (1, {"x": np.full((1, 2, 2560), np.inf, np.float32)}),
])
def test_frame_rejected_before_model_load(index, arrays, stage):
    with pytest.raises(ValueError):
        worker.Handler(index).execute(dict(META, stage=index), arrays)
    stage.assert_not_called()


@pytest.mark.parametrize("bad", [
    None, IDS, np.ones((1, 1, 2560), np.float32), np.ones((1, 2, 2560), np.float64),
    np.full((1, 2, 2560), -np.inf, np.float32), np.full((1, 2, 2560), np.nan, np.float32),
])
def test_invalid_stage_output_never_sent(stage, bad):
    stage.return_value = lambda x: bad
    with pytest.raises(ValueError):
        worker.Handler(0).execute(META, {"x": IDS})


@pytest.mark.parametrize("index,url", [
    (0, URL), (1, URL + "/"), (1, "https://[::1]:8766/"), (0, "http://100.64.1.2:8766"),
])
def test_cli_worker_exchange_uses_dedicated_hub(index, url, monkeypatch, capsys):
    client = httpx.Client
    calls = []
    command = dict(META, stage=index)
    x = IDS if index == 0 else np.zeros((1, 2, 2560), np.float32)
    rpc = "c" * 32

    def exchange(request):
        assert request.method == "POST" and request.url.path == "/drafts/pipeline/v1"
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert request.headers["Content-Type"] == MIME
        assert request.headers["Accept-Encoding"] == "identity"
        peer, tensors = unpack(request.content)
        assert peer["name"] == f"draft-{index}"
        calls.append(peer["kind"])
        if calls == ["poll"]:
            data = pack({"input": command, "id": rpc}, {"x": x})
            return httpx.Response(200, headers={"Content-Type": MIME}, content=data)
        if peer["kind"] == "result":
            assert peer["key"] == {**identity(command), "id": rpc}
            assert peer["output"]["stage"] == index
            assert tensors["x"].shape == (1, 2, 2560)
            assert np.all(tensors["x"] == 1)
        if peer["kind"] == "poll":
            return httpx.Response(401)
        return httpx.Response(204)

    def offline(**kwargs):
        assert kwargs["timeout"] == 60
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        result = client(transport=httpx.MockTransport(exchange), **kwargs)
        request = result.build_request("POST", "/pipeline/v1")
        assert str(request.url) == url.rstrip("/") + "/drafts/pipeline/v1"
        return result

    monkeypatch.setattr(worker.httpx, "Client", offline)
    monkeypatch.setattr(split_worker, "machine_id", lambda: "d" * 32)
    monkeypatch.setattr(worker.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    password = Mock(return_value=TOKEN)
    monkeypatch.setattr(worker.getpass, "getpass", password)
    monkeypatch.setenv("NEXO_TOKEN", TOKEN if index == 0 else "")
    with pytest.raises(ConnectionError, match="401"):
        worker.main(["--url", url, "--stage", str(index)])
    assert password.call_count == index
    assert "NEXO_TOKEN" not in os.environ
    assert calls == ["poll", "result", "poll", "leave"]
    assert TOKEN not in "".join(capsys.readouterr())


@pytest.mark.parametrize("url,index,token", [
    ("https://example.org", "0", TOKEN), (URL + "/extra", "0", TOKEN),
    (URL, "2", TOKEN), (URL, "1", "x" * 23), (URL, "0", TOKEN + " "),
    (URL, "0", TOKEN + "ñ"), (URL, "1", TOKEN + "\n"), (URL, "0", ""),
])
def test_cli_rejects_invalid_configuration_before_network(url, index, token, monkeypatch, capsys):
    client = Mock(side_effect=AssertionError("Unexpected connection"))
    monkeypatch.setattr(worker.httpx, "Client", client)
    monkeypatch.setattr(worker.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setenv("NEXO_TOKEN", token)
    with pytest.raises(SystemExit) as error:
        worker.main(["--url", url, "--stage", index])
    assert error.value.code == 2
    client.assert_not_called()
    if token:
        assert token not in "".join(capsys.readouterr())

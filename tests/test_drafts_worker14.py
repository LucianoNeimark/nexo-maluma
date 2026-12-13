"""Qwen 14B worker contract, without model files, a GPU or a network."""
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import httpx
import numpy as np
import pytest

from nexo.drafts import worker14 as worker
from nexo.drafts.weights import REVISION as SMALL_REVISION
from nexo.pipeline.large import QWEN14
from nexo.pipeline.transport import MIME, identity, pack, unpack
from scripts import split_worker

MIB = 1 << 20
SIZES = [11_466_805_248, 8_808_595_456]
TOKEN = "t" * 24
URL = "http://100.64.1.2:8766"
META = dict(run="a" * 32, attempt="b" * 32, step=0, stage=0,
            op="draft_forward", revision=QWEN14["revision"])
IDS = np.array([[0, 152063]], np.int32)


@pytest.fixture(autouse=True)
def device(monkeypatch):
    mx = SimpleNamespace(
        device_info=Mock(return_value=dict(memory_size=24 << 30, max_recommended_working_set_size=18 << 30)),
        get_memory_limit=Mock(return_value=27 << 30), set_memory_limit=Mock(), set_cache_limit=Mock(),
        get_peak_memory=Mock(return_value=np.int64(11 << 30)),
    )
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(worker.shard14, "stage_bytes", Mock(side_effect=lambda _, i: SIZES[i]))
    monkeypatch.setattr(worker.shard14, "verify_stage", Mock())
    forward = Mock(side_effect=lambda x: np.ones((1, x.shape[1], 5120), np.float32))
    monkeypatch.setattr(worker.shard14, "FrozenStage", Mock(return_value=forward))
    monkeypatch.setattr(worker, "os", SimpleNamespace(environ={"NEXO_TOKEN": TOKEN}, getpid=os.getpid))
    return mx


@pytest.mark.parametrize("index,minimum", [(0, 11960), (1, 9425)])
def test_check_verifies_files_and_budget_offline(index, minimum, device, monkeypatch, capsys):
    monkeypatch.setattr(worker.httpx, "Client", Mock(side_effect=AssertionError))
    monkeypatch.setattr(worker.getpass, "getpass", Mock(side_effect=AssertionError))
    worker.os.environ.clear()
    args = ["--stage", str(index), "--check", "--budget-mib"]
    with pytest.raises(SystemExit):
        worker.main([*args, str(minimum - 1)])
    assert f"{minimum} MiB" in capsys.readouterr().err
    worker.shard14.verify_stage.assert_not_called()
    worker.main([*args, str(minimum)])
    assert json.loads(capsys.readouterr().out) == dict(
        revision=QWEN14["revision"], stage=index, budget_bytes=minimum * MIB,
        weights_bytes=SIZES[index], required_bytes=SIZES[index] + (1 << 30), reserve_bytes=1 << 30,
        physical_bytes=24 << 30, recommended_bytes=18 << 30)
    worker.shard14.verify_stage.assert_called_once_with(worker.WEIGHTS, index)
    device.set_memory_limit.assert_not_called()
    device.set_cache_limit.assert_not_called()
    worker.shard14.FrozenStage.assert_not_called()


@pytest.mark.parametrize("limit", ["memory_size", "max_recommended_working_set_size", "mlx"])
def test_budget_also_respects_hardware_and_existing_mlx_limit(limit, device):
    if limit == "mlx":
        device.get_memory_limit.return_value = 11 << 30
    else:
        device.device_info.return_value[limit] = 11 << 30
    with pytest.raises(ValueError, match="11960 MiB"):
        worker.Handler(0, 32768).execute(META, {"x": IDS})
    worker.shard14.verify_stage.assert_not_called()
    device.set_memory_limit.assert_not_called()
    worker.shard14.FrozenStage.assert_not_called()


@pytest.mark.parametrize("index,budget,effective", [(0, 32768, 18432), (1, 12288, 12288)])
def test_forward_validates_and_reuses_stage(index, budget, effective, device):
    handler = worker.Handler(index, budget)
    for step, length in [(0, 1), (2047, 384)]:
        x = np.resize(IDS, (1, length)) if index == 0 else np.zeros((1, length, 5120), np.float32)
        info, arrays = handler.execute(dict(META, stage=index, step=step), {"x": x})
        assert info == dict(stage=index, cuts=[0, 27, 31, 48], revision=QWEN14["revision"], pid=os.getpid(),
                            peak_bytes=11 << 30, budget_bytes=effective * MIB,
                            physical_bytes=24 << 30, recommended_bytes=18 << 30)
        assert type(info["peak_bytes"]) is int
        assert arrays.keys() == {"x"} and arrays["x"].shape == (1, length, 5120)
        assert arrays["x"].dtype == np.float32 and np.all(arrays["x"] == 1)
        assert worker.shard14.FrozenStage.return_value.call_args.args[0] is x
    device.set_memory_limit.assert_called_once_with(effective * MIB)
    worker.shard14.FrozenStage.assert_called_once_with(worker.WEIGHTS, index)


def test_over_budget_load_does_not_run_inference(device):
    device.get_peak_memory.return_value = (16 << 30) + 1
    with pytest.raises(MemoryError):
        worker.Handler(0, 16384).execute(META, {"x": IDS})
    worker.shard14.FrozenStage.return_value.assert_not_called()


@pytest.mark.parametrize("index,budget", [
    (-1, 16000), (2, 16000), (0.0, 16000), (True, 16000), (1, False), (1, 0), (1, 16000.0),
])
def test_invalid_local_stage_or_budget(index, budget):
    with pytest.raises(ValueError):
        worker.Handler(index, budget)


@pytest.mark.parametrize("update", [
    {"op": "backward"}, {"op": "load"}, {"weights": "other"}, {"budget_bytes": 1},
    {"revision": SMALL_REVISION}, {"stage": 1}, {"stage": False}, {"step": True},
    {"step": -1}, {"step": 2048}, {"attempt": "short"}, {"run": None},
])
def test_rejects_non_pinned_commands_before_accessing_weights(update):
    with pytest.raises(ValueError):
        worker.Handler(0, 16384).execute({**META, **update}, {"x": IDS})
    worker.shard14.stage_bytes.assert_not_called()
    worker.shard14.FrozenStage.assert_not_called()


@pytest.mark.parametrize("index,arrays", [
    (0, None), (0, {}), (0, {"x": IDS, "y": IDS}), (0, {"x": [[1]]}),
    (0, {"x": IDS[0]}), (0, {"x": IDS.T}), (0, {"x": IDS.astype(np.int64)}),
    (0, {"x": np.array([[-1]], np.int32)}), (0, {"x": np.array([[152064]], np.int32)}),
    (0, {"x": np.zeros((1, 0), np.int32)}), (0, {"x": np.zeros((1, 385), np.int32)}),
    (1, {"x": IDS}), (1, {"x": np.zeros((1, 1, 5120), np.float16)}),
    (1, {"x": np.zeros((1, 1, 2560), np.float32)}), (1, {"x": np.zeros((2, 1, 5120), np.float32)}),
    (1, {"x": np.full((1, 2, 5120), np.nan, np.float32)}),
])
def test_rejects_invalid_input_before_accessing_weights(index, arrays):
    with pytest.raises(ValueError):
        worker.Handler(index, 16384).execute(dict(META, stage=index), arrays)
    worker.shard14.stage_bytes.assert_not_called()
    worker.shard14.FrozenStage.assert_not_called()


@pytest.mark.parametrize("bad", [None, IDS, np.ones((1, 1, 5120), np.float32),
                                 np.ones((1, 2, 5120), np.float64), np.full((1, 2, 5120), np.inf, np.float32)])
def test_rejects_invalid_output(bad):
    worker.shard14.FrozenStage.return_value = lambda _: bad
    with pytest.raises(ValueError):
        worker.Handler(0, 16384).execute(META, {"x": IDS})


@pytest.mark.parametrize("index,over_budget", [(0, False), (1, False), (1, True)])
def test_dedicated_authenticated_rpc_and_peak_guard(index, over_budget, device, monkeypatch, capsys):
    client = httpx.Client
    calls = []
    command = dict(META, stage=index)
    x = IDS if index == 0 else np.zeros((1, 2, 5120), np.float32)
    rpc = "c" * 32
    if over_budget:
        device.get_peak_memory.side_effect = [11 << 30, (16 << 30) + 1]

    def exchange(request):
        assert str(request.url) == URL + "/drafts14/pipeline/v1"
        assert request.method == "POST" and request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert request.headers["Content-Type"] == MIME and request.headers["Accept-Encoding"] == "identity"
        peer, tensors = unpack(request.content)
        assert peer["name"] == f"draft14-{index}"
        calls.append(peer["kind"])
        if calls == ["poll"]:
            worker.shard14.verify_stage.assert_called_once_with(worker.WEIGHTS, index)
            worker.shard14.FrozenStage.assert_not_called()
            data = pack({"input": command, "id": rpc}, {"x": x})
            return httpx.Response(200, headers={"Content-Type": MIME}, content=data)
        if peer["kind"] in ("error", "result"):
            assert peer["key"] == {**identity(command), "id": rpc}
            if over_budget:
                assert "output" not in peer and not tensors
            else:
                assert peer["output"]["stage"] == index and peer["output"]["budget_bytes"] == 16 << 30
                assert tensors["x"].shape == (1, 2, 5120)
        return httpx.Response(401 if peer["kind"] == "poll" else 204)

    def offline(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return client(transport=httpx.MockTransport(exchange), **kwargs)

    monkeypatch.setattr(worker.httpx, "Client", offline)
    monkeypatch.setattr(split_worker, "machine_id", lambda: "d" * 32)
    with pytest.raises(ConnectionError):
        worker.main(["--url", URL + "/", "--stage", str(index), "--budget-mib", "16384"])
    assert "NEXO_TOKEN" not in worker.os.environ
    assert calls == (["poll", "error", "leave"] if over_budget else ["poll", "result", "poll", "leave"])
    assert TOKEN not in "".join(capsys.readouterr())


@pytest.mark.parametrize("args", [
    ["--url", URL], ["--budget-mib", "16384"], ["--budget-mib", "0", "--check"],
    ["--budget-mib", "16384", "--url", "https://example.org"],
    ["--budget-mib", "16384", "--url", URL + "/drafts/"],
])
def test_rejects_invalid_cli_before_connection(args, monkeypatch):
    monkeypatch.setattr(worker.httpx, "Client", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        worker.main(["--stage", "1", *args])
    assert error.value.code == 2
    worker.shard14.verify_stage.assert_not_called()


def test_bad_token_or_shards_never_announced(monkeypatch, capsys):
    monkeypatch.setattr(worker.httpx, "Client", Mock(side_effect=AssertionError))
    args = ["--stage", "0", "--budget-mib", "16384", "--url", URL]
    worker.os.environ["NEXO_TOKEN"] = TOKEN[:-1]
    with pytest.raises(SystemExit):
        worker.main(args)
    worker.shard14.verify_stage.assert_not_called()
    worker.os.environ["NEXO_TOKEN"] = TOKEN
    worker.shard14.verify_stage.side_effect = ValueError("SHA-256 incorrecto")
    with pytest.raises(SystemExit):
        worker.main(args)
    errors = capsys.readouterr().err
    assert "SHA-256" in errors and TOKEN[:-1] not in errors
    worker.shard14.FrozenStage.assert_not_called()


def test_stream_check_is_offline_and_exclusive_to_stage_one(monkeypatch, capsys):
    monkeypatch.setattr(worker.httpx, "Client", Mock(side_effect=AssertionError))
    memory = Mock()
    monkeypatch.setattr(worker.stream14, "check_memory", memory)
    args = ["--budget-mib", "12288", "--check", "--stream", "--stage"]
    with pytest.raises(SystemExit):
        worker.main([*args, "0"])
    assert "etapa 1" in capsys.readouterr().err
    with pytest.raises(ValueError):
        worker.Handler(0, 12288, stream=True)
    worker.main([*args, "1"])
    report = json.loads(capsys.readouterr().out)
    assert report["stream"] and not report["shards_verified"]
    assert report["weights_bytes"] == SIZES[1]
    memory.assert_called_once_with(SIZES[1], 12 << 30)
    worker.shard14.verify_stage.assert_not_called()
    worker.shard14.FrozenStage.assert_not_called()


@pytest.mark.parametrize("error", [None, MemoryError("RAM insuficiente"), ValueError("SHA-256 incorrecto"),
                                   httpx.ReadError("https://example.org/?secret")])
def test_stream_loads_once_before_announcing_and_fails_closed(error, monkeypatch, capsys):
    monkeypatch.setattr(worker.stream14, "check_memory", Mock())
    monkeypatch.setattr(worker.httpx, "Client", MagicMock())
    worker.shard14.FrozenStage.side_effect = error

    def connected(client, name, handler):
        worker.shard14.FrozenStage.assert_called_once_with(worker.WEIGHTS, 1, stream_budget=12 << 30)
        assert name == "draft14-1"
        x = np.zeros((1, 2, 5120), np.float32)
        handler.execute(dict(META, stage=1), {"x": x})

    monkeypatch.setattr(worker, "serve", Mock(side_effect=connected))
    args = ["--stage", "1", "--stream", "--budget-mib", "12288", "--url", URL]
    if error is None:
        worker.main(args)
        worker.serve.assert_called_once()
    else:
        with pytest.raises(SystemExit):
            worker.main(args)
        worker.httpx.Client.assert_not_called()
        worker.serve.assert_not_called()
        assert "secret" not in capsys.readouterr().err
    worker.shard14.verify_stage.assert_not_called()
    worker.shard14.FrozenStage.assert_called_once_with(worker.WEIGHTS, 1, stream_budget=12 << 30)


def test_disk_groups_budget_excludes_nonresident_layers(device, monkeypatch):
    monkeypatch.setattr(worker.shard14, "resident_bytes", Mock(return_value=5 << 30))
    device.get_peak_memory.return_value = 5 << 30
    handler = worker.Handler(0, 8192, block_layers=6)
    report = handler.check()
    assert report["weights_bytes"] == SIZES[0]
    assert report["required_bytes"] == 6 << 30
    handler.execute(META, {"x": IDS})
    worker.shard14.FrozenStage.assert_called_once_with(worker.WEIGHTS, 0, block_layers=6)
    with pytest.raises(ValueError):
        worker.Handler(1, 4096, block_layers=6)

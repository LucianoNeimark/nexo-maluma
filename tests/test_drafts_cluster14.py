"""Three synthetic machines over the real in-memory Hub. No listener, weights or MLX."""
import asyncio
import hashlib
import json
import os
import stat
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from nexo.drafts import cluster14 as cluster
from nexo.pipeline.transport import MIME, identity, pack, unpack

TOKEN = "a" * 32
BUDGET = 12000 << 20
ROWS = [([1, n + 5], [n + 5, 3]) for n in range(10)]


@pytest.fixture(autouse=True)
def machines(monkeypatch):
    monkeypatch.setattr(cluster, "machine_id", lambda: "c" * 32)
    monkeypatch.setattr(cluster.shard14, "WIDTH", 5)
    monkeypatch.setattr(cluster.shard14, "CUTS", cluster.CUTS)


def metadata(i=0):
    return dict(stage=i, revision=cluster.shard14.REVISION, cuts=list(cluster.CUTS), pid=20 + i,
                peak_bytes=1000, budget_bytes=BUDGET, physical_bytes=24 << 30, recommended_bytes=18 << 30)


def test_authenticated_forward_chain_and_checkpoint(tmp_path, monkeypatch):
    hub = cluster.DraftHub(TOKEN)
    status = cluster.Status(tmp_path, 24)
    signal = tmp_path / "go"
    monkeypatch.setattr(cluster, "examples", lambda: ROWS)
    monkeypatch.setattr(cluster.train14, "limits", lambda budget, block_layers: {
        "budget_bytes": budget, "block_layers": block_layers})

    def tune(train, valid, steps, output, budget, report, *, block_layers):
        assert (len(train), len(valid), steps, budget, block_layers) == (8, 2, 24, BUDGET, 4)
        for i, (hidden, labels) in enumerate(train + valid):
            assert labels == ROWS[i][1]
            assert hidden.shape == (1, 2, 5) and np.all(hidden == i + 1)
        report(1)
        assert json.loads((tmp_path / "status.json").read_text())["step"] == 1
        report(steps)
        output.mkdir()
        metrics = dict(steps=steps)
        for kind, filename in (("config", "adapter_config.json"), ("adapter", "adapters.safetensors")):
            (output / filename).write_bytes(kind.encode())
            metrics[kind + "_sha256"] = hashlib.sha256(kind.encode()).hexdigest()
        manifest = dict(metrics, model=cluster.QWEN14["model"], revision=cluster.shard14.REVISION)
        data = json.dumps(manifest).encode()
        (output / "manifest.json").write_bytes(data)
        return dict(metrics, manifest_sha256=hashlib.sha256(data).hexdigest())

    monkeypatch.setattr(cluster.train14, "tune", tune)

    async def exercise():
        headers = {"Authorization": "Bearer " + TOKEN, "Content-Type": MIME}
        route = "/drafts14/pipeline/v1"
        transport = httpx.ASGITransport(app=cluster.application(hub))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.post(route, content=b"")).status_code == 401
            assert (await client.get("/status")).status_code == 404
            bad = pack({"name": "draft-0", "kind": "poll"}, {})
            assert (await client.post(route, content=bad, headers=headers)).status_code == 403

            async def worker(index):
                peer = dict(name=cluster.NODES[index], machine=str(index + 1) * 32,
                            session=str(index + 3) * 32)
                for step in range(10):
                    req = pack(dict(peer, kind="poll"), {})
                    response = await client.post(route, content=req, headers=headers)
                    while response.status_code == 204:
                        await asyncio.sleep(.001)
                        response = await client.post(route, content=req, headers=headers)
                    assert response.status_code == 200
                    frame, arrays = unpack(response.content)
                    meta = frame["input"]
                    assert meta["op"] == "draft_forward" and meta["stage"] == index and meta["step"] == step
                    assert meta["revision"] == cluster.shard14.REVISION
                    if index == 0:
                        assert arrays["x"].dtype == np.int32 and arrays["x"].tolist() == [ROWS[step][0]]
                        y = np.full((1, 2, 5), step, np.float32)
                    else:
                        assert np.all(arrays["x"] == step)
                        y = arrays["x"] + 1
                    result = dict(peer, kind="result", key=dict(identity(meta), id=frame["id"]),
                                  output=dict(metadata(index), peak_bytes=1000 + step))
                    result = await client.post(route, content=pack(result, {"x": y}), headers=headers)
                    assert result.status_code == 204

            async with asyncio.TaskGroup() as group:
                group.create_task(worker(0))
                group.create_task(worker(1))
                while not cluster.placement(hub):
                    await asyncio.sleep(.001)
                job = group.create_task(cluster.run(hub, signal, status, BUDGET))
                await asyncio.sleep(.01)
                assert not job.done() and status.data["status"] == "waiting"
                assert status.data["physical_ready"] and not status.data["start_requested"]
                signal.touch()

    asyncio.run(asyncio.wait_for(exercise(), 5))
    path = tmp_path / "status.json"
    state = json.loads(path.read_text())
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert state["status"] == "completed" and state["step"] == 24 and state["transfer_bytes"] > 1200
    assert 0 <= state["active_ms"] == state["elapsed_ms"] - state["wait_ms"]
    assert state["metrics"]["manifest_sha256"] and state["corpus_sha256"]
    assert state["local"] == {"budget_bytes": BUDGET, "block_layers": 4}
    for i, name in enumerate(cluster.NODES):
        client = state["clients"][name]
        assert client["peak_bytes"] == 1009 and client["rows"] == 10
        assert client["received_bytes"] == 400 and client["sent_bytes"] == (80, 400)[i]
        assert len(client["activation_sha256"]) == 64
    assert TOKEN not in path.read_text() and "machine" not in path.read_text()


@pytest.mark.parametrize("remote", [None, "0" * 32, "c" * 32, "1" * 32, "bad"])
def test_no_same_unverified_or_local_machine(remote):
    hub = SimpleNamespace(nodes=lambda: {"draft14-0": {"machine": "1" * 32},
                                         "draft14-1": {"machine": remote}})
    assert cluster.placement(hub) is None


@pytest.mark.parametrize("change", [
    {"revision": "wrong"}, {"cuts": [0, 18, 34, 48]}, {"cuts": [False, 27, 31, 48]},
    {"stage": False}, {"stage": 1}, {"budget_bytes": False}, {"physical_bytes": 1000},
    {"peak_bytes": BUDGET + 1}, {"pid": 0}, {"recommended_bytes": 1},
])
def test_bad_remote_metadata(change):
    with pytest.raises(ValueError):
        cluster.checked_output(0, 2, dict(metadata(), **change), {"x": np.zeros((1, 2, 5), np.float32)})


@pytest.mark.parametrize("bad", [None, np.zeros((1, 1, 5), np.float32), np.zeros((1, 2, 5), np.float16),
                                 np.full((1, 2, 5), np.nan, np.float32)])
def test_bad_wire_output(bad):
    with pytest.raises(ValueError):
        cluster.checked_output(0, 2, metadata(), {"x": bad})


def test_changed_machine_aborts_without_checkpoint(tmp_path, monkeypatch):
    nodes = {name: {"machine": str(i + 1) * 32} for i, name in enumerate(cluster.NODES)}

    async def call(node, meta, arrays, timeout):
        assert timeout == 240
        nodes[node]["machine"] = "4" * 32
        return metadata(), {"x": np.zeros((1, 2, 5), np.float32)}

    hub = SimpleNamespace(nodes=lambda: nodes, call=call, transfer_bytes=0)
    monkeypatch.setattr(cluster, "examples", lambda: ROWS)
    monkeypatch.setattr(cluster.train14, "limits", lambda *a, **k: {})
    signal = tmp_path / "go"
    signal.touch()
    status = cluster.Status(tmp_path, 3)
    with pytest.raises(ExceptionGroup):
        asyncio.run(cluster.run(hub, signal, status, BUDGET))
    assert status.data["status"] == "failed" and status.data["error"] == "ConnectionError"
    assert not (tmp_path / "adapter").exists()


def test_expiry_and_invalid_signal(tmp_path):
    hub = SimpleNamespace(nodes=lambda: {})
    status = cluster.Status(tmp_path, 1)
    signal = tmp_path / "go"
    signal.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError):
        asyncio.run(cluster.run(hub, signal, status, BUDGET))
    signal.unlink()
    status.started -= 7201
    with pytest.raises(TimeoutError):
        asyncio.run(cluster.run(hub, signal, status, BUDGET))
    assert status.data["status"] == "failed" and status.data["error"] == "TimeoutError"


def test_cli_only_accepts_vpn_fresh_paths_and_long_token(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster, "ROOT", tmp_path)
    monkeypatch.setattr(os, "environ", {})
    calls = []

    async def serve(args, token):
        assert token == TOKEN and "NEXO_TOKEN" not in os.environ
        assert args.bind == "100.90.0.1" and args.steps == 24 and args.budget_mib == 12000
        calls.append(args.output)

    monkeypatch.setattr(cluster, "serve", serve)
    output = tmp_path / "runs" / "cluster14"
    signal = output.with_suffix(".go")
    args = ["--output", str(output), "--start-file", str(signal), "--budget-mib", "12000", "--bind"]
    for host, key in [("100.90.0.1", ""), ("100.90.0.1", "x" * 23), ("0.0.0.0", TOKEN), ("8.8.8.8", TOKEN)]:
        os.environ["NEXO_TOKEN"] = key
        with pytest.raises(SystemExit):
            cluster.main([*args, host])
    assert not output.exists()
    os.environ["NEXO_TOKEN"] = TOKEN
    cluster.main([*args, "100.90.0.1"])
    assert calls == [output] and not signal.exists()
    os.environ["NEXO_TOKEN"] = TOKEN
    with pytest.raises(SystemExit):
        cluster.main([*args, "100.90.0.1"])


def test_pinned_chatml_and_completion_labels(tmp_path, monkeypatch):
    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"synthetic")
    monkeypatch.setattr(cluster.shard14, "WEIGHTS", tmp_path)
    monkeypatch.setattr(cluster, "TOKENIZER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())

    def encode(text, add_special_tokens):
        assert not add_special_tokens
        if text.startswith("<|im_start|>system"):
            assert text.endswith("<|im_start|>assistant\n") and "<|im_start|>user\n" in text
            return SimpleNamespace(ids=[1, 2, 3])
        return SimpleNamespace(ids=[4, 5])

    token = SimpleNamespace(encode=encode, token_to_id=lambda _: 151645)
    monkeypatch.setattr(cluster, "Tokenizer", SimpleNamespace(from_buffer=lambda _: token))
    assert cluster.examples() == [([1, 2, 3, 4, 5], [4, 5, 151645])] * 10
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Tokenizador"):
        cluster.examples()


def test_bind_failure_is_recorded_without_opening_socket(tmp_path, monkeypatch):
    class FakeServer:
        started = False

        def __init__(self, config):
            assert config.host == "100.90.0.1" and config.port == 8766
            assert config.proxy_headers is False and config.access_log is False

        async def serve(self):
            raise SystemExit(1)

    monkeypatch.setattr(cluster.uvicorn, "Server", FakeServer)
    args = SimpleNamespace(output=tmp_path, steps=24, bind="100.90.0.1", port=8766)
    with pytest.raises(ConnectionError):
        asyncio.run(cluster.serve(args, TOKEN))
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "failed"


def test_eval_precedes_short_preview_and_keeps_training_receipt(tmp_path, monkeypatch):
    from nexo.drafts import evaluate14, sample14

    calls = []
    status = cluster.Status(tmp_path, 24)
    status.update(status="completed", step=24)
    before = (tmp_path / "status.json").read_bytes()
    hub, machines = object(), ("a", "b")

    async def preview(h, pair, current, budget, *, short):
        assert short and h is hub and pair == machines
        assert budget == BUDGET and current is status
        calls.append("generated")

    async def benchmark(h, pair, current, budget, *, n, report):
        assert n == 16 and h is hub and pair == machines
        assert budget == BUDGET and current is status
        report(dict(status="running", done=1))
        assert json.loads((tmp_path / "evaluation.json").read_bytes())["done"] == 1
        report(dict(status="completed", done=n))
        calls.append("compared")

    monkeypatch.setattr(sample14, "generate", preview)
    monkeypatch.setattr(evaluate14, "evaluate", benchmark)
    args = SimpleNamespace(budget_mib=12000, short_demo=True, evaluate=True)
    asyncio.run(cluster.post_training(hub, machines, status, args))
    assert calls == ["compared", "generated"]
    assert (tmp_path / "status.json").read_bytes() == before
    assert json.loads((tmp_path / "evaluation.json").read_bytes()) == dict(status="completed", done=16)


def test_default_run_skips_additional_inference(tmp_path):
    args = SimpleNamespace(budget_mib=12000)
    asyncio.run(cluster.post_training(None, None, cluster.Status(tmp_path, 24), args))
    assert not list(tmp_path.iterdir())

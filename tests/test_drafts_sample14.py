"""CPU control-plane checks for a synthetic, bounded local preview."""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from nexo.drafts import sample14, cluster14, decode14, runtime14


@pytest.mark.parametrize("mode", ["ok", "timeout", "bad", "swapped", "limit", "different"])
def test_one_fixed_sample_after_adapter(monkeypatch, tmp_path, mode):
    calls = []
    info = dict(adapter_sha256="a" * 64, manifest_sha256="b" * 64)
    status = SimpleNamespace(output=tmp_path, data=dict(metrics=info, model="fake", run="0" * 32))
    peers = ("a" * 32, "b" * 32)
    monkeypatch.setattr(sample14, "prompt", lambda **kwargs: (SimpleNamespace(decode=lambda x, **k:"listo", encode=lambda *a, **k:SimpleNamespace(ids=[3])), [1, 3]))
    monkeypatch.setattr(sample14.train14, "verify_checkpoint",
                        lambda *a: info if mode != "bad" else dict(adapter_sha256="c" * 64))
    monkeypatch.setattr(cluster14, "placement", lambda h: peers if mode != "different" else None)
    monkeypatch.setattr(decode14, "next_tokens", lambda *args: [1 if len(calls) == 2 or mode == "limit" else 151645] * args[-1])
    monkeypatch.setattr(sample14, "LIMIT", 3)

    async def call(name, meta, arrays, timeout):
        calls.append(name)
        if mode == "timeout":
            raise TimeoutError
        i = meta["stage"]
        assert name == cluster14.NODES[i] and meta["op"] == "draft_forward"
        assert meta["step"] == 100 + (len(calls)-1)//2
        length = arrays["x"].shape[1]
        worker = dict(stage=i, cuts=list(cluster14.CUTS), revision=sample14.shard14.REVISION,
                      pid=len(calls) if mode == "swapped" else 1+i,
                      budget_bytes=512, physical_bytes=800, recommended_bytes=600, peak_bytes=400)
        return worker, {"x": np.zeros((1, length, 5120), np.float32)}

    hub = SimpleNamespace(transfer_bytes=0, call=call)
    asyncio.run(sample14.generate(hub, peers, status, 6500 << 20))
    receipt = json.loads((tmp_path / "preview.json").read_text())
    assert receipt["delivered"] is False and receipt["external_model_calls"] == 0
    assert receipt["status"] == {"ok": "completed", "limit": "truncated",
                                  "timeout": "timeout"}.get(mode, "failed")
    if mode == "ok":
        assert receipt["text"] == "listo" and receipt["tokens"] == 1
        assert calls == list(cluster14.NODES)*2
    else:
        assert "text" not in receipt
    if mode == "limit":
        assert len(calls) == sample14.LIMIT*2
    if mode in {"bad", "different"}:
        assert not calls


def test_memory_policy_waits_for_three_stable_samples(monkeypatch):
    m = dict(resident_bytes=3500 << 20, reserve_bytes=1024 << 20)
    reduced = dict(resident_bytes=1100 << 20, reserve_bytes=1024 << 20)
    monkeypatch.setattr(runtime14.time, "sleep", lambda n: None)
    series = iter([(5300 << 20, 0), (5400 << 20, 0), (2400 << 20, 1), (2500 << 20, 1), (2600 << 20, 1)])
    monkeypatch.setattr(runtime14.stream14, "_memory", lambda: next(series))
    assert runtime14.choose(m, reduced) is True
    assert list(series) == []
    monkeypatch.setattr(runtime14.stream14, "_memory", lambda: (6400 << 20, 5))
    assert runtime14.choose(m, reduced) is False
    monkeypatch.setattr(runtime14.stream14, "_memory", lambda: (1800 << 20, 5))
    with pytest.raises(MemoryError):
        runtime14.choose(m, reduced, wait=0)


@pytest.mark.parametrize("free_mib,selected", [(5400, 4), (2800, 2), (1900, 1), (1480, None)])
def test_local_tuning_mode_rechecks_ram_after_prefix(monkeypatch, tmp_path, free_mib, selected):
    calls = []
    def limits(budget, block_layers):
        return dict(resident_bytes=(3650 if block_layers == 4 else 1051 if block_layers == 2 else 526) << 20, reserve_bytes=1024 << 20,
                    budget_bytes=budget, block_layers=block_layers)
    def fit(train, valid, steps, output, budget, *, report, block_layers):
        calls.append((block_layers, budget))
        return 17
    for module in (runtime14.train14, runtime14.lowmem14):
        monkeypatch.setattr(module, "limits", limits)
        monkeypatch.setattr(module, "tune", fit)
    monkeypatch.setattr(runtime14.stream14, "_memory", lambda: (free_mib << 20, 4))
    monkeypatch.setattr(runtime14.time, "sleep", lambda n: None)
    ticks = iter(range(0, 3000, 20))
    monkeypatch.setattr(runtime14.time, "monotonic", lambda: next(ticks))
    if selected is None:
        with pytest.raises(MemoryError):
            runtime14.tune([], [], 24, tmp_path, 6500 << 20)
        assert not calls
    else:
        assert runtime14.tune([], [], 24, tmp_path, 6500 << 20) == 17
        assert calls == [(selected, free_mib << 20)]


def test_short_sample_has_its_own_prompt(tmp_path, monkeypatch):
    import hashlib

    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(sample14.shard14, "WEIGHTS", tmp_path)
    monkeypatch.setattr(cluster14, "TOKENIZER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    prompts = []

    def encode(text, add_special_tokens):
        assert not add_special_tokens
        prompts.append(text)
        return SimpleNamespace(ids=[1, 2])

    token = SimpleNamespace(encode=encode, token_to_id=lambda _: 151645)
    monkeypatch.setattr(sample14, "Tokenizer", SimpleNamespace(from_buffer=lambda _: token))
    sample14.prompt(short=True)
    sample14.prompt()
    assert sample14.SHORT_QUESTION in prompts[0] and sample14.SHORT_GUIDE in prompts[0]
    assert sample14.QUESTION in prompts[1] and sample14.GUIDE in prompts[1]
    assert all(q not in prompts[0] + prompts[1] for q, _ in cluster14.EXAMPLES)

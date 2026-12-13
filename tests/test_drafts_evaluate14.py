"""Paired continuation metrics and recovery with no external model, MLX or network."""
import asyncio
import hashlib
import json
import math
import re
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from nexo.drafts import cluster14, decode14, evaluate14, shard14
from nexo.pipeline.transport import identity


class Tokenizer:
    """Small deterministic vocabulary with one token per word."""
    def __init__(self, raw):
        assert raw == b"toy"
        self.vocab = {"<|im_end|>": 151645}

    def token_to_id(self, word):
        return self.vocab.setdefault(word, len(self.vocab))

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        words = re.findall(r"<\|im_\w+\|>|\w+|[^\w\s]", text)
        return SimpleNamespace(ids=[self.token_to_id(w) for w in words])


@pytest.fixture
def weights(tmp_path, monkeypatch):
    (tmp_path / "tokenizer.json").write_bytes(b"toy")
    monkeypatch.setattr(shard14, "WEIGHTS", tmp_path)
    monkeypatch.setattr(cluster14, "TOKENIZER_SHA256", hashlib.sha256(b"toy").hexdigest())
    monkeypatch.setattr(evaluate14, "Tokenizer", SimpleNamespace(from_buffer=Tokenizer))
    return tmp_path


def test_balanced_pairs_and_causal_alignment(weights):
    rows = evaluate14.cases()
    assert len(rows) == len({case.question for case in rows}) == 16
    assert not {case.question for case in rows}.intersection(q for q, _ in cluster14.EXAMPLES)
    for x, y in zip(rows[::2], rows[1::2]):
        assert (x.reference, y.reference) == (y.foil, x.foil)
        assert x.labels[:x.at] == y.labels[:y.at]
        assert x.labels[x.at] == y.alternative
        assert y.labels[y.at] == x.alternative
        for case in (x, y):
            assert case.labels[-1] == 151645
            assert case.inputs[-len(case.labels) + 1:] == case.labels[:-1]
            # The branch logit sees only the prefix preceding the contrast word.
            assert case.inputs[-len(case.labels) + case.at] == case.labels[case.at - 1]
            assert len(case.inputs) <= 56


def test_requires_matched_pairs_and_verified_tokenizer(weights, monkeypatch):
    for n in (None, True, 0, 1, 3, 18):
        with pytest.raises(ValueError):
            evaluate14.cases(n)
    monkeypatch.setattr(evaluate14, "PAIRS", (("Elegí", "dos palabras", "una", "¿A?", "¿B?"),))
    with pytest.raises(ValueError, match="contraste"):
        evaluate14.cases(2)
    (weights / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="verificar"):
        evaluate14.cases(2)


def test_reference_loss_and_conditional_log_ratio(monkeypatch):
    monkeypatch.setattr(shard14, "VOCAB", 8)
    case = evaluate14.Case("q", "yes", "no", (1, 2, 3), (2, 3, 4), 1, 6)
    z = np.full((3, 8), 1000., np.float32)
    z[np.arange(3), case.labels] += 1.
    expected = math.log(math.exp(1.) + 7) - 1.
    result = evaluate14._measure(case, z)
    assert result["nll"] == pytest.approx(expected)
    assert result["top1_tokens"] == 3
    assert result["margin"] == 1.
    z[case.at, case.alternative] += 2.
    result = evaluate14._measure(case, z)
    assert result["margin"] == -1.
    assert result["alternative_nll"] == pytest.approx(result["word_nll"] - 1.)
    assert result["top1_tokens"] == 2
    z[case.at, case.alternative] = np.inf
    with pytest.raises(ValueError):
        evaluate14._measure(case, z)


class Hub:
    """Check worker wire format. Drop a single reply on demand."""
    def __init__(self, failure=None):
        self.transfer_bytes = 0
        self.failure = failure
        self.calls = {}
        self.peers = {name: dict(machine=str(i + 1) * 32) for i, name in enumerate(cluster14.NODES)}

    def nodes(self):
        return self.peers

    async def call(self, name, meta, arrays, timeout):
        key = identity(meta)
        assert key["op"] == "draft_forward" and meta["revision"] == shard14.REVISION
        stage, step = key["stage"], key["step"]
        run = self.calls.setdefault(key["run"], [0, 0])
        assert name == cluster14.NODES[stage] and step == run[stage]
        run[stage] += 1
        await asyncio.sleep(.002)
        if stage == 1 and step == self.failure:
            self.failure = None
            raise ConnectionError("test")
        x = arrays["x"]
        assert x.dtype == (np.int32 if stage == 0 else np.float32)
        assert x.shape[0] == 1 and 1 <= x.shape[1] <= 56
        y = np.zeros((1, x.shape[1], shard14.WIDTH), np.float32)
        self.transfer_bytes += x.nbytes + y.nbytes
        info = dict(stage=stage, revision=shard14.REVISION, cuts=list(shard14.CUTS),
                    peak_bytes=1, budget_bytes=2, physical_bytes=3, recommended_bytes=3, pid=4)
        return info, {"x": y}


def score(case, x, raw, requested, compact):
    assert len(case.inputs) == x.shape[1] and raw == b"test"
    return dict(base=dict(nll=2., word_nll=1., alternative_nll=1., margin=0., top1_tokens=0),
                tuned=dict(nll=1., word_nll=1., alternative_nll=2., margin=1., top1_tokens=1),
                peak_bytes=3)


@pytest.fixture
def status(weights, monkeypatch):
    sleep = asyncio.sleep

    async def fast(seconds):
        await sleep(seconds if seconds < 1 else 0.)

    monkeypatch.setattr(asyncio, "sleep", fast)
    monkeypatch.setattr(cluster14, "machine_id", lambda: "3" * 32)
    monkeypatch.setattr(shard14, "WIDTH", 3)
    monkeypatch.setattr(decode14, "_checkpoint", lambda *args: b"test")
    monkeypatch.setattr(evaluate14, "_score", score)
    obj = cluster14.Status(weights, 24)
    metrics = dict(manifest_sha256="a" * 64, adapter_sha256=hashlib.sha256(b"test").hexdigest())
    obj.data.update(status="completed", step=24, metrics=metrics)
    return obj


def run(hub, status, **kwargs):
    return asyncio.run(evaluate14.evaluate(hub, cluster14.placement(hub), status, 1, **kwargs))


def test_complete_without_writing_to_training_run(status):
    initial = deepcopy(status.data)
    hub = Hub()
    result = run(hub, status)
    assert status.data == initial
    assert {f.name for f in status.output.iterdir()} == {"tokenizer.json"}
    assert list(hub.calls.values()) == [[16, 16]]
    assert result["done"] == result["a"] == result["b"] == 16
    assert result["status"] == "completed"
    assert result["base"]["ties"] == 16 and result["base"]["correct"] == 0
    assert result["tuned"]["pairs_correct"] == 8 and result["tuned"]["correct"] == 16
    assert result["base"]["nll"] == 2. and result["tuned"]["nll"] == 1.
    assert result["teacher_forcing"] and not result["generated"] and not result["guide"]
    assert not result["delivered"] and result["external_model_calls"] == 0
    receipt = json.dumps(result, allow_nan=False)
    assert all(v["machine"] not in receipt for v in hub.peers.values())


@pytest.mark.parametrize("auto", [True, False])
def test_preserves_completed_rows_after_disconnect(status, auto):
    hub = Hub(failure=5)
    receipts = []

    def report(payload):
        receipts.append(json.loads(json.dumps(payload, allow_nan=False)))
        payload["rows"].clear()  # Caller does not retain an alias to internal progress.

    if auto:
        result = run(hub, status, report=report)
        assert result["reconnections"] == 1
    else:
        with pytest.raises(ConnectionError):
            run(hub, status, report=report, retries=0)
        result = run(hub, status, report=report, resume=receipts[-1])
    partial = next(x for x in receipts if x["status"] == "failed")
    done = partial["done"]
    assert 0 < done <= 5
    assert result["status"] == "completed" and result["done"] == 16
    assert result["resumed"] == done and result["rows"][:done] == partial["rows"]
    assert len(hub.calls) == 2 and list(hub.calls.values())[1] == [16 - done] * 2
    assert result["transfer_bytes"] == hub.transfer_bytes


def test_memory_compaction_reuses_activations(status, monkeypatch):
    calls = []

    def narrow(case, x, raw, requested, compact):
        calls.append((case.question, id(x), requested, compact))
        if len(calls) <= 6:
            raise MemoryError
        return score(case, x, raw, requested, compact)

    monkeypatch.setattr(evaluate14, "_score", narrow)
    hub = Hub()
    result = run(hub, status, n=2)
    assert result["done"] == 2 and list(hub.calls.values()) == [[2, 2]]
    assert len(set(k[:3] for k in calls[:7])) == 1
    assert [k[3] for k in calls] == [False] * 6 + [True, False]


def test_rejects_incompatible_receipt_before_dispatch(status):
    previous = run(Hub(), status, n=2)
    hub = Hub()
    for change in ({"corpus_sha256": ""}, {"adapter_sha256": ""}, {"base": {}}, {"done": 0}):
        with pytest.raises(ValueError):
            run(hub, status, n=2, resume=dict(previous, **change))
    previous["rows"][0]["base"]["margin"] = float("nan")
    with pytest.raises(ValueError):
        run(hub, status, n=2, resume=previous)
    assert not hub.calls


def test_rejects_wrong_placement_incomplete_run_and_adapter(status, monkeypatch):
    hub = Hub()
    with pytest.raises(ConnectionError):
        asyncio.run(evaluate14.evaluate(hub, None, status, 1))
    status.data["step"] = 0
    with pytest.raises(ValueError):
        run(hub, status)
    status.data["step"] = 24
    monkeypatch.setattr(decode14, "_checkpoint", lambda *args: b"modified")
    with pytest.raises(ValueError):
        run(hub, status)
    assert not hub.calls

"""Real adapter and greedy reference on tiny, CPU-only Qwen2 weights."""
import hashlib
import json
import weakref
from unittest.mock import Mock

import numpy as np
import pytest

from nexo.drafts import decode14, shard14, train14
from test_drafts_shard14 import mini
from test_drafts_train14 import batches

BUDGET = 2 << 30


@pytest.fixture(autouse=True)
def available_memory(monkeypatch):
    monkeypatch.setattr(decode14.stream14, "_memory", lambda: (2400 << 20, 0))


@pytest.fixture
def adapter(batches, tmp_path, monkeypatch):
    monkeypatch.setattr(decode14, "RUNS", tmp_path)
    _, rows = batches
    output = tmp_path / "adapter"
    result = train14.tune(rows, rows, 2, output, BUDGET, block_layers=2)
    return output, result["manifest_sha256"]


def test_greedy_token_matches_full_model_and_releases_groups(mini, batches, adapter, monkeypatch):
    import mlx.core as mx
    from mlx_lm.tuner.utils import load_adapters

    path, digest = adapter
    tokens, rows = batches
    load_adapters(mini, str(path))
    mini.eval()
    old_limit = mx.get_memory_limit()
    load = shard14.load_stage
    final = decode14._last_stage
    refs, groups = [], []

    def track(path, index, **kw):
        assert not any(r() is not None for r in refs)
        assert index == 2
        groups.append((kw["start"], kw["stop"]))
        stage = load(path, index, **kw)
        refs.append(weakref.ref(stage))
        return stage

    def track_final(config, entries, count):
        assert not any(r() is not None for r in refs)
        stage = final(config, entries, count)
        assert not hasattr(stage, "lm_head")
        groups.append((47, 48))
        refs.append(weakref.ref(stage))
        return stage

    monkeypatch.setattr(shard14, "load_stage", track)
    monkeypatch.setattr(decode14, "_last_stage", track_final)
    monkeypatch.setattr(decode14, "PROJECTION_ROWS", 7)
    project = decode14._argmax
    observed = []

    def capture(last, entry, budget):
        assert not any(r() is not None for r in refs)
        assert not entry[0].closed
        observed.append(np.array(last.astype(mx.float32)))
        return project(last, entry, budget)

    monkeypatch.setattr(decode14, "_argmax", capture)
    for ids, (hidden, _) in zip(tokens, rows):
        last = mini.model(mx.array(ids))[0, -1].astype(mx.float32)
        logits = mini.lm_head.weight.astype(mx.float32) @ last
        expected = int(mx.argmax(logits).item())
        token = decode14.next_token(hidden, path, digest, BUDGET)
        np.testing.assert_array_equal(observed[-1], np.asarray(last))
        assert type(token) is int and token == expected
        assert mx.get_memory_limit() == old_limit and not any(r() is not None for r in refs)
    assert groups == [(31, 33), (33, 35), (35, 37), (37, 39), (39, 41), (41, 43), (43, 44),
                      (44, 46), (46, 47), (47, 48)] * 2


def test_last_positions_match_full_adapted_model(mini, adapter, tmp_path, monkeypatch):
    import mlx.core as mx
    from mlx_lm.tuner.utils import load_adapters

    path, digest = adapter
    load_adapters(mini, str(path))
    mini.eval()
    ids = np.array([[2, 7, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5, 2, 3, 5, 3, 6, 0, 2, 8, 7]], np.int32)
    a = shard14.FrozenStage(tmp_path, 0)
    b = shard14.FrozenStage(tmp_path, 1)
    hidden = b(a(ids))
    last = mini.model(mx.array(ids))[0].astype(mx.float32)
    logits = last @ mini.lm_head.weight.astype(mx.float32).T
    expected = mx.argmax(logits, axis=-1).tolist()
    assert len(set(expected[-17:])) > 1
    monkeypatch.setattr(decode14, "PROJECTION_ROWS", 7)
    project = decode14._argmax_many
    observed = []

    def capture(positions, entry, budget):
        observed.append(np.array(positions))
        return project(positions, entry, budget)

    monkeypatch.setattr(decode14, "_argmax_many", capture)
    for count in (1, 2, 7, 17):
        result = decode14.next_tokens(hidden, path, digest, BUDGET, count)
        assert result == expected[-count:] and all(type(token) is int for token in result)
        np.testing.assert_array_equal(observed[-1], np.asarray(last[-count:]))
    assert decode14.next_token(hidden, path, digest, BUDGET) == expected[-1]


def test_one_head_pass_for_seventeen_positions_matches_scalar_argmax(monkeypatch, tmp_path):
    import mlx.core as mx

    monkeypatch.setattr(shard14, "WIDTH", 4)
    monkeypatch.setattr(shard14, "VOCAB", 11)
    monkeypatch.setattr(decode14, "PROJECTION_ROWS", 3)
    rng = np.random.default_rng(12)
    with mx.stream(mx.cpu):
        last = mx.array(rng.normal(size=(17, 4)), dtype=mx.float32)
        w = rng.normal(size=(11, 4))
        w[0] = w[-1] = np.array(last[0]) * 100
        weight = mx.array(w, dtype=mx.bfloat16)
        path = tmp_path / "head"
        path.write_bytes(b"offset" + np.asarray(weight.view(mx.uint16)).tobytes())
        with path.open("rb") as stream:
            entry = (stream, 6, (11, 4))
            expected = [decode14._argmax(row, entry, BUDGET) for row in last]
            direct = [mx.argmax(weight.astype(mx.float32) @ row).item() for row in last]
            assert expected == direct and expected[0] == 0
            reads = []
            fromfile = np.fromfile

            def track(source, *, dtype, count):
                reads.append((source.tell(), count))
                return fromfile(source, dtype=dtype, count=count)

            monkeypatch.setattr(np, "fromfile", track)
            assert decode14._argmax_many(last, entry, BUDGET) == expected
            assert reads == [(6, 12), (30, 12), (54, 12), (78, 8)]
            corrupted = np.array(last)
            corrupted[3, 2] = np.nan
            with pytest.raises(FloatingPointError):
                decode14._argmax_many(mx.array(corrupted), entry, BUDGET)


@pytest.mark.parametrize("count,length", [(True, 2), (False, 2), (-1, 2), (0, 2), (2.0, 2),
                                          ("2", 2), (None, 2), (3, 2), (18, 20)])
def test_invalid_count_rejected_before_file_access(count, length, monkeypatch):
    monkeypatch.setattr(decode14, "_checkpoint", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="posiciones"):
        decode14.next_tokens(np.zeros((1, length, 5120), np.float32), None, None, BUDGET, count)


def test_projection_resolves_close_logits_in_fp32_and_rejects_nan(monkeypatch, tmp_path):
    import mlx.core as mx

    monkeypatch.setattr(shard14, "WIDTH", 2)
    monkeypatch.setattr(shard14, "VOCAB", 3)
    monkeypatch.setattr(decode14, "PROJECTION_ROWS", 1)
    with mx.stream(mx.cpu):
        last = mx.array([1, 1], dtype=mx.bfloat16)
        weight = mx.array([[1, 0], [1, .001], [-1, 0]], dtype=mx.bfloat16)
        path = tmp_path / "head"
        path.write_bytes(b"offset" + np.asarray(weight.view(mx.uint16)).tobytes())
        with path.open("rb") as stream:
            entry = (stream, 6, (3, 2))
            assert decode14._argmax(last, entry, BUDGET) == 1
            with pytest.raises(FloatingPointError):
                decode14._argmax(mx.array([float("nan"), 0]), entry, BUDGET)
            with pytest.raises(ValueError, match="truncada"):
                decode14._argmax(last, (stream, 8, entry[2]), BUDGET)


@pytest.mark.parametrize("x", [None, [], np.ones((1, 5120), np.float32), np.ones((1, 1, 5120), np.float16),
                               np.zeros((1, 0, 5120), np.float32), np.zeros((2, 1, 5120), np.float32),
                               np.full((1, 1, 5120), np.inf, np.float32), np.zeros((1, 1, 5119), np.float32),
                               np.zeros((1, 385, 5120), np.float32)])
def test_bad_hidden_rejected_before_file_access(x, monkeypatch):
    monkeypatch.setattr(decode14, "_checkpoint", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError):
        decode14.next_token(x, None, None, BUDGET)


def test_rejects_invalid_budgets_and_tampered_files(batches, adapter, monkeypatch, tmp_path):
    import mlx.core as mx

    path, digest = adapter
    hidden = batches[1][0][0]
    monkeypatch.setattr(shard14, "blocked_forward", Mock(side_effect=AssertionError))
    for bad in (True, False, 1.5, -1, 0):
        with pytest.raises(ValueError):
            decode14.next_token(hidden, path, digest, bad)
    with pytest.raises(MemoryError):
        decode14.next_token(hidden, path, digest, 1)
    with pytest.raises(ValueError):
        decode14.next_token(hidden, path, "0" * 64, BUDGET)
    symlink = tmp_path / "link"
    symlink.symlink_to(path)
    with pytest.raises(ValueError):
        decode14.next_token(hidden, symlink, digest, BUDGET)
    for file in path.iterdir():
        raw = file.read_bytes()
        file.write_bytes(raw + b" ")
        with pytest.raises(ValueError):
            decode14.next_token(hidden, path, digest, BUDGET)
        file.write_bytes(raw)
    monkeypatch.setattr(mx, "get_active_memory", lambda: BUDGET)
    with pytest.raises(MemoryError):
        decode14.next_token(hidden, path, digest, BUDGET)


def test_bad_tensor_even_with_valid_hashes(batches, adapter, monkeypatch):
    import mlx.core as mx

    path, _ = adapter
    weights = path / train14.ADAPTER
    params = mx.load(weights)
    mx.eval(params)
    params.pop(next(iter(params)))
    mx.save_safetensors(weights, params)
    manifest = path / train14.MANIFEST
    data = json.loads(manifest.read_bytes())
    data["adapter_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))
    monkeypatch.setattr(shard14, "blocked_forward", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="LoRA"):
        decode14.next_token(batches[1][0][0], path, hashlib.sha256(manifest.read_bytes()).hexdigest(), BUDGET)


def test_6500_mib_cap_peak_guard_and_restoration(batches, adapter, monkeypatch):
    import mlx.core as mx

    path, digest = adapter
    hidden = batches[1][0][0]
    old_limit = mx.get_memory_limit()
    monkeypatch.setattr(mx, "device_info", lambda: dict(memory_size=16 << 30, max_recommended_working_set_size=12 << 30))
    assert decode14._budget(10 << 30) == min(old_limit, 2400 << 20) - train14.RESERVE
    monkeypatch.setattr(decode14.stream14, "_memory", lambda: (12 << 30, 0))
    assert decode14._budget(10 << 30) == min(old_limit, 6500 << 20) - train14.RESERVE
    monkeypatch.setattr(mx, "get_peak_memory", lambda: (6500 << 20) + 1)
    monkeypatch.setattr(shard14, "blocked_forward", lambda *a, **kw: [hidden])
    monkeypatch.setattr(shard14, "load_stage", Mock(side_effect=AssertionError))
    with pytest.raises(MemoryError):
        decode14.next_token(hidden, path, digest, 10 << 30)
    assert mx.get_memory_limit() == old_limit


def test_reserve_uses_available_memory_and_only_two_blocks(monkeypatch):
    import mlx.core as mx

    block = 550_537_216
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx, "device_info", lambda: dict(memory_size=16 << 30, max_recommended_working_set_size=12 << 30))
    monkeypatch.setattr(shard14, "stage_bytes", lambda *_: 4 * block)
    assert decode14._budget(5 << 30) == (2400 - 1024) << 20
    monkeypatch.setattr(decode14.stream14, "_memory", lambda: (block + train14.RESERVE + (128 << 20) - 1, 0))
    with pytest.raises(MemoryError):
        decode14._budget(5 << 30)

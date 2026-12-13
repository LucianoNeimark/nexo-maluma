"""Tiny, synthetic, CPU-only checks for the optional stage C training path."""
import weakref
from unittest.mock import Mock

import numpy as np
import pytest

from nexo.drafts import decode14, lowmem14, shard14, train14
from test_drafts_shard14 import mini
from test_drafts_train14 import batches

GIB = 1 << 30


@pytest.fixture(autouse=True)
def cpu_only():
    import mlx.core as mx

    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


@pytest.mark.parametrize("layers", [1, 2])
def test_groups_match_reference_and_release_weights(batches, tmp_path, monkeypatch, layers):
    import mlx.core as mx

    _, rows = batches
    ref = tmp_path / "full"
    out = tmp_path / "grouped"
    full = train14.tune(rows, rows[::-1], 3, ref, 2 * GIB, block_layers=4)
    loaded, tiles, events = [], [], []
    original, read = lowmem14._load_group, lowmem14._read

    def watch_groups(config, entries, lo, hi, params):
        assert 44 <= lo < hi <= 48 and hi - lo <= layers
        assert all(r() is None for r in loaded)
        group = original(config, entries, lo, hi, params)
        loaded.append(weakref.ref(group))
        return group

    def watch_head(entry, shape, first=0, count=None):
        if shape == (shard14.VOCAB, shard14.WIDTH):
            assert 0 < count <= 11
            assert loaded[-1]() is None
            tiles.append((first, count))
        return read(entry, shape, first, count)

    monkeypatch.setattr(lowmem14, "_load_group", watch_groups)
    monkeypatch.setattr(lowmem14, "_read", watch_head)
    monkeypatch.setattr(lowmem14, "HEAD_ROWS", 11)
    before = mx.get_memory_limit()
    result = lowmem14.tune(rows, rows[::-1], 3, out, 2 * GIB, events.append, block_layers=layers)
    assert mx.get_memory_limit() == before
    assert events == [1, 2, 3]
    assert all(r() is None for r in loaded)
    assert len(loaded) == (4 // layers) * (4 + 3 * 2)
    assert tiles == [(0, 11), (11, 11), (22, 11), (33, 11), (44, 4)] * 10
    assert result["block_layers"] == layers and result["reserve_bytes"] == GIB
    assert result["resident_bytes"] < full["resident_bytes"]
    assert 0 < result["active_bytes"] <= result["peak_bytes"] <= result["budget_bytes"]
    assert result["trained_tokens"] == full["trained_tokens"]
    assert result["before"] == pytest.approx(full["before"])
    assert result["after"] == pytest.approx(full["after"])
    assert (out / train14.CONFIG).read_bytes() == (ref / train14.CONFIG).read_bytes()
    assert not out.stat().st_mode & 0o077
    assert train14.verify_checkpoint(out, result["manifest_sha256"])["steps"] == 3
    monkeypatch.setattr(decode14, "RUNS", tmp_path.resolve())
    assert decode14._checkpoint(out.resolve(), result["manifest_sha256"]) == (out / train14.ADAPTER).read_bytes()
    expected, actual = mx.load(ref / train14.ADAPTER), mx.load(out / train14.ADAPTER)
    assert len(actual) == 16 and actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(np.array(actual[key]), np.array(expected[key]))


def test_budget_caps_and_chosen_group_before_allocating(monkeypatch):
    import mlx.core as mx

    # Pinned Qwen2.5 geometry, no access to the actual shards.
    layer = 550_537_216
    norm = 2 * 5120
    stage = 17 * layer + norm + 152064 * norm
    monkeypatch.setattr(shard14, "stage_bytes", lambda _, index: stage if index == 2 else 4 * layer)
    monkeypatch.setattr(shard14, "load_stage", Mock(side_effect=AssertionError))
    monkeypatch.setattr(mx, "device_info", lambda: dict(memory_size=16 * GIB,
                                                      max_recommended_working_set_size=10 * GIB))
    monkeypatch.setattr(mx, "get_memory_limit", lambda: 3 * GIB)
    for requested in (0, 2, 4, 8):
        metrics = lowmem14.limits(8 * GIB, block_layers=requested)
        assert metrics["block_layers"] == 2 and metrics["budget_bytes"] == 3 * GIB
        assert metrics["weights_bytes"] == stage
        assert metrics["resident_bytes"] == 2 * layer + norm < (1300 << 20)
        assert metrics["reserve_bytes"] == GIB
    assert lowmem14.limits(3 * GIB, 1)["block_layers"] == 1
    for layers in (1, 2):
        minimum = layers * layer + norm + GIB
        assert lowmem14.limits(minimum)["block_layers"] == layers
        if layers == 2:
            assert lowmem14.limits(minimum - 1)["block_layers"] == 1
        else:
            with pytest.raises(ValueError, match="MiB"):
                lowmem14.limits(minimum - 1)


@pytest.mark.parametrize("layers", [True, -1, 9, 1.0, "4", None])
def test_invalid_limits_before_io(layers, monkeypatch):
    monkeypatch.setattr(shard14, "stage_bytes", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="capas"):
        lowmem14.limits(3 * GIB, layers)
    with pytest.raises(ValueError, match="presupuesto"):
        lowmem14.limits(False)


def test_reject_unsafe_training_arguments(tmp_path, monkeypatch):
    rows = [(np.zeros((1, 2, 5120), np.float32), [1])]
    monkeypatch.setattr(shard14, "stage_bytes", Mock(side_effect=AssertionError))
    for invalid in (True, 0, 65):
        with pytest.raises(ValueError, match="pasos"):
            lowmem14.tune(rows, rows, invalid, tmp_path / "out", 3 * GIB)
    with pytest.raises(ValueError, match="existe"):
        lowmem14.tune(rows, rows, 2, tmp_path, 3 * GIB)
    with pytest.raises(ValueError, match="Etiquetas"):
        lowmem14.tune(rows, [(rows[0][0], [152064])], 2, tmp_path / "out", 3 * GIB)


@pytest.mark.parametrize("failure", ["active", "checksum", "peak", "nan", "callback", "changed"])
def test_failures_do_not_publish_or_leave_lower_limit(batches, tmp_path, monkeypatch, failure):
    import mlx.core as mx

    _, rows = batches
    old_limit = mx.get_memory_limit()
    original = set(tmp_path.iterdir())
    events = []
    target = tmp_path / "out"
    if failure == "active":
        monkeypatch.setattr(mx, "get_active_memory", lambda: GIB)
        monkeypatch.setattr(shard14, "load_stage", Mock(side_effect=AssertionError))
        error = MemoryError
    elif failure == "checksum":
        file = sorted(tmp_path.glob("*.safetensors"))[-1]
        file.write_bytes(file.read_bytes() + b"x")
        error = ValueError
    elif failure == "peak":
        monkeypatch.setattr(mx, "get_peak_memory", lambda: 2 * GIB + 1)
        monkeypatch.setattr(lowmem14, "_load_group", Mock(side_effect=AssertionError))
        error = MemoryError
    elif failure == "nan":
        monkeypatch.setattr(mx.fast, "cross_entropy", lambda *_: mx.array([float("nan")]))
        error = FloatingPointError
    elif failure == "callback":
        error = InterruptedError
    else:
        error = ValueError

    def report(step):
        events.append(step)
        if failure == "callback":
            raise InterruptedError
        if failure == "changed":
            file = sorted(tmp_path.glob("*.safetensors"))[-1]
            with file.open("ab") as stream:
                stream.write(b"x")

    with pytest.raises(error):
        lowmem14.tune(rows, rows, 1, target, 2 * GIB, report)
    assert events == ([1] if failure in ("callback", "changed") else [])
    assert set(tmp_path.iterdir()) == original
    assert mx.get_memory_limit() == old_limit


def test_streamed_head_matches_full_gradient_with_prompt_and_uneven_tiles(mini, tmp_path, monkeypatch):
    import mlx.core as mx

    monkeypatch.setattr(lowmem14, "HEAD_ROWS", 7)
    with shard14._reader(tmp_path, 2) as (_, entries):
        hidden = mx.random.normal((1, 37, 16)).astype(mx.bfloat16)
        labels = [0, 20, 47, 6, 9]
        entry = entries["lm_head.weight"]

        def reference(x):
            logits = mini.lm_head(x[:, -len(labels):]).astype(mx.float32)
            return mx.fast.cross_entropy(logits, mx.array([labels])).mean()

        expected, expected_dh = mx.value_and_grad(reference)(hidden)
        loss, dh = lowmem14._head(entry, hidden, labels, True, 2 * GIB)
        assert loss == pytest.approx(expected.item())
        assert mx.array_equal(dh, expected_dh).item()
        assert mx.all(dh[:, :-len(labels)] == 0).item()
        with pytest.raises(ValueError):
            lowmem14._read(entry, (48, 16), 47, 2)
        with pytest.raises(ValueError):
            lowmem14._read(entry, (48, 16), 0, 8)

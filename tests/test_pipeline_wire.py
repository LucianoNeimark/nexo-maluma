"""The compact wire format must never perturb a value, including signed zero."""
import struct

import numpy as np
import pytest

from nexo.pipeline import transport
from nexo.pipeline.transport import pack_frame, unpack_frame


def test_exact_mixed_bundle_prefers_bfloat_and_preserves_bits():
    # BF16 includes signed zeros, subnormals, and values outside the FP16 range.
    bf = np.array([0, 0x80000000, 0x00010000, 0x7f7f0000], "<u4").view("<f4")
    half = np.array([-0., 0., 1.001, 65504, 2**-24], "<f2").astype("<f4")
    tensors = {
        "x": np.tile(bf, (2, 3, 640))[:, ::-1, :],
        "dy": np.tile(half, (2, 1, 180))[:, :, ::-1],
        "both": np.ones((1, 2, 896), np.float32),
        "wide": np.array([[[np.pi, 1e37]]], dtype=np.float32),
        "ids": np.array([[32, 33]], dtype=np.int32),
        "adapter": np.ones((2, 4), np.float32),
        "data": np.zeros((1, 1, 3, 2), np.uint8),
    }
    meta = {"kind": "result", "output": {"revision": "test"}}
    frame = pack_frame(meta, tensors, compact=True)
    assert frame[:6] == b"NXC1\x00\x07"
    assert frame[6:13] == bytes([1, 2, 1, 0, 0, 0, 0])
    assert len(frame) < len(transport.pack(meta, tensors)) * 0.51
    for raw in (frame, bytearray(frame)):
        actual, arrays = unpack_frame(raw, compact=True)
        assert actual == meta and arrays.keys() == tensors.keys()
        for name, x in tensors.items():
            y = arrays[name]
            assert (y.dtype, y.shape, y.tobytes()) == (x.dtype, x.shape, x.tobytes())
    with pytest.raises(ValueError):
        unpack_frame(frame)


def test_all_finite_fp16_patterns_round_trip():
    words = np.arange(2**16, dtype="<u2").view("<f2")
    x = words[np.isfinite(words)].astype("<f4").reshape(1, 1, -1)
    frame = pack_frame({}, {"dx": x}, compact=True)
    assert frame[6] == 2
    _, out = unpack_frame(frame, compact=True)
    assert x.tobytes() == out["dx"].tobytes()


def test_legacy_and_inexact_fallback():
    arrays = {"x": np.ones((1, 3, 12), np.float32)}
    legacy = transport.pack({}, arrays)
    assert pack_frame({}, arrays) == legacy
    assert unpack_frame(legacy, compact=True)[1]["x"].tobytes() == arrays["x"].tobytes()
    for bits in (1, 0x80000001, 0x3f800001, 0x7f7fffff):
        arrays["x"].view("<u4")[0, 1, 1] = bits
        assert pack_frame({}, arrays, compact=True) == transport.pack({}, arrays)
    assert pack_frame({}, {}, compact=True) == transport.pack({}, {})


def wrapped(x, tag):
    return b"NXC1" + struct.pack("!HB", 1, tag) + transport.pack({}, {"x": x})


@pytest.mark.parametrize("tag,word", [(1, 0x7f80), (1, 0xffc0), (2, 0x7c00), (2, 0xfc01)])
def test_nonfinite_input_and_encoded_words(tag, word):
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            pack_frame({}, {"x": np.full((1, 1, 1), bad, np.float32)}, compact=True)
    with pytest.raises(ValueError):
        unpack_frame(wrapped(np.array([word], "<u2").view("u1").reshape(1, 1, 1, 2), tag),
                     compact=True)


def test_malformed_envelopes():
    x = np.zeros((1, 1, 4, 2), np.uint8)
    valid = wrapped(x, 1)
    for bad in (valid[:5], valid[:-1], valid + b"x", wrapped(x, 0), wrapped(x, 3),
                wrapped(x.astype(np.int32), 1), wrapped(x[..., 0], 1), wrapped(x[..., :1], 2),
                b"NXC1\x00\x02\x01\x01" + valid[7:], b"NXC1\x00\x01\x01" + valid):
        with pytest.raises(ValueError):
            unpack_frame(bad, compact=True)


def test_both_frame_limits_enforced_before_expansion(monkeypatch):
    x = np.zeros((1, 2, 512), np.float32)
    legacy = transport.pack({}, {"x": x})
    small = pack_frame({}, {"x": x}, compact=True)
    monkeypatch.setattr(transport, "MAX_FRAME", len(legacy))
    assert pack_frame({}, {"x": x}, compact=True) == legacy
    monkeypatch.setattr(transport, "MAX_FRAME", len(small))
    with pytest.raises(ValueError):
        unpack_frame(small, compact=True)
    with pytest.raises(ValueError):
        pack_frame({}, {"x": x}, compact=True)
    monkeypatch.setattr(transport, "MAX_FRAME", len(small) - 1)
    with pytest.raises(ValueError):
        unpack_frame(small, compact=True)

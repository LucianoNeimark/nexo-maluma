"""Use the pinned offline conversion, including its actual quantized tensors."""
import io

import numpy as np
import pytest

from nexo.pipeline import manifest
from nexo.weights import REVISION, SHA256, WEIGHTS


@pytest.mark.parametrize("cuts", [
    [], [0, 24, 24], [0, 12, 10, 24], [1, 24], [0, 8, 23], [0, 1.0, 24], [False, 24],
])
def test_invalid_cuts(cuts):
    with pytest.raises(ValueError):
        manifest.build(cuts)


def test_truncated_and_modified_weights():
    with pytest.raises(ValueError, match="Cabecera"):
        manifest.inventory(io.BytesIO((1 << 24).to_bytes(8, "little")))
    header = b'{"x":{"dtype":"U32","data_offsets":[0,4],"shape":[1]}}'
    prefix = len(header).to_bytes(8, "little") + header
    with pytest.raises(ValueError, match="truncados"):
        manifest.inventory(io.BytesIO(prefix + b"abc"))
    with pytest.raises(ValueError, match="revisión"):
        manifest.inventory(io.BytesIO(prefix + b"abcd"))


weights = pytest.mark.skipif(not (WEIGHTS / "model.safetensors").exists(),
                             reason="Ejecutá ./nexo.sh setup para las pruebas de Qwen.")


@weights
@pytest.mark.parametrize("cuts", [[0, 12, 24], [0, 8, 16, 24]])
def test_pinned_manifest(cuts):
    spec = manifest.build(cuts)
    assert spec["schema"] == "nexo.split.v1"
    assert spec["revision"] == REVISION and spec["sha256"] == SHA256
    assert spec["quantization"] == {"bits": 4, "group_size": 64}
    assert spec["head"] == {"tied": True, "rows": [32, 33, 34, 35]}
    assert len(spec["tensors"]) == 628
    assert all(len(t["sha256"]) == 64 for t in spec["tensors"].values())
    assert [i for s in spec["stages"] for i in range(s["from"], s["to"] + 1)] == list(range(24))
    # 4 output rows, each with 112 uint32 weights, 14 fp16 scales and 14 fp16 biases.
    extra = 4 * (112 * 4 + 28 * 2)
    assert sum(s["bytes"] for s in spec["stages"]) == sum(
        t["bytes"] for t in spec["tensors"].values()) + extra


@weights
def test_only_local_tensors_and_tied_rows(monkeypatch):
    from nexo.pipeline import model

    original = model.safe_open
    requests = []

    class Reader:
        def __init__(self, *args, **kwargs):
            self.file = original(*args, **kwargs)

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def get_tensor(self, key):
            requests.append((key, None))
            return self.file.get_tensor(key)

        def get_slice(self, key):
            reader = self.file.get_slice(key)

            class Slice:
                def __getitem__(self, rows):
                    requests.append((key, rows))
                    return reader[rows]
            return Slice()

    monkeypatch.setattr(model, "safe_open", Reader)
    for index in range(3):
        requests.clear()
        stage = model.Stage([0, 8, 16, 24], index)
        assert len(stage.layers) == 8
        assert len(stage.projections) == 16
        expected = {k for k, t in stage.manifest["tensors"].items() if t["stage"] == index}
        assert {k for k, rows in requests if rows is None} == expected
        slices = [(k, rows) for k, rows in requests if rows is not None]
        if index == 2:
            assert len(slices) == 3 and stage.head.shape == (4, 896)
            assert all(k.startswith("model.embed_tokens.") and rows == slice(32, 36)
                       for k, rows in slices)
        else:
            assert not slices
        del stage


@weights
def test_split_logits_against_unmodified_mvp():
    import mlx.core as mx
    from nexo.model import Model, finish
    from nexo.pipeline.encoding import encode
    from nexo.pipeline.model import Stage

    texts = ["Me cobraron dos veces", "Mi pedido no llegó a la dirección que indiqué 😟"]
    reference = Model()
    seqs = [reference.encode(text) for text in texts]
    assert encode(texts) == seqs
    logits = np.array(finish(reference.net, *reference._prefix(seqs), reference.head))
    del reference
    mx.clear_cache()
    lengths = np.array([len(s) for s in seqs], np.int32)
    tokens = np.array([s + [0] * (max(lengths) - len(s)) for s in seqs], np.int32)
    y = tokens
    for i in range(2):
        stage = Stage([0, 12, 24], i)
        y = stage.forward(y, lengths - 1, None)
        del stage
    np.testing.assert_allclose(y, logits, rtol=1e-5, atol=1e-5)


@weights
def test_barrier_and_exact_adam_restore():
    from nexo.pipeline.model import Stage

    stage = Stage([0, 1, 24], 0)
    batch = (np.array([[32, 33, 34]], np.int32), np.array([2], np.int32), None)
    dy = np.random.default_rng(200).normal(size=(1, 3, 896)).astype(np.float32)
    with pytest.raises(ValueError):
        stage.backward(*batch, dy * np.nan)
    stage.backward(*batch, dy)
    g1 = stage.gradients()
    with pytest.raises(ValueError):
        stage.state()
    with pytest.raises(ValueError):
        stage.update(2)
    # Evaluate the second VJP separately, including its FP16 rounding.
    standalone = Stage([0, 1, 24], 0)
    standalone.backward(*batch, -dy / 2)
    stage.backward(*batch, -dy / 2)
    np.testing.assert_array_equal(stage.gradients(), (g1 + standalone.gradients()) / 2)
    stage.update(2)
    state = stage.state()
    assert state["step"][0] == 1 and np.any(state["b"] != 0)
    replica = Stage([0, 1, 24], 0)
    for bad in ({"b": state["b"] * np.nan}, {"v": -np.ones_like(state["v"])},
                {"seed": state["seed"] + 1}, {"m": state["m"][:-1]}):
        with pytest.raises(ValueError):
            replica.restore(state | bad)
    replica.restore(state)
    for s in (stage, replica):
        s.backward(*batch, dy)
        s.update(1)
    for key, expected in stage.state().items():
        np.testing.assert_array_equal(replica.state()[key], expected)

"""Optional integration with the 7f9719c draft engine, miniature BF16 CPU fixture."""
import pytest

train14 = pytest.importorskip("nexo.drafts.train14")
from test_drafts_train14 import batches, mini


def test_reloaded_c_scores_match_full_model_after_lora(tmp_path, mini, batches, monkeypatch):
    import mlx.core as mx
    from mlx_lm.tuner.utils import load_adapters
    from nexo.drafts import stream14
    from nexo.pipeline.guide_decode import _score

    tokens, rows = batches
    path = tmp_path / "tuned"
    budget = 2 << 30
    run = train14.tune(rows, rows, 3, path, budget, block_layers=4)
    manifest = train14.verify_checkpoint(path, run["manifest_sha256"])
    limits = train14.limits(budget, 4)
    monkeypatch.setattr(stream14, "_memory", lambda: (budget, 0))
    model = load_adapters(mini, path)
    model.eval()
    for ids, (hidden, _) in zip(tokens, rows):
        reference = mx.argmax(model(mx.array(ids)), axis=-1)[0].tolist()
        actual, peak = _score(hidden, len(reference), path, manifest, limits, 0)
        assert actual == reference and 0 < peak <= budget
    monkeypatch.setattr(stream14, "_memory", lambda: (budget, 1))
    with pytest.raises(MemoryError):
        _score(rows[0][0], 1, path, manifest, limits, 0)
    monkeypatch.setattr(stream14, "_memory", lambda: (budget, 0))
    (path / train14.ADAPTER).write_bytes(b"changed")
    with pytest.raises(ValueError, match="adaptador"):
        _score(rows[0][0], 1, path, manifest, limits, 0)


def test_complete_synthetic_draft_requires_an_independent_checkpoint_digest(batches, tmp_path, monkeypatch):
    import asyncio
    import numpy as np
    from nexo.drafts import shard14, stream14
    from nexo.pipeline import guide_decode as guide, transport

    _, rows = batches
    path = tmp_path / "checkpoint"
    budget = 2 << 30
    run = train14.tune(rows, rows, 1, path, budget, block_layers=4)
    monkeypatch.setattr(stream14, "_memory", lambda: (budget, 0))
    monkeypatch.setattr(transport, "machine_id", lambda: "c" * 32)
    monkeypatch.setattr(shard14, "WIDTH", 5120)
    monkeypatch.setattr(shard14, "VOCAB", 152064)
    monkeypatch.setattr(train14, "limits", lambda *_: dict(resident_bytes=4096, budget_bytes=budget))

    class Tokenizer:
        eos_token_id = 47

        def apply_chat_template(self, messages, **kwargs):
            assert guide.GUIDE in messages[0]["content"] and messages[1]["content"] == guide.QUESTION
            return [41, 42]

        def encode(self, text, **kwargs):
            assert text == guide.GUIDE
            return [11, 12]

        def decode(self, ids, **kwargs):
            assert ids == [11, 12]
            return "Resultado de prueba"

    class Hub:
        transfer_bytes = 0

        def nodes(self):
            return {"draft14-0": {"machine": "a" * 32}, "draft14-1": {"machine": "b" * 32}}

        async def call(self, node, meta, arrays, timeout):
            i = meta["stage"]
            assert meta["step"] == 0 and arrays["x"].shape[1] == 4
            self.transfer_bytes += 50
            return (dict(cuts=list(guide.CUTS), revision=shard14.REVISION, stage=i, pid=1,
                         budget_bytes=100, peak_bytes=45), {"x": np.ones((1, 4, 5120), np.float32)})

    def packed(x, count, output, manifest, limits, swaps):
        assert x.shape == (1, 4, 5120) and count == 3 and output == path
        assert manifest["adapter_sha256"] == run["adapter_sha256"]
        return [11, 12, 47], 50

    monkeypatch.setattr(guide, "_score", packed)
    hub = Hub()
    with pytest.raises(ValueError, match="SHA-256"):
        asyncio.run(guide.demo(hub, Tokenizer(), path, "0" * 64, budget_bytes=budget))
    assert hub.transfer_bytes == 0
    result = asyncio.run(guide.demo(hub, Tokenizer(), path, run["manifest_sha256"], budget_bytes=budget))
    assert result["accepted"] == 2 and result["passes"] == 1 and result["synthetic"] is True
    assert result["transfer_bytes"] == 100 and result["peak_bytes"] == [45, 45, 50]
    assert result["delivered"] is False and result["draft"] == "Resultado de prueba"

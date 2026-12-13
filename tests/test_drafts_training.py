"""Tiny, offline tests. No weights, training, or mailboxes are required."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from nexo.drafts import finetune, generator


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert kwargs == dict(add_generation_prompt=True, enable_thinking=False, tokenize=True)
        return [10, 20, 30]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        assert text == "privado"
        return [40, 50]


@pytest.fixture
def paths(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(finetune, "RUNS", runs)
    data = runs / "data"
    data.mkdir(parents=True)
    for split in ("train", "valid"):
        row = {"messages": [{"role": "system", "content": "instrucción"},
                            {"role": "user", "content": split},
                            {"role": "assistant", "content": "privado"}]}
        (data / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return tmp_path, data, runs / "adapter"


def test_only_reply_and_eos_are_targets():
    inputs, targets = finetune._encode(Tokenizer(), [("s", "u", "privado")], "train")[0]
    assert inputs == [10, 20, 30, 40, 50]
    assert targets == [40, 50, 99]

    def backbone(x):
        return x

    backbone.embed_tokens = SimpleNamespace(as_linear=lambda x: x)
    projected = finetune._answer_logits(SimpleNamespace(model=backbone),
                                        np.array([inputs]), np.array([targets]))
    assert projected.tolist() == [[30, 40, 50]]


def test_cli_saves_private_standard_adapter(paths, capsys, monkeypatch):
    model, data, output = paths
    for key in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
        monkeypatch.delenv(key, raising=False)
    verified = []
    monkeypatch.setattr(finetune.weights, "verify", verified.append)
    monkeypatch.setattr(generator, "DraftModel", lambda p: SimpleNamespace(model=p, tokenizer=Tokenizer()))

    def train(loaded, train, valid, steps, stage):
        assert verified == [loaded] == [model]
        assert finetune.os.environ["HF_HUB_OFFLINE"] == "1"
        assert not output.exists()
        assert steps == 16
        assert train == valid == [([10, 20, 30, 40, 50], [40, 50, 99])]
        (stage / "adapters.safetensors").write_bytes(b"stub")

    monkeypatch.setattr(finetune, "_train", train)
    assert finetune.main(["--model", str(model), "--data", str(data), "--output", str(output)]) == 0
    assert (output / "adapters.safetensors").read_bytes() == b"stub"
    assert output.stat().st_mode & 0o077 == 0
    config = json.loads((output / "adapter_config.json").read_text())
    assert config["mask_prompt"] and config["batch_size"] == 1
    assert config["num_layers"] == 4 and config["fine_tune_type"] == "lora"
    assert config["lora_parameters"]["keys"] == ["self_attn.q_proj", "self_attn.v_proj"]
    captured = capsys.readouterr()
    assert "privado" not in captured.out + captured.err + json.dumps(config)
    with pytest.raises(finetune.InputError):
        finetune.run(*paths, steps=1)


@pytest.mark.parametrize("content", ["", "privado", "{}", '{"messages":[]}', '{"messages":[1,2,3]}'])
def test_invalid_validation_never_loads_model(paths, content):
    _, data, output = paths
    (data / "valid.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(finetune.InputError, match="valid.jsonl") as error:
        finetune.run(*paths, steps=1)
    assert "privado" not in str(error.value)
    assert not output.exists()


def test_no_truncation_or_external_paths(paths, monkeypatch):
    model, data, output = paths
    monkeypatch.setattr(finetune, "MAX_TOKENS", 5)
    monkeypatch.setattr(finetune, "_load", lambda p: (p, Tokenizer()))
    with pytest.raises(finetune.InputError, match="5 tokens"):
        finetune.run(*paths, steps=1)
    with pytest.raises(finetune.InputError, match="runs/"):
        finetune.run(model, data, model / "outside", 1)
    (data / "link").symlink_to(model)
    with pytest.raises(finetune.InputError, match="runs/"):
        finetune.run(model, data / "link", output, 1)
    with pytest.raises(finetune.InputError, match="positiva"):
        finetune.run(*paths, steps=0)


def test_failure_hides_data_and_discards_partial_adapter(paths, monkeypatch, capsys):
    model, data, output = paths
    monkeypatch.setattr(finetune, "_load", lambda p: (p, Tokenizer()))

    def fail(model, train, valid, steps, stage):
        assert steps == 3
        (stage / "adapters.safetensors").write_bytes(b"partial")
        raise RuntimeError("privado")

    monkeypatch.setattr(finetune, "_train", fail)
    assert finetune.main(["--model", str(model), "--data", str(data),
                          "--output", str(output), "--steps", "3"]) == 1
    assert list(output.parent.iterdir()) == [data]
    captured = capsys.readouterr()
    assert "privado" not in captured.out + captured.err

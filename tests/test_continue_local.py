"""Second-stage warm starts with synthetic CPU tensors only."""
import json
import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import load, save

from nexo.drafts import continue_local as local, finetune as ft, weights


def _write(folder, obj):
    (folder / "source.json").write_text(json.dumps(obj))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "runs"
    parent, data, output = (root / k for k in ("split", "data", "child"))
    monkeypatch.setattr(ft, "RUNS", root)
    monkeypatch.setattr(ft, "_load", Mock(side_effect=AssertionError("Unexpected MLX request")))
    parent.mkdir(parents=True)
    data.mkdir()
    receipt = dict(revision=weights.REVISION, source="a" * 40)
    for part in ("train", "valid"):
        path = data / f"{part}.jsonl"
        messages = [dict(role=r, content="synthetic-" + part) for r in ("system", "user", "assistant")]
        path.write_text(json.dumps({"messages": messages}) + "\n")
        receipt[part] = 1
        receipt[part + "_sha256"] = weights.digest(path)
    _write(data, receipt)
    tensors = {f"model.layers.{i}.{key}.{leaf}": np.full((2, 3), i, dtype=np.float32)
               for i in range(32, 36) for key in ft.LORA["keys"] for leaf in ("lora_a", "lora_b")}
    (parent / "adapters.safetensors").write_bytes(save(tensors))
    (parent / "adapter_config.json").write_text(json.dumps(ft._config(3)))
    receipt.update(source="b" * 40, steps=3,
                   execution=dict(mode="physical_macs", prefix_peak_bytes=[10, 20], transfer_bytes=88),
                   metrics=dict(before=2., after=1., peak_bytes=30))
    for name in ("adapters.safetensors", "adapter_config.json"):
        receipt[name] = weights.digest(parent / name)
    _write(parent, receipt)
    return parent, data, output


@pytest.mark.parametrize("mode", ["physical_macs", "physical_pair", "local_processes"])
def test_cli_keeps_both_sources_and_parent_bytes(trial, monkeypatch, capsys, mode):
    parent, data, output = trial
    receipt = json.loads((parent / "source.json").read_text())
    receipt["execution"]["mode"] = mode
    _write(parent, receipt)
    before = {f.name: weights.digest(f) for f in parent.iterdir()}
    monkeypatch.setattr(ft, "_load", lambda path: (path, None))
    monkeypatch.setattr(ft, "_encode", lambda *args: [([1, 2], [3])])

    def fake_train(model, train, valid, steps, stage, *, initial):
        assert model == weights.WEIGHTS and steps == 20
        assert train == valid == [([1, 2], [3])]
        assert len(initial) == 16
        assert np.all(initial["model.layers.35.self_attn.v_proj.lora_b"] == 35)
        (stage / "adapters.safetensors").write_bytes(save({k: v + 1 for k, v in initial.items()}))
        return dict(before=3., after=2., peak_bytes=44)

    monkeypatch.setattr(ft, "_train", fake_train)
    assert local.main(["--parent", str(parent), "--parent-sha256", before["source.json"],
                       "--data", str(data), "--output", str(output)]) == 0
    assert {f.name: weights.digest(f) for f in parent.iterdir()} == before
    child = json.loads((output / "source.json").read_text())
    assert child["source"] == "a" * 40 and child["steps"] == 20
    assert child["execution"] == dict(mode="local_private", transfer_bytes=0, optimizer_reset=True)
    assert child["parent"] == dict(receipt, manifest_sha256=before["source.json"])
    assert child["metrics"]["peak_bytes"] == 44
    assert child["adapters.safetensors"] == weights.digest(output / "adapters.safetensors")
    assert child["adapters.safetensors"] != before["adapters.safetensors"]
    assert not (output.parent / "active-split").exists()
    assert output.stat().st_mode & 0o077 == 0
    assert "synthetic-" not in json.dumps(child) + capsys.readouterr().out


@pytest.mark.parametrize("target", ["adapter_config.json", "adapters.safetensors", "data/train.jsonl",
                                    "data/valid.jsonl", "manifest", "linked", "existing", "nested",
                                    "outside", "bad_steps"])
def test_mismatched_inputs_never_load_model(trial, target):
    parent, data, output = trial
    kwargs = {"steps": 1}
    if target == "linked":
        output.symlink_to(parent)
    elif target == "existing":
        output.mkdir()
    elif target == "nested":
        output = parent / "nested"
    elif target == "outside":
        output = parent.parent.parent / "outside"
    elif target == "bad_steps":
        kwargs["steps"] = 65
    elif target == "manifest":
        kwargs["parent_sha256"] = "0" * 64
    else:
        path = (data.parent if target.startswith("data/") else parent) / target
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ft.InputError):
        local.run(parent, data, output, **kwargs)
    ft._load.assert_not_called()


@pytest.mark.parametrize("bad", ["mode", "peaks", "metrics", "revision", "config", "missing",
                                 "extra", "nonfinite", "integer", "corpus", "null_hash"])
def test_incompatible_parent_even_when_hash_is_updated(trial, bad):
    parent, data, output = trial
    receipt = json.loads((parent / "source.json").read_text())
    if bad == "mode":
        receipt["execution"]["mode"] = "local_private"
    elif bad == "peaks":
        receipt["execution"]["prefix_peak_bytes"] = [1]
    elif bad == "metrics":
        receipt["metrics"]["after"] = float("nan")
    elif bad == "revision":
        receipt["revision"] = "c" * 40
    elif bad == "corpus":
        source = json.loads((data / "source.json").read_text())
        source["train"] += 1
        _write(data, source)
    elif bad == "null_hash":
        receipt["adapters.safetensors"] = None
    elif bad == "config":
        path = parent / "adapter_config.json"
        path.write_text(json.dumps(dict(ft._config(3), fine_tune_type="full")))
        receipt[path.name] = weights.digest(path)
    else:
        path = parent / "adapters.safetensors"
        tensors = load(path.read_bytes())
        name = next(iter(tensors))
        if bad == "missing":
            del tensors[name]
        elif bad == "extra":
            tensors["model.embed_tokens.weight"] = tensors[name]
        elif bad == "integer":
            tensors[name] = tensors[name].astype(np.int32)
        elif bad == "nonfinite":
            tensors[name] = np.full_like(tensors[name], np.nan)
        path.write_bytes(save(tensors))
        receipt[path.name] = weights.digest(path)
    _write(parent, receipt)
    with pytest.raises(ft.InputError):
        local.run(*trial, 1)
    ft._load.assert_not_called()
    assert not output.exists()


def test_load_exact_trainables_only_before_optimizer():
    model = Mock()
    a = "model.layers.32.self_attn.q_proj.lora_a"
    b = "model.layers.32.self_attn.q_proj.lora_b"
    expected = {a: np.zeros((2, 3), np.float32), b: np.zeros((3, 4), np.float32)}
    initial = {k: v + 2 for k, v in expected.items()}
    for actual in ({a: initial[a]}, dict(initial, extra=initial[b]),
                   {**initial, a: initial[b]}, {**initial, b: initial[b].astype(np.float16)}):
        with pytest.raises(ft.InputError):
            ft._restore(model, expected, actual)
    with pytest.raises(ft.InputError):
        ft._restore(model, {"weight": initial[a]}, {"weight": initial[a]})
    model.load_weights.assert_not_called()
    ft._restore(model, expected, initial)
    model.load_weights.assert_called_once_with(list(initial.items()), strict=False)


def test_warm_start_installs_after_lora_before_adam(monkeypatch):
    # Provide tiny import stubs and stop before constructing a real optimizer.
    for name in ("mlx", "mlx.core", "mlx.nn", "mlx.optimizers", "mlx.utils",
                 "mlx_lm", "mlx_lm.tuner", "mlx_lm.tuner.utils"):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            package, child = name.rsplit(".", 1)
            setattr(sys.modules[package], child, module)
    core = sys.modules["mlx.core"]
    core.random = Mock()
    core.set_cache_limit = Mock()
    core.array = np.asarray
    sys.modules["mlx.utils"].tree_flatten = lambda values: values.items()
    order = []
    model = Mock()
    model.freeze.side_effect = lambda: order.append("freeze")
    key = "model.layers.32.self_attn.q_proj.lora_a"
    model.trainable_parameters.return_value = {key: np.zeros((2, 3), np.float32)}
    previous = {key: np.ones((2, 3), np.float32)}
    sys.modules["mlx_lm.tuner.utils"].linear_to_lora_layers = lambda *args: order.append("lora")
    model.load_weights.side_effect = lambda *args, **kwargs: order.append("load")

    def stop(**kwargs):
        order.append("adam")
        raise StopIteration

    sys.modules["mlx.optimizers"].Adam = stop
    with pytest.raises(StopIteration):
        ft._train(model, [], [], 0, None, initial=previous)
    assert order == ["freeze", "lora", "load", "adam"]
    model.load_weights.assert_called_once_with(list(previous.items()), strict=False)

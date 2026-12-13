"""Fictitious receipts and LoRA tensors, entirely offline and CPU only."""
import json

import numpy as np
import pytest
from safetensors.numpy import load, save

from nexo.drafts.weights import MODEL, REVISION, digest
from scripts.compare_drafts import CONFIG, TENSORS, compare, main


def _receipt(folder, **changes):
    path = folder / "source.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    info.update({name: digest(folder / name) for name in (CONFIG, TENSORS)})
    info.update(changes)
    path.write_text(json.dumps(info))


@pytest.fixture
def pair(tmp_path):
    single, split = tmp_path / "adapter", tmp_path / "split"
    cfg = dict(model=MODEL, revision=REVISION, fine_tune_type="lora", num_layers=4,
               lora_parameters=dict(keys=["self_attn.q_proj", "self_attn.v_proj"], rank=8,
                                    scale=8.0, dropout=0.0),
               batch_size=1, iters=20, seed=42, mask_prompt=True)
    arrays = {}
    for i in range(32, 36):
        for key, width in (("q_proj", 4096), ("v_proj", 1024)):
            name = f"model.layers.{i}.self_attn.{key}."
            arrays[name + "lora_a"] = np.ones((2560, 8), dtype=np.float32)
            arrays[name + "lora_b"] = np.ones((8, width), dtype=np.float32)
    raw = save(arrays)
    for folder in (single, split):
        folder.mkdir()
        (folder / CONFIG).write_text(json.dumps(cfg))
        (folder / TENSORS).write_bytes(raw)
        _receipt(folder, train=20, valid=4, steps=20, source="a" * 40, revision=REVISION,
                 train_sha256="b" * 64, valid_sha256="c" * 64,
                 metrics=dict(before=2.0, after=1.0, peak_bytes=4000 if folder == single else 1000))
    _receipt(split, execution=dict(mode="physical_macs", prefix_peak_bytes=[2000, 1500], transfer_bytes=456))
    return single, split


def test_json_report_compares_same_experiment(pair, capsys):
    a, b = pair
    main(["--single", str(a), "--split", str(b), "--single-ms", "16000", "--split-ms", "20000"])
    data = json.loads(capsys.readouterr().out)
    assert data["mode"] == "physical_macs" and data["transfer_bytes"] == 456
    assert data["manifest_sha256"] == {"single": digest(a / "source.json"), "split": digest(b / "source.json")}
    assert data["timing"]["speedup"] == 0.8 and not data["timing"]["faster"]
    assert data["mlx"]["stage_peak_bytes"] == [2000, 1500, 1000]
    assert data["mlx"]["per_device_reduction_pct"] == 50
    assert data["lora"]["equal_tensors"] == 16 and data["lora"]["max_abs_delta"] == 0
    assert data["validation_loss"]["after"]["delta"] == 0


def test_two_macs_report_process_peaks_only(pair):
    _receipt(pair[1], execution=dict(mode="physical_pair", prefix_peak_bytes=[2000, 1500], transfer_bytes=123))
    data = compare(*pair, 10, 15)
    assert data["mode"] == "physical_pair" and "dos Mac" in data["notes"][0]
    assert data["mlx"]["per_device_reduction_pct"] is None
    assert data["mlx"]["stage_peak_bytes"] == [2000, 1500, 1000]


def test_local_processes_and_numerical_drift(pair):
    _, split = pair
    path = split / TENSORS
    arrays = load(path.read_bytes())
    arrays[next(iter(arrays))][0, 0] -= 0.125
    path.write_bytes(save(arrays))
    _receipt(split, execution=dict(mode="local_processes", prefix_peak_bytes=[2000, 1500], transfer_bytes=123),
             metrics=dict(before=2.0, after=1.25, peak_bytes=1000))
    data = compare(*pair, 10, 5)
    assert data["mode"] == "local_processes" and data["mlx"]["per_device_reduction_pct"] is None
    assert data["lora"]["equal_tensors"] == 15 and data["lora"]["max_abs_delta"] == 0.125
    assert data["validation_loss"]["after"]["delta"] == 0.25
    assert data["timing"]["faster"]


@pytest.mark.parametrize("changes", [
    {"steps": 21}, {"train_sha256": "d" * 64}, {"valid_sha256": "0" * 64},
    {"source": "d" * 40}, {"revision": "d" * 40}, {"train": 21}, {"parent": {}},
    {"metrics": dict(before=2.0, after=float("nan"), peak_bytes=1)},
    {"execution": dict(mode="physical_macs", prefix_peak_bytes=[100], transfer_bytes=100)},
    {"execution": dict(mode="unknown", prefix_peak_bytes=[100, 100], transfer_bytes=123)},
])
def test_incompatible_experiment_rejected(pair, changes):
    _receipt(pair[1], **changes)
    with pytest.raises(ValueError):
        compare(*pair, 10, 12)


@pytest.mark.parametrize("modification", ["hash", "seed", "type", "shape", "missing", "nan"])
def test_corrupt_or_incompatible_file_rejected(pair, modification):
    folder = pair[1]
    path = folder / TENSORS
    if modification == "hash":
        path.write_bytes(path.read_bytes() + b"!")
    elif modification == "seed":
        config = folder / CONFIG
        config.write_text(json.dumps(dict(json.loads(config.read_text()), seed=43)))
        _receipt(folder)
    else:
        tensors = load(path.read_bytes())
        key = next(iter(tensors))
        if modification == "type":
            tensors[key] = tensors[key].astype(np.float16)
        elif modification == "shape":
            tensors[key] = tensors[key][:1].copy()
        elif modification == "missing":
            del tensors[key]
        else:
            tensors[key][0, 0] = np.nan
        path.write_bytes(save(tensors))
        _receipt(folder)
    with pytest.raises(ValueError):
        compare(*pair, 20, 30)


def test_cli_rejects_bad_times_and_hides_invalid_content(pair, capsys):
    for n in [0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            compare(*pair, n, 5)
    (pair[1] / "source.json").write_text("privado")
    with pytest.raises(SystemExit) as exc:
        main(["--single", str(pair[0]), "--split", str(pair[1]), "--single-ms", "1", "--split-ms", "2"])
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not captured.out and "privado" not in captured.err

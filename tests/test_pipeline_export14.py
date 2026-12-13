"""Full-sized synthetic adapter only. No base model, network, torch or MLX required."""
import hashlib
import json

import numpy as np
import pytest
from safetensors.numpy import load, save

from scripts import split_export14 as portable


def write(path, value):
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def checkpoint(folder, bad=None):
    folder.mkdir()
    rng = np.random.default_rng(17)
    params = {}
    for layer in range(44, 48):
        for key, width in (("q_proj", 5120), ("v_proj", 1024)):
            name = f"model.layers.{layer}.self_attn.{key}.lora_"
            params[name + "a"] = rng.standard_normal((5120, 8), dtype=np.float32) / 64
            params[name + "b"] = rng.standard_normal((8, width), dtype=np.float32) / 64
    if bad == "shape":
        params[name + "b"] = params[name + "b"].T.copy()
    if bad == "missing":
        params.pop(name + "a")
    if bad == "infinite":
        params[name + "a"][0, 0] = np.inf
    if bad == "extra":
        params["other"] = np.ones(3, dtype=np.float32)
    cfg = dict(**portable.BASE, fine_tune_type="lora", num_layers=4, batch_size=1, iters=24,
               seed=42, mask_prompt=True, lora_parameters=dict(rank=8, dropout=0.0, scale=8.0,
               keys=["self_attn.q_proj", "self_attn.v_proj"]))
    if bad == "scale":
        cfg["lora_parameters"]["scale"] = 1
    manifest = dict(**portable.BASE, stage=2, dtype="bfloat16", steps=24, changed_tensors=16,
                    before=2.3, after=1.5, local_note="DO_NOT_COPY",
                    config_sha256=write(folder / "adapter_config.json", cfg),
                    adapter_sha256=write(folder / "adapters.safetensors",
                                         save(params, metadata={"note": "DO_NOT_COPY"})))
    if bad == "null_hash":
        manifest["adapter_sha256"] = None
    if bad == "revision":
        manifest["revision"] = "wrong"
    write(folder / "inbox.json", {"msg": "DO_NOT_COPY"})
    return write(folder / "manifest.json", manifest), params


def test_portable_offline_bundle_preserves_all_projection_outputs(tmp_path, capsys):
    path, out = tmp_path / "source", tmp_path / "bundle"
    source, params = checkpoint(path)
    assert portable.main(["export", str(path), "--output", str(out),
                          "--manifest-sha256", source]) == 0
    receipt = json.loads(capsys.readouterr().out)
    digest = receipt["bundle_sha256"]
    assert portable.main(["verify", str(out), "--bundle-sha256", digest]) == 0
    assert not receipt["base_included"] and receipt["tensors"] == 16
    assert len(list(out.rglob("*.safetensors"))) == 2
    for file in out.rglob("*"):
        if file.is_file():
            assert b"DO_NOT_COPY" not in file.read_bytes() and not (file.stat().st_mode & 0o077)
    config = json.loads((out / "peft/adapter_config.json").read_bytes())
    assert config["base_model_name_or_path"] == "Qwen/Qwen2.5-14B-Instruct"
    assert config["layers_to_transform"] == [44, 45, 46, 47]
    assert config["layers_pattern"] == "layers" and config["target_modules"] == ["q_proj", "v_proj"]
    assert config["lora_alpha"] == 64 and config["r"] == 8 and config["use_rslora"] is False
    weights = load((out / "peft/adapter_model.safetensors").read_bytes())
    mlx = load((out / "mlx/adapters.safetensors").read_bytes())
    x = np.random.default_rng(24).standard_normal((2, 5120), dtype=np.float32)
    for name, a in params.items():
        np.testing.assert_array_equal(a, mlx[name])
        if name.endswith("lora_a"):
            pref = "base_model.model." + name[:-1]
            pa, pb = weights[pref + "A.weight"], weights[pref + "B.weight"]
            expected = 8 * ((x @ a) @ params[name[:-1] + "b"])
            actual = config["lora_alpha"] / config["r"] * ((x @ pa.T) @ pb.T)
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    with pytest.raises(ValueError):
        portable.export(path, source, out)
    with pytest.raises(ValueError):
        portable.verify(out, "0" * 64)
    (out / "peft/adapter_model.safetensors").write_bytes(b"truncated")
    with pytest.raises(ValueError):
        portable.verify(out, digest)


@pytest.mark.parametrize("bad", ["shape", "missing", "extra", "scale", "infinite", "revision",
                                 "null_hash", "wrong_digest", "symlink"])
def test_no_publication_with_incompatible_checkpoint(tmp_path, bad):
    path, out = tmp_path / "source", tmp_path / "bundle"
    source, _ = checkpoint(path, bad)
    if bad == "symlink":
        f = path / "adapters.safetensors"
        f.rename(tmp_path / "outside")
        f.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        portable.export(path, source if bad != "wrong_digest" else "0" * 64, out)
    assert not out.exists()


@pytest.mark.parametrize("issue", [None, "other_file", "tokenizer", "changed_manifest", "archive_digest"])
def test_receive_verified_zip_without_extracting_other_files(tmp_path, issue):
    import zipfile

    path, out = tmp_path / "source", tmp_path / "bundle"
    checkpoint(path)
    members = {k: (path / k).read_bytes()
               for k in ("adapter_config.json", "adapters.safetensors", "manifest.json")}
    token_hash = portable.TOKENIZER_SHA256 if issue != "tokenizer" else "0" * 64
    members["README.md"] = (" ".join(portable.BASE.values()) + " " + token_hash).encode()
    members["SHA256SUMS"] = "".join(
        hashlib.sha256(content).hexdigest() + "  " + key + "\n" for key, content in members.items()
    ).encode()
    if issue == "other_file":
        members["../sibling"] = b"other data"
    if issue == "changed_manifest":
        members["manifest.json"] += b" "
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if issue is None:
        result = portable.from_zip(archive, digest, out)
        assert portable.verify(out, result)["layers"] == [44, 45, 46, 47]
        return
    if issue == "archive_digest":
        digest = "0" * 64
    with pytest.raises(ValueError):
        portable.from_zip(archive, digest, out)
    assert not out.exists() and not (tmp_path / "sibling").exists()

"""Export the 7f9719c Qwen2.5 14B adapter offline. Never copy the inbox or base weights."""
import argparse
import hashlib
import io
import json
import math
import re
import stat
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, save

from nexo.pipeline.large import QWEN14, SHARDS

LAYERS = [44, 45, 46, 47]
PROJECTIONS = {"q_proj": 5120, "v_proj": 1024}
RANK, SCALE = 8, 8
BASE = {k: QWEN14[k] for k in ("model", "revision")}
# SHA-256 of tokenizer.json verified at the same immutable Qwen revision.
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
MAX_JSON = 65536
MAX_WEIGHTS = 4 << 20
FILES = ("mlx/adapter_config.json", "mlx/adapters.safetensors",
         "peft/adapter_config.json", "peft/adapter_model.safetensors")
PEFT = dict(base_model_name_or_path=BASE["model"], revision=BASE["revision"],
            peft_type="LORA", task_type="CAUSAL_LM", inference_mode=True,
            bias="none", r=RANK, lora_alpha=RANK * SCALE, lora_dropout=0.0,
            fan_in_fan_out=False, use_rslora=False, use_dora=False,
            layers_to_transform=LAYERS, layers_pattern="layers", target_modules=list(PROJECTIONS))


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _require(condition):
    if not condition:
        raise ValueError("El paquete no coincide con el ajuste LoRA de Qwen2.5 14B.")


def _read(path, cap, digest):
    _require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= cap)
    with path.open("rb") as f:
        raw = f.read(cap + 1)
    _require(0 < len(raw) <= cap and _sha(raw) == digest)
    return raw


def _config(steps):
    return dict(**BASE, fine_tune_type="lora", num_layers=4, batch_size=1,
                iters=steps, seed=42, mask_prompt=True, lora_parameters={
                    "rank": RANK, "scale": float(SCALE), "dropout": 0.0,
                    "keys": ["self_attn." + k for k in PROJECTIONS]})


def _convert(weights):
    """MLX computes scale * x @ A @ B. PEFT uses alpha/r * (B @ A) with Linear."""
    tensors = load(weights)
    out = {}
    for layer in LAYERS:
        for projection, width in PROJECTIONS.items():
            prefix = f"model.layers.{layer}.self_attn.{projection}.lora_"
            for leaf, shape in (("a", (5120, RANK)), ("b", (RANK, width))):
                w = tensors.pop(prefix + leaf, None)
                _require(w is not None and w.dtype == np.float32 and w.shape == shape
                         and np.isfinite(w).all())
                out["base_model.model." + prefix + leaf.upper() + ".weight"] = w.T.copy()
    _require(not tensors)
    return out


def _package(source, steps, files):
    return dict(schema="nexo.lora14.v1", base=QWEN14, base_shards_sha256=SHARDS,
                base_included=False, tokenizer_reference=BASE, layers=LAYERS, steps=steps,
                training_manifest_sha256=source, sha256={k: _sha(v) for k, v in files.items()})


def verify(folder, digest):
    """Check a handoff against its externally supplied digest, then compare every matrix."""
    folder = Path(folder)
    _require(not folder.is_symlink() and re.fullmatch("[a-f0-9]{64}", digest))
    _require(all(not (folder / d).is_symlink() for d in ("peft", "mlx")))
    _require({p.relative_to(folder).as_posix() for p in folder.rglob("*")}
             == {*FILES, "mlx", "peft", "bundle.json"})
    receipt = json.loads(_read(folder / "bundle.json", MAX_JSON, digest))
    _require(isinstance(receipt, dict) and isinstance(receipt.get("sha256"), dict))
    source, steps = receipt["training_manifest_sha256"], receipt["steps"]
    _require(re.fullmatch("[a-f0-9]{64}", source) and type(steps) is int and 1 <= steps <= 64)
    files = {k: _read(folder / k, MAX_JSON if k.endswith(".json") else MAX_WEIGHTS,
                      receipt["sha256"][k]) for k in FILES}
    _require(receipt == _package(source, steps, files))
    _require(files[FILES[0]] == _json(_config(steps)) and files[FILES[2]] == _json(PEFT))
    native = _convert(files[FILES[1]])
    peft = load(files[FILES[3]])
    _require(native.keys() == peft.keys() and all(peft[k].dtype == w.dtype
             and np.array_equal(w, peft[k]) for k, w in native.items()))
    return receipt


def export(checkpoint, manifest_sha256, output):
    """Re-serialize only allowlisted tensors and config fields into a new private directory."""
    checkpoint, output = Path(checkpoint), Path(output)
    _require(not checkpoint.is_symlink() and not output.exists() and not output.is_symlink()
             and re.fullmatch("[a-f0-9]{64}", manifest_sha256))
    src = json.loads(_read(checkpoint / "manifest.json", MAX_JSON, manifest_sha256))
    _require(isinstance(src, dict) and all(src[k] == v for k, v in BASE.items())
             and src["stage"] == 2 and src["dtype"] == "bfloat16")
    steps = src["steps"]
    _require(type(steps) is int and 1 <= steps <= 64 and type(src["changed_tensors"]) is int
             and 1 <= src["changed_tensors"] <= 16)
    _require(all(type(src[k]) in (float, int) and math.isfinite(src[k]) and src[k] >= 0
                 for k in ("before", "after")))
    cfg = _read(checkpoint / "adapter_config.json", MAX_JSON, src["config_sha256"])
    _require(json.loads(cfg) == _config(steps))
    raw = _read(checkpoint / "adapters.safetensors", MAX_WEIGHTS, src["adapter_sha256"])
    peft = _convert(raw)
    # Discard arbitrary file-level metadata and local paths in the source directory.
    files = dict(zip(FILES, (_json(_config(steps)), save(load(raw)), _json(PEFT),
                             save(peft, metadata={"format": "pt"})), strict=True))
    manifest = _json(_package(manifest_sha256, steps, files))
    digest = _sha(manifest)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        tmp = Path(scratch) / "export"
        tmp.mkdir(mode=0o700)
        for name, data in {**files, "bundle.json": manifest}.items():
            path = tmp / name
            path.parent.mkdir(exist_ok=True, mode=0o700)
            with path.open("xb") as stream:
                stream.write(data)
            path.chmod(0o600)
        verify(tmp, digest)
        _require(not output.exists() and not output.is_symlink())
        tmp.rename(output)
    return digest


def from_zip(archive, archive_sha256, output):
    """Receive the five-file MLX handoff without extracting arbitrary ZIP paths."""
    _require(re.fullmatch("[a-f0-9]{64}", archive_sha256))
    raw = _read(Path(archive), MAX_WEIGHTS + 5 * MAX_JSON, archive_sha256)
    members = {"adapter_config.json", "adapters.safetensors", "manifest.json", "README.md", "SHA256SUMS"}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        items = z.infolist()
        _require(len(items) == 5 and {i.filename for i in items} == members)
        data = {}
        for item in items:
            limit = MAX_WEIGHTS if item.filename == "adapters.safetensors" else MAX_JSON
            _require(item.orig_filename == item.filename and not item.flag_bits & 1
                     and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                     and not stat.S_ISLNK(item.external_attr >> 16)
                     and 0 < item.file_size <= limit)
            data[item.filename] = z.read(item)
    digests = {}
    for line in data["SHA256SUMS"].decode("ascii").splitlines():
        value, key = line.split(maxsplit=1)
        _require(key in members - {"SHA256SUMS"} and key not in digests and _sha(data[key]) == value)
        digests[key] = value
    _require(digests.keys() == members - {"SHA256SUMS"})
    readme = data["README.md"].decode("utf-8")
    _require(BASE["model"] in readme and BASE["revision"] in readme and TOKENIZER_SHA256 in readme)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)
        for member in ("adapter_config.json", "adapters.safetensors", "manifest.json"):
            (source / member).write_bytes(data[member])
        return export(source, digests["manifest.json"], output)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    opts = p.add_subparsers(dest="action", required=True)
    create = opts.add_parser("export")
    create.add_argument("checkpoint", type=Path)
    create.add_argument("--manifest-sha256", required=True)
    create.add_argument("--output", type=Path, required=True)
    receive = opts.add_parser("from-zip")
    receive.add_argument("archive", type=Path)
    receive.add_argument("--archive-sha256", required=True)
    receive.add_argument("--output", type=Path, required=True)
    check = opts.add_parser("verify")
    check.add_argument("bundle", type=Path)
    check.add_argument("--bundle-sha256", required=True)
    args = p.parse_args(argv)
    try:
        if args.action == "export":
            digest = export(args.checkpoint, args.manifest_sha256, args.output)
        elif args.action == "from-zip":
            digest = from_zip(args.archive, args.archive_sha256, args.output)
        else:
            verify(args.bundle, args.bundle_sha256)
            digest = args.bundle_sha256
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError, OSError, SafetensorError,
            zipfile.BadZipFile, EOFError):
        p.error("Revisá la carpeta, la revisión, las matrices, el destino y el SHA-256 independiente.")
    print(json.dumps(dict(bundle_sha256=digest, layers=LAYERS, tensors=16, base_included=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

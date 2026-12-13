"""Ajuste privado en una Mac a partir de LoRA por capas, con Adam nuevo."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from safetensors.numpy import load

from . import finetune as ft, weights
from .shard import CUTS

_PARTS = ("train", "valid")
_DATA = {"source", "revision", "train", "valid", "train_sha256", "valid_sha256"}
_PARENT = _DATA | {"adapter_config.json", "adapters.safetensors", "steps", "metrics", "execution"}


def _inside(path):
    path = path.absolute()
    if (ft.RUNS.is_symlink() or ft.RUNS not in path.parents
            or ".." in path.parts or path.resolve() != path):
        raise ft.InputError("Usá rutas dentro de runs/ sin enlaces simbólicos.")
    return path


def _read(path, limit=64_000, expected=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ft.InputError("Falta un archivo local válido.")
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ft.InputError("La huella SHA-256 del archivo no coincide.")
    return raw


def _positive(n):
    return type(n) is int and n > 0


def _sha256(text):
    return isinstance(text, str) and re.fullmatch("[a-f0-9]{64}", text)


def _manifest(raw, *, parent=False):
    receipt = json.loads(raw)
    if (not isinstance(receipt, dict) or receipt.keys() != (_PARENT if parent else _DATA)
            or receipt["revision"] != weights.REVISION
            or not isinstance(receipt["source"], str) or not re.fullmatch("[a-f0-9]{40}", receipt["source"])
            or any(not _positive(receipt[p]) or receipt[p] > 128
                   or not _sha256(receipt[p + "_sha256"]) for p in _PARTS)):
        raise ft.InputError("El manifiesto no corresponde al corpus y la revisión esperados.")
    return receipt


def _parent(folder, expected=None):
    raw = _read(folder / "source.json", expected=expected)
    receipt = _manifest(raw, parent=True)
    execution, metrics = receipt["execution"], receipt["metrics"]
    if (not isinstance(execution, dict) or not isinstance(metrics, dict)
            or execution.keys() != {"mode", "transfer_bytes", "prefix_peak_bytes"}
            or execution["mode"] not in ("local_processes", "physical_macs", "physical_pair")
            or not _positive(execution["transfer_bytes"])
            or type(peaks := execution["prefix_peak_bytes"]) is not list
            or len(peaks) != 2 or not all(map(_positive, peaks))
            or metrics.keys() != {"before", "after", "peak_bytes"}
            or not _positive(metrics["peak_bytes"]) or not _positive(receipt["steps"])
            or any(type(metrics[k]) not in (int, float) or not math.isfinite(metrics[k])
                   or metrics[k] < 0 for k in ("before", "after"))):
        raise ft.InputError("Se requiere un ajuste por capas con métricas válidas.")
    config = "adapter_config.json"
    tensors = "adapters.safetensors"
    if not all(_sha256(receipt[k]) for k in (config, tensors)):
        raise ft.InputError("Faltan las huellas del adaptador anterior.")
    settings = json.loads(_read(folder / config, expected=receipt[config]))
    if json.dumps(settings, sort_keys=True) != json.dumps(ft._config(receipt["steps"]), sort_keys=True):
        raise ft.InputError("La configuración LoRA anterior no es compatible.")
    # Decode the very bytes whose digest we checked. Never import an adapter
    # as Python code or ask the upstream loader to resolve an external model.
    arrays = load(_read(folder / tensors, 8_000_000, receipt[tensors]))
    names = {f"model.layers.{i}.{key}.{leaf}" for i in range(CUTS[-2], CUTS[-1])
             for key in ft.LORA["keys"] for leaf in ("lora_a", "lora_b")}
    if (arrays.keys() != names or any(x.dtype != np.float32 or x.ndim != 2
                                      or not np.isfinite(x).all() for x in arrays.values())):
        raise ft.InputError("El adaptador no contiene los tensores LoRA esperados.")
    return arrays, dict(receipt, manifest_sha256=hashlib.sha256(raw).hexdigest())


def run(parent, data, output, steps, *, parent_sha256=None):
    parent, data, output = map(_inside, (parent, data, output))
    if output.exists() or parent in output.parents or data in output.parents:
        raise ft.InputError("Elegí una carpeta nueva fuera de los directorios de entrada.")
    if not _positive(steps) or steps > 64:
        raise ft.InputError("Usá entre 1 y 64 pasos para la segunda etapa.")
    initial, origin = _parent(parent, parent_sha256)
    receipt = _manifest(_read(data / "source.json"))
    rows = []
    for part in _PARTS:
        path = data / (part + ".jsonl")
        if path.is_symlink() or path.stat().st_size > 4_000_000:
            raise ft.InputError("Archivo de ejemplos no apto para este ajuste.")
        split = ft._read_split(path, expected=receipt[part + "_sha256"])
        if len(split) != receipt[part]:
            raise ft.InputError("La cantidad de ejemplos cambió.")
        rows.append(split)
    model, tokenizer = ft._load(weights.WEIGHTS)
    train, valid = (ft._encode(tokenizer, values, name + ".jsonl")
                    for name, values in zip(_PARTS, rows, strict=True))
    if sum(len(x) for x, _ in train + valid) > 65536:
        raise ft.InputError("Se excedió el límite de tokens de la prueba.")
    receipt.update(parent=origin, execution=dict(mode="local_private", transfer_bytes=0,
                                                optimizer_reset=True))
    return ft.fit(model, train, valid, steps, output, receipt, initial=initial)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parent", type=Path, required=True, help="Adaptador por capas bajo runs/")
    parser.add_argument("--parent-sha256", help="SHA-256 esperado de source.json del ajuste por capas")
    parser.add_argument("--data", type=Path, required=True, help="Corpus privado con manifiesto")
    parser.add_argument("--output", type=Path, required=True, help="Directorio nuevo bajo runs/")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        run(**vars(args))
    except ft.InputError as exc:
        parser.error(str(exc))
    except Exception as exc:
        print(f"Falló el ajuste privado ({type(exc).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

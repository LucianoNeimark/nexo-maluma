"""Compará dos ajustes de borradores sin cargar MLX, el modelo ni las consultas.

Los tiempos externos deben cubrir la misma ventana, desde la preparación del
modelo y los datos hasta guardar el adaptador. Los recibos identifican el corpus
y el modo declarado por el entrenador. No certifican la identidad de los equipos.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load

from nexo.drafts.finetune import LORA, SEED, _config
from nexo.drafts.shard import CUTS, WIDTH
from nexo.drafts.weights import MODEL, REVISION


CONFIG = "adapter_config.json"
TENSORS = "adapters.safetensors"
FIELDS = ("source", "revision", "train", "valid", "train_sha256", "valid_sha256", "steps")
MODES = {
    "physical_macs": "Tres Mac según el entrenador.",
    "physical_pair": "Tres procesos en dos Mac. Se informan picos por proceso.",
    "local_processes": "Tres procesos en una sola Mac.",
}
# Qwen3-4B uses 32 query heads and 8 value heads with 128 features per head.
SHAPES = {
    f"model.layers.{layer}.self_attn.{proj}.lora_{side}": shape
    for layer in range(CUTS[-2], CUTS[-1])
    for proj, width in (("q_proj", 4096), ("v_proj", 1024))
    for side, shape in (("a", (WIDTH, LORA["rank"])), ("b", (LORA["rank"], width)))
}


def _read(folder, name, receipt=None):
    path = folder / name
    limit = 2 ** 21 if name == TENSORS else 65536
    if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError
    raw = path.read_bytes()
    if receipt is not None and hashlib.sha256(raw).hexdigest() != receipt[name]:
        raise ValueError
    return raw


def _positive(n):
    return type(n) is int and 0 < n < 2**63


def _adapter(folder, *, split=False):
    raw = _read(folder, "source.json")
    receipt = json.loads(raw)
    expected = {*FIELDS, CONFIG, TENSORS, "metrics"}
    if split:
        expected.add("execution")
    if (not isinstance(receipt, dict) or receipt.keys() != expected
            or receipt["revision"] != REVISION or not re.fullmatch("[0-9a-f]{40}", receipt["source"])
            or any(not re.fullmatch("[0-9a-f]{64}", receipt[k]) for k in ("train_sha256", "valid_sha256"))
            or any(not _positive(receipt[k]) for k in ("train", "valid", "steps"))):
        raise ValueError
    metrics = receipt["metrics"]
    losses = (metrics["before"], metrics["after"])
    if (not _positive(metrics["peak_bytes"]) or
            any(type(v) not in (float, int) or v < 0 or not math.isfinite(v) for v in losses)):
        raise ValueError
    config = json.loads(_read(folder, CONFIG, receipt))
    if json.dumps(config, sort_keys=True, allow_nan=False) != json.dumps(_config(receipt["steps"]), sort_keys=True):
        raise ValueError
    tensors = load(_read(folder, TENSORS, receipt))
    if tensors.keys() != SHAPES.keys() or any(
        x.dtype != np.float32 or x.shape != SHAPES[k] or not np.isfinite(x).all()
        for k, x in tensors.items()
    ):
        raise ValueError
    return receipt, tensors, hashlib.sha256(raw).hexdigest()


def compare(single, split, single_ms, split_ms):
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (single_ms, split_ms)):
        raise ValueError
    ref, a, ref_sha = _adapter(single)
    trial, b, trial_sha = _adapter(split, split=True)
    if any(ref[k] != trial[k] for k in FIELDS):
        raise ValueError
    run = trial["execution"]
    peaks = run["prefix_peak_bytes"]
    if (run["mode"] not in MODES or not _positive(run["transfer_bytes"])
            or not isinstance(peaks, list) or len(peaks) != 2 or not all(map(_positive, peaks))):
        raise ValueError
    physical = run["mode"] == "physical_macs"
    peaks = peaks + [trial["metrics"]["peak_bytes"]]
    whole = ref["metrics"]["peak_bytes"]
    deltas = [float(np.abs(a[k].astype(np.float64) - b[k]).max()) for k in a]
    return {
        "model": MODEL, "seed": SEED, **{k: ref[k] for k in FIELDS},
        "manifest_sha256": {"single": ref_sha, "split": trial_sha},
        "mode": run["mode"],
        "timing": {"single_ms": single_ms, "split_ms": split_ms,
                   "speedup": single_ms / split_ms, "faster": split_ms < single_ms},
        "mlx": {"single_peak_bytes": whole, "stage_peak_bytes": peaks,
                "max_stage_peak_bytes": max(peaks),
                "per_device_reduction_pct": 100 * (1 - max(peaks) / whole) if physical else None},
        "transfer_bytes": run["transfer_bytes"],
        "validation_loss": {key: {"single": ref["metrics"][key], "split": trial["metrics"][key],
                                  "delta": trial["metrics"][key] - ref["metrics"][key]}
                            for key in ("before", "after")},
        "lora": {"count": len(a), "equal_tensors": deltas.count(0), "max_abs_delta": max(deltas),
                 "single_sha256": ref[TENSORS], "split_sha256": trial[TENSORS]},
        "notes": [
            MODES[run["mode"]],
            "El ajuste por etapas fue más rápido." if split_ms < single_ms else "No se observó aceleración.",
            "Tiempos externos con preparación. Los picos MLX por proceso excluyen RAM del sistema.",
            "La transferencia mide el transporte entre etapas. No se midieron energía ni costos.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--single", type=Path, required=True, help="Carpeta del adaptador convencional")
    parser.add_argument("--split", type=Path, required=True, help="Carpeta del adaptador por etapas")
    parser.add_argument("--single-ms", type=float, required=True)
    parser.add_argument("--split-ms", type=float, required=True)
    args = parser.parse_args(argv)
    try:
        report = compare(args.single, args.split, args.single_ms, args.split_ms)
        print(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, SafetensorError):
        parser.error("Revisá los tiempos, las huellas y la compatibilidad de los dos ajustes de Qwen3.")


if __name__ == "__main__":
    main()

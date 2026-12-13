"""Explicit HTTPS source for stage 1 only. No Hub client, disk cache or remote code."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import httpx

from nexo.pipeline import large
from . import shard14

CHUNK = 1 << 20
RESERVE = 1 << 30


def _memory():
    """Conservative macOS estimate without counting swap or compressed pages."""
    def query(*command):
        return subprocess.check_output(command, text=True, timeout=5, env={"LC_ALL": "C"},
                                       stderr=subprocess.DEVNULL)

    try:
        pressure = int(query("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
        stats = query("/usr/bin/vm_stat")
        pages = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", stats, re.M)}
        available = (pages["Pages free"] + pages["File-backed pages"]) * os.sysconf("SC_PAGE_SIZE")
        swaps = pages["Swapouts"]
    except (KeyError, ValueError, OSError, subprocess.SubprocessError):
        raise MemoryError("No se pudo verificar la memoria disponible en macOS.") from None
    if pressure != 1:
        raise MemoryError("Presión de memoria elevada. Cerrá aplicaciones antes de usar --stream.")
    return available, swaps


def check_memory(remaining, budget, swaps=None):
    import mlx.core as mx

    if (type(budget) is not int or budget < remaining + RESERVE
            or max(mx.get_peak_memory(), mx.get_active_memory() + remaining) > budget):
        raise MemoryError("La carga en RAM excede el presupuesto de la etapa 1.")
    available, current = _memory()
    if swaps is not None and current > swaps:
        raise MemoryError("macOS empezó a paginar a disco. Se detuvo la carga en RAM.")
    if available < remaining + RESERVE:
        raise MemoryError(f"RAM insuficiente para --stream. Disponibles {available >> 20} MiB, "
                          f"se necesitan {math.ceil((remaining + RESERVE) / 2**20)} MiB libres.")
    return current


@contextmanager
def _download(client, shard):
    # Only accept HTTPS redirects to the Hub's own distribution hosts.
    url = httpx.URL(f"https://huggingface.co/{large.QWEN14['model']}/resolve/{shard14.REVISION}/{shard}")
    for _ in range(5):
        if (url.scheme != "https" or url.port not in (None, 443) or url.userinfo
                or not (url.host == "huggingface.co" or url.host.endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("Redirección de Hugging Face no permitida.")
        with client.stream("GET", url) as response:
            if response.next_request is not None:
                url = response.next_request.url
                continue
            if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
                raise ValueError(f"Respuesta de Hugging Face inválida (HTTP {response.status_code}).")
            yield _Body(response.iter_raw(chunk_size=CHUNK))
            return
    raise ValueError("Demasiadas redirecciones de Hugging Face.")


class _Body:
    """Hash the entire wire image while copying only the selected byte ranges."""

    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.buffer = memoryview(b"")
        self.digest = hashlib.sha256()

    def consume(self, count, target=None):
        pos = 0
        while pos < count:
            if not self.buffer:
                block = next(self.chunks, None)
                if not block:
                    raise ValueError("Descarga de Qwen 14B truncada.")
                self.digest.update(block)
                self.buffer = memoryview(block)
            n = min(count - pos, len(self.buffer))
            if target is not None:
                target[pos:pos + n] = self.buffer[:n]
            self.buffer = self.buffer[n:]
            pos += n

    def header(self):
        prefix = bytearray(8)
        self.consume(8, prefix)
        size = int.from_bytes(prefix, "little")
        if not 0 < size <= 1 << 20:
            raise ValueError("Cabecera de Qwen 14B inválida.")
        raw = bytearray(size)
        self.consume(size, raw)
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Cabecera de Qwen 14B inválida.")
        data.pop("__metadata__", None)
        return data

    def verify(self, expected):
        if self.buffer or next(self.chunks, None) is not None or self.digest.hexdigest() != expected:
            raise ValueError("SHA-256 incorrecto en fragmento de Qwen 14B.")


def _ranges(header, expected):
    """Bound every allocation and skipped range by the pinned architecture."""
    if header.keys() != expected.keys():
        raise ValueError("La cabecera no coincide con el índice de Qwen 14B.")
    ranges = []
    for name, shape in expected.items():
        spec = header[name]
        if (not isinstance(spec, dict) or spec.get("dtype") != "BF16"
                or spec.get("shape") != list(shape)):
            raise ValueError("Tensor BF16 incompatible en la descarga.")
        offsets = spec.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets)
                or offsets[1] - offsets[0] != 2 * math.prod(shape)):
            raise ValueError("Tamaño de tensor incompatible en la descarga.")
        ranges.append((*offsets, name))
    cursor = 0
    for start, end, name in sorted(ranges):
        if start != cursor:
            raise ValueError("Rangos de tensores incompatibles en la descarga.")
        yield name, end - start
        cursor = end


def load_middle(path: Path, budget: int):
    """Keep only the middle layers in their final MLX buffers. Verify before attaching."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock

    config, mapping, remaining = shard14._inventory(Path(path), 1)
    swaps = check_memory(remaining, budget)
    owned = {name for name in mapping if name.startswith("model.layers.")
             and shard14.CUTS[1] <= int(name.split(".")[2]) < shard14.CUTS[2]}
    shards = sorted({mapping[name] for name in owned})
    # Only inspect shapes from the lazy, locally installed Qwen2 implementation.
    template = TransformerBlock(ModelArgs.from_dict(config))
    shapes = {k: v.shape for k, v in tree_flatten(template.parameters())}
    del template
    tensors = {}
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=60,
                      headers={"Accept-Encoding": "identity"}) as client:
        for i, shard in enumerate(shards, 1):
            print(f"Qwen 14B · descargando en RAM {i}/{len(shards)}", file=sys.stderr, flush=True)
            expected = {name: shapes[name.split(".", 3)[3]]
                        for name, file in mapping.items() if file == shard}
            with _download(client, shard) as body:
                for name, count in _ranges(body.header(), expected):
                    if name not in owned:
                        body.consume(count)
                        continue
                    check_memory(remaining, budget, swaps)
                    # Fill one fresh, contiguous MLX allocation before any graph
                    # uses it. No intermediate NumPy tensor or full shard copy.
                    tensor = mx.zeros(expected[name], dtype=mx.bfloat16, stream=mx.cpu)
                    mx.eval(tensor)
                    with memoryview(tensor).cast("B") as raw:
                        if raw.readonly or len(raw) != count:
                            raise ValueError("MLX no permite cargar BF16 en memoria directa.")
                        body.consume(count, raw)
                    tensors[name] = tensor
                    remaining -= count
                body.verify(large.SHARDS[shard])
    if remaining or tensors.keys() != owned:
        raise ValueError("Faltan tensores para la etapa 1 de Qwen 14B.")
    check_memory(0, budget, swaps)
    stage = shard14._build_stage(config, 1, lambda name, shape: tensors.pop(name))
    check_memory(0, budget, swaps)
    return stage

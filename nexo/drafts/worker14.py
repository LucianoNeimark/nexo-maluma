"""Nodo de inferencia para una etapa congelada de Qwen2.5-14B BF16."""
import argparse
import getpass
import json
import os
import re
import sys

import httpx
import numpy as np

from nexo.pipeline.transport import MIME, identity
from nexo.worker import coordinator_url
from scripts.split_worker import serve

from . import shard14
from .shard14 import MAX_TOKENS, REVISION, VOCAB, WEIGHTS, WIDTH

MIB = 1 << 20
RESERVE = 1 << 30


def _hidden(x, length):
    if (not isinstance(x, np.ndarray) or x.dtype != np.float32
            or x.shape != (1, length, WIDTH) or not np.isfinite(x).all()):
        raise ValueError("Activaciones de Qwen 14B inválidas.")


class Handler:
    """Only the local operator chooses the stage, snapshot and memory limit."""

    def __init__(self, index: int, budget_mib: int):
        if type(index) is not int or index not in (0, 1):
            raise ValueError("Etapa congelada inválida.")
        if type(budget_mib) is not int or budget_mib <= 0:
            raise ValueError("Indicá un presupuesto positivo en MiB.")
        self.index = index
        self.requested = budget_mib * MIB
        self.limits = self.model = None

    def check(self):
        """Read the device limits and hash the assigned files without loading tensors."""
        weights = shard14.stage_bytes(WEIGHTS, self.index)
        required = weights + RESERVE
        import mlx.core as mx

        device = mx.device_info()
        physical = int(device["memory_size"])
        recommended = int(device["max_recommended_working_set_size"])
        budget = min(self.requested, physical, recommended, int(mx.get_memory_limit()))
        if budget < required:
            minimum = (required + MIB - 1) // MIB
            raise ValueError(f"La etapa {self.index} necesita al menos {minimum} MiB. "
                             f"El límite efectivo es de {budget // MIB} MiB.")
        shard14.verify_stage(WEIGHTS, self.index)
        self.limits = dict(budget_bytes=budget, physical_bytes=physical, recommended_bytes=recommended)
        return dict(revision=REVISION, stage=self.index, weights_bytes=weights,
                    reserve_bytes=RESERVE, required_bytes=required, **self.limits)

    def _peak(self):
        import mlx.core as mx

        # MLX treats its limit as a guideline. Check both loading and inference.
        peak = int(mx.get_peak_memory())
        if not 0 <= peak <= self.limits["budget_bytes"]:
            raise MemoryError("Pico de memoria fuera del presupuesto de la etapa.")
        return peak

    def execute(self, meta, arrays):
        key = identity(meta)
        if (meta.keys() != key.keys() | {"revision"} or meta["revision"] != REVISION
                or key["op"] != "draft_forward" or key["stage"] != self.index or key["step"] >= 2048):
            raise ValueError("Operación de borradores 14B inválida.")
        if not isinstance(arrays, dict) or arrays.keys() != {"x"}:
            raise ValueError("Se requiere un único tensor.")
        x = arrays["x"]
        if not isinstance(x, np.ndarray) or x.ndim < 2 or not 1 <= x.shape[1] <= MAX_TOKENS:
            raise ValueError("Longitud de secuencia inválida.")
        length = x.shape[1]
        if self.index == 0:
            if x.dtype != np.int32 or x.shape != (1, length) or x.min() < 0 or x.max() >= VOCAB:
                raise ValueError("Identificadores de tokens inválidos.")
        else:
            _hidden(x, length)

        if self.model is None:
            if self.limits is None:
                self.check()
            import mlx.core as mx

            mx.set_memory_limit(self.limits["budget_bytes"])
            mx.set_cache_limit(96 * MIB)
            model = shard14.FrozenStage(WEIGHTS, self.index)
            self._peak()
            self.model = model
        output = self.model(x)
        _hidden(output, length)
        return (dict(revision=REVISION, stage=self.index, pid=os.getpid(), peak_bytes=self._peak(),
                     **self.limits), {"x": output})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", type=int, choices=(0, 1), required=True)
    parser.add_argument("--budget-mib", type=int, required=True, help="Límite local de memoria en MiB.")
    parser.add_argument("--url", type=coordinator_url)
    parser.add_argument("--check", action="store_true",
                        help="Verificar archivos y memoria sin cargar pesos ni conectar al coordinador.")
    args = parser.parse_args(argv)
    if args.budget_mib <= 0:
        parser.error("Indicá un presupuesto positivo en MiB.")
    if not args.check:
        if not args.url:
            parser.error("Falta --url para conectar al coordinador.")
        token = os.environ.pop("NEXO_TOKEN", "")
        if not token and sys.stdin.isatty():
            token = getpass.getpass("Clave del coordinador: ")
        if not re.fullmatch(r"[!-~]{24,}", token):
            parser.error("Ingresá una clave de al menos 24 caracteres ASCII sin espacios.")

    # Only announce a ready node after validating local capacity and the pinned shards.
    handler = Handler(args.stage, args.budget_mib)
    try:
        report = handler.check()
    except ValueError as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("No se pudieron leer los archivos locales en .cache/qwen14-bf16.")
    except (ImportError, KeyError, RuntimeError):
        parser.error("No se pudieron consultar los límites de memoria de MLX.")
    if args.check:
        print(json.dumps(report))
        return
    headers = {"Authorization": f"Bearer {token}", "Content-Type": MIME, "Accept-Encoding": "identity"}
    with httpx.Client(base_url=args.url.rstrip("/") + "/drafts14/", headers=headers, timeout=60,
                      trust_env=False, follow_redirects=False) as client:
        serve(client, f"draft14-{args.stage}", handler)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Nodo desconectado.")
    except (ValueError, OSError, EOFError, httpx.HTTPError):
        sys.exit("Nodo desconectado. Verificá la clave, la VPN, la etapa y los pesos de Qwen 14B.")

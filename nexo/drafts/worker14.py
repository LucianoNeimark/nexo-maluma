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

from . import shard14, stream14
from .shard14 import MAX_TOKENS, REVISION, VOCAB, WEIGHTS, WIDTH

MIB = 1 << 20
RESERVE = stream14.RESERVE


def _hidden(x, length):
    if (not isinstance(x, np.ndarray) or x.dtype != np.float32
            or x.shape != (1, length, WIDTH) or not np.isfinite(x).all()):
        raise ValueError("Activaciones de Qwen 14B inválidas.")


class Handler:
    """Only the local operator chooses the stage, snapshot and memory limit."""

    def __init__(self, index: int, budget_mib: int, *, stream=False, block_layers=0):
        if type(index) is not int or index not in (0, 1):
            raise ValueError("Etapa congelada inválida.")
        if type(budget_mib) is not int or budget_mib <= 0:
            raise ValueError("Indicá un presupuesto positivo en MiB.")
        if type(stream) is not bool or (stream and index != 1):
            raise ValueError("--stream solo está disponible en la etapa 1.")
        if type(block_layers) is not int or not 0 <= block_layers <= 8 or (block_layers and index != 0):
            raise ValueError("Usá --block-layers solo en la etapa 0 con 1 a 8 capas.")
        self.block_layers = block_layers
        self.stream = stream
        self.index = index
        self.requested = budget_mib * MIB
        self.limits = self.model = None

    def check(self):
        """Offline preflight. HTTPS shards can only be verified during loading."""
        weights = shard14.stage_bytes(WEIGHTS, self.index)
        resident = (shard14.resident_bytes(WEIGHTS, self.index, self.block_layers)
                    if self.block_layers else weights)
        required = resident + RESERVE
        import mlx.core as mx

        device = mx.device_info()
        physical = int(device["memory_size"])
        recommended = int(device["max_recommended_working_set_size"])
        budget = min(self.requested, physical, recommended, int(mx.get_memory_limit()))
        if budget < required:
            minimum = (required + MIB - 1) // MIB
            raise ValueError(f"La etapa {self.index} necesita al menos {minimum} MiB. "
                             f"El límite efectivo es de {budget // MIB} MiB.")
        report = dict(resident_bytes=resident, block_layers=self.block_layers) if self.block_layers else {}
        if self.stream:
            stream14.check_memory(weights, budget)
            report.update(stream=True, shards_verified=False)
        else:
            shard14.verify_stage(WEIGHTS, self.index)
        self.limits = dict(budget_bytes=budget, physical_bytes=physical, recommended_bytes=recommended)
        return dict(revision=REVISION, stage=self.index, weights_bytes=weights,
                    reserve_bytes=RESERVE, required_bytes=required, **self.limits, **report)

    def _peak(self):
        import mlx.core as mx

        # MLX treats its limit as a guideline. Check both loading and inference.
        peak = int(mx.get_peak_memory())
        if not 0 <= peak <= self.limits["budget_bytes"]:
            raise MemoryError("Pico de memoria fuera del presupuesto de la etapa.")
        return peak

    def load(self):
        if self.model is not None:
            return
        if self.limits is None:
            self.check()
        import mlx.core as mx

        budget = self.limits["budget_bytes"]
        mx.set_memory_limit(budget)
        mx.set_cache_limit(96 * MIB)
        options = {"stream_budget": budget} if self.stream else {}
        if self.block_layers:
            options["block_layers"] = self.block_layers
        model = shard14.FrozenStage(WEIGHTS, self.index, **options)
        self._peak()
        self.model = model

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

        self.load()
        if self.stream:
            stream14.check_memory(0, self.limits["budget_bytes"])
        output = self.model(x)
        _hidden(output, length)
        return (dict(revision=REVISION, stage=self.index, cuts=list(shard14.CUTS), pid=os.getpid(), peak_bytes=self._peak(),
                     **self.limits), {"x": output})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", type=int, choices=(0, 1), required=True)
    parser.add_argument("--budget-mib", type=int, required=True, help="Límite local de memoria en MiB.")
    parser.add_argument("--url", type=coordinator_url)
    parser.add_argument("--block-layers", type=int, choices=range(1, 9), default=0,
                        help="Solo etapa 0. Procesar este número de capas por lectura desde disco.")
    parser.add_argument("--stream", action="store_true",
                        help="Solo etapa 1. Descargar y verificar los pesos en RAM sin guardarlos.")
    parser.add_argument("--check", action="store_true",
                        help="Verificar archivos y memoria sin red. Con --stream solo evalúa metadatos y RAM.")
    args = parser.parse_args(argv)
    if args.budget_mib <= 0:
        parser.error("Indicá un presupuesto positivo en MiB.")
    if args.stream and args.stage != 1:
        parser.error("--stream solo está disponible en la etapa 1.")
    if args.block_layers and args.stage != 0:
        parser.error("--block-layers solo está disponible en la etapa 0.")
    if not args.check:
        if not args.url:
            parser.error("Falta --url para conectar al coordinador.")
        token = os.environ.pop("NEXO_TOKEN", "")
        if not token and sys.stdin.isatty():
            token = getpass.getpass("Clave del coordinador: ")
        if not re.fullmatch(r"[!-~]{24,}", token):
            parser.error("Ingresá una clave de al menos 24 caracteres ASCII sin espacios.")

    # Only announce a ready node after validating local capacity and the pinned shards.
    handler = Handler(args.stage, args.budget_mib, stream=args.stream, block_layers=args.block_layers)
    try:
        report = handler.check()
    except (ValueError, MemoryError) as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("No se pudieron leer los archivos locales en .cache/qwen14-bf16.")
    except (ImportError, KeyError, RuntimeError):
        parser.error("No se pudieron consultar los límites de memoria de MLX.")
    if args.check:
        print(json.dumps(report))
        return
    if args.stream:
        try:
            handler.load()
        except (ValueError, MemoryError) as exc:
            parser.error(str(exc))
        except (OSError, httpx.HTTPError):
            parser.error("Falló la descarga HTTPS de Hugging Face. El nodo no se conectó.")
        except (ImportError, KeyError, RuntimeError, TypeError, BufferError, RecursionError):
            parser.error("No se pudieron cargar y validar los pesos en RAM. El nodo no se conectó.")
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

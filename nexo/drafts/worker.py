"""Nodo de solo inferencia para una etapa congelada del modelo de borradores."""
import argparse
import getpass
import os
import re
import sys

import httpx
import numpy as np

from nexo.pipeline.transport import MIME, identity
from nexo.worker import coordinator_url
from scripts.split_worker import serve

from .weights import REVISION, WEIGHTS


def _hidden(x, length):
    if (not isinstance(x, np.ndarray) or x.dtype != np.float32
            or x.shape != (1, length, 2560) or not np.isfinite(x).all()):
        raise ValueError("Activaciones inválidas.")


class Handler:
    """The local CLI chooses the stage and weights. The peer only supplies x."""

    def __init__(self, index: int):
        if type(index) is not int or index not in (0, 1):
            raise ValueError("Etapa inválida.")
        self.index = index
        self.model = None

    def execute(self, meta, arrays):
        key = identity(meta)
        if (meta.keys() != key.keys() | {"revision"} or meta["revision"] != REVISION
                or key["op"] != "draft_forward" or key["stage"] != self.index
                or not 0 <= key["step"] < 2048):
            raise ValueError("Operación de borradores inválida.")
        if not isinstance(arrays, dict) or arrays.keys() != {"x"}:
            raise ValueError("Se requiere un único tensor.")
        x = arrays["x"]
        if not isinstance(x, np.ndarray) or x.ndim < 2 or not 1 <= x.shape[1] <= 2048:
            raise ValueError("Longitud de secuencia inválida.")
        length = x.shape[1]
        if self.index == 0:
            if (x.dtype != np.int32 or x.shape != (1, length)
                    or x.min() < 0 or x.max() >= 151936):
                raise ValueError("Identificadores de tokens inválidos.")
        else:
            _hidden(x, length)

        # A poll or invalid command must not allocate GPU memory.
        if self.model is None:
            from .shard import FrozenStage
            import mlx.core as mx

            mx.set_memory_limit(min(mx.get_memory_limit(), 2 * 1024**3))
            self.model = FrozenStage(WEIGHTS, self.index)
        import mlx.core as mx

        output = self.model(x)
        _hidden(output, length)
        return (dict(revision=REVISION, stage=self.index, pid=os.getpid(),
                     peak_bytes=int(mx.get_peak_memory())), {"x": output})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", type=int, choices=(0, 1), required=True)
    parser.add_argument("--url", type=coordinator_url, required=True)
    args = parser.parse_args(argv)
    token = os.environ.pop("NEXO_TOKEN", "")
    if not token and sys.stdin.isatty():
        token = getpass.getpass("Clave del coordinador: ")
    if not re.fullmatch(r"[!-~]{24,}", token):
        parser.error("Ingresá una clave de al menos 24 caracteres ASCII sin espacios.")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": MIME, "Accept-Encoding": "identity"}
    with httpx.Client(base_url=args.url.rstrip("/") + "/drafts/", headers=headers, timeout=60, trust_env=False,
                      follow_redirects=False) as client:
        serve(client, f"draft-{args.stage}", Handler(args.stage))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Nodo desconectado.")
    except (ValueError, OSError, EOFError, httpx.HTTPError):
        sys.exit("Nodo desconectado. Verificá la clave, la VPN, la etapa y el modelo local.")

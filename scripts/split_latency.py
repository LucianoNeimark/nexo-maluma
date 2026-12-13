"""Medí classify en frío y con los procesos residentes usando una copia local."""
import argparse
import asyncio
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from nexo.pipeline import api, checkpoint


def measure(source, count):
    if not 2 <= count <= 200 or not source.is_file() or source.is_symlink():
        raise ValueError("Usá un checkpoint .nexo y de 2 a 200 repeticiones.")
    if os.getenv("NEXO_SPLIT_14B") or os.getenv("NEXO_SPLIT_CUTS") or os.getenv("NEXO_SPLIT_NODES"):
        raise ValueError("Quitá NEXO_SPLIT_14B, NEXO_SPLIT_CUTS y NEXO_SPLIT_NODES.")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "pipeline/checkpoints"
        folder.mkdir(parents=True)
        shutil.copyfile(source, folder / source.name)
        saved = checkpoint.load(folder, source.stem)
        if saved.plan["cuts"] != [0, 8, 16, 24]:
            raise ValueError("Usá el perfil local de tres etapas de ocho capas.")
        app = FastAPI()
        app.state.training_lock = asyncio.Lock()
        api.install(app, runs=Path(temp), token="")
        with TestClient(app, headers={"X-Nexo": "1"}) as client:
            def classify(threshold):
                start = time.perf_counter()
                reply = client.post("/api/pipeline/classify",
                                    json=dict(text="Me cobraron dos veces", threshold=threshold))
                reply.raise_for_status()
                elapsed = (time.perf_counter() - start) * 1000
                data = reply.json()
                if data["run"] != saved.plan["run"] or not math.isfinite(data["confidence"]):
                    raise ValueError("El motor no sirvió el checkpoint indicado.")
                return elapsed, data

            cold, baseline = classify(.25)
            if baseline["route"] != "local":
                raise ValueError("No hubo una predicción local.")
            warm = []
            for _ in range(count):
                elapsed, actual = classify(.25)
                if actual != baseline:
                    raise ValueError("Predicción inconsistente entre solicitudes.")
                warm.append(elapsed)
            _, strict = classify(1.)
            if strict["route"] != ("fallback" if baseline["confidence"] < 1 else "local"):
                raise ValueError("Ruta inesperada para el umbral de confianza.")
            warm.sort()
            return dict(mode="local_processes", checkpoint=source.stem, cold_ms=cold,
                        warm_count=count, warm_p50_ms=warm[math.ceil(.5*count)-1],
                        warm_p95_ms=warm[math.ceil(.95*count)-1], identical=True,
                        threshold_1_route=strict["route"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(measure(args.checkpoint, args.count), indent=2, allow_nan=False))

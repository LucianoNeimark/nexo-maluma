"""Reuse the repository model, or the adjacent self-contained macOS bundle."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def prepare():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    package = ROOT.parent
    if not (package / "nexo/model.py").is_file():
        package = package / "Nexo Nodo.app/Contents/Resources/project"
    if not (package / "nexo/model.py").is_file():
        raise SystemExit("Ejecutá el piloto en el repo de Nexo o junto a Nexo Nodo.app.")
    sys.path.insert(0, str(package))
    from nexo.weights import ready
    if not ready():
        raise SystemExit("Faltan los pesos verificados de Nexo. Ejecutá ./nexo.sh setup en el repo.")


class Motor:
    def __init__(self, model=None):
        if __package__:
            from .red import DATA, EVAL, read_data
        else:
            from red import DATA, EVAL, read_data
        if model is None:
            from nexo.model import Model
            model = Model()
        self.model = model
        self.eval_rows = read_data(DATA / "eval.jsonl", EVAL, 40)
        self.initial = self.model.initial

    def evaluate(self, weights, step):
        metrics = self.model.evaluate(weights, self.eval_rows)
        selected = [s for s in metrics["scores"] if s["confidence"] >= 0.9]
        return dict(round=step, correct=metrics["correct"], total=metrics["total"],
                    over_threshold=len(selected), wrong_over_threshold=sum(
                        not s["correct"] for s in selected))

    def predict(self, path, text):
        base = self.model.predict(self.initial, text)
        tuned = self.model.predict(self.model.load(path), text)
        return dict(label=tuned["label"], confidence=tuned["confidence"],
                    base_label=base["label"], base_confidence=base["confidence"])

    def save(self, weights, path):
        self.model.save(weights, path)
        import numpy as np
        if not np.array_equal(self.model.load(path), weights):
            raise ValueError("No se pudo verificar el adaptador.")

"""Shared tensor contracts for the two frozen Qwen revisions."""
from dataclasses import dataclass

from nexo.weights import REVISION


@dataclass(frozen=True)
class Profile:
    revision: str
    hidden: int
    adapter_per_layer: int
    max_tokens: int
    max_batch: int


MAX_STAGES = 9  # Coordinator and at most eight authenticated workers.
MVP = Profile(REVISION, 896, 8192, 1536, 4)


def profile(cuts):
    if not isinstance(cuts, list) or any(type(c) is not int for c in cuts):
        raise ValueError("Cortes inválidos.")
    if cuts and cuts[-1] == 48:
        from .large import CUTS, QWEN14
        if cuts == CUTS:
            return Profile(QWEN14["revision"], 5120, 49152, 128, 1)
    elif (2 <= len(cuts) <= MAX_STAGES + 1 and cuts[0] == 0 and cuts[-1] == 24
          and cuts == sorted(set(cuts))):
        return MVP
    raise ValueError("Cortes incompatibles con la base.")

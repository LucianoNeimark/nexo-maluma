"""Produce staff-only suggestions. No database, provider or messaging client."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .generator import DraftModel
from .knowledge import Knowledge, excerpt
from .weights import DIGESTS, MODEL, REVISION, digest, verify


def staff_result(action, category, reason, title, reply=None):
    """Shape of a staff decision, with mandatory review on every draft."""
    return dict(ok=True, creador=None, accion=action, categoria=category,
                confianza="medium" if action == "reply" else "low",
                respuesta=reply, resumen=(title or reason)[:300],
                motivoDerivacion=reason if action == "handoff" else None, datosClave=[],
                retenidoPor=["staff_review"], propone=[], herramientas=[])


class Desk:
    def __init__(self, repo: Path, ref: str, runs: Path, weights: Path, *, pilot=None):
        self.kb = Knowledge(repo, ref)
        self.folder = runs
        self.weights = weights
        self.model = None
        self.active = None
        self.verified = None
        self.pilot = pilot

    def weights_ready(self):
        try:
            names = sorted(self.weights.glob("*.safetensors"))
            if self.weights.is_symlink() or names != [self.weights / "model.safetensors"]:
                return False
            files = [(self.weights / name).lstat() for name in DIGESTS]
            fingerprint = [(f.st_ino, f.st_size, f.st_ctime_ns) for f in files]
            if self.verified != fingerprint:
                verify(self.weights)
                self.verified = fingerprint
            return True
        except (OSError, ValueError):
            return False

    def adapter(self, variant="lora"):
        try:
            if variant == "split":
                if self.pilot is None:
                    pointer = self.folder / "active-split"
                    if pointer.is_symlink() or pointer.stat().st_size != 32:
                        return None
                    run = pointer.read_text()
                else:
                    run = self.pilot
                if not re.fullmatch(r"[a-f0-9]{32}", run):
                    return None
                directory = self.folder / ("split-" + run)
            else:
                directory = self.folder / "adapter"
            if directory.is_symlink() or (directory / "source.json").is_symlink():
                return None
            receipt = json.loads((directory / "source.json").read_text())
            if (not isinstance(receipt.get("execution", {}), dict)
                    or not isinstance(receipt.get("parent", {}), dict)
                    or not isinstance(receipt.get("parent", {}).get("execution", {}), dict)):
                return None
            if (receipt["source"] == self.kb.sha and receipt["revision"] == REVISION
                    and all(type(receipt[k]) is int and receipt[k] > 0 for k in ("train", "steps"))
                    and all(receipt[k] == digest(directory / k)
                            for k in ("adapter_config.json", "adapters.safetensors"))):
                return dict(receipt, directory=directory)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return None

    def status(self):
        adapter = self.adapter()
        split = self.adapter("split")
        from .parallel import corpus
        try:
            prepared = corpus(self.folder, self.kb.sha)
        except (OSError, ValueError, TypeError, KeyError):
            prepared = None
        return dict(source=self.kb.sha, articles=len(self.kb.articles), mode="draft_only",
                    original=self.kb.model_default, ready=self.weights_ready(),
                    prepared=bool(prepared), split=bool(split), read_only=self.pilot is not None,
                    split_sha256=split["adapters.safetensors"] if split else None,
                    split_steps=split["steps"] if split else None,
                    split_examples=split["train"] if split else None,
                    split_mode=split.get("execution", {}).get("mode") if split else None,
                    parent_mode=split.get("parent", {}).get("execution", {}).get("mode") if split else None,
                    parent_steps=split.get("parent", {}).get("steps") if split else None,
                    tuned=bool(adapter), steps=adapter["steps"] if adapter else None,
                    examples=adapter["train"] if adapter else None)

    def load(self, variant):
        if variant not in {"base", "lora", "split"}:
            raise ValueError("Variante inválida.")
        receipt = self.adapter(variant) if variant != "base" else None
        if variant != "base" and not receipt:
            raise ValueError("No hay candidato verificado para esta revisión.")
        version = (variant, receipt and receipt["adapters.safetensors"], receipt and receipt["adapter_config.json"])
        if self.model is None or self.active != version:
            self.model = None
            verify(self.weights)
            path = receipt["directory"] if receipt else None
            self.model = DraftModel(self.weights, adapter_path=path)
            self.active = version
        return self.model

    def reply(self, text, variant="base"):
        start = time.perf_counter()
        hit = self.kb.lookup(text)
        article = hit["article"]
        action = hit["action"]
        reason = hit["reason"]
        title = article["title"] if article else None
        used, draft = None, None
        if action == "draft" and article:
            used = self.load(variant).generate(text, article)
            if used["finish_reason"] != "stop" or not 0 < len(used["text"].strip()) <= 1200:
                action, reason = "handoff", "No se pudo fundamentar una respuesta completa en la guía."
            else:
                action, draft = "reply", used["text"].strip()
        if action not in ("reply", "handoff", "no_reply"):
            action, reason = "handoff", "La consulta requiere revisión."
        # Keep article bodies and input text on this machine, out of the audit trail.
        audit = dict(model=MODEL if used else None, variant=variant if used else None,
                     adapter_sha256=self.active[1] if used and self.active else None,
                     input_tokens=used["input_tokens"] if used else 0,
                     output_tokens=used["output_tokens"] if used else 0,
                     inference_ms=round(used["seconds"]*1000) if used else 0,
                     total_ms=round((time.perf_counter()-start)*1000),
                     source=self.kb.sha, article=title, slug=article["slug"] if article else None,
                     reason=reason, external_calls=0, delivered=False)
        return dict(result=staff_result(action, hit["category"], reason, title, draft),
                    audit=audit, excerpt=excerpt(article, text))

"""Offline stand-in. Its quality and token counts do not describe a real SDK."""

import re
import time
import unicodedata
from types import SimpleNamespace


def _classify(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode()
    if re.search(r"\b(devol|devuelv|cancel|garant|reintegr|reembols|reemplaz|cambi[ao]|roto|falla)", plain):
        return "devoluciones"
    if re.search(r"\b(cuenta|perfil|clave|contrasena|login|sesion|acceso|usuario|registr|notific)", plain):
        return "cuenta"
    if re.search(r"\b(pag|cobr|cargo|tarjeta|debit|cuota|transfer|factur|saldo|dinero|abon|credito)", plain):
        return "pagos"
    return "envios"


class MockOpenAI:
    """Only one interface is implemented. No SDK, network or credentials."""

    def __init__(self, nexo=None):
        self.chat = SimpleNamespace(completions=self)
        self.nexo = nexo
        self.telemetry = []

    async def create(self, *, model, messages, temperature):
        start = time.perf_counter()
        event = dict(provider="openai", model=model, simulated=True, requests=1,
                     cached_tokens=0, charged_usd=0.0, errors=0)
        try:
            label = _classify(messages[-1]["content"])
            # Count words only as an explicit proxy. No real tokenizer or billing.
            event.update(input_tokens_estimate=sum(len(m["content"].split()) for m in messages),
                         output_tokens_estimate=len(label.split()))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=label))])
        except Exception:
            event["errors"] = 1
            raise
        finally:
            event["latency_ms"] = (time.perf_counter() - start) * 1000
            self.telemetry.append(event)

"""One call site, one month. Total input tokens include all cache hits."""

import re
from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import Field, field_validator, model_validator

from .datasets import Origin, _clean

Money = Annotated[float, Field(ge=0, le=1e12)]
Count = Annotated[int, Field(ge=0, le=10**15)]


def cost_per_correct(total_usd: float | None, correct: int | None) -> float | None:
    """No correct resolutions means no finite cost per correct resolution."""
    if total_usd is None or not correct:
        return None
    if total_usd < 0 or correct < 0:
        raise ValueError("Costo y aciertos deben ser positivos o cero.")
    return total_usd / correct


def token_cost(input_tokens, cached_tokens, output_tokens,
               input_per_m, cached_per_m, output_per_m) -> float | None:
    """Return USD for total tokens. A missing price matters only for nonzero usage."""
    if None in (input_tokens, cached_tokens, output_tokens):
        return None
    if not 0 <= cached_tokens <= input_tokens or output_tokens < 0:
        raise ValueError("Los tokens en caché deben ser parte del total de entrada.")
    total = 0.0
    for amount, rate in ((input_tokens - cached_tokens, input_per_m),
                         (cached_tokens, cached_per_m), (output_tokens, output_per_m)):
        if amount:
            if rate is None:
                return None
            if rate < 0:
                raise ValueError("Las tarifas no pueden ser negativas.")
            total += amount * rate
    return total / 1_000_000


class Estimate(Origin):
    """Reported data and explicit scenario inputs. No assumed prices or traffic."""

    call_id: str = Field(min_length=1, max_length=128)
    calls: int | None = Field(default=None, gt=0, le=10**12)
    input_tokens: Count | None = None
    cached_tokens: Count | None = None
    output_tokens: Count | None = None
    input_per_m: Money | None = None
    cached_per_m: Money | None = None
    output_per_m: Money | None = None
    latency_p95_ms: Money | None = None
    errors: Count | None = None
    # Monthly total paid to the provider, if measured, overrides token pricing.
    billed_usd: Money | None = None
    local_share: float | None = Field(default=None, ge=0, le=1)
    inference_usd: Money | None = None
    operations_usd: Money | None = None
    training_usd: Money | None = None
    amortization_months: int | None = Field(default=None, ge=1, le=1200)
    corrections_usd: Money | None = None
    projected_errors: Count | None = None

    @field_validator("call_id")
    @classmethod
    def identifier(cls, value):
        if re.fullmatch(r"[a-f0-9]{12,64}", value) and not value.isdecimal():
            return value
        return _clean(value)

    @model_validator(mode="after")
    def consistent(self):
        if self.input_tokens is not None and self.cached_tokens is not None:
            if self.cached_tokens > self.input_tokens:
                raise ValueError("La caché no puede superar los tokens de entrada.")
        for count in (self.errors, self.projected_errors):
            if self.calls is not None and count is not None and count > self.calls:
                raise ValueError("Los errores no pueden superar las llamadas.")
        return self


def estimate(t: Estimate) -> dict:
    if not t.authorized:
        raise HTTPException(403, "Confirmá la autorización para importar la telemetría.")
    required = ["calls", "latency_p95_ms", "errors", "projected_errors",
                "local_share", "inference_usd", "operations_usd", "training_usd",
                "corrections_usd"]
    if t.training_usd != 0:
        required.append("amortization_months")
    if t.billed_usd is None:
        required += ["input_tokens", "cached_tokens", "output_tokens"]
        if t.input_tokens is None or t.cached_tokens != t.input_tokens:
            required.append("input_per_m")
        if t.cached_tokens != 0:
            required.append("cached_per_m")
        if t.output_tokens != 0:
            required.append("output_per_m")
    missing = [name for name in required if getattr(t, name) is None]
    baseline = t.billed_usd
    if baseline is None:
        baseline = token_cost(t.input_tokens, t.cached_tokens, t.output_tokens,
                              t.input_per_m, t.cached_per_m, t.output_per_m)
    residual = None
    if baseline is not None and t.local_share is not None:
        residual = baseline * (1 - t.local_share)
    amortized = None
    if t.training_usd == 0:
        amortized = 0.0
    elif t.training_usd is not None and t.amortization_months:
        amortized = t.training_usd / t.amortization_months
    costs = (residual, t.inference_usd, t.operations_usd, amortized, t.corrections_usd)
    projected = None if None in costs or t.calls is None else sum(costs)

    def correct(errors):
        return t.calls - errors if t.calls is not None and errors is not None else None

    return {
        "call_id": t.call_id,
        "measured": t.model_dump(include={"source", "calls", "input_tokens", "cached_tokens",
                                          "output_tokens", "input_per_m", "cached_per_m",
                                          "output_per_m", "latency_p95_ms", "errors", "billed_usd"}),
        "projection": {
            "baseline_usd": baseline,
            "residual_usd": residual,
            "inference_usd": t.inference_usd,
            "operations_usd": t.operations_usd,
            "amortized_training_usd": amortized,
            "corrections_usd": t.corrections_usd,
            "projected_usd": projected,
            "net_savings_usd": baseline - projected if projected is not None else None,
            "baseline_per_correct_usd": cost_per_correct(baseline, correct(t.errors)),
            "projected_per_correct_usd": cost_per_correct(projected, correct(t.projected_errors)),
        },
        "missing": missing,
        "assumptions": [
            "Se compara el mismo volumen mensual. El costo medio por llamada al proveedor se mantiene.",
            "Los tokens de entrada incluyen caché. El importe facturado prevalece sobre las tarifas.",
            "Cada llamada representa una resolución. Los errores cuentan resoluciones incorrectas finales, incluidos los desvíos.",
            "Los costos locales son totales mensuales, salvo el entrenamiento que se amortiza en cuotas iguales.",
        ],
    }


def router() -> APIRouter:
    routes = APIRouter()
    routes.add_api_route("/estimate", estimate, methods=["POST"])
    return routes

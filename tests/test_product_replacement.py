import asyncio
import inspect
from pathlib import Path

import httpx
import pytest

from examples.product.sample import support
from examples.product.sample.mock_provider import MockOpenAI
from nexo.product import replacement as r

TEXT = "Me cobraron dos veces"
RUN = "a" * 32
GOOD = {"route": "local", "run": RUN, "label": "cuenta", "confidence": .91}


def resolve(trial, handler, text=TEXT):
    async def demo():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                     base_url="http://127.0.0.1") as client:
            return await trial.resolve(client, text)
    return asyncio.run(demo())


def test_original_local_shadow_and_byte_exact_revert(tmp_path):
    original = Path(support.__file__).read_bytes()
    trial = r.Trial(tmp_path, "fedavg", RUN, .9)
    assert inspect.signature(trial.classify) == inspect.signature(support.classify)
    assert trial.path.read_bytes() == original
    assert (trial.folder / "replacement.diff").read_text() == trial.diff
    calls = []

    def classify(request):
        assert request.url.path == "/api/classify"
        calls.append(request)
        return httpx.Response(200, json=GOOD)

    first = resolve(trial, classify)
    assert first["route"] == "original" and not calls
    assert first["label"] == "pagos" and TEXT not in str(first["telemetry"])
    assert first["telemetry"][0]["charged_usd"] == 0
    trial.switch("shadow", 0)
    shadow = resolve(trial, classify)
    assert shadow["route"] == "shadow" and shadow["shadow_label"] == "cuenta"
    assert shadow["label"] == first["label"] and len(shadow["telemetry"]) == 1
    trial.switch("active", 100)
    live = resolve(trial, classify)
    assert live["route"] == "local" and live["label"] == "cuenta"
    assert not live["telemetry"] and len(calls) == 2
    assert trial.path.read_bytes() != original
    trial.switch("off", 0)
    assert trial.path.read_bytes() == original == Path(support.__file__).read_bytes()
    assert resolve(trial, classify)["route"] == "original"
    assert len(calls) == 2


@pytest.mark.parametrize("body,reason", [
    ({**GOOD, "run": "other"}, "run_mismatch"),
    ({**GOOD, "confidence": .89}, "low_confidence"),
    ({**GOOD, "confidence": True}, "invalid_response"),
    ({**GOOD, "confidence": 1.1}, "invalid_response"),
    ({**GOOD, "label": "secret"}, "invalid_response"),
    ([], "invalid_response"),
    ({"route": "fallback", "reason": "no_adapter", "label": None}, "no_adapter"),
    ({**GOOD, "route": "fallback", "label": None, "confidence": .2}, "low_confidence"),
])
def test_rejects_wrong_version_confidence_and_contract(tmp_path, body, reason):
    trial = r.Trial(tmp_path, "pipeline", RUN, .9)
    trial.switch("active", 100)
    result = resolve(trial, lambda request: httpx.Response(200, json=body))
    assert (result["route"], result["reason"], result["label"]) == ("fallback", reason, "pagos")
    assert len(result["telemetry"]) == 1


@pytest.mark.parametrize("failure", ["timeout", "unavailable", "invalid_response"])
def test_failures_fall_back_to_mock(tmp_path, monkeypatch, failure):
    trial = r.Trial(tmp_path, "pipeline", RUN, .9)
    trial.switch("active", 100)
    monkeypatch.setattr(r, "TIMEOUT_S", .01)

    async def broken(request):
        assert request.url.path == "/api/pipeline/classify"
        if failure == "timeout":
            await asyncio.sleep(1)
        if failure == "unavailable":
            raise httpx.ConnectError("unavailable")
        return httpx.Response(200, content=b"not json")

    response = resolve(trial, broken)
    assert response["reason"] == failure and response["label"] == "pagos"


def test_gradual_sticky_and_rollback_while_waiting(tmp_path):
    trial = r.Trial(tmp_path, "fedavg", RUN, .9)
    trial.switch("active", 20)
    for i in range(10):
        text = str(i)
        actual = resolve(trial, lambda request: httpx.Response(200, json=GOOD), text)
        assert actual["route"] == ("local" if r.bucket(text) < 20 else "original")

    trial.switch("active", 100)

    async def cancel_before_return(request):
        trial.switch("off", 0)
        return httpx.Response(200, json=GOOD)

    result = resolve(trial, cancel_before_return)
    assert (result["reason"], result["label"]) == ("rollout_changed", "pagos")


def test_mock_records_errors_without_data():
    mock = MockOpenAI()
    with pytest.raises(IndexError):
        asyncio.run(mock.create(model="demo", messages=[], temperature=0))
    assert mock.telemetry[0]["errors"] == 1

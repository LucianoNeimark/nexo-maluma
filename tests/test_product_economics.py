import pytest
from fastapi.testclient import TestClient

from nexo.product import economics
from nexo.product.guard import local_app

IDENTITY = {"authorized": True, "source": "soporte-mayo", "call_id": "soporte:17"}
REPORT = {
    **IDENTITY,
    "calls": 10_000, "input_tokens": 4_000_000, "cached_tokens": 1_000_000,
    "output_tokens": 500_000, "input_per_m": 5, "cached_per_m": 1, "output_per_m": 8,
    "errors": 100, "latency_p95_ms": 405,
    "local_share": 0.75, "inference_usd": 2, "operations_usd": 3, "training_usd": 9,
    "amortization_months": 3, "corrections_usd": 1, "projected_errors": 150,
}


@pytest.fixture()
def estimate():
    app = local_app()
    app.include_router(economics.router(), prefix="/api/product")
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 3700),
                    headers={"X-Nexo": "1"}) as client:
        yield lambda data: client.post("/api/product/estimate", json=data)


def test_separates_measured_projected_and_includes_all_costs(estimate):
    data = estimate(REPORT).json()
    assert data["missing"] == []
    assert data["measured"]["calls"] == 10_000
    assert data["measured"]["latency_p95_ms"] == 405
    assert "projected_errors" not in data["measured"]
    expected = {
        "baseline_usd": 20,
        "residual_usd": 5,
        "inference_usd": 2,
        "operations_usd": 3,
        "amortized_training_usd": 3,
        "corrections_usd": 1,
        "projected_usd": 14,
        "net_savings_usd": 6,
        "baseline_per_correct_usd": 20 / 9900,
        "projected_per_correct_usd": 14 / 9850,
    }
    assert data["projection"] == pytest.approx(expected)
    assert estimate({**REPORT, "operations_usd": 23}).json()["projection"]["net_savings_usd"] == -14


def test_rates_and_observations_are_optional_but_not_invented(estimate):
    none = estimate(IDENTITY).json()
    assert all(x is None for x in none["projection"].values())
    assert {"calls", "input_tokens", "latency_p95_ms", "errors"} <= set(none["missing"])
    for key in ("calls", "input_per_m", "output_per_m", "cached_tokens", "cached_per_m",
                "inference_usd", "operations_usd", "corrections_usd", "training_usd",
                "amortization_months", "local_share"):
        row = estimate({**REPORT, key: None}).json()
        assert key in row["missing"]
        assert row["projection"]["net_savings_usd"] is None
    partial = estimate({**REPORT, "errors": None, "projected_errors": None}).json()["projection"]
    assert partial["net_savings_usd"] == 6.0
    assert partial["baseline_per_correct_usd"] is None
    assert partial["projected_per_correct_usd"] is None


def test_bill_takes_precedence_and_zeros_are_not_missing(estimate):
    data = estimate({**REPORT, "billed_usd": 12, "training_usd": 0,
                     "amortization_months": None, "errors": 10_000,
                     "projected_errors": 10_000}).json()
    assert not data["missing"]
    p = data["projection"]
    assert p["baseline_usd"] == 12 and p["residual_usd"] == 3
    assert p["amortized_training_usd"] == 0
    assert p["baseline_per_correct_usd"] is p["projected_per_correct_usd"] is None
    free = estimate({**REPORT, "cached_tokens": 0, "cached_per_m": None}).json()
    assert not free["missing"] and free["projection"]["baseline_usd"] == 24


def test_financial_helpers():
    assert economics.cost_per_correct(0, 1) == 0
    assert economics.cost_per_correct(10, 4) == 2.5
    assert economics.cost_per_correct(10, 0) is None
    assert economics.cost_per_correct(None, 3) is None
    assert economics.token_cost(2946, 0, 40, 1, None, 4) == pytest.approx(0.003106)
    assert economics.token_cost(1000, 1000, 0, None, 1, None) == pytest.approx(0.001)
    assert economics.token_cost(1000, None, 0, 20, None, None) is None
    with pytest.raises(ValueError):
        economics.token_cost(1000, 1001, 0, 1, None, 4)


@pytest.mark.parametrize("bad", [
    {"calls": -3}, {"calls": True}, {"calls": 2.3}, {"local_share": 1.01},
    {"errors": 20_000}, {"projected_errors": 20_000}, {"input_per_m": "100"},
    {"cached_tokens": 4_000_001}, {"amortization_months": 0}, {"training_usd": -1},
    {"source": " "}, {"call_id": "sk-naive-secret"}, {"body": "texto-privado"},
])
def test_invalid_telemetry_does_not_leak(estimate, bad):
    response = estimate({**REPORT, **bad})
    assert response.status_code == 422
    assert "texto-privado" not in response.text and "sk-naive-secret" not in response.text


def test_no_import_without_authorization(estimate):
    assert estimate({**REPORT, "authorized": False}).status_code == 403
    assert estimate({**REPORT, "authorized": "true"}).status_code == 422
    assert estimate({}).status_code == 422

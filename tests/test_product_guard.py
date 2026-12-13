import pytest
from fastapi.testclient import TestClient
from nexo.product.guard import local_app


@pytest.fixture
def panel():
    app = local_app()

    @app.post("/action")
    def action(payload: dict):
        return {"ok": True}

    with TestClient(app, base_url="http://127.0.0.1:8779", client=("127.0.0.1", 10001),
                    headers={"X-Nexo": "1", "Content-Type": "application/json"}) as client:
        yield client


def test_exact_limit_and_no_store(panel):
    for length, expected in [(8192, 200), (8193, 413)]:
        response = panel.post("/action", content=b"{}" + b" " * (length - 2),
                              headers={"Origin": "http://127.0.0.1:8779"})
        assert response.status_code == expected
        assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("headers,status", [
    ({"Host": "other.invalid"}, 403),
    ({"Origin": "http://127.0.0.1:8080"}, 403),
    ({"Origin": "null"}, 403),
    ({"X-Nexo": "0"}, 403),
    ({"Content-Type": "text/plain"}, 415),
])
def test_reject_unsafe_request(panel, headers, status):
    assert panel.post("/action", headers=headers, json={}).status_code == status


def test_validation_never_echoes_input(panel):
    response = panel.post("/action", json=["private-input"])
    assert response.status_code == 422
    assert "private-input" not in response.text

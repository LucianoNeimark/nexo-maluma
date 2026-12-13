"""The network lives inside Nexo, including when opened from an older link."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

if __package__:
    from ..integracion import mount_routes
else:
    try:
        from empresas.integracion import mount_routes
    except ModuleNotFoundError:
        from integracion import mount_routes


def test_network_routes_preserve_one_session():
    admin, pilot = FastAPI(), FastAPI()
    seen = []

    @pilot.post("/api/predict")
    def predict(body: dict):
        seen.append(body["id"])
        return {"id":body["id"]}

    @pilot.get("/api/state")
    def state():
        return seen

    mount_routes(admin, pilot)
    with TestClient(admin, follow_redirects=False) as client:
        for prefix in ("/red", "/empresas"):
            for ending in ("", "/", "/index.html"):
                response = client.get(prefix+ending)
                assert response.status_code == 307
                assert response.headers["location"] == "/#comunidad"
            assert client.post(prefix+"/api/predict", json={"id":prefix}).json() == {"id":prefix}
        assert client.get("/red/api/state").json() == ["/red", "/empresas"]
        assert client.get("/empresas/api/state").json() == ["/red", "/empresas"]

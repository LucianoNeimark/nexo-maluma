"""Origin metadata belongs to one authenticated poll, never to an entire VPN."""
import numpy as np
from fastapi.testclient import TestClient

from nexo.coordinator import create_app, worker_app
from nexo.weights import REVISION
from nexo.worker import location_headers


class Engine:
    initial = np.zeros(4, dtype=np.float32)


def test_mixed_cluster_places_and_withdrawal(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "America/Argentina/Buenos_Aires")
    key = "test-local-session"
    app = create_app(Engine(), [], key, tmp_path, vpn_url="http://100.68.0.12:8766")

    def poll(client, uid, hint=None):
        headers = {"Authorization": "Bearer " + key, **(hint or {})}
        info = {"id": uid*32, "revision": REVISION, "name": uid, "chip": "test"}
        return client.post("/worker/poll", headers=headers, json=info)

    def state():
        return {w["name"]: w for w in admin.get("/api/state").json()["workers"]}

    with TestClient(app, base_url="http://127.0.0.1:8876", client=("127.0.0.1", 9999)) as admin, \
            TestClient(worker_app(app), client=("100.78.1.2", 9999)) as vpn:
        assert poll(admin, "a").status_code == 204
        assert poll(vpn, "b", location_headers({"zone":"Europe/Madrid"})).status_code == 204
        assert poll(vpn, "c", location_headers({"area":"35.7,139.7"})).status_code == 204
        assert poll(vpn, "d").status_code == 204
        rows = state()
        assert rows["a"]["local"] and rows["a"]["location"]["name"] == "Buenos Aires"
        assert not rows["b"]["local"] and rows["b"]["location"]["name"] == "Madrid"
        assert rows["b"]["location"]["source"] == "timezone"
        assert not rows["c"]["local"] and rows["c"]["location"]["lat"] == 35.7
        assert rows["c"]["location"]["source"] == "device"
        assert rows["d"]["location"] is None and not rows["d"]["local"]
        assert vpn.get("/api/state").status_code == 404
        assert poll(vpn, "c").status_code == 204
        assert state()["c"]["location"] is None
        assert poll(vpn, "b", {"X-Nexo-Area":"-34.6037,-58.3816",
                                "X-Nexo-Timezone":"../../outside"}).status_code == 204
        assert state()["b"]["location"] is None
        assert state()["a"]["location"]["name"] == "Buenos Aires"


def test_worker_never_sends_fine_location_or_arbitrary_zone():
    assert location_headers({}) == {}
    assert location_headers({"area": "12.345,67.890", "zone": "not-a-zone"}) == {}
    assert location_headers({"area": "12.3,67.8", "zone": "Asia/Tokyo"}) == {"X-Nexo-Area": "12.3,67.8"}

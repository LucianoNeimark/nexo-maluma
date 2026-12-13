"""Opt-in exercise for a private, local three-process integration test."""
import argparse
from time import monotonic, sleep

import httpx


def exercise(client):
    def post(route, **body):
        return client.post(route, json=body).raise_for_status().json()

    def state():
        return client.get("state").raise_for_status().json()

    before = state()
    assert before["mode"] == "local" and before["capabilities"]["resume"]
    assert before["status"] in {"idle", "completed"} and len(before["workers"]) == 3
    assert all(w.get("enabled") and w["status"] in {"ready", "done"} for w in before["workers"])
    task = post("product/tasks/demo")
    result = post("product/play", task_id=task["task_id"], rounds=8)
    assert result["plan"]["engine"] == "fedavg"
    removed = None
    restored = False
    try:
        deadline = monotonic() + 240
        while monotonic() < deadline:
            current = state()
            assert current["run"] == result["state"]["run"] and current["mode"] == "local"
            if current["status"] in {"failed", "stopped", "completed"}:
                break
            if current["round"] == 4 and current["status"] == "training" and not removed:
                busy = [w for w in current["workers"] if w["status"] == "training"]
                if busy:
                    removed = busy[-1]["id"]
                    post("participation", id=removed, enabled=False)
            if removed and current["round"] >= 6 and not restored:
                post("participation", id=removed, enabled=True)
                restored = True
            sleep(.05)
        assert current["status"] == "completed" and removed and restored
        assert len(current["history"]) == 9
        for row in current["history"][1:]:
            parts = row["contributions"]
            assert len(parts) == len({p["partition"] for p in parts}) == 3
            assert sum(p["samples"] for p in parts) == 160
            owners = {p["worker"] for p in parts}
            if row["round"] in (4, 5):
                assert removed not in owners
            print("Ronda", row["round"], "· procesos", len(owners), "· intentos", row["attempts"])
        assert current["history"][4]["attempts"] > 3
        print("PASS · relevo en el mismo grupo ·", round(current["elapsed"], 2), "s")
    finally:
        if removed and not restored:
            post("participation", id=removed, enabled=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or not __debug__:
        parser.error("Usá el puerto del ensayo local y Python sin optimizaciones.")
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}/api/", trust_env=False,
                      headers={"X-Nexo": "1"}, timeout=15) as session:
        exercise(session)

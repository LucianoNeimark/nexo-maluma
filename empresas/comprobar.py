"""Entrenar los tres modos y verificar sus artefactos en un panel local de prueba."""
import argparse
import hashlib
import time

import httpx


def check(host, rounds):
    with httpx.Client(base_url=host, trust_env=False, headers={"X-Nexo":"1"}, timeout=40) as client:
        def api(route, body=None):
            response = (client.get("/api/"+route) if body is None else
                        client.post("/api/"+route, json=body))
            response.raise_for_status()
            return response.json()

        state = api("state")
        if state["vpn_mode"] or state["active"] or state["balance"] < 3 * rounds:
            raise RuntimeError("Usá un panel local libre con suficientes créditos de prueba.")
        for mode in ("private","federated","community"):
            before = state["balance"]
            cost = 3 * rounds if mode == "community" else 0
            state = api("start", {"mode":mode,"rounds":rounds,"budget":cost})
            uid = state["active"]["id"]
            deadline = time.monotonic() + 300 * rounds
            while state["active"]:
                if time.monotonic() > deadline:
                    raise TimeoutError("El panel sigue ocupado. Revisá el estado de los nodos.")
                time.sleep(0.5)
                state = api("state")
            run = state["runs"][0]
            assert run["id"] == uid and run["status"] == "completed", run["error"]
            assert state["balance"] == before - cost
            assert len(run["history"]) == rounds + 1
            assert sum(n["samples"] for n in run["nodes"]) == 160
            assert sum(n["credits"] for n in run["nodes"]) == cost
            assert all(n["round"] == rounds for n in run["nodes"])
            base = f"/api/runs/{uid}/"
            assert client.get(base+"report").json() == run
            assert hashlib.sha256(client.get(base+"adapter").content).hexdigest() == run["sha256"]
            assert uid in client.get(base+"patch").text
            pred = api("predict", {"id":uid,"text":"Me cobraron dos veces el mismo pedido."})
            assert pred["id"] == uid and pred["label"] in ("envios","pagos","cuenta","devoluciones")
            print(mode, run["history"][0]["correct"], "→", run["history"][-1]["correct"],
                  "de 40 ·", run["seconds"], "s ·", cost, "créditos de prueba", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--rounds", type=int, choices=range(1,13), default=8)
    args = parser.parse_args()
    check(f"http://127.0.0.1:{args.port}", args.rounds)

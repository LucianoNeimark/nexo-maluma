"""Exercise one isolated local panel with synthetic tickets and the mock provider.

Run against a fresh examples.product.serve instance using the same NEXO_RUNS:
    .venv/bin/python tests/product/acceptance.py --port 8876 --runs runs/acceptance

Pass --github to also read the product branch on GitHub before starting.
"""

import argparse
from pathlib import Path
import re
from time import monotonic, sleep

import httpx

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = "examples/product/sample/support.py"
PRODUCT = "/api/product/"
TICKET = {"text": "Me cobraron dos veces el mismo pedido."}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def scan(client, github):
    source = (dict(kind="github", repo="LucianoNeimark/nexo-maluma", ref="codex/martin-producto")
              if github else dict(kind="local", repo=str(ROOT), ref="HEAD"))
    result = client.post(PRODUCT + "scan", json=source).raise_for_status().json()
    check(re.fullmatch("[0-9a-f]{40}", result["sha"]), "Falta la revisión Git del análisis.")
    matches = [row for row in result["candidates"] if row["path"] == SAMPLE and
               row["task"] == "support_classification" and row["provider"] == "openai"
               and not row["dynamic"] and row["priority"] == 2]
    check(len(matches) == 1, "Se esperaba una sola clasificación de soporte compatible.")
    print(f"{source['kind']} · {result['sha'][:12]} · {result['files']} archivos · "
          f"{SAMPLE} en la línea {matches[0]['line']}", flush=True)


def train(client, task, rounds):
    state = client.get("/api/state").raise_for_status().json()
    check(state["mode"] == "local" and state["status"] == "idle" and not state.get("run"),
          "Se requiere una instancia local nueva y sin corridas previas.")
    check(any(w["status"] == "ready" for w in state["workers"]), "Falta un nodo listo.")
    body = {"task_id": task["task_id"], "rounds": rounds}
    choice = client.post(PRODUCT + "plan", json=body).raise_for_status().json()
    check(choice["engine"] == "fedavg", "El panel de aceptación requiere FedAvg.")
    result = client.post(PRODUCT + "play", json=body).raise_for_status().json()
    check(result["plan"]["engine"] == choice["engine"], "Cambió la elección del motor.")
    run = result["state"]["run"]
    check(run, "Falta el identificador de la corrida.")
    deadline = monotonic() + 600
    while monotonic() < deadline:
        state = client.get("/api/state").raise_for_status().json()
        check((state.get("task_id"), state["run"]) == (task["task_id"], run),
              "La tarea o la versión cambió durante el ensayo.")
        if state["status"] == "completed":
            check(state["round"] == rounds, "No se completaron las rondas pedidas.")
            print(f"FedAvg · {rounds} rondas · {state['elapsed']:.2f} s", flush=True)
            return run
        check(state["status"] in {"training", "evaluating"}, "La corrida se interrumpió.")
        sleep(.5)
    raise RuntimeError("La corrida no terminó en 10 minutos. Revisá el panel aislado.")


def verify_change(client, report, runs):
    run = report["run"]
    check(re.fullmatch(r"product-[A-Za-z0-9_-]+", report["artifact"]), "Nombre de copia inválido.")
    folder = runs / report["artifact"]
    check(not folder.is_symlink() and folder.is_dir(), "Revisá la ruta de NEXO_RUNS.")
    original = (ROOT / SAMPLE).read_bytes()
    copy = folder / "support.py"
    check(copy.read_bytes() == original and report["mode"] == "off", "La copia debe empezar intacta.")
    for name, key in [("PR.md", "pr_text"), ("replacement.diff", "diff")]:
        check(report[key] and (folder / name).read_text(encoding="utf8") == report[key],
              f"El artefacto {name} no coincide con el informe.")

    def switch(mode, expected=200):
        response = client.post(PRODUCT + "replacement", json=dict(run=run, mode=mode, percent=100))
        check(response.status_code == expected, f"Estado inesperado al solicitar {mode}.")
        if expected == 200:
            check(response.json()["mode"] == mode, f"No se aplicó el modo {mode}.")

    def resolve():
        value = client.post(PRODUCT + "resolve", json=TICKET).raise_for_status().json()
        check(value["run"] == run, "Se resolvió el ticket con otra versión.")
        check(all(item["simulated"] and item["charged_usd"] == 0 for item in value["telemetry"]),
              "La telemetría no corresponde al proveedor simulado.")
        return value

    try:
        switch("shadow")
        shadow = resolve()
        check(shadow["route"] == "shadow" and shadow["label"] == "pagos"
              and shadow["confidence"] is not None and copy.read_bytes() != original,
              "La prueba en sombra no conservó la respuesta o no consultó el modelo.")
        if report["passed"]:
            switch("active")
            active = resolve()
            check(active["route"] == "local" or (active["route"] == "fallback"
                  and active["reason"] == "low_confidence"), "Falló el enrutamiento en la copia.")
            print("Activación en copia ·", active["route"])
        else:
            switch("active", 409)
            check(resolve()["route"] == "shadow", "Se activó un modelo bloqueado.")
            print("Bloqueo por calidad verificado ·", " ".join(report["reasons"]))
    finally:
        switch("off")
    check(copy.read_bytes() == original == (ROOT / SAMPLE).read_bytes()
          and resolve()["route"] == "original", "Falló la reversión.")
    print("PASS · sombra, control de activación, artefactos y reversión")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--github", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Se requiere un puerto local entre 1024 y 65535.")
    origin = f"http://127.0.0.1:{args.port}"
    with httpx.Client(base_url=origin, trust_env=False, follow_redirects=False, timeout=120,
                      headers={"X-Nexo": "1", "Origin": origin}) as client:
        scan(client, github=False)
        if args.github:
            scan(client, github=True)
        task = client.post(PRODUCT + "tasks/demo", json={}).raise_for_status().json()
        check(task["source"] == "demo" and re.fullmatch("[0-9a-f]{32}", task["task_id"])
              and (args.runs / "tasks" / task["task_id"] / "task.json").is_file(),
              "Falta la tarea sintética. Verificá que --runs coincida con NEXO_RUNS.")
        run = train(client, task, args.rounds)
        body = dict(task_id=task["task_id"], run=run, engine="fedavg")
        report = client.post(PRODUCT + "evaluate", json=body).raise_for_status().json()
        check(all(report[k] == v for k, v in body.items()) and report["simulated_provider"]
              and report["calibration"]["split"] == "eval" and report["split"] == "test"
              and report["passed"] == (not report["reasons"]), "Evaluación inconsistente.")
        for label in ("original", "base", "tuned"):
            score = report["metrics"][label]
            check(score["available"] and score["samples"] == task["counts"]["test"]
                  and score["provider_charged_usd"] == 0, "Comparación incompleta.")
            print(f"{label} · {score['correct']}/{score['samples']} · "
                  f"cobertura {score['coverage']:.1%} · p95 {score['p95_ms']:.1f} ms")
        verify_change(client, report, args.runs)


if __name__ == "__main__":
    main()

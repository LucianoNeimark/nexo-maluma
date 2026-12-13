"""Exercise the zip, native session and coordinator with two real desktop workers."""
import json
import math
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check_views(report, state):
    """One local process registers first, then the two app sessions, without churn."""
    views = json.loads(report.read_text())
    workers = state["workers"]
    assert len(views) == 2 and len(workers) == 3
    assert [w["local"] for w in workers] == [True, False, False]
    owners = []
    for view in views:
        mine = [node["slot"] for node in view if node["mine"]]
        assert len(mine) == 1
        owners.extend(mine)
        for slot, (node, worker) in enumerate(zip(view, workers, strict=True), 1):
            assert node["slot"] == slot
            assert node["status"] == worker["status"] == "done"
            assert node["samples"] == worker["samples"]
            assert math.isclose(node["seconds"], worker["seconds"], rel_tol=1e-12)
    assert sorted(owners) == [2, 3]


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    archive = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else ROOT/"dist"/"Nexo-Nodo.zip"
    with TemporaryDirectory(prefix="Prueba Nexo ") as tmp:
        work = Path(tmp)
        subprocess.run(["ditto", "-x", "-k", str(archive), str(work)], cwd=ROOT, check=True)
        app = work/"Nexo Nodo.app"
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
        executable = work/"Smoke"
        subprocess.run(["xcrun", "swiftc", "-parse-as-library", "macos/PowerSession.swift",
                        "macos/Session.swift",
                        "tests/Smoke.swift", "-o", str(executable)], cwd=ROOT, check=True)
        admin, workers = port(), port()
        assert admin != workers
        token = secrets.token_urlsafe(32)

        def api(route, payload=None):
            req = urllib.request.Request(f"http://127.0.0.1:{admin}/api/{route}",
                                         data=json.dumps(payload).encode() if payload else None,
                                         headers={"Content-Type": "application/json", "X-Nexo": "1"})
            with OPENER.open(req, timeout=10) as response:
                return json.load(response)

        def wait_for(condition, seconds=90):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                assert server.poll() is None
                if smoke and smoke.poll() not in (0, None):
                    raise AssertionError("El cliente terminó con error.")
                try:
                    state = api("state")
                except OSError:
                    time.sleep(0.25)
                    continue
                if condition(state):
                    return state
                time.sleep(0.3)
            raise TimeoutError("La integración no terminó a tiempo.")

        smoke = None
        report = work/"contributions.json"
        server = subprocess.Popen(
            [sys.executable, "-B", "-m", "nexo", "--nodes", "1", "--port", str(admin),
             "--vpn-ip", "127.0.0.1", "--vpn-port", str(workers)], cwd=ROOT,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "NEXO_TOKEN": token, "NEXO_RUNS": str(work/"runs")})
        try:
            wait_for(lambda state: len(state["workers"]) == 1)
            smoke = subprocess.Popen([str(executable), str(app/"Contents"/"Resources"),
                                      f"127.0.0.1:{workers}", str(report)], stdin=subprocess.PIPE, text=True)
            smoke.stdin.write(token + "\n")
            smoke.stdin.close()
            wait_for(lambda state: len(state["workers"]) == 3)
            api("start", {"rounds": 2})
            state = wait_for(lambda s: s["status"] in ("completed", "failed"))
            assert state["status"] == "completed", state["error"]
            assert smoke.wait(timeout=12) == 0
            assert state["round"] == state["rounds"] == 2
            check_views(report, state)
            print("Ejemplos por nodo", [w["samples"] for w in state["workers"]])
            assert sorted(w["samples"] for w in state["workers"]) == [53, 53, 54]
            assert all(w["loss"] is not None for w in state["workers"])
            assert state["available"]
            wait_for(lambda s: sum(w["status"] == "offline" for w in s["workers"]) == 2, seconds=12)
            subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
            print("OK · ZIP portátil, autenticación, entrenamiento, aportes de tres procesos y desconexión")
        finally:
            for proc in (smoke, server):
                if proc and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


if __name__ == "__main__":
    main()

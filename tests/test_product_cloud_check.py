"""Double-click flow tested against a disposable project, without UI, network or MLX."""
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "examples/product/Probar-Nexo.command"
DEFAULT = "Library/Application Support/Nexo/equipo/nexo-equipo.txt"
REPORT = "runs/remote/" + "a" * 32


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\nset -eu\n" + body)
    path.chmod(0o700)


@pytest.fixture
def launch(tmp_path):
    home = tmp_path / "Mi usuario"
    project = tmp_path / "Nexo de prueba"
    launcher = project / "examples/product" / LAUNCHER.name
    launcher.parent.mkdir(parents=True)
    shutil.copy2(LAUNCHER, launcher)
    for relative in ("tests/product/cloud_disconnect.py", "nexo/product/cloud_node.py"):
        path = project / relative
        path.parent.mkdir(parents=True)
        path.touch()

    tools = tmp_path / "bin"
    executable(tools / "uname", 'echo "Darwin arm64"')
    executable(tools / "sw_vers", 'echo "14.4"')
    executable(tools / "open", '[[ "$1" == "$REPORT" ]]; echo open >> "$EVENTS"')
    executable(tools / "osascript", r'''
script=$(cat)
if [[ "$script" == *"choose file"* ]]; then
    echo choose >> "$EVENTS"
    printf '%s\n' "$SELECTED"
elif [[ "$4" == "Probar Nexo" ]]; then
    echo confirm >> "$EVENTS"
    printf '%s\n' "$3" > "$HOME/plan"
    echo "$CHOICE"
elif [[ "$4" == "Ver resultados" ]]; then
    echo success >> "$EVENTS"
    echo "$RESULT_CHOICE"
else
    echo error >> "$EVENTS"
fi
''')
    executable(project / ".venv/bin/python", r'''
if [[ "$2" == -c ]]; then
    echo preflight >> "$EVENTS"
    exit "$PREFLIGHT"
fi
echo run >> "$EVENTS"
[[ "$#" == 6 && "$1" == -B && "$2" == -u && "$3" == tests/product/cloud_disconnect.py ]]
[[ "$4" == --run-private-test && "$5" == --operator-file && "$6" == "$EXPECTED_FILE" ]]
[[ -f "$6" && -z "${NEXO_JOIN_CODE:-}" && -z "${NEXO_COORDINATOR_KEY:-}" ]]
[[ "$HF_HUB_OFFLINE" == 1 && "$PYTHONNOUSERSITE" == 1 ]]
echo "Ronda 2 · proceso interrumpido al recibir 80 ejemplos."
if [[ "$RUNNER" == error ]]; then exit 1; fi
if [[ "$RUNNER" == success ]]; then
    mkdir -p "$REPORT"
    echo '{}' > "$REPORT/report.json"
fi
echo "Ajuste verificado · 35 de 40. Archivos en $REPORT."
''')

    def invoke(*args, default=True, selected=True, confirm="Probar Nexo", result="Cerrar",
               preflight="0", runner="success"):
        private = home / DEFAULT if default else home / "Nexo d'otro equipo.txt"
        private.parent.mkdir(parents=True, exist_ok=True)
        sentinel = "nxo_" + "x" * 43
        if default or selected:
            private.write_text(sentinel)
        events = tmp_path / "events"
        env = dict(PATH=f"{tools}:/usr/bin:/bin", HOME=str(home), EVENTS=str(events),
                   SELECTED=str(private) if selected else "", EXPECTED_FILE=str(private),
                   PREFLIGHT=preflight, CHOICE=confirm, RESULT_CHOICE=result,
                   RUNNER=runner, REPORT=REPORT, NEXO_JOIN_CODE=sentinel, NEXO_COORDINATOR_KEY=sentinel)
        run = subprocess.run([launcher, *args], env=env, cwd=tmp_path, capture_output=True,
                             text=True, timeout=10)
        output = run.stdout + run.stderr
        assert sentinel not in output and str(private) not in output
        return run.returncode, events.read_text().splitlines(), output

    return invoke


@pytest.mark.parametrize("default", [True, False])
def test_confirmed_run_uses_only_the_private_file_path(launch, tmp_path, default):
    rc, events, output = launch(default=default, result="Ver resultados")
    assert rc == 0
    assert events == ["preflight"] + ([] if default else ["choose"]) + ["confirm", "run", "success", "open"]
    assert "Ronda 2" in output and "Prueba verificada" in output and REPORT + "/report.json" in output
    plan = (tmp_path / "Mi usuario" / "plan").read_text()
    assert all(term in plan for term in ("dos procesos", "Internet", "privado", "ronda 2", "sin cortes"))


@pytest.mark.parametrize(("options", "expected"), [
    (dict(default=False, selected=False), ["preflight", "choose"]),
    (dict(confirm="Cerrar"), ["preflight", "confirm"]),
    (dict(confirm=""), ["preflight", "confirm"]),
])
def test_cancel_never_runs_training(launch, options, expected):
    rc, events, _ = launch(**options)
    assert rc == 0 and events == expected


@pytest.mark.parametrize("runner", ["error", "no-report"])
def test_failure_never_looks_like_success(launch, runner):
    rc, events, output = launch(runner=runner)
    assert rc != 0 and events == ["preflight", "confirm", "run", "error"]
    assert "Prueba verificada" not in output


def test_no_automatic_setup_or_file_selection_when_unprepared(launch):
    rc, events, output = launch(default=False, preflight="1")
    assert rc != 0 and events == ["preflight", "error"] and "./nexo.sh setup" in output


def test_rejects_arguments(launch):
    rc, events, _ = launch("--run-private-test")
    assert rc != 0 and events == ["error"]


@pytest.mark.skipif(sys.platform != "darwin", reason="AppleScript compiler requires macOS")
def test_apple_scripts_compile_without_running_them(tmp_path):
    scripts = re.findall(r"<<'APPLESCRIPT'\n(.*?)\nAPPLESCRIPT", LAUNCHER.read_text(), re.S)
    assert len(scripts) == 2
    for index, script in enumerate(scripts):
        subprocess.run(["/usr/bin/osacompile", "-o", tmp_path / f"dialog-{index}.scpt", "-"],
                       input=script, text=True, check=True, timeout=15)

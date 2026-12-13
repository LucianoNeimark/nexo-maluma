"""Pruebas sin red ni GPU del asistente de contribución."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import warnings

import pytest

import aportar


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = Path(aportar.__file__).parent / "Aportar a Nexo.command"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    project = ROOT if (ROOT / "nexo/worker.py").exists() else ROOT / "Nexo Nodo.app/Contents/Resources/project"
    monkeypatch.syspath_prepend(str(project))
    monkeypatch.setattr(aportar.motor, "prepare", Mock())
    monkeypatch.setattr(aportar.httpx, "Client", Mock(side_effect=AssertionError("Sin conexión")))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setitem(sys.modules, "nexo.model", SimpleNamespace(Model=Mock(return_value="model")))
    monkeypatch.setattr(aportar.getpass, "getpass", Mock(side_effect=AssertionError("Sin clave")))


def test_private_destination():
    assert aportar.endpoint(" 100.90.0.1 ") == "http://100.90.0.1:8791"
    assert aportar.endpoint("192.168.2.1:4444") == "http://192.168.2.1:4444"
    for bad in ("localhost", "1.1.1.1", "[::1]", "http://10.1.1.1", "user@10.1.1.1",
                "10.0.0.1:0", "10.0.0.1:", "10.0.0.1:98765", "10.0.0.1:123/path"):
        with pytest.raises((ValueError, argparse.ArgumentTypeError)):
            aportar.endpoint(bad)


def test_confirm_before_key(monkeypatch, capsys):
    answers = iter(["1.1.1.1", "100.91.0.1", "4", "1", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    aportar.main()
    shown = capsys.readouterr().out
    assert "100.91.0.1:8791" in shown and "Puesto 1" in shown and "Cancelado" in shown
    assert "54 consultas ficticias" in shown and "El texto queda acá" in shown
    assert "crédito" not in shown.lower()
    assert "Ctrl+C" in shown and "VPN" in shown
    aportar.getpass.getpass.assert_not_called()
    aportar.httpx.Client.assert_not_called()


def test_confirm_once_never_reuse_or_print_key(monkeypatch, capsys):
    for key in ("NEXO_TOKEN", "NEXO_NODE_TOKEN"):
        monkeypatch.setenv(key, "inherited" * 6)
    answers = iter(["100.70.0.2:1234", "3", "Sí"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    secret = "q" * 42

    def ask(_):
        assert "Puesto 3" in capsys.readouterr().out
        assert "NEXO_NODE_TOKEN" not in os.environ and "NEXO_TOKEN" not in os.environ
        return secret

    monkeypatch.setattr(aportar.getpass, "getpass", ask)
    context = Mock()
    context.__enter__ = Mock(return_value="client")
    context.__exit__ = Mock(return_value=False)
    factory = Mock(return_value=context)
    monkeypatch.setattr(aportar.httpx, "Client", factory)
    monkeypatch.setattr(aportar.nodo, "run", Mock())
    aportar.main()
    opts = factory.call_args.kwargs
    assert opts["headers"]["Authorization"] == "Bearer " + secret
    assert opts["base_url"] == "http://100.70.0.2:1234"
    assert not opts["trust_env"] and not opts["follow_redirects"]
    aportar.nodo.run.assert_called_once_with("client", "model", 2, "community", once=True)
    output = capsys.readouterr()
    assert secret not in output.out + output.err


def test_cannot_echo_credentials(monkeypatch):
    answers = iter(["10.0.0.1", "2", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    def unsafe(_):
        warnings.warn("No echo control", aportar.getpass.GetPassWarning)
        pytest.fail("No se debe aceptar una clave visible.")

    monkeypatch.setattr(aportar.getpass, "getpass", unsafe)
    with pytest.raises(SystemExit, match="ocultar"):
        aportar.main()
    aportar.httpx.Client.assert_not_called()


@pytest.mark.parametrize("mode", ("bundle", "ready", "setup"))
def test_launcher_selects_runtime_and_ignores_env(tmp_path, mode):
    folder = tmp_path / "Nexo en prueba"
    folder.mkdir()
    launcher = folder / LAUNCHER.name
    launcher.write_bytes(LAUNCHER.read_bytes())
    launcher.chmod(0o755)
    if mode == "bundle":
        exe = tmp_path / "Nexo Nodo.app/Contents/Resources/runtime/bin/python3.12"
    else:
        exe = tmp_path / ".venv/bin/python"
        (tmp_path / "nexo").mkdir()
        (tmp_path / "nexo/model.py").touch()
        (tmp_path / ".cache").mkdir()
        if mode == "ready":
            (tmp_path / ".venv").mkdir()
            (tmp_path / ".venv/.installed").touch()
        else:
            setup = tmp_path / "nexo.sh"
            setup.write_text('#!/bin/bash\n[[ "$1" == setup ]] && echo setup\n')
            setup.chmod(0o755)
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text('#!/bin/bash\n[[ -z "$NEXO_NODE_TOKEN" && -z "$NEXO_TOKEN" ]] || exit 1\necho "$@"\n')
    exe.chmod(0o755)
    result = subprocess.run([str(launcher), "--mode", "private"], cwd=tmp_path,
                            env={**os.environ, "NEXO_NODE_TOKEN":"old", "NEXO_TOKEN":"old"},
                            check=True, capture_output=True, text=True)
    assert result.stdout == ("setup\n" if mode == "setup" else "") + "-B aportar.py\n"

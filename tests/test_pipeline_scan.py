"""The CLI uses the mounted coordinator in memory, without importing scanned code."""
import json
import os
import socket
import subprocess

import pytest
from fastapi import FastAPI

from scripts import split_scan


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    endpoints = []
    original = FastAPI.__call__

    async def observe(app, scope, receive, send):
        if scope["type"] == "http":
            endpoints.append((scope["method"], scope["path"]))
        await original(app, scope, receive, send)

    def deny_connection(*_args, **_kwargs):
        pytest.fail("El escaneo local no necesita abrir conexiones.")

    monkeypatch.setattr(FastAPI, "__call__", observe)
    monkeypatch.setattr(socket.socket, "connect", deny_connection)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("NEXO_RUNS", str(tmp_path / "runs"))
    return endpoints


def _git(repo, *args):
    env = dict(PATH=os.environ.get("PATH", os.defpath), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Demo",
         "-c", "user.email=demo@example.invalid", *args],
        check=True, capture_output=True, text=True, cwd=repo, env=env,
    ).stdout.strip()


def _scan(capsys, *args):
    assert split_scan.main([*map(str, args), "--json"]) == 0
    captured = capsys.readouterr()
    assert "SYNTHETIC_MARKER" not in captured.out + captured.err
    return json.loads(captured.out)


def _reject(capsys, *args):
    assert split_scan.main([*map(str, args), "--json"]) == 2
    captured = capsys.readouterr()
    assert not captured.out.strip() and captured.err.strip()
    assert "SYNTHETIC_MARKER" not in captured.err and "Traceback" not in captured.err


def test_committed_python_and_typescript_only(tmp_path, capsys):
    repo = tmp_path / "fixture"
    repo.mkdir()
    _git(repo, "init", "-q", "--template=")
    sentinel = tmp_path / "must-not-exist"
    source = repo / "support.py"
    source.write_text(f'''
from pathlib import Path
Path({str(sentinel)!r}).touch()
from openai import OpenAI
client = OpenAI()
client.responses.create(model="gpt-4o-mini",
    input="SYNTHETIC_MARKER. Clasificá en envios, pagos, devoluciones o cuenta.")
''', encoding="utf-8")
    (repo / "other.ts").write_text('''
import Anthropic from "@anthropic-ai/sdk";
const client = new Anthropic();
client.messages.create({model: process.env.MODEL, messages: []});
client.messages.create({model: "claude-sonnet-4-5", messages: []});
''', encoding="utf-8")
    _git(repo, "add", "support.py", "other.ts")
    _git(repo, "commit", "-qm", "fixture")
    sha = _git(repo, "rev-parse", "HEAD")

    source.write_text("# cambio sin confirmar")
    (repo / "new.py").write_text("invalid syntax (")
    status = _git(repo, "status", "--porcelain")
    data = _scan(capsys, repo)
    assert data["sha"] == sha and data["kind"] == "local"
    assert data["files"] == 2 and not data["warnings"]
    assert len(data["candidates"]) == 3
    pilot = next(c for c in data["candidates"] if c["path"] == "support.py")
    assert pilot["action"] == "pilot" and pilot["task"] == "support_classification"
    assert pilot["provider"] == "openai" and pilot["model"] == "gpt-4o-mini"
    others = [c for c in data["candidates"] if c["path"] == "other.ts"]
    assert {c["dynamic"] for c in others} == {False, True}
    assert all(c["action"] == "review" and c["provider"] == "anthropic" for c in others)
    assert all(c["estimate"] is None for c in data["candidates"])
    assert _git(repo, "status", "--porcelain") == status
    _git(repo, "commit", "-qam", "new revision")
    assert _scan(capsys, repo, "--ref", sha)["candidates"] == data["candidates"]
    assert _scan(capsys, repo)["sha"] != sha
    assert not sentinel.exists()


def test_sample_estimates_via_real_coordinator(tmp_path, capsys, offline):
    result = _scan(capsys, "--sample")
    assert result["kind"] == "sample" and result["files"] == 1
    candidate, = result["candidates"]
    assert candidate["action"] == "pilot" and candidate["estimate"] is None
    site = dict(call_id=candidate["id"], authorized=True, source="piloto", calls=1000,
                billed_usd=120, errors=10, latency_p95_ms=350, local_share=.75,
                inference_usd=4, operations_usd=3, training_usd=10, amortization_months=5,
                corrections_usd=1, projected_errors=40)
    usage = tmp_path / "usage.json"
    usage.write_text(json.dumps(dict(sha=result["sha"], month="2026-11", sites=[site])))
    report = _scan(capsys, "--sample", "--usage", usage)
    assert ("POST", "/api/product/scan") in offline
    assert ("POST", "/api/product/estimate") in offline
    estimate = report["candidates"][0]["estimate"]
    assert estimate["call_id"] == candidate["id"] and not estimate["missing"]
    assert estimate["measured"]["calls"] == 1000 and report["month"] == "2026-11"
    assert "source" not in estimate["measured"]
    costs = estimate["projection"]
    assert costs["baseline_usd"] == 120 and costs["residual_usd"] == 30
    assert costs["projected_usd"] == 40 and costs["net_savings_usd"] == 80
    assert costs["projected_per_correct_usd"] == pytest.approx(40 / 960)
    assert split_scan.main(["--sample", "--usage", str(usage)]) == 0
    rendered = capsys.readouterr().out
    assert "PROBAR EN SOMBRA" in rendered and "USD 80.00/mes" in rendered
    assert "piloto" not in rendered


def test_errors_do_not_echo_payloads_or_repository_text(tmp_path, capsys):
    result = _scan(capsys, "--sample")
    site = dict(call_id=result["candidates"][0]["id"], authorized=True, source="SYNTHETIC_MARKER")
    usage = tmp_path / "invalid.json"
    body = dict(sha=result["sha"], month="2026-11", sites=[site])
    for change in [
        {"sha": "0" * len(result["sha"])}, {"sites": [site, site]},
        {"sites": [{**site, "authorized": False}]}, {"month": "2026-13"},
        {"sites": [{**site, "calls": -1}]},
        {"sites": [{"source": site["source"], "authorized": True}]},
        {"sites": [{**site, "call_id": "abcdef" * 3}]},
    ]:
        usage.write_text(json.dumps({**body, **change}))
        _reject(capsys, "--sample", "--usage", usage)
    usage.write_text(json.dumps(body) + " " * (1 << 20))
    _reject(capsys, "--sample", "--usage", usage)
    (tmp_path / "bad.py").write_text("SYNTHETIC_MARKER")
    _reject(capsys, tmp_path)


def test_template_and_human_report(capsys, tmp_path):
    report = _scan(capsys, "--sample")
    assert split_scan.main(["--sample", "--usage-template"]) == 0
    template = json.loads(capsys.readouterr().out)
    assert template["sha"] == report["sha"]
    (item,) = template["sites"]
    assert item["call_id"] == report["candidates"][0]["id"]
    assert item["calls"] is None and item["billed_usd"] is None
    assert item["authorized"] is False
    usage = tmp_path / "telemetry.json"
    usage.write_text(json.dumps(template))
    _reject(capsys, "--sample", "--usage", usage)
    assert split_scan.main(["--sample"]) == 0
    message = capsys.readouterr().out
    assert "support.py:16" in message and "PROBAR EN SOMBRA" in message
    assert "sin estimar" in message and "USD" not in message


def test_focus_finds_late_file_without_changing_call_ids(tmp_path, capsys):
    repo = tmp_path / "checkout"
    repo.mkdir()
    _git(repo, "init", "-q", "--template=")
    (repo / "z.ts").write_text('''
import Anthropic from "@anthropic-ai/sdk";
const client = new Anthropic();
client.messages.create({model: process.env.MODEL, messages: []}); client.messages.create({model: "claude-opus-4-1", messages: []});
''')
    _git(repo, "add", "z.ts")
    _git(repo, "commit", "-qm", "inbox")
    full = _scan(capsys, repo)
    selected = _scan(capsys, repo, "--file", "z.ts")
    assert len(full["candidates"]) == 2
    assert selected["candidates"] == full["candidates"]
    assert selected["sha"] == full["sha"]
    assert selected["selected"] == ["z.ts"]
    for i in range(161):
        (repo / f"a{i}.ts").write_text("// bounds")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "larger project")
    after = _scan(capsys, repo, "--file", "z.ts")
    assert len(after["candidates"]) == 2
    assert after["sha"] == _git(repo, "rev-parse", "HEAD")
    assert after["candidates"][0]["id"] != full["candidates"][0]["id"]
    _reject(capsys, repo, "--file", "../z.ts")
    _reject(capsys, "--sample", "--file", "z.ts")

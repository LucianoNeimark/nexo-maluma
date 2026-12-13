"""In-memory scan, pinned synthetic guide and draft decisions without MLX or API calls."""
import hashlib
import json
import os
import socket
import subprocess
from types import SimpleNamespace

import pytest

from nexo.drafts.generator import messages
from scripts import split_demo as demo


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Esta prueba no necesita conexiones ni carga de modelos.")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(demo.Desk, "load", forbidden)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("NEXO_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("NEXO_DRAFT_REPO", raising=False)
    monkeypatch.delenv("NEXO_DRAFT_REF", raising=False)


def _git(repo, *args):
    env = dict(PATH=os.environ.get("PATH", os.defpath), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "--no-pager", *args], cwd=repo, env=env,
                          capture_output=True, check=True, text=True).stdout.strip()


def test_demo_traces_the_question_and_call_to_one_commit(tmp_path):
    output = tmp_path / "demo"
    report = demo.run(output)
    assert report["synthetic"] is True and report["scan_ms"] >= 0
    assert json.loads((output / "result.json").read_bytes()) == report
    repo, scan, evidence = output / "repo", report["scan"], report["evidence"]
    sha = _git(repo, "rev-parse", "HEAD")
    assert scan["sha"] == sha and scan["kind"] == "local"
    assert not _git(repo, "status", "--porcelain")

    def committed(path):
        return _git(repo, "show", "--no-ext-diff", "--no-textconv", f"{sha}:{path}")

    candidate, = scan["candidates"]
    assert candidate["provider"] == "anthropic" and candidate["action"] == "review"
    assert candidate["model"] == demo.MODEL and candidate["estimate"] is None
    source = committed(candidate["path"])
    assert source == demo.PROVIDER.replace("__MODEL__", demo.MODEL).strip()
    assert "messages.create" in source.splitlines()[candidate["line"] - 1]
    guide, = json.loads(committed("kapso/knowledge/creator-faq.json"))
    question, *controls = json.loads(committed("eval.json"))["cases"]
    assert guide == evidence["guide"] and guide["audience"] == "CREATOR"
    assert question["action"] == "reply" and question["question"] == evidence["question"]
    prompt = messages(question["question"], guide)
    assert hashlib.sha256(demo.pretty(prompt).encode()).hexdigest() == evidence["input_sha256"]
    assert evidence["controls"] == controls
    assert {c["action"] for c in controls} == {"handoff", "no_reply"}
    assert evidence["draft"] is None and evidence["model"] is None
    assert evidence["external_calls"] == 0 and evidence["delivered"] is False
    assert evidence["opus_comparison"] is None and evidence["monthly_volume"] is None
    assert demo.run(tmp_path / "repeat")["scan"] == scan


def test_existing_output_is_untouched(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    original = output / "result.json"
    original.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        demo.run(output)
    assert list(output.iterdir()) == [original] and original.read_bytes() == b"previous"


def test_only_the_factual_question_reaches_the_fake_generator(tmp_path, monkeypatch):
    calls = []
    draft = ". ".join(demo.CONCEPTS) + "."

    def generate(question, article):
        calls.append((question, article["slug"], article["content"]))
        return dict(text=draft, finish_reason="stop", input_tokens=20, output_tokens=10,
                    seconds=.125)

    def load(desk, variant):
        assert variant == "base"
        return SimpleNamespace(generate=generate)

    monkeypatch.setattr(demo.Desk, "load", load)
    evidence = demo.run(tmp_path / "inference", infer=True)["evidence"]
    guide = evidence["guide"]
    assert calls == [(evidence["question"], guide["slug"], guide["content"])]
    assert evidence["inference_ms"] == 125 and evidence["draft"] == draft
    assert evidence["concepts"] == dict.fromkeys(demo.CONCEPTS, True)
    assert evidence["opus_comparison"] is None and not evidence["delivered"]


def test_provider_example_is_review_only_and_skips_controls():
    # Only compile our own constant. Never import or execute a scanned file.
    namespace = {}
    exec(compile(demo.PROVIDER.replace("__MODEL__", demo.MODEL), "<synthetic-demo>", "exec"),
         namespace)
    propose = namespace["propose"]
    prompt = messages(demo.QUESTION, demo.GUIDE)
    calls = []
    answer = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(text=" Borrador ")])

    def create(**kwargs):
        calls.append(kwargs)
        return answer

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    for action in ("handoff", "no_reply", "draft"):
        result = propose(client, {"action": action, "article": None}, prompt)
        assert result["accion"] == ("no_reply" if action == "no_reply" else "handoff")
        assert result["respuesta"] is None and result["retenidoPor"] == ["staff_review"]
    assert not calls
    hit = {"action": "draft", "article": demo.GUIDE}
    result = propose(client, hit, prompt)
    assert result == dict(accion="reply", respuesta="Borrador", retenidoPor=["staff_review"])
    assert len(calls) == 1 and calls[0]["model"] == demo.MODEL
    assert calls[0]["system"] == prompt[0]["content"] and calls[0]["messages"] == prompt[1:]
    for reason, text in (("max_tokens", "Parcial"), ("end_turn", "SIN_RESPALDO"), ("end_turn", " ")):
        answer.stop_reason, answer.content[0].text = reason, text
        result = propose(client, hit, prompt)
        assert result == dict(accion="handoff", respuesta=None, retenidoPor=["staff_review"])

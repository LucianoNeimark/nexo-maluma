"""Synthetic fixtures only. Exercise Desk routing with a fake knowledge base and generator."""
import json
from types import SimpleNamespace

import pytest

from nexo.drafts import evaluate, service


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    data = runs / "data"
    data.mkdir(parents=True)
    receipt = {}
    for name in ("train", "valid"):
        path = data / f"{name}.jsonl"
        user = dict(role="user", content=json.dumps({"consulta": f"Pregunta {name}"}))
        path.write_text(json.dumps({"messages": [{}, user, {}]}) + "\n")
        receipt[name + "_sha256"] = evaluate.digest(path)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setenv("NEXO_DRAFT_REPO", str(tmp_path))
    monkeypatch.setenv("NEXO_DRAFT_REF", "rev")
    monkeypatch.setenv("NEXO_RUNS", str(runs / "demo"))
    for key in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
        monkeypatch.delenv(key, raising=False)

    class Knowledge:
        sha = "synthetic"

        def __init__(self, repo, ref):
            assert repo == tmp_path and ref == "rev"

        def lookup(self, question):
            action = {"ayuda": "handoff", "gracias": "no_reply"}.get(question, "draft")
            article = dict(title="Guía", slug="guia", content="Guía sintética.")
            return dict(action=action, article=article if action == "draft" else None,
                        reason="test", category="test")

    calls = []

    def load(desk, variant):
        assert desk.folder == runs / "demo" / "drafts"
        assert desk.weights == evaluate.WEIGHTS

        def generate(question, article):
            calls.append((variant, question))
            n = 2 if question == "primera" else 4
            answer = "Guía de revisión. Subí." if variant == "lora" else "guía de revisiones. Subí."
            return dict(text=answer, input_tokens=n * 10, output_tokens=n,
                        seconds=n / 100, finish_reason="stop")

        return SimpleNamespace(generate=generate)

    monkeypatch.setattr(service, "Knowledge", Knowledge)
    monkeypatch.setattr(service.Desk, "adapter", lambda desk, variant: receipt)
    monkeypatch.setattr(service.Desk, "load", load)
    return runs / "eval.json", data, calls


def run(inputs, cases):
    path, data, _ = inputs
    path.write_text(json.dumps({"cases": cases}))
    evaluate.main(["--input", str(path), "--data", str(data)])


def test_offline_cli_separates_controls_and_inference(inputs, capsys):
    run(inputs, [
        dict(question="primera", action="reply", groups=[["GUIA-DE-REVISION"], ["cargá", "subí"]]),
        dict(question="ayuda", action="handoff"),
        dict(question="segunda", action="reply", groups=[["subí"]]),
        dict(question="gracias", action="no_reply"),
    ])
    out = capsys.readouterr().out
    assert all(term not in out for term in ["primera", "guía", "revisiones", "gracias"])
    report = json.loads(out)
    assert report["base"]["failed_indices"] == [1]
    assert report["lora"]["passed"] == 4
    for variant in report.values():
        assert variant["inferences"] == variant["controls_without_inference"] == 2
        assert variant["median"]["inference_ms"] == 30
        assert variant["median"]["input_tokens"] == 30
        assert variant["median"]["output_tokens"] == 3
        assert variant["by_action"]["handoff"] == {"passed": 1, "total": 1}
    assert inputs[2] == [(v, q) for v in ("base", "lora") for q in ("primera", "segunda")]


def test_bad_control_route_never_generates(inputs, capsys):
    run(inputs, [dict(question="privado", action="handoff")])
    report = json.loads(capsys.readouterr().out)
    assert not inputs[2]
    assert report["base"]["failed_indices"] == [1]
    assert report["lora"]["median"]["inference_ms"] is None


def test_compare_sharded_result(inputs, capsys):
    path, data, calls = inputs
    path.write_text(json.dumps({"cases": [dict(question="primera", action="reply", groups=[["subí"]])]}))
    evaluate.main(["--input", str(path), "--data", str(data), "--variant", "split"])
    assert json.loads(capsys.readouterr().out)["split"]["passed"] == 1
    assert calls == [("base", "primera"), ("split", "primera")]


@pytest.mark.parametrize("question,groups", [
    ("¿Pregúnta train?", [["ok"]]), ("PREGUNTA VALID", [["ok"]]),
    ("PRIVADO", [["ok"]]), ("test", [[]]), ("test", [[".*"]]), ("test", ["literal"]),
])
def test_duplicates_or_invalid_concepts_fail_before_inference(inputs, capsys, question, groups):
    with pytest.raises(SystemExit):
        run(inputs, [dict(question="privado", action="reply", groups=[["ok"]]),
                     dict(question=question, action="reply", groups=groups)])
    assert not inputs[2] and "privado" not in capsys.readouterr().err


def test_rejects_changed_training_data_or_external_file(inputs):
    path, data, calls = inputs
    cases = [dict(question="primera", action="reply", groups=[["subí"]])]
    with pytest.raises(SystemExit):
        run((path.parent.parent / "outside.json", data, calls), cases)
    (data / "valid.jsonl").write_text("")
    with pytest.raises(SystemExit):
        run(inputs, cases)
    assert not calls

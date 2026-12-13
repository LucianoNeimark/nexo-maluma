"""Real offline FAQ retrieval and routing, without loading the model or an API."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import split_kora as kora


@pytest.fixture
def local(tmp_path, monkeypatch):
    calls = []

    def generate(question, article):
        calls.append(question)
        return dict(text=article["content"], finish_reason="stop",
                    input_tokens=12, output_tokens=5, seconds=.02)

    def load(desk, variant):
        assert variant == "base"
        return SimpleNamespace(generate=generate)

    monkeypatch.setattr(kora.Desk, "load", load)
    for env in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
        monkeypatch.delenv(env, raising=False)
    output = tmp_path / "first"
    report = kora.run(output)
    return output, report, calls


def test_offline_desk_does_not_generate_on_controls(local):
    output, report, calls = local
    assert calls == [q for q, *_ in kora.FACTS]
    assert len(report["cases"]) == 12 and report["comparison"] == "missing_opus"
    assert not (output / "blind.json").exists() and not (output / "key.json").exists()
    assert report["metrics"]["reply"] == {"passed": 6, "total": 6}
    assert report["metrics"]["handoff"] == {"passed": 4, "total": 4}
    assert report["metrics"]["no_reply"] == {"passed": 2, "total": 2}
    assert report["metrics"]["inference_ms"] == {"p50": 20, "p95": 20}
    assert report["metrics"]["savings_usd"] is None
    assert report["metrics"]["local_total_cost_usd"] is None
    assert all(not c["audit"]["external_calls"] and not c["audit"]["delivered"]
               for c in report["cases"])
    package = (output / "opus-prompts.json").read_bytes()
    assert hashlib.sha256(package).hexdigest() == report["package_sha256"]
    prompts = json.loads(package)["cases"]
    assert len(prompts) == 6
    for row, fact in zip(prompts, kora.FACTS):
        assert set(row) == {"id", "messages"}
        assert row["messages"] == kora.messages(fact[0], dict(title=fact[1], content=fact[2]))
    with pytest.raises(ValueError):
        kora.run(output)


@pytest.mark.parametrize("i,text,issue", [
    (0, "No toques Solicitar revisión. Evitá la sección Contenido.", "posible_negacion"),
    (1, "Abrí Perfil y tocá Conectar cuenta. Instagram se vincula en dos días.",
     "posible_dato_sin_respaldo"),
    (2, "Usá formato vertical de 30 segundos. También se acepta horizontal.",
     "posible_dato_sin_respaldo"),
    (3, "Los pagos son los martes a las 14:00. Consultá Pagos.", "falta_concepto"),
    (3, "Los pagos son los martes a las 14:00 hora de Buenos Aires. También el jueves.",
     "posible_dato_sin_respaldo"),
    (4, "Abrí Explorar y elegí Campañas abiertas.", "extension"),
    (5, None, "sin_borrador"),
])
def test_screening_vetoes(i, text, issue):
    assert issue in kora.grade(text, kora.FACTS[i])


def imported(report):
    return dict(model="claude-opus-4-6", package_sha256=report["package_sha256"],
                responses=[dict(id=c["id"], text="Alternativa de prueba. Texto sintético.")
                           for c in reversed(report["cases"][:6])])


def test_blind_export_and_package_reproducibility(tmp_path, local):
    output, report, _ = local
    responses = tmp_path / "test-input.json"
    responses.write_text(json.dumps(imported(report)))
    paired = tmp_path / "paired"
    second = kora.run(paired, responses)
    assert second["comparison"] == "blind_pending"
    assert (paired / "opus-prompts.json").read_bytes() == (output / "opus-prompts.json").read_bytes()
    key = json.loads((paired / "key.json").read_bytes())
    assert key["provenance_verified"] is False and key["opus_model_declared"] == "claude-opus-4-6"
    blind = json.loads((paired / "blind.json").read_bytes())
    assert len(blind["cases"]) == 6
    assert sorted(c["local"] for c in key["cases"]) == ["A"] * 3 + ["B"] * 3
    for item, link, row in zip(blind["cases"], key["cases"], report["cases"]):
        assert set(item) == {"id", "question", "source", "A", "B", "vote", "reason"}
        assert item["id"] == link["id"] == row["id"] and item["vote"] is None
        assert item[link["local"]] == row["text"]
        assert item[link["opus"]].startswith("Alternativa")
    assert (paired / "key.json").stat().st_mode & 0o077 == 0


def test_rejects_mismatched_or_incomplete_comparisons_before_generation(tmp_path, local):
    _, report, calls = local
    path = tmp_path / "bad.json"
    first = imported(report)
    rows = first["responses"]
    for change in ({"model": "opus"}, {"model": "claude-opus-latest"},
                   {"package_sha256": "0" * 64}, {"responses": rows[:-1]},
                   {"responses": rows + rows[:1]},
                   {"responses": [*rows, {"id": "K07", "text": "control"}]}):
        path.write_text(json.dumps({**first, **change}))
        with pytest.raises(ValueError):
            kora.run(tmp_path / "invalid", path)
    assert not (tmp_path / "invalid").exists() and len(calls) == 6

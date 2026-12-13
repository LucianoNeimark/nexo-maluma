import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from nexo import coordinator
from nexo.drafts import corpus, service
from nexo.drafts.weights import REVISION, digest
from test_coordinator import Engine, TOKEN, TRAIN, local, ADMIN


class Source:
    sha = "9" * 40
    model_default = "test-model"
    articles = [dict(title="Revisión de videos", slug="revision", content="Pedí la revisión en el grupo.")]

    def __init__(self, *args):
        pass

    def lookup(self, text):
        allowed = text == "¿Cómo pido una revisión?"
        return dict(action="draft" if allowed else "handoff", category="contenido",
                    reason="Revisión", article=self.articles[0] if allowed else None)


@pytest.fixture
def panel(monkeypatch, tmp_path):
    monkeypatch.setattr(coordinator, "optional_api", lambda name: None)
    monkeypatch.setattr(service, "Knowledge", Source)
    monkeypatch.setenv("NEXO_DRAFT_REPO", str(tmp_path))
    return coordinator.create_app(Engine(), TRAIN, TOKEN, tmp_path)


def test_local_drafts_only(panel):
    with local(panel) as api, TestClient(coordinator.worker_app(panel)) as vpn:
        assert api.get("/bandeja/").status_code == 200
        assert api.get("/api/state").json()["capabilities"]["drafts"]
        assert api.get("/api/drafts/status").json()["source"] == Source.sha
        for path in ["/bandeja/", "/api/drafts/status", "/api/drafts/reply"]:
            assert vpn.get(path).status_code == 404
            assert vpn.post(path, json={}, headers=ADMIN).status_code == 404
        assert api.post("/api/drafts/reply", json={"text":"ok"}).status_code == 403
        for payload in ({"text":" "}, {"text":"x" * 601}, {"text":"msg","send":True},
                        {"text":"msg","variant":"external"}):
            assert api.post("/api/drafts/reply", headers=ADMIN, json=payload).status_code == 422
        lock = panel.state.training_lock
        api.portal.call(lock.acquire)
        try:
            assert api.post("/api/drafts/reply", json={"text":"ok"}, headers=ADMIN).status_code == 409
        finally:
            api.portal.call(lock.release)
        reply = api.post("/api/drafts/reply", json={"text":"privado"}, headers=ADMIN)
        assert "privado" not in reply.text
        assert reply.json()["result"]["accion"] == "handoff"
        assert reply.json()["result"]["respuesta"] is None
        assert reply.json()["audit"]["external_calls"] == 0


def test_staff_contract_and_no_delivery(panel, monkeypatch):
    def generate(text, article):
        return dict(text="Pedí la revisión en el grupo.", input_tokens=41, output_tokens=8,
                    seconds=.15, finish_reason="stop")

    monkeypatch.setattr(service.Desk, "load", lambda self, variant: SimpleNamespace(generate=generate))
    with local(panel) as api:
        result = api.post("/api/drafts/reply", headers=ADMIN,
                          json={"text":"¿Cómo pido una revisión?"}).json()
        staff = result["result"]
        assert staff["ok"] and staff["accion"] == "reply" and staff["retenidoPor"] == ["staff_review"]
        assert staff["creador"] is None and not staff["propone"] and not staff["herramientas"]
        assert result["audit"]["delivered"] is False and result["audit"]["slug"] == "revision"
        assert result["audit"]["output_tokens"] == 8
        assert result["excerpt"] == Source.articles[0]["content"]
        assert "excerpt" not in result["audit"]


def test_no_outbox_or_recipient_fields(panel, monkeypatch):
    def fail(*args):
        pytest.fail("Una solicitud de envío no puede llegar al modelo.")

    monkeypatch.setattr(service.Desk, "load", fail)
    with local(panel) as api:
        for field in ("send", "to", "phone", "recipient", "whatsapp", "creador", "webhook"):
            data = {"text": "¿Cómo pido una revisión?", field: "simulado"}
            assert api.post("/api/drafts/reply", headers=ADMIN, json=data).status_code == 422
        for route in ("send", "deliver", "whatsapp", "publish"):
            assert api.post("/api/drafts/" + route, headers=ADMIN, json={}).status_code in (404, 405)
        html = api.get("/bandeja/").text
        assert "connect-src 'self'" in html and "form-action 'none'" in html


def test_excerpt_only_shows_a_filtered_fact():
    article = dict(content="Hechos:\n- Saludos.\n- Horario del taller los lunes.\n"
                           "Cómo responder:\n- El horario del taller lo confirma a mano el equipo.")
    assert service.excerpt(article, "¿Qué horario tiene el taller?") == "Horario del taller los lunes."
    assert service.excerpt(None, "reclamo") is None


def test_ready_checks_the_whole_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "Knowledge", Source)
    desk = service.Desk(tmp_path, "ref", tmp_path, tmp_path)
    (tmp_path / "model.safetensors").write_text("unverified")
    assert not desk.status()["ready"]
    for name in service.DIGESTS:
        (tmp_path / name).touch()
    assert not desk.status()["ready"]


def test_corpus_and_pinned_adapter(monkeypatch, tmp_path):
    kb = Source()
    data = dict(sha=kb.sha, train=[["revision","¿Dónde hago la revisión?", "En el grupo."]],
                valid=[["revision","¿Adónde lo mando para revisión?", "Mandalo al grupo."]])
    receipt = corpus.prepare(kb, data, tmp_path/"pairs")
    assert receipt["train"] == receipt["valid"] == 1
    assert digest(tmp_path/"pairs"/"train.jsonl") == receipt["train_sha256"]
    with pytest.raises(ValueError):
        corpus.prepare(kb, dict(data, sha="other"), tmp_path/"other")
    with pytest.raises(ValueError):
        corpus.prepare(kb, dict(data, valid=data["train"]), tmp_path/"duplicate")
    monkeypatch.setattr(service, "Knowledge", Source)
    desk = service.Desk(tmp_path, "ref", tmp_path, tmp_path)
    assert not desk.adapter()
    ad = tmp_path/"adapter"
    ad.mkdir()
    for fname in ("adapters.safetensors", "adapter_config.json"):
        (ad/fname).write_bytes(b"fixture")
        receipt[fname] = digest(ad/fname)
    (ad/"source.json").write_text(json.dumps(receipt))
    assert not desk.adapter()
    receipt["steps"] = 1
    (ad/"source.json").write_text(json.dumps(receipt))
    assert desk.adapter()["revision"] == REVISION
    (ad/"adapters.safetensors").write_bytes(b"changed")
    assert not desk.adapter()
    with pytest.raises(ValueError):
        desk.load("lora")


def test_pilot_is_pinned_read_only_and_does_not_move_active_split(tmp_path, monkeypatch):
    run = "a" * 32
    base = tmp_path / "drafts"
    pilot = base / ("split-" + run)
    pilot.mkdir(parents=True)
    pointer = base / "active-split"
    pointer.write_text("c" * 32)
    receipt = dict(source=Source.sha, revision=REVISION, steps=4, train=2,
                   parent=dict(execution=dict(mode="physical_pair"), steps=5),
                   execution=dict(mode="local_private"))
    for name in ("adapter_config.json", "adapters.safetensors"):
        (pilot / name).write_bytes(b"synthetic")
        receipt[name] = digest(pilot / name)
    (pilot / "source.json").write_text(json.dumps(receipt))
    monkeypatch.setenv("NEXO_DRAFT_REPO", str(tmp_path))
    monkeypatch.setenv("NEXO_DRAFT_PILOT_RUN", run)
    monkeypatch.delenv("NEXO_DRAFT_SHARE_SHA256", raising=False)
    monkeypatch.setattr(coordinator, "optional_api", lambda name: None)
    monkeypatch.setattr(service, "Knowledge", Source)
    monkeypatch.setattr(service, "verify", lambda *args: None)

    def fake_model(weights, adapter_path):
        assert adapter_path == pilot
        return SimpleNamespace(generate=lambda *a: dict(text="Prueba.", input_tokens=1,
                                output_tokens=1, seconds=.05, finish_reason="stop"))

    monkeypatch.setattr(service, "DraftModel", fake_model)
    app = coordinator.create_app(Engine(), TRAIN, TOKEN, tmp_path)
    with local(app) as api, TestClient(coordinator.worker_app(app)) as vpn:
        status = api.get("/api/drafts/status").json()
        assert status["split"] and status["read_only"]
        assert status["parent_mode"] == "physical_pair" and status["parent_steps"] == 5
        for mode in ("physical_macs", "physical_pair", "local_processes"):
            assert api.post("/api/drafts/train", json=dict(mode=mode), headers=ADMIN).status_code == 403
        assert vpn.post("/drafts/pipeline/v1").status_code == 404
        reply = api.post("/api/drafts/reply", headers=ADMIN,
                       json=dict(text="¿Cómo pido una revisión?", variant="split")).json()
        assert reply["audit"]["adapter_sha256"] == receipt["adapters.safetensors"]
        assert not reply["audit"]["delivered"] and status["split_sha256"] == reply["audit"]["adapter_sha256"]
        (pilot / "adapters.safetensors").write_bytes(b"changed")
        assert not api.get("/api/drafts/status").json()["split"]
        assert api.post("/api/drafts/reply", headers=ADMIN,
                        json=dict(text="¿Cómo pido una revisión?", variant="split")).status_code == 503
        assert pointer.read_text() == "c"*32


@pytest.mark.parametrize(("pilot", "share"), [("a"*32, "e"*64), ("../example", ""), ("", "")])
def test_pilot_rejects_sharing_and_invalid_paths(tmp_path, monkeypatch, pilot, share):
    monkeypatch.setenv("NEXO_DRAFT_REPO", str(tmp_path))
    monkeypatch.setenv("NEXO_DRAFT_PILOT_RUN", pilot)
    monkeypatch.setenv("NEXO_DRAFT_SHARE_SHA256", share)
    monkeypatch.setattr(coordinator, "optional_api", lambda name: None)
    with pytest.raises(ValueError):
        coordinator.create_app(Engine(), TRAIN, TOKEN, tmp_path)

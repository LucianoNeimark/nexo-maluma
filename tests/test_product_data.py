import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexo.product import datasets
from nexo.product.guard import local_app

ORIGIN = {"authorized": True, "source": "consultas-propias"}
TRAIN = [
    {"text": "  ¿Cuándo   llega? ", "label": "envios"},
    {"text": "Ya pagué con débito", "label": "pagos"},
    {"text": "Decidí no comprar", "label": "devoluciones"},
    {"text": "No recuerdo mi usuario", "label": "cuenta"},
]


@pytest.fixture()
def api(tmp_path):
    app = local_app()
    app.include_router(datasets.router(tmp_path), prefix="/api/product")
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 3400),
                    headers={"X-Nexo": "1"}) as client:
        yield lambda path, data: client.post("/api/product/" + path, json=data)


def begin(api):
    return "uploads/" + api("uploads", ORIGIN).json()["upload_id"]


def test_demo_contract_and_hidden_partition(api, tmp_path):
    task = api("tasks/demo", {}).json()
    ident = task["task_id"]
    assert re.fullmatch("[a-f0-9]{32}", ident)
    assert task["counts"] == {"train": 160, "eval": 40, "test": 40}
    root = tmp_path / "tasks" / ident
    assert json.loads((root / "task.json").read_bytes()) == {
        "task_id": ident, "schema": "nexo.task.v1", "kind": "support_classification",
        "labels": ["envios", "pagos", "devoluciones", "cuenta"], "sha256": task["sha256"],
    }
    assert "rows" not in task and "test" not in task
    seen = set()
    for split, n in task["counts"].items():
        name = split + ".jsonl"
        raw = (root / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == task["sha256"][name]
        rows = datasets.load_split(tmp_path, ident, split)
        assert len(rows) == n
        assert Counter(r["label"] for r in rows) == dict.fromkeys(task["labels"], n // 4)
        if split != "test":
            repo = datasets.ROOT / "data" / name
            assert rows == [json.loads(line) for line in repo.read_bytes().splitlines()]
        for r in rows:
            key = re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD", r["text"].lower()))
            assert key and key not in seen
            seen.add(key)
    newer = api("tasks/demo", {}).json()
    assert newer["task_id"] != ident and newer["sha256"] == task["sha256"]


def test_batches_atomic_normalized_and_provenance(api, tmp_path):
    uid = begin(api)
    assert api(uid + "/finish", {}).status_code == 422
    assert api(uid + "/batch", {"split": "train", "rows": TRAIN}).status_code == 200
    one = {"text": "Pagué en la sucursal", "label": "pagos"}
    duplicate = {"text": "CUANDO llega!!!", "label": "cuenta"}
    assert api(uid + "/batch", {"split": "eval", "rows": [one, duplicate]}).status_code == 422
    assert not (tmp_path / "tasks").exists()
    assert api(uid + "/batch", {"split": "eval", "rows": [one]}).status_code == 200
    assert api(uid + "/batch", {"split": "test", "rows": [one, one]}).status_code == 422
    for start in (0, 100):
        rows = [{"text": f"Consulta de acceso {start + i}", "label": "cuenta"} for i in range(100)]
        assert api(uid + "/batch", {"split": "test", "rows": rows}).status_code == 200
    task = api(uid + "/finish", {}).json()
    assert task["counts"] == dict(train=4, eval=1, test=200)
    ident = task["task_id"]
    assert datasets.load_split(tmp_path, ident, "train")[0]["text"] == "¿Cuándo llega?"
    assert json.loads((tmp_path / "tasks" / ident / "provenance.json").read_bytes()) == {
        "kind": "upload", **ORIGIN,
    }
    assert api(uid + "/finish", {}).status_code == 404


@pytest.mark.parametrize("invalid", [
    "mail＠ejemplo.com", "WhatsApp +54 9 (11) 5555-2222", "DNI 12.345.678",
    "Tarjeta 4444 9999 8888 7777", "Me llamo Juana", "Soy Emilia Torres",
    "Av. Rivadavia 1234", "clave: dato-privado", "Bearer token-secreto",
    "sk-proj-no-es-real", "ghp_no_es_real", "a\u200bb", "   ", "x" * 301,
])
def test_no_leak_on_invalid_data(api, invalid):
    uid = begin(api)
    bad = {"text": invalid, "label": "cuenta"}
    response = api(uid + "/batch", {"split": "eval", "rows": [TRAIN[0], bad]})
    assert response.status_code == 422
    assert invalid.strip() not in response.text or not invalid.strip()
    assert api(uid + "/batch", {"split": "eval", "rows": [TRAIN[0]]}).status_code == 200


def test_requires_authorization_and_limits(api):
    assert api("uploads", {**ORIGIN, "authorized": False}).status_code == 403
    for bad in ({}, {"authorized": 1}, {"source": ""}, {"source": "person@example.org"}):
        assert api("uploads", {**ORIGIN, **bad} if bad else {}).status_code == 422
    uid = begin(api)
    for bad in ([], [{"label": "otras", "text": "hola"}],
                [{"text": "abc", "extra": "hola", "label": "envios"}], [TRAIN[0]] * 161):
        response = api(uid + "/batch", {"split": "train", "rows": bad})
        assert response.status_code in (413, 422)
    assert api(uid + "/batch", {"split": "../test", "rows": TRAIN}).status_code == 422
    assert api(uid + "/batch", {"split": "train", "rows": [{"text": "x" * 300, "label": "cuenta"}]}).status_code == 200


@pytest.mark.parametrize("damage", ["file", "label", "schema", "id", "link", "traversal"])
def test_read_checks_files_and_manifest(api, tmp_path, damage):
    task = api("tasks/demo", {}).json()
    ident = task["task_id"]
    folder = tmp_path / "tasks" / ident
    meta = folder / "task.json"
    test = folder / "test.jsonl"
    manifest = json.loads(meta.read_bytes())
    if damage == "file":
        test.write_bytes(test.read_bytes() + b" ")
    elif damage == "label":
        raw = test.read_bytes().replace(b"pagos", b"otros")
        test.write_bytes(raw)
        manifest["sha256"]["test.jsonl"] = hashlib.sha256(raw).hexdigest()
    elif damage == "schema":
        manifest["schema"] = "nexo.task.v2"
    elif damage == "id":
        manifest["task_id"] = "0" * 32
    elif damage == "link":
        other = tmp_path / "other"
        test.rename(other)
        test.symlink_to(other)
    elif damage == "traversal":
        ident = "../tasks/" + ident
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        datasets.load_split(tmp_path, ident, "test")


def test_failed_publication_leaves_no_visible_or_partial_task(api, tmp_path, monkeypatch):
    def fail(self, dest):
        raise OSError("test failure")

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError):
        api("tasks/demo", {})
    assert not list((tmp_path / "tasks").iterdir())


def test_split_limit_applies_across_batches_before_upload_mutates(monkeypatch):
    monkeypatch.setattr(datasets, "COORDINATOR_LIMITS", {"eval.jsonl": 4})
    upload = datasets.Upload("demo")
    upload.add("eval", TRAIN[:3])
    upload.add("eval", TRAIN[3:])
    before = upload.counts()
    extra = [{"text": "Necesito una factura fiscal", "label": "pagos"}]
    with pytest.raises(ValueError, match="4 messages in eval"):
        upload.add("eval", extra)
    assert upload.counts() == before
    upload.add("train", extra)

"""Task isolation and reproducibility without loading a GPU or the model."""
import asyncio
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from nexo import model, tasks

ID = "a" * 32
TRAIN = [{"text": "Pagos", "label": "pagos"}]
EVAL = [{"text": "Llega hoy", "label": "envios"}]
TEST = [{"text": "No puedo ingresar", "label": "cuenta"}]


def publish(root, uid=ID, train=TRAIN, evaluation=EVAL, test=TEST):
    folder = root / "tasks" / uid
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"schema": "nexo.task.v1", "task_id": uid, "kind": "support_classification",
            "labels": list(model.LABELS), "sha256": {}}
    for key, rows in (("train", train), ("eval", evaluation), ("test", test)):
        data = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
        name = f"{key}.jsonl"
        (folder / name).write_bytes(data)
        meta["sha256"][name] = hashlib.sha256(data).hexdigest()
    (folder / "task.json").write_text(json.dumps(meta))
    return folder


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks.weights, "WEIGHTS", tmp_path / "model")


def test_snapshot_defaults_and_tokenizer_compatibility(tmp_path, monkeypatch):
    # Fake engines used by the scheduler aren't restricted to model.LABELS.
    source = [{"text": "x", "label": "0"}]

    def demo():
        return tasks.load_task(tmp_path, None, source, [])

    a = demo()
    assert a.id is None and a.eval == [] and len(a.fingerprint) == 64
    assert demo() == a
    source[0]["text"] = "y"
    assert a.train[0]["text"] == "x"
    assert a.fingerprint != demo().fingerprint
    b = demo()
    assets = tasks.weights.WEIGHTS
    assets.mkdir()
    (assets / "tokenizer.json").write_text("A")
    c = demo()
    assert c.fingerprint != b.fingerprint
    (assets / "tokenizer.json").write_text("B")
    d = demo()
    assert d.fingerprint != c.fingerprint
    monkeypatch.setattr(model, "LORA_SEED", 51)
    assert demo().fingerprint != d.fingerprint


def test_task_is_separate_from_demo_and_test_set(tmp_path):
    rows = [{"text": str(n), "label": "envios"} for n in range(321)]
    publish(tmp_path, train=rows)
    a = tasks.load_task(tmp_path, ID, TRAIN, TEST)
    assert a.id == ID and a.eval == EVAL and a.train == rows
    assert not hasattr(a, "test") and "No puedo ingresar" not in repr(a)
    assert tasks.load_task(tmp_path, ID, [], []) == a
    # Changes of the same size, even in held-out test, invalidate a checkpoint.
    publish(tmp_path, train=rows, test=[{"text": "No puedo ingresar".upper(), "label": "cuenta"}])
    assert tasks.load_task(tmp_path, ID, [], []).fingerprint != a.fingerprint
    uid = "b" * 32
    publish(tmp_path, uid, train=rows)
    assert tasks.load_task(tmp_path, uid, [], []).fingerprint != a.fingerprint


@pytest.mark.parametrize("name", ["train.jsonl", "eval.jsonl", "test.jsonl"])
def test_bad_hash_fails_closed_without_raw_data(tmp_path, name):
    path = publish(tmp_path) / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError) as error:
        tasks.load_task(tmp_path, ID, [], [])
    assert str(tmp_path) not in str(error.value)
    assert all(row["text"] not in str(error.value) for row in TRAIN + EVAL + TEST)


@pytest.mark.parametrize("uid", ["", "..", "../" + ID, ID.upper(), ID + "\n", ID[:31], 8])
def test_id_restrictions(tmp_path, uid):
    with pytest.raises(ValueError):
        tasks.load_task(tmp_path, uid, [], [])


@pytest.mark.parametrize("field,value", [
    ("schema", "nexo.task.v2"), ("task_id", "b" * 32),
    ("labels", list(reversed(model.LABELS))), ("kind", "other"), ("sha256", []),
    ("sha256", {"train.jsonl": "../../other"}),
])
def test_reject_invalid_metadata(tmp_path, field, value):
    path = publish(tmp_path) / "task.json"
    meta = json.loads(path.read_bytes())
    meta[field] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        tasks.load_task(tmp_path, ID, [], [])


@pytest.mark.parametrize("rows", [
    [], [None], ["not a record"], [{"label": "envios"}],
    [{"text": "", "label": "cuenta"}], [{"text": "  ", "label": "pagos"}],
    [{"text": "a" * 301, "label": "envios"}], [{"text": "\ud800", "label": "pagos"}],
    [{"text": "consulta", "label": 1}], [{"text": "consulta", "label": "otro"}],
    [{"text": "hola", "label": "envios", "secret": "bad"}],
    [{"text": "LLEGA   hoy", "label": "pagos"}],
])
def test_invalid_data_and_leakage(tmp_path, rows):
    publish(tmp_path, train=rows)
    with pytest.raises(ValueError):
        tasks.load_task(tmp_path, ID, [], [])


@pytest.mark.parametrize("move_dir", ["tasks", ID, "test.jsonl", "task.json"])
def test_reject_symlinks(tmp_path, move_dir):
    folder = publish(tmp_path)
    original = {"tasks": folder.parent, ID: folder}.get(move_dir, folder / move_dir)
    other = original.rename(tmp_path / "other")
    original.symlink_to(other)
    with pytest.raises(ValueError):
        tasks.load_task(tmp_path, ID, [], [])


def test_size_and_file_type_limits(tmp_path, monkeypatch):
    folder = publish(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(tasks, "MAX_DATA_BYTES", 1)
        with pytest.raises(ValueError):
            tasks.load_task(tmp_path, ID, [], [])
    with monkeypatch.context() as m:
        m.setitem(tasks.LIMITS, "eval.jsonl", 0)
        with pytest.raises(ValueError):
            tasks.load_task(tmp_path, ID, [], [])
    path = folder / "task.json"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(ValueError):
        tasks.load_task(tmp_path, ID, [], [])


def test_evaluation_uses_own_rows_and_weights_partial_window():
    class FakeModel:
        def evaluate(self, flat, rows):
            assert flat == "adapter"
            assert 0 < len(rows) <= 64
            # Only the last item of the last window is correct.
            count = sum(row["label"] == "cuenta" for row in rows)
            return {"total": len(rows), "correct": count, "accuracy": count / len(rows),
                    "loss": 1 - count / len(rows), "scores": [r["text"] for r in rows]}

    engine = object.__new__(model.Engine)
    engine.rows = EVAL
    engine.model = FakeModel()
    data = [{"text": str(i), "label": "pagos"} for i in range(128)] + TEST

    async def run():
        with pytest.raises(ValueError):
            await engine.evaluate_rows("adapter", [])
        return await asyncio.gather(engine.evaluate("adapter"), engine.evaluate_rows("adapter", data))

    with ThreadPoolExecutor(max_workers=1) as engine.pool:
        default, custom = asyncio.run(run())
    assert default["scores"] == ["Llega hoy"] and engine.rows is EVAL
    assert custom["correct"] == 1 and custom["total"] == 129
    assert custom["scores"] == [r["text"] for r in data]
    assert custom["loss"] == pytest.approx(128 / 129)
    assert custom["accuracy"] == pytest.approx(1 / 129)

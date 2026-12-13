"""Validated, reproducible inputs for FedAvg and checkpoint recovery."""
import hashlib
import json
import os
import re
import stat
import unicodedata
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from . import model, weights

SPLIT_SEED = 42
MAX_BATCH_ROWS = 160  # v1 wire protocol, not a limit on the task.
MAX_MANIFEST_BYTES = 128 * 1024
MAX_DATA_BYTES = 16 * 1024 * 1024
# Keep the 13 evaluations (base + 12 rounds) within checkpoint metadata limits.
LIMITS = {"train.jsonl": 50_000, "eval.jsonl": 4096, "test.jsonl": 50_000}


@dataclass(frozen=True)
class Task:
    id: str | None
    train: list[dict]
    eval: list[dict]
    fingerprint: str


def _digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _fingerprint(corpus):
    # The revision pins the tokenizer. Also detect local modifications of the
    # config and tokenization files. Fake engines may have no model installed.
    assets = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json",
                 "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"):
        try:
            with (weights.WEIGHTS / name).open("rb") as stream:
                assets[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        except FileNotFoundError:
            assets[name] = None
    return _digest({
        "recipe": "fedavg-fixed-a-v1",
        "model": weights.MODEL, "revision": weights.REVISION, "weights": weights.SHA256,
        "tokenizer_and_config": assets, "prompt": model.INSTRUCTION, "labels": model.LABELS,
        "lora": [model.RANK, model.LAYERS, model.SCALE, model.PROJECTIONS, model.LORA_SEED],
        "adam": [model.LEARNING_RATE, model.DECAY], "batch": model.BATCH,
        "shuffle": "default_rng(round)", "partition_seed": SPLIT_SEED,
        "corpus": corpus,
    })


def _read(directory, name, limit):
    # Open once relative to the pinned directory. Do not follow links or
    # block on a FIFO. Hash and parse these same bytes even if the path moves.
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError
        raw = stream.read(limit + 1)
        if not raw or len(raw) != info.st_size:
            raise ValueError
        return raw


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _invalid_constant(_):
    raise ValueError


def _parse(raw):
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                       parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError
    return value


def _rows(raw, limit, seen):
    rows, keys = [], set()
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        if len(rows) >= limit:
            raise ValueError
        row = _parse(line)
        if set(row) != {"text", "label"} or row["label"] not in model.LABELS:
            raise ValueError
        text = row["text"]
        if not isinstance(text, str) or not text.strip() or len(text) > 300:
            raise ValueError
        text.encode("utf-8")  # reject isolated surrogates before the worker sees them
        key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if key in seen:
            raise ValueError
        keys.add(key)
        rows.append(row)
    if not rows:
        raise ValueError
    seen.update(keys)
    return rows


def _load_files(root, task_id):
    if not isinstance(task_id, str) or not re.fullmatch("[0-9a-f]{32}", task_id):
        raise ValueError
    with ExitStack() as stack:
        directory = None
        for component in (root, "tasks", task_id):
            directory = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=directory)
            stack.callback(os.close, directory)
        raw = _read(directory, "task.json", MAX_MANIFEST_BYTES)
        meta = _parse(raw)
        hashes = meta["sha256"]
        if (meta["schema"] != "nexo.task.v1" or meta["task_id"] != task_id
                or meta["kind"] != "support_classification"
                or meta["labels"] != list(model.LABELS)
                or not isinstance(hashes, dict) or set(hashes) != set(LIMITS)):
            raise ValueError
        partitions, seen = {}, set()
        for name, limit in LIMITS.items():
            content = _read(directory, name, MAX_DATA_BYTES)
            if hashes[name] != hashlib.sha256(content).hexdigest():
                raise ValueError
            rows = _rows(content, limit, seen)
            if name != "test.jsonl":
                partitions[name] = rows
        # The manifest binds its ID and the verified hashes of all three files.
        return Task(task_id, partitions["train.jsonl"], partitions["eval.jsonl"],
                    _fingerprint(hashlib.sha256(raw).hexdigest()))


def load_task(root: Path, task_id: str | None, default_train: list, default_eval: list) -> Task:
    """Read a snapshot; never return test examples or expose user input in errors."""
    try:
        if task_id is None:
            train = [dict(row) for row in default_train]
            evaluation = [dict(row) for row in default_eval]
            return Task(None, train, evaluation, _fingerprint(_digest([train, evaluation])))
        return _load_files(root, task_id)
    except (KeyError, TypeError, ValueError, OSError, RecursionError):
        raise ValueError("No se pudo validar la tarea. Revisá los datos, el esquema y los hashes.") from None

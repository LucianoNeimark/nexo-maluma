"""Content-addressed global commits. Each part names the exact training barrier."""
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .profile import profile
from .manifest import RATE, SEED
from .runtime import require, tensor
from .transport import MAX_FRAME, pack, unpack


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fingerprint(manifest):
    return sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())


def validate_state(state, cuts, stage, step):
    width = profile(cuts).adapter_per_layer * (cuts[stage + 1] - cuts[stage])
    require(state.keys() == {"b", "m", "v", "step", "seed", "lr"})
    for name in ("b", "m", "v"):
        tensor(state[name], np.float32, (width,))
    require((state["v"] >= 0).all())
    for name, value in (("step", step), ("seed", SEED)):
        require(tensor(state[name], np.int32, (1,))[0] == value)
    require(tensor(state["lr"], np.float32, (1,))[0] == np.float32(RATE))


def part(plan, index, state):
    validate_state(state, plan["cuts"], index, plan["step"])
    return pack({"plan": plan, "stage": index}, state)


def assemble(plan, manifest, history, parts):
    meta = {"schema": "nexo.checkpoint.v1", "plan": plan, "manifest": manifest,
            "history": history, "hashes": [sha(blob) for blob in parts]}
    return pack(meta, {f"stage{i}": np.frombuffer(b, np.uint8) for i, b in enumerate(parts)})


@dataclass
class Checkpoint:
    key: str
    plan: dict
    history: list
    states: list

    def summary(self):
        p = self.plan
        return dict(id=self.key, round=p["round"], rounds=p["rounds"],
                    partitions=len(self.states), resumable=p["round"] < p["rounds"])


def decode(body, key, owner=None, step=None):
    require(key == sha(body))
    meta, arrays = unpack(body)
    require(meta["schema"] == "nexo.checkpoint.v1")
    p, manifest = meta["plan"], meta["manifest"]
    cuts = p["cuts"]
    require(manifest["revision"] == profile(cuts).revision and manifest["cuts"] == cuts
            and fingerprint(manifest) == p["base"])
    require(re.fullmatch("[0-9a-f]{32}", p["run"]) and re.fullmatch("[0-9a-f]{32}", p["attempt"]))
    require(len(meta["history"]) == p["round"] and 0 <= p["round"] <= p["rounds"]
            and p["step"] > 0 and 0 <= p["cursor"] < p["rows"])
    require(p["step"] == p["round"] * ((p["rows"] + 7) // 8) + (p["cursor"] // 8)
            and p["cursor"] % 8 == 0 and (p["round"] < p["rounds"] or p["cursor"] == 0))
    if owner:
        require((p["run"], p["attempt"]) == owner[:2] and p["step"] == step)
    rng = np.random.default_rng()
    rng.bit_generator.state = p["rng"]
    require(len(meta["hashes"]) == len(arrays) == len(cuts) - 1)
    states = []
    for i, checksum in enumerate(meta["hashes"]):
        raw = arrays[f"stage{i}"]
        require(raw.ndim == 1 and raw.dtype == np.uint8 and sha(raw) == checksum)
        info, state = unpack(raw.tobytes())
        require(info == {"plan": p, "stage": i})
        validate_state(state, cuts, i, p["step"])
        states.append(state)
    return Checkpoint(key, p, meta["history"], states)


def save(folder: Path, body: bytes, key: str, owner=None, step=None):
    """Validate both the bytes received and the bytes read back before publication."""
    decode(body, key, owner, step)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".pending", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
            require(sha(temp.read_bytes()) == key)
            temp.replace(folder / f"{key}.nexo")
            fd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temp.unlink(missing_ok=True)
    return key


def load(folder, key):
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Identificador de checkpoint inválido.")
    try:
        path = folder / f"{key}.nexo"
        require(not path.is_symlink() and path.stat().st_size <= MAX_FRAME)
        return decode(path.read_bytes(), key)
    except (OSError, KeyError, TypeError, IndexError, ValueError, OverflowError) as exc:
        raise ValueError("Checkpoint incompleto o incompatible.") from exc


def latest(folder, *, cuts=None):
    for path in sorted(folder.glob("*.nexo"), key=lambda file: file.stat().st_mtime_ns, reverse=True):
        try:
            saved = load(folder, path.stem)
            if cuts is None or saved.plan["cuts"] == cuts:
                return saved
        except ValueError:
            continue
    return None

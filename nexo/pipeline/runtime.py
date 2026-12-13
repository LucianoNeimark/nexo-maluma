"""Stage protocol shared by the stdin subprocess and the outbound VPN client."""
import resource
import sys
import time
from pathlib import Path

import numpy as np

from .profile import MVP, profile
from .transport import MAX_FRAME, identity, pack, unpack

MAX_MICROS = 8


def require(ok):
    if not ok:
        raise ValueError("Estado o tensor de etapa incompatible.")


def tensor(value, dtype, shape):
    require(isinstance(value, np.ndarray) and value.dtype == dtype
            and value.shape == shape and np.isfinite(value).all())
    return value


def validate_batch(index, x, last, targets, layout=MVP):
    require(x.ndim == (3 if index else 2))
    batch, width = x.shape[:2]
    require(1 <= batch <= layout.max_batch and 1 <= width <= layout.max_tokens)
    tensor(last, np.int32, (batch,))
    tensor(targets, np.int32, (batch,))
    require(last.min() >= 0 and last.max() < width and targets.min() >= 0 and targets.max() < 4)
    if index:
        tensor(x, np.float32, (batch, width, layout.hidden))
    else:
        tensor(x, np.int32, (batch, width))
        require(x.min() >= 0 and x.max() < 151936)


class Handler:
    def __init__(self, replica_dir: Path):
        self.replica_dir = replica_dir
        self.model = None
        self.pending = {}
        self.count = 0
        self.owner = None

    def execute(self, meta, arrays):
        from mlx import core as mx

        start = time.perf_counter()
        info, result = self._execute(meta, arrays)
        info.update(compute_s=time.perf_counter() - start,
                    rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                    mlx_mib=mx.get_peak_memory() / 2**20)
        return info, result

    def _execute(self, meta, arrays):
        identity(meta)
        index, op = meta["stage"], meta["op"]
        owner = (meta["run"], meta["attempt"], index)
        if op == "init":
            from .model import Stage
            from .checkpoint import fingerprint, validate_state

            require(owner != self.owner)
            self.model = self.owner = None
            self.pending.clear()
            self.count = 0
            self.step = meta["step"]
            self.cuts = meta["cuts"]
            self.layout = profile(self.cuts)
            require(0 <= index < len(self.cuts) - 1)
            self.final = index == len(self.cuts) - 2
            model = Stage(self.cuts, index)
            require(fingerprint(model.manifest) == meta["base"])
            if self.step:
                validate_state(arrays, self.cuts, index, self.step)
                model.restore(arrays)
            else:
                require(not arrays)
            self.owner, self.model = owner, model
            return {}, {}

        require(owner == self.owner and self.model is not None)
        if op == "close":
            self.pending.clear()
            self.model = self.owner = None
            return {}, {}
        require(self.step == meta["step"])
        if op == "forward":
            require(arrays.keys() == {"x", "last", "targets"})
            args = tuple(arrays[k] for k in ("x", "last", "targets"))
            validate_batch(index, *args, layout=self.layout)
            require(type(meta["train"]) is bool)
            if meta["train"]:
                micro = meta["micro"]
                require(type(micro) is int and micro == len(self.pending)
                        and micro < MAX_MICROS and not self.count)
                self.pending[micro] = args
            else:
                require(not self.pending and not self.count)
            return {}, {"y": self.model.forward(*args)}

        if op == "backward":
            micro = meta["micro"]
            require(type(micro) is int and micro == self.count and micro in self.pending)
            args = self.pending.pop(micro)
            require(arrays.keys() == (set() if self.final else {"dy"}))
            if not self.final:
                tensor(arrays["dy"], np.float32, (*args[0].shape[:2], self.layout.hidden))
            dx, loss = self.model.backward(*args, arrays.get("dy"))
            self.count += 1
            result = {} if index == 0 else {"dx": dx}
            return ({"loss": float(loss)} if self.final else {}), result

        require(not self.pending)
        if op == "update":
            require(self.count > 0 and self.count == meta["count"] and not arrays)
            result = {"grad": self.model.gradients()} if meta["trace"] else {}
            self.model.update(self.count)
            if meta["trace"]:
                result["adapter"] = self.model.adapters()
            self.count = 0
            self.step += 1
            return {"version": self.step}, result
        require(not self.count)
        if op == "snapshot":
            from .checkpoint import part
            blob = part(meta["plan"], index, self.model.state())
            return {}, {"data": np.frombuffer(blob, np.uint8)}
        if op == "replica":
            from .checkpoint import save
            body = arrays["data"]
            tensor(body, np.uint8, (body.size,))
            key = save(self.replica_dir, body.tobytes(), meta["key"], self.owner, self.step)
            return {"key": key}, {}
        raise ValueError("Operación desconocida.")


def main():
    handler = Handler(Path(sys.argv[1]))
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    while header := source.read(4):
        length = int.from_bytes(header, "big")
        require(len(header) == 4 and 0 < length <= MAX_FRAME)
        meta, arrays = unpack(source.read(length))
        info, result = handler.execute(meta, arrays)
        reply = pack(info, result)
        sink.write(len(reply).to_bytes(4, "big"))
        sink.write(reply)
        sink.flush()
        if meta["op"] == "close":
            break


if __name__ == "__main__":
    main()

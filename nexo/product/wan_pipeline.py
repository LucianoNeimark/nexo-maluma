"""Coalesce four microbatches at each remote boundary of the Qwen 0.5B lab."""
from time import perf_counter

import numpy as np

from nexo.pipeline.profile import MVP
from nexo.pipeline.runtime import require, tensor
from nexo.pipeline.session import Pipeline, batch, together


def _inputs(micros):
    # Each pair keeps its own padding, as in the unbundled trainer.
    return {f"{key}{j}": value for j, data in enumerate(micros)
            for key, value in zip(("x", "last", "targets"), data)}


class BundledPipeline(Pipeline):
    """Trade stage overlap for fewer RPCs. Adam and checkpoint barriers stay intact."""

    async def _bundle(self, stage, op, arrays):
        start = perf_counter()
        info, result = await self.call(stage, op, arrays)
        elapsed = perf_counter() - start
        # Pipeline.call already tracks the memory peaks, but only records timings
        # for the stock forward, backward and update operations.
        compute = info.get("compute_s")
        require(type(compute) in (int, float) and 0 <= compute <= elapsed + 1)
        self.stats[stage]["compute_s"] += compute
        self.stats[stage]["wait_s"] += max(0., elapsed - compute)
        return info, result

    def _boundary(self, array, shape):
        value = tensor(array, np.float32, shape)
        self.boundary_bytes += value.nbytes
        return value

    async def train_step(self, rows, trace=False):
        if (trace or self.layout != MVP or len(rows) != 8 or self.size not in (2, 3)
                or self.nodes[1] is not None or not self.nodes[0]
                or (self.size == 3 and (not self.nodes[2] or self.nodes[0] == self.nodes[2]))):
            return await super().train_step(rows, trace=trace)

        micros = [batch(rows[j:j + 2]) for j in range(0, 8, 2)]
        if any(x.shape[1] > 128 for x, _, _ in micros):
            return await super().train_step(rows, trace=trace)

        # No fallback after this point. The workers may have pending activations.
        shapes = [(*x.shape, MVP.hidden) for x, _, _ in micros]
        _, head = await self._bundle(0, "bundle_head", _inputs(micros))
        require(head.keys() == {f"y{j}" for j in range(4)})
        local_final = self.size == 2
        logits, tail_inputs = [], []
        for j, (_, last, targets) in enumerate(micros):
            x = self._boundary(head[f"y{j}"], shapes[j])
            _, out = await self.call(1, "forward", dict(x=x, last=last, targets=targets),
                                     train=True, micro=j)
            if local_final:
                logits.append(tensor(out["y"], np.float32, (2, 4)))
            else:
                tail_inputs.append((self._boundary(out["y"], shapes[j]), last, targets))

        losses, gradients = [], []
        if not local_final:
            info, tail = await self._bundle(2, "bundle_tail", _inputs(tail_inputs))
            require(tail.keys() == {f"{field}{j}" for j in range(4) for field in ("y", "dx")})
            losses = info.get("losses")
            require(isinstance(losses, list) and len(losses) == 4)
            for j, shape in enumerate(shapes):
                logits.append(tensor(tail[f"y{j}"], np.float32, (2, 4)))
                gradients.append(self._boundary(tail[f"dx{j}"], shape))

        dy = {}
        for j, shape in enumerate(shapes):
            arrays = {} if local_final else {"dy": gradients[j]}
            info, out = await self.call(1, "backward", arrays, micro=j)
            if local_final:
                losses.append(info.get("loss"))
            dy[f"dy{j}"] = self._boundary(out["dx"], shape)
        require(all(type(v) is float and 0 <= v <= float(np.finfo(np.float32).max) for v in losses))
        _, out = await self._bundle(0, "bundle_grad", dy)
        require(not out)

        updates = await together(self.call(i, "update", {}, count=4, trace=False)
                                 for i in range(self.size))
        require(all(type(info.get("version")) is int and info["version"] == self.step + 1
                    for info, _ in updates))
        self.step += 1
        self.tokens += sum(int((last + 1).sum()) for _, last, _ in micros)
        return {"logits": np.vstack(logits), "loss": np.array(losses, np.float32)}

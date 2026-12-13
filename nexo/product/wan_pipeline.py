"""Coalesce four microbatches at each remote boundary of the Qwen 0.5B lab."""
from time import perf_counter

import numpy as np

from nexo.pipeline.profile import MAX_STAGES, MVP
from nexo.pipeline.runtime import require, tensor
from nexo.pipeline.session import Pipeline, batch, together


_Y = {f"y{j}" for j in range(4)}
_DX = {f"dx{j}" for j in range(4)}


def _inputs(micros):
    # Each pair keeps its own padding, as in the unbundled trainer.
    return {f"{key}{j}": value for j, data in enumerate(micros)
            for key, value in zip(("x", "last", "targets"), data)}


class BundledPipeline(Pipeline):
    """Trade stage overlap for fewer RPCs. Adam and checkpoint barriers stay intact."""

    async def _local_group(self, stage, op, arrays):
        """The local subprocess still uses its standard per-microbatch protocol."""
        require(op in ("bundle_forward", "bundle_backward", "bundle_tail"))
        out, losses = {}, []
        if op != "bundle_backward":
            for j in range(4):
                inputs = {k: arrays[f"{k}{j}"] for k in ("x", "last", "targets")}
                _, result = await self.call(stage, "forward", inputs, train=True, micro=j)
                require(result.keys() == {"y"})
                out[f"y{j}"] = result["y"]
        if op != "bundle_forward":
            for j in range(4):
                grad = {} if op == "bundle_tail" else {"dy": arrays[f"dy{j}"]}
                info, result = await self.call(stage, "backward", grad, micro=j)
                require(result.keys() == {"dx"})
                out[f"dx{j}"] = result["dx"]
                if op == "bundle_tail":
                    losses.append(info.get("loss"))
        return {"losses": losses}, out

    async def _bundle(self, stage, op, arrays):
        if self.nodes[stage] is None:
            return await self._local_group(stage, op, arrays)
        # Keep each activation and gradient rank-3. The negotiated wire codec
        # can compress these independently when the FP32 round trip is exact.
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
        local = self.size // 2
        peers = self.nodes[:local] + self.nodes[local + 1:]
        if (trace or self.layout != MVP or len(rows) != 8 or not 2 <= self.size <= MAX_STAGES
                or self.nodes[local] is not None or not all(isinstance(n, str) and n for n in peers)
                or len(set(peers)) != len(peers)):
            return await super().train_step(rows, trace=trace)

        micros = [batch(rows[j:j + 2]) for j in range(0, 8, 2)]
        if any(x.shape[1] > 128 for x, _, _ in micros):
            return await super().train_step(rows, trace=trace)

        # No fallback after this point. The workers may have pending activations.
        shapes = [(*x.shape, MVP.hidden) for x, _, _ in micros]
        last_stage = self.size - 1
        for i in range(last_stage):
            op = "bundle_forward" if i else "bundle_head"
            _, out = await self._bundle(i, op, _inputs(micros))
            require(out.keys() == _Y)
            micros = [(self._boundary(out[f"y{j}"], shapes[j]), last, targets)
                      for j, (_, last, targets) in enumerate(micros)]

        # The final stage seeds its own backward pass, saving one exchange.
        info, out = await self._bundle(last_stage, "bundle_tail", _inputs(micros))
        require(out.keys() == _Y | _DX)
        losses = info.get("losses")
        require(isinstance(losses, list) and len(losses) == 4)
        require(all(type(v) is float and 0 <= v <= float(np.finfo(np.float32).max) for v in losses))
        logits = [tensor(out[f"y{j}"], np.float32, (2, 4)) for j in range(4)]

        for i in reversed(range(last_stage)):
            dy = {f"dy{j}": self._boundary(out[f"dx{j}"], shape) for j, shape in enumerate(shapes)}
            _, out = await self._bundle(i, "bundle_backward" if i else "bundle_grad", dy)
            require(out.keys() == (_DX if i else set()))

        updates = await together(self.call(i, "update", {}, count=4, trace=False)
                                 for i in range(self.size))
        require(all(type(info.get("version")) is int and info["version"] == self.step + 1
                    for info, _ in updates))
        self.step += 1
        self.tokens += sum(int((last + 1).sum()) for _, last, _ in micros)
        return {"logits": np.vstack(logits), "loss": np.array(losses, np.float32)}

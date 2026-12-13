# Choosing a coordinator and layer cuts

Run `python -m examples.product.wan` from the repository root. The example is synthetic.
B can host the complete model, A has a fast link and C has a slower one. Compare the
fastest feasible layout of each size, then benchmark the finalists. The CLI operates
offline. It never connects to a peer, changes a running job or migrates a checkpoint.

## Profile a real group

Make a copy of [wan.json](wan.json) using aliases only. Pass the copy to
`python -m examples.product.wan path/to/profile.json --steps 20`.

1. On each Mac, warm up the same revision, quantization and eight-example batch.
   At two legal cuts, record per-stage peak memory and forward/backward timings
   separately. Use the maximum **tested** layer count within the memory budget
   with embeddings for `first_capacity`, without them for `capacity`. Reserve
   memory for the runtime, output head and coordinator where applicable. Enter
   the average ms per layer per two-example microbatch. Backward includes recompute.
   Aggregate `wait_s` includes overhead. It cannot stand in for a bandwidth measurement.
2. Only add approved worker-to-coordinator links. Verify the path is direct or
   relayed with [Tailscale](https://tailscale.com/docs/reference/connection-types).
   Measure small round trips and application goodput in both directions with
   representative payloads (roughly 0.5 MB activation and 2.4 MB replica here).
   For repeated same-route, different-size transfers, estimate payload rate as
   `8 * delta_bytes / delta_seconds / 1e6` when the time difference is positive
   and processing costs are stable. Use separate measurements for upload and
   download. A ping alone cannot supply either. Retest with both workers active.
3. Set `rtt_ms` to the median and repeat with p95 RTT and low-percentile goodput
   to test sensitivity. Mark unavailable coordinators false. Omit absent routes.
   An all-connected three-node profile with unrestricted capacities has 1,659
   layouts. Placement follows the engine, with the coordinator at index
   `floor(stage_count / 2)` and the first remote stage storing the full replica.
4. For a fresh run, translate the winning order to worker names with the coordinator
   replaced by `local`. For example, use `NEXO_SPLIT_NODES=A,local` and
   `NEXO_SPLIT_CUTS=0,12,24` for the example winner. Keep the original cuts on
   resume. Check measured time, loss and adapter parity against a single Mac where
   possible before adopting a plan. Different GPU generations need a parity test.

## What is estimated

Training only for the first 1–20 updates of the built-in Qwen2.5 0.5B task.
The simulation follows the [pipeline](../../nexo/pipeline/session.py) forward drain,
backward drain, Adam barrier, parallel snapshots and full replica per step. It
serializes RPCs per stage and overlaps the other stages with the next worker poll.
One RPC costs one RTT plus payload time and compute, with another RTT before the
next poll is ready. Per-layer compute is constant across these short microbatches.
Startup, local IPC, token IDs, logits, headers, optimizer compute, metadata, storage,
validation, dropouts, TCP ramp-up and link contention are outside the estimate.
A shared uplink can make two active paths slower than separate measurements.

Each boundary sends padded slots × 896 × 4 bytes in **each** direction.
For the 8/8/8 split, the first epoch has 169,537,536 bytes of boundary tensors,
31,457,280 of remote snapshot state and 47,185,920 of full replica state.
The transport counter also includes local pipes. Keep it separate.
Regenerate the slot counts with the cached pinned tokenizer and the built-in task.

```python
from pathlib import Path
import numpy as np
from nexo.pipeline.manifest import SEED
from nexo.pipeline.session import batch
from nexo.pipeline.tasks import load
from nexo.product.wan import SLOTS

train = load(Path("runs"), None).train
rows = [train[i] for i in np.random.default_rng(SEED).permutation(len(train))]
assert SLOTS == tuple(batch(rows[i:i + 2])[0].size for i in range(0, len(rows), 2))
```

The search follows the subset-and-cut idea in [GeoTrain](https://arxiv.org/html/2610.26178v1).
The scheduling model is specific to Nexo. It does not predict the 14B configuration.
When a complete replica fits within each region, [DiLoCo](https://arxiv.org/abs/2311.08105)
suggests a different experiment with infrequent synchronization between regions.
That changes the optimization algorithm and needs its own validation.

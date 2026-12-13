# Nexo Lab · run the measured plan

This opt-in CLI connects the [offline planner](WAN.md) to real MLX training on
the built-in 160-example synthetic classification task. It uses Qwen2.5 0.5B Q4.
Each worker needs the pinned files on disk. Only its assigned blocks are loaded
during the distributed training run. The calibration depth is a separate limit.

## Try it on one Mac

From a fresh checkout of the same revision on Apple Silicon with Python 3.12, run
`./nexo.sh setup` once. Then run these commands from the repository root.

```sh
./examples/product/Nexo-Lab.command
./examples/product/Nexo-Lab.command demo --auto --rtt-ms 120
```

The first command also works by double-clicking the launcher. It runs two steps
with two outbound HTTP workers on loopback and a middle stage on the same Mac.
A single local calibration is shared across the three processes. The second
command adds 120 ms of round-trip latency to C and permits the planner to exclude
a worker. It may choose two stages or B alone. Rates and cuts vary on each run.

For a memory-limited rehearsal, try
`./examples/product/Nexo-Lab.command demo --max-layers 8 --no-compare`.
Each process then calibrates or trains at most eight layers and the full reference
is disabled. For a complete epoch add `--steps 20`. For measurements alone add
`--profile-only`. Calibration still computes a forward and backward pass without
updating weights.

## When a distant worker is required

From the repo root run `./examples/product/Nexo-Distance.command`. This is a
paired loopback test. It caps each of the three roles at eight layers and adds
120 ms round-trip delay on the C link only. It uses the existing worker path,
including the delay on polls and acknowledgments. It does not shape bandwidth,
loss, jitter, or TCP congestion. The host still uses the same physical GPU as
the worker processes. Keep the three participants in the test.

To change the delay or run length, start with this command.

```sh
./examples/product/Nexo-Lab.command demo --rtt-ms 120 --max-layers 8 --no-compare --benchmark
```

The default `--transport auto` scores two schedules before training.
`standard` overlaps microbatches. `bundled` sends the four existing microbatches
together. The first stage receives one forward call and one backward call. The
last stage has the targets and can execute both directions in a single call.
It returns the original logits, losses and gradients. The middle stage stays
on the coordinator. Each pair keeps its original padding and order, FP32
transport, Adam update barrier and per-step checkpoint. The grouped schedule
trades overlap for fewer waits. The bytes of activation and gradient tensors
stay the same. A slow uplink can still dominate. Use the same revision across
workers. If a peer only advertises v1, automatic mode keeps the standard path.

`--benchmark` starts both runs from the same seed on the same selected cuts.
The alternate schedule runs first and the selected one second. For a crossover
test repeat with `--transport standard` and `--transport bundled` under the same
eight-layer caps. With `--rtt-ms 0` you can check the effect on a fast link.
Use `--benchmark` without `--auto` or `--profile-only`. The separate `--compare`
flag requests a full reference on B. It is unnecessary for a paired test and
requires enough memory for all 24 layers on B.

B writes both outcomes to `report.json` under `training` and
`training.benchmark.alternate`. The protocol ratio compares training plus
checkpoint time and excludes calibration, startup, validation and shutdown.
`remote_calls` counts completed remote stage commands during training and
checkpointing. It excludes polls, acknowledgments, setup and evaluation.
Check `training.benchmark.parity.exact` before using the timing result. The
comparison checks every step's mean loss and the final B, m and v tensors.
Any difference exits with status 2. Each training run keeps its own checkpoints.

To repeat on three real Macs, B runs
`./examples/product/Nexo-Lab.command host --max-layers 8 --benchmark`.
Append `--max-layers 8` to **each** printed join command on A and C. The
artificial delay is available only in the local demo. Physical mode always
uses actual connections. Run `host --max-layers 8` without the benchmark
flag to perform just the selected training run.

## Train across Macs

Use three trusted Apple Silicon Macs. All must have the same code, matching
model files and a connected Tailscale client. Only A and C need a route to B.
Keep the Mac running B awake. Pick a fresh, random session key of 24–256 printable
ASCII characters without spaces and share it privately with the two operators.
Enter it in the hidden prompts only. Do not put it in a command or room.

1. On B, run `./examples/product/Nexo-Lab.command host --compare`. It checks its
   own Tailscale address, calibrates, binds the worker channel on that address
   only (port 8778), and prints the exact join command for each participant.
2. On A and C, run the corresponding printed line in the repository root.
   Each worker checks that B is an online Tailscale peer routed via a VPN interface
   on macOS. If the route check fails, verify the sharing invitation and Tailscale
   status before retrying. Never expose a public port.
3. B starts after both nodes join. Check for `physical_macs`, the selected order
   and cuts, the verified checkpoint and the comparison. All processes close when
   the run ends. The default wait for workers is 240 seconds. Use `--wait 600`
   on B if needed. Use `host --workers A` for two Macs.

The default host uses every requested worker. Add `--auto` on B to let it select
a subset. B stays coordinator because these invitations give A and C access to B.
To compare other coordinators, verify the other authorized routes and run a new
session with the other Mac as B. Changing a VPN, deploying servers and migrating a running
checkpoint are outside this command.

The default calibration on each Mac measures a 24-layer prefix including embeddings.
On smaller machines supply `--max-layers 8` on B and append it to both join commands.
In that case use `host --max-layers 8` without `--compare`. A reference run requires
the whole model on B. The three limits must sum to at least 24. Live mode rejects
multiple roles from the same boot identity. Only use trusted peers. A shared key
is session authentication, not hardware attestation.

## Read the result

- Before training, B writes `plan.json` under the printed `runs/wan-lab/...` path.
  It contains tested layer limits, physical RAM, peak memory and per-layer timings.
  It records application RTT estimates and effective short-transfer rates, measured
  concurrently with 512 KiB payloads. The p95 of five samples is a rough indicator.
  These rates include application overhead and do not represent sustained bandwidth.
- `report.json` contains the plan, observed timings, per-stage statistics, separate
  HTTP body and local pipe counters, checkpoint ID and any reference comparison.
  HTTP bytes include polling and evaluation. The forecast excludes them. Compare
  the forecast to `train_s + commit_s`. Loading, evaluation and verification are
  included in `wall_s`. Estimates assume independent stages. Loopback shares one GPU.
- A successful demo prints `checkpoint verified` and `Reference parity EXACT`.
  The comparison covers each step's mean loss, final LoRA B and both Adam moments.
  If a comparison differs, the report lists maximum absolute errors and the command
  exits with status 2. A single selected stage has no distributed comparison.
  Validation accuracy is reported only at step 20. Correct execution and useful
  model accuracy need separate checks.
- After an interruption, keep the printed folder. Confirmed checkpoints are under
  `planned/pipeline/checkpoints`. A new Lab invocation starts a fresh run.
  The regular pipeline can resume a partial checkpoint with the same cuts and task
  using the planned directory as its runs root. See [pipeline recovery](../../docs/pipeline.md).

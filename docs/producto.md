# From a support API call to a local classifier

Nexo fine-tunes a LoRA adapter for 4-bit Qwen2.5-0.5B-Instruct using MLX. The demo routes support messages through a disposable copy of [support.py](../examples/product/sample/support.py). A [keyword simulator](../examples/product/sample/mock_provider.py) stands in for the original provider. No API key is required.

## Download Nexo for Mac

[Download Nexo-Mac.zip](https://nexo-rondas.vercel.app/descargar/mac) and extract it on an Apple Silicon Mac running macOS 14 or newer. The [join guide](https://nexo-rondas.vercel.app/unirse/) shows the SHA-256. This build has a local signature and no Apple notarization. Follow your device policy if macOS blocks it.

Open **Nexo.app**, paste the private code and choose **Aportar**. The app sends the code to the bundled worker through a pipe. It does not store the code in a file. Leave the Mac awake. The Terminal alternative is **Aportar.command**.

| Code prefix | How the team works | Who creates the code |
| --- | --- | --- |
| `nxw_` | Each Mac loads Qwen and trains assigned examples. HTTPS carries the updates, with no VPN or repository checkout required. | An operator in the [team panel](https://nexo-rondas.vercel.app/equipo/) |
| `nexo1.` | The coordinator assigns contiguous layers. Activations and gradients cross a private Tailscale network. | The person running **Coordinar.command** in the extracted folder |

For distant computers that can each load Qwen, start with rounds to limit network exchanges. Layer splitting trades more network traffic for the ability to spread working memory. Both paths use synthetic examples. Their adapters have different shapes and cannot be interchanged. The public download server delivers files only and does not route model traffic.

### Publish a new Mac build

Run `./scripts/build_mac_release.sh` on Apple Silicon with the audited portable runtime. The script stages the allowed files, verifies hashes and package contents, adds third-party notices and creates a ZIP and checksum in `dist/Nexo-Mac`. After verifying the release, upload just the ZIP to the public download store under `mac/<sha256>/Nexo-Mac.zip`. Keep the coordinator’s private store separate. Set `sha256` and `bytes` in `examples/product/cloud/mac-release.json` to the uploaded file’s digest and size. Build the site in a clean directory, deploy it and check the final download hash before announcing the build.

## Train with a changing group of Macs

Nexo Swarm splits Qwen2.5-0.5B’s 24 transformer layers into contiguous ranges for a coordinator and one to eight workers. Each machine holds the full model file on disk and computes its assigned layers. The 14B workflow has separate constraints. Each Mac needs Apple Silicon, macOS 14 or later, and MLX. Use trusted participants, since workers receive training inputs or intermediate tensors and can hold a checkpoint replica. The built-in task uses synthetic messages.

**Try a failure on one Mac.** From the repository root, run the following command. The first launch can download dependencies and weights.

```sh
./examples/product/Nexo-Swarm.command demo --workers 3
```

This local check forces all three workers into the initial group. It interrupts one worker after a forward pass in step 2, recovers on three processes from the last verified checkpoint and brings in a replacement for steps 3 and 4. Check the comparison with the single-stage reference. This exercises local processes on one Mac. Cross-device parity and speed need a separate measurement.

**Run with teammates.** Use the same checkout on every Mac or run `./examples/product/Preparar-Swarm.command` once. Share `dist/Nexo-Swarm/Nexo-Swarm.zip` and its SHA-256 privately. Verify the ZIP before extracting it. The kit includes the runtime, model and launchers for each role.

1. Connect each Mac to Tailscale. Accept the coordinator’s private Tailscale invitation if needed and verify access to that Mac.
2. Start the coordinator first. Keep it awake and online through training and distribution. Send the Swarm invitation privately to each worker.
3. On each worker, run the join command and paste the invitation only at the Terminal prompt. Keep secrets out of commands, URLs and logs.

```sh
# Coordinator
./examples/product/Nexo-Swarm.command host --min-peers 2 --steps 20 --quantum 2
# Each worker, in its own Terminal
./examples/product/Nexo-Swarm.command join
```

In the extracted kit, use `./Coordinar.command` with the same host flags and `./Aportar.command` on volunteers. Optionally set `--max-layers` per Mac. The selected group must fit all 24 layers. Two measured workers are required to start this example. The coordinator reassesses placement every two steps and when membership changes. It can continue with one worker if capacity permits. The initial participation threshold and the number of active stages are independent.

**Choose a placement.** The default `--policy dynamic` measures compute time per layer and probes both directions on each authenticated worker–coordinator link. After 30 seconds, a planning barrier refreshes stale measurements. The scheduler estimates how long the next batches will take, including activations, gradients, snapshots and the replica acknowledgement. It compares a pipelined schedule with one that groups four microbatches per call. A valid current placement stays loaded unless the estimated gain exceeds 5%. A disconnect invalidates the loaded attempt, and the next placement restores the verified LoRA and Adam tensors by layer. Losing the coordinator still stops the session.

- Use `--min-stages 4 --max-stages 4` to require exactly four active Macs including the coordinator. Losing a worker then requires a replacement. Leave the defaults for automatic resizing. `--max-layers` limits the local contribution.
- The fastest estimated group trains. Other feasible groups appear as reserves, all sharing the same coordinator. The scheduler uses measured links to the coordinator. There is no country lookup or concurrent gradient averaging across regions. The time estimate excludes model loading, reconfiguration, disk I/O and validation.
- Use `--policy rotate` to prioritize participation over speed with at most two active workers per step. Use the same kit on every node. The host limits older guests to three-stage plans.
- Inspect `report.json` for measured `links`, proposed `clusters`, active ranges, confirmed contributions, `loads`, `reuses`, `step_ms` and `wire_bytes`. The measured step includes checkpointing and, on the final corpus step, evaluation. Wire counts cover application frames during that step, including concurrent polls.

**Measure the cost of distance on one Mac.** This command runs the same training examples with 2 and 4 stages. It adds delay on loopback HTTP requests and responses, checks every result against the single-stage model and prints one JSON record per condition. It does not emulate bandwidth limits, loss, independent GPUs or network contention.

```sh
.venv/bin/python -B -m examples.product.swarm_bench --workers 1 3 --rtt-ms 0 37 176 270 --steps 2 --quantum 1
```

**Local measurements.** In [this run](swarm-latency.json), every two-step test produced the exact reference losses and optimizer state. The times below average the two measured steps with one Apple Silicon GPU shared by the processes. They exclude loading and calibration. They are a latency sensitivity check, never a speedup forecast for other computers.

| Added round-trip delay | 2 stages | 4 stages |
| --- | ---: | ---: |
| 0 ms | 0.59 s | 1.10 s |
| 37 ms | 0.87 s | 1.59 s |
| 176 ms | 1.59 s | 3.23 s |
| 270 ms | 2.58 s | 4.48 s |

In a separate one-step run, `--workers 8 --rtt-ms 0 --steps 1` completed on nine stages with the exact reference state. This verifies that the maximum stage count works in local processes. The failure check above exercises resizing separately.

**Try two countries.** Ask an authorized Apple Silicon owner to join using the private steps above. Compare the same revision, seed and steps. Check the measured RTT, checkpoint timings and final state digest. A VPN exit location alone proves nothing about the location of the compute. The portable kit requires macOS. A generic Linux VM cannot run it.

**Verify the result.** The coordinator schedules training, routes tensors and confirms checkpoints. Peer-to-peer transfer applies to the finished adapter. Workers can exchange 64 KiB pieces directly, and the coordinator supplies missing pieces. Each piece and the assembled file are SHA-256 verified. In the coordinator’s run directory, compare `shasum -a 256 adapter.safetensors` with `adapter_sha256` in `report.json`. This Nexo adapter contains the trained LoRA B matrices. Keep the checkpoint to retain Adam state.

### Watch the private pipeline from the hosted site

On the coordinator, run `Coordinar.command`, open [the session monitor](https://nexo-rondas.vercel.app/sesion/) and choose **Ver sesión**. Allow access to the local network if the browser asks. Vercel delivers the UI. The browser reads live training status directly from the local monitor on 127.0.0.1 port 18969. The server accepts only the production browser origin. The read-only snapshot contains random node IDs, measured link times, layer ranges, counts, loss and adapter delivery status. A stopped monitor leaves the last reading in the open tab. The Terminal and local report keep working if the port is occupied. Only the Mac that started the session can use this monitor.

The [Vercel team panel](https://nexo-rondas.vercel.app/equipo/) runs a separate data-parallel protocol. Each participating Mac loads the whole model and submits updates over HTTPS. Its contributor code cannot start a private layer-split session.

### Scale the Vercel team to 20 contributors

This release raises the earlier four-worker team limit to **20 online clients**. Open the downloaded Nexo.app and enter the code from the [team panel](https://nexo-rondas.vercel.app/equipo/). Developers with a configured checkout may also run [Aportar-en-Nexo.command](../examples/product/Aportar-en-Nexo.command). Wait for the expected online count and dataset confirmations before starting if everyone should participate in the first round. Workers use the same complete local Qwen 0.5B. A larger model that cannot fit on one machine requires the separate pipeline workflow.

1. Workers check the local model revision and ordered synthetic corpus. The handshake includes the two SHA-256 hashes. A mismatch fails before dispatch. Legacy workers verify locally and are shown separately. A matching digest is a compatibility check for trusted peers.
2. Each round covers 160 messages in 20 balanced batches of eight. The coordinator optimizes the slowest predicted completion time by dynamic programming over workers and batch offsets, accounting for cached inputs and timing variability. A new node can split an unsent range or pick up a released assignment. If everything is in flight it waits for the next opportunity. With 20 nodes, each receives one batch.
3. The optional **Más pasos locales en equipos grandes** setting is off by default. With compatible clients it enables two passes per local assignment for 10–19 nodes and five for 20. A participant reuses cached frozen features for extra local Adam steps. It returns one adapter per assignment. The coordinator weights that result by unique examples only. With older clients present at planning time or fewer than 10 nodes, training uses one pass. An older replacement can finish one assignment using a single pass. The panel flags the mixed round.
4. Updated workers send heartbeats every four seconds. After 16 seconds of silence, the next request can release the missing work. Legacy leases expire after 120 seconds. A clean departure releases work immediately. One conditional write records the accepted task and its weighted FP64 sum. An identical retry of the latest accepted result by an updated worker receives a duplicate acknowledgment. Late results from reassigned leases are rejected. Concurrent requests on a single warm instance can share a write. Independent instances retry on version conflicts.

One private Blob is still the coordination point per team. Active multi-pass runs, teams over four clients and partial sums use state version 2. Older clients can connect to the new service. Drain active work and return to a group of at most four before deploying an old service that only understands version 1.

#### Reproduce the checks

```sh
node --test tests/product/*.test.mjs
.venv/bin/python -B -m pytest -q tests/test_product_cloud_node.py tests/test_product_guides.py
# Real model, private local pipes, no production traffic
.venv/bin/python -B tests/product/cloud-mlx.py
.venv/bin/python -B tests/product/cloud-mlx.py --scale
```

In a single-Mac run with six logical IDs, a worker left with 24 messages pending. Its replacement completed those messages. All 160 indices were counted once and the aggregate matched NumPy byte for byte. In a separate four-round run with 20 logical IDs, the one-pass configuration scored 18/40 on the final validation and the five-pass configuration scored 32/40. Both used the same 40 synthetic validation messages throughout. The extra passes consumed more compute. These results measure a specific training recipe. They do not establish generalization, multi-Mac speedup or throughput across countries.

### Negotiate storage before loading Qwen 14B

This preflight is independent of 0.5B training. On each of three Macs, set `--root` to the local directory containing the pinned config.json and model.safetensors.index.json for Qwen2.5-14B-Instruct. The revision and checksums live in `nexo/pipeline/large.py`. The default directory is `.cache/qwen14-bf16`.

```sh
# Coordinator, in a private Tailscale session
.venv/bin/python -m examples.product.placement host --wait 180
# Each volunteer, in their own Terminal
.venv/bin/python -m examples.product.placement join
```

The host prints a private invitation that expires with the process. Each Mac offers its usable RAM, free disk and SHA-verified shard IDs. Use `--ram-mib` or `--disk-mib` to lower the local limit. The planner checks 946 layer splits and both orders of the two endpoints for each pair of workers. It charges whole missing files, including shards that span stage boundaries. Among placements within 1% of the smallest download, it minimizes peak RAM utilization. Each selected peer recomputes its costs and checks capacity twice. A refusal causes a new measurement. A deadline or disconnect cannot authorize a download.

A confirmed preflight writes a local plan under `runs/placement`. It does not reserve resources, fetch weights, modify the training engine or start a job. RAM estimates assume resident BF16 tensors plus a 1 GiB reserve. Streaming and blockwise loading need their own runtime checks. The generative branch at 0a9692c uses 0/18/34/48 and 7f9719c uses 0/27/31/48. Other cuts require a compatible runtime.

## Start the dashboard

Use an Apple Silicon Mac with native Python 3.12. Run one of the following from the repository root. On integrated `main`, setup installs all modules and downloads the model.

```sh
./nexo.sh setup
NEXO_RUNS="$PWD/runs/product-demo" ./nexo.sh server --nodes 3 --port 8876
```

On the standalone product branch, use the v1 development launcher with `uv`.

```sh
./nexo.sh setup
uv pip install --python .venv/bin/python -r nexo/product/requirements.txt
NEXO_RUNS="$PWD/runs/product-demo" HF_HUB_OFFLINE=1 .venv/bin/python -m examples.product.serve --nodes 3 --port 8876
```

## Locate nodes

On the local dashboard, click the Nexo logo and select **Nodos** under **Actividad**. The globe groups processes by their reported location. The default city is an estimate from the system time zone. Three local processes can share one Mac. The hosted connector replaces node names with aliases and omits device locations.

- **Local browser**. Enable **Use device location** in the city picker on localhost. The browser asks for permission if needed. Granted access allows an automatic estimate. The rounded result stays in memory in this tab.
- **Remote worker**. In Nexo Nodo 1.1, enable **Compartir mi zona en esta conexión**. The app shares a time zone when joining. Once connected it can request one location from macOS. Only an area rounded to 0.1° crosses the pipe and reaches the coordinator. Denying access leaves the time zone estimate available. A command-line worker can add `--share-location` to share only its time zone. Older clients and workers that opt out keep working with no automatic location.
- **Manual override**. A city picked in this tab overrides the estimate. Removing it restores the estimate. A private VPN address never supplies coordinates. The map is illustrative until a location is available. Locations are self-reported and never used to authorize a node or estimate network latency.

Run `.venv/bin/python -B tests/product/map.py` for offline simulated permission and map checks. Build the optional worker with `bash scripts/build_app.sh`. The local app has an ad hoc signature and has not been notarized.

## What travels during training

For a three-node FedAvg run with 160 training examples, each worker holds the base model and receives a partition of 53 or 54 examples. It optimizes the LoRA B matrices on the attention query and value projections of the last eight layers. The coordinator averages the returned matrices by the number of examples and evaluates on a separate validation set. Each update contains 65,536 float32 parameters, or 256 KiB before Base64 and HTTP overhead. Eight rounds with three workers move 12 MiB of adapters counting both directions, plus example text, encoding, metadata and any retries. Pipeline splits layers instead and exchanges activations and gradients.

## Train or contribute

**Nexo team agent.** [Entrenar mi modelo](https://nexo-rondas.vercel.app/equipo/) opens the hosted team agent. It accepts an accuracy goal, assigns batches, evaluates results and preserves its state across requests. See the [agent guide](agente-nexo.md) for access, setup and measurements. The [worker guide](https://nexo-rondas.vercel.app/#aportar) covers the cloud worker first and the optional VPN kit separately.

**Local and VPN modes**

- **Entrenar** opens the training view. Choose **Entrenar** or **Volver a entrenar**, select 1–12 rounds and click **Empezar a entrenar**. When training finishes, choose **Probar modelo** to compare predictions or **Descargar** to save the adapter.
- **Aportar** opens the worker instructions. **Copiar pedido de invitación** copies a request you can send privately to your team. Join the group VPN, enter the private address and session key in **Nexo Nodo**, then select **Conectar nodo**. Keep the app open while contributing. No dashboard pairing is required.

The [training guide](https://nexo-rondas.vercel.app/#entrenar) and [worker guide](https://nexo-rondas.vercel.app/#aportar) can be opened directly without pairing. A host can use **Invitar → Copiar invitación** to copy a message containing the public worker guide. It excludes addresses and credentials. Send the private worker package and connection details separately to trusted participants. Use **Nexo Coordinador.command** on the group VPN, then wait for the remote nodes in the panel it opens. The default hosted launcher runs local processes only.

Run `.venv/bin/python -B tests/product/onboarding.py` to check first visits and recovery without a connector. The invitation checks in `tests/product/browser.py` simulate a remote worker joining and leaving.

The [team pilot](http://127.0.0.1:8876/#comunidad) remains at `/#comunidad` on the integrated coordinator. If your invitation assigns you slot 1, 2 or 3, open **Aportar a Nexo.command** and enter the address, slot and key. This worker disconnects after one run.

### Read the layer test

**Trabajo por nodo** and **Por ronda** track the current FedAvg job. **Última prueba por capas** shows a separate [Nexo Lab](../examples/product/LAB.md) result. Check the timestamp and machine count before interpreting the measured round-trip times and inclusive layer ranges. **Cómo se midió** shows how many layouts were considered, whether the lab trained or only planned, and whether the result matched a full-model reference when available.

The panel checks `runs/wan-lab/` and `$NEXO_RUNS/wan-lab/` for the latest valid `report.json`. It excludes runs with injected latency and hides the card when no measurement is available. Opening the panel does not start a test.

## Run the demo and roll back

1. From **Entrenar**, open the training dialog and select **Usar mis propios datos** to reach [the optional setup](http://127.0.0.1:8876/#producto). Choose **Customer support example** → **Scan code** → **Use my cluster**. Some coordinators label the last button **Set up fine-tuning**.
2. Keep **Synthetic data** and **Auto · Choose by performance**. Wait for three nodes, then click **Play · 8 rounds**. Follow the run in the same tab.
3. Choose **Evaluate on held-out data** → **Review changes** → **Shadow mode**. Click **Send test message**. The original provider responds while the dashboard shows what Nexo would predict.
4. If the checks pass, select a traffic share and click **Activate in example**. Use 100% to try one message. Low confidence, a version mismatch, an invalid response, a failure or a 1.5-second timeout sends the request to the original provider.
5. Click **Roll back** and repeat the message. Verify **Original provider** and the **Original** route. The copy reverts to its original contents. The patch and draft PR remain under `$NEXO_RUNS/product-*/`. No repository edit, model promotion or PR publication occurs. Press Ctrl+C to stop the server.

**Auto** defaults to Data parallel when both engines qualify and timing data is sparse. After two comparable runs per engine, it picks the lower median time. Pipeline requires verified output parity and assigned stages. **If a node leaves** simulates a loss without disconnecting a node.

## Use your own code and data

- On the local dashboard, **GitHub** reads an authorized `owner/repo` and revision through your authenticated GitHub CLI session. Check `gh auth status` first. **Local Git repository** reads the selected commit from a clone, skipping uncommitted changes. Both scans parse Python and TypeScript without executing code. A private GitHub scan and local scan at `bc4c73a` each read 35 eligible files and identified the same call at [support.py, line 16](../examples/product/sample/support.py#L16).
- **My JSONL files** requires three independent splits, a data source and permission to share training examples with the nodes. Remove personal data and secrets first. Use one object per line, e.g. `{"text":"¿Dónde está mi pedido?","label":"envios"}`. The supported labels are `envios`, `pagos`, `devoluciones` and `cuenta`.
- The demo trains on 160 messages, calibrates confidence on 40 and tests on 40 new messages. Calibration maximizes coverage at ≥85% local accuracy. Activation requires ≥80% overall accuracy, ≥60% per class, ≥85% local accuracy, ≥50% coverage, a drop of at most five percentage points versus the original, p95 ≤1,500 ms and zero technical errors.

## How automatic planning works

Select **Compare engines and simulate a node leaving** to see how many batches the same partitions would require with one fewer process. The preview never disables a node. **Play** checks both the published task and current availability before it starts one engine. Manual engine selection remains available.

Auto requires assigned stages and either a positive engine parity result or a successful local check for the current layout. With two or more comparable runs per eligible engine, the planner selects the shortest median duration. Until then, it prefers data parallelism when available. A group is scoped to its coordinator and results directory. The local `.nexo-timings.json` file holds at most 256 timing observations with hashed keys. The forecast uses up to 12 recent measurements per profile, matching the engine, revision, environment, reported hardware, number of rows and rounds. Estimates do not control for message length or changing network conditions.

To check a local layout, open **Compare engines and simulate a node leaving** and select **Verify local stages**. The coordinator reserves the same training slot as the business pilot, then compares two synthetic steps on the full model and the two- and three-stage layouts. This checks logits, loss, gradients and the updated adapter. The result applies only to the standard local layout in this server session. It cannot qualify remote stages, a custom split, the 14B model or a failed engine parity result. Per-run parity remains separate.

After the check, select **Pipeline** manually to collect timings from real runs. The supervisor measures wall time from start until its first poll observing completion. The last poll can add about 0.6 seconds under normal load. Data-parallel timings come from the coordinator. Auto ranks speed alone. Use the held-out evaluation to judge quality before enabling the example.

The preview refreshes while visible so it can detect another job taking the shared resource. Play checks again on submission. The supervisor rejects duplicate starts for the last 256 accepted task IDs in this server process and checks for a manual stop before retrying. The integrated coordinator accepts up to 4,096 calibration messages, within the overall 10,000-message product limit.

The adapter transfer estimate includes Base64 encoding and excludes texts and retries. The VPN simulation estimates compute time only when workers report usable timings. Local processes share one GPU. The integrated coordinator manages work reassignment. During an automatic data-parallel run, the product supervisor may request one retry from a valid checkpoint after a failure. It respects a manual stop. The v1 launcher does not offer recovery.

The [agent task drafts](../examples/product/board-nexo.json) can be used on the team's own Vercel Board. Posting tasks is separate from training. The dashboard does not send training data to Board.

## Connect the hosted interface to a local coordinator

On the coordinator Mac, double-click [Abrir Nexo Web.command](../examples/product/cloud/Abrir%20Nexo%20Web.command) and keep Terminal open. The launcher starts or reuses the local coordinator and browser connector. A fresh launch runs three processes on one GPU and saves results in `runs/online`.

Open [Nexo on Vercel](https://nexo-rondas.vercel.app/) and choose **Panel local**. Allow local network access for this site if prompted. The browser can start and stop real jobs, compare predictions and download results. **Aportar sin VPN** opens the Vercel team instructions even before pairing.

In this local mode, Vercel serves the interface. The Mac runs the API, coordinates training and stores checkpoints. The linked dashboard requires authorized JSONL files for training, validation and testing. Use the local panel for GitHub or local repository scans. Restrict deployment access to people you trust to operate the coordinator.

- **Same Mac.** The connector accepts browser pairing from the production origin on loopback port 18967. The app keeps a session key in tab storage for up to eight hours. The connector permits a fixed set of dashboard requests. It encrypts each request and response with AES-GCM and rejects duplicate requests.
- **Another device.** An optional feature requires `cloudflared` installed on the Mac. In **Dispositivos**, choose **Generar código privado** to open a temporary Cloudflare tunnel to a separate encrypted listener. Only then does the connector start the tunnel. On the trusted device, open the same Vercel site and choose **Vincular otro dispositivo**, enter the code and press **Vincular dispositivo** within three minutes. The code is single-use. Treat the recipient as an operator who can train, stop jobs, supply data, and download artifacts for an hour. Use **Cerrar accesos remotos** to revoke access. Closing a tab alone does not revoke a guest. Never use a worker key as a pairing code.
- **Manual setup.** With a running Nexo Mac coordinator, use `.venv/bin/python -m nexo.product.bridge --panel 18965` and replace the port if needed. Both connector listeners bind only to loopback. Stopping the connector invalidates its sessions. The original coordinator retains its own local access checks.

To build the hosted site, run `python3 examples/product/cloud/build.py /absolute/path/to/new-directory`. Deploy only the generated directory to the existing Vercel project. Keep the production origin in `nexo/product/bridge.py` aligned with the site. The build fails on unexpected changes to the UI hooks. A deployment does not restart a local coordinator.

One production browser check ran eight rounds on three processes on one M1 Pro in 22.39 seconds, with 37/40 correct on validation. The adapter downloaded from the linked browser matched the saved adapter byte for byte. A Spanish payment message returned Payments. This exercised the same-Mac path. The separate-device transport was tested with a simulated tunnel.

## Explore a round forecast

Both dashboards show **World model** only when a real forecast is available. Use **Usar mis propios datos** → **Scan code** → **Use my cluster** and repeat comparable local FedAvg jobs with **Auto** and **Play**. After two matching runs, the next run can show a forecast at each saved round. The outcome remains pending until the next checkpoint.

Open **Entrenar** or scroll below the setup form at `/#producto`. Select a round with the pointer or arrow keys, or choose **Replay rounds** to review multiple predictions. Blue dashes show the forecast and the solid line shows measured time between checkpoints. The grids compare the previous, predicted and observed validation counts.

The question is “What happens if this group trains one more round?” The predictor fits a conditional median over at most 12 earlier runs with matching hardware profile, recipe, data splits, partition layout, round budget, current round and validation score. It needs at least two distinct earlier runs. For validation it learns the change in correct answers. For duration it learns the ratio between next-round time and recent pace, then scales that ratio by the current pace. Pace uses the latest three available intervals after warm-up. At the first checkpoint it uses the elapsed time including baseline evaluation. Ranges in the training form show past scaled estimates, without a statistical coverage guarantee.

Each completed local Play run adds aggregate counts, cumulative wall times and hashed keys to `.nexo-dynamics.json` in the results directory. The file holds up to 256 runs. The observer checks the manifest bound to the checkpoint and uses only the training and validation hashes for data matching. It never opens examples. A missed checkpoint, retry, interruption or observed roster change disqualifies that trajectory. Forecasts do not alter scheduling, stopping or model promotion. Pipeline and VPN runs are outside this predictor. To clear this history, stop the panel and move the file out of the results directory before restarting.

Replay saved history without starting a training job. The replay scores each prefix using only earlier completed runs, then adds that run to the history.

```sh
.venv/bin/python -m examples.product.forecasts --runs "$PWD/runs/product-demo"
```

The implementation borrows the idea of [predicting state changes](https://arxiv.org/pdf/1708.02596) and keeps [model predictions separate from control](https://worldmodels.github.io/). For a future scheduler, [Oort](https://www.usenix.org/conference/osdi21/presentation/lai) motivates measuring utility as well as speed. That would require comparable runs with different participant sets, per-attempt timings and time to a fixed quality target on separate machines.

### Local forecast checks

Two independent batches of three eight-round MLX runs each used the same synthetic examples and a single M1 Pro with three local processes. Each batch learned from two runs and scored rounds 2–8 of the third. Lower mean absolute error is better.

| Batch | Forecast time error | Recent pace error | Correct count error |
| --- | ---: | ---: | ---: |
| A | 0.166 s | 0.120 s | 0 of 40 |
| B, shown in the recording | 0.230 s | 0.436 s | 0 of 40 |

The validation curve repeated exactly, including 35 → 32 → 37 correct on rounds 6–8. Carrying forward the previous count missed by 3.86 answers on average. The time predictor won one comparison and lost the other. These checks establish behavior on a repeated demo only. A separate relay trial finished with two processes in rounds 4 and 5 and three again in round 6. The predictor discarded the interrupted trajectory.

## Measured results

On December 13, 2026, coordinator `74752fd` with product modules `d72a264` completed eight FedAvg rounds in **26.09 seconds** on one M1 Pro with three logical nodes sharing a GPU. Validation accuracy rose from 13/40 to 37/40. Calibration selected a confidence threshold of 0.50.

| Held-out route | Correct | Accuracy | Handled locally | p95 |
| --- | ---: | ---: | ---: | ---: |
| Simulated provider | 36/40 | 90% | 0/40 | 0.03 ms |
| Base Qwen | 15/40 | 37.5% | 40/40 | 64.89 ms |
| Fine-tuned Qwen with fallback | 35/40 | 87.5% | 39/40 | 32.80 ms |

Nexo got 34 of 39 local answers right. The simulator handled the remaining message correctly. The combined route passed with one fewer correct answer than the simulator. Shadow mode and rollback both returned `pagos`. Base p95 includes the entire `/api/predict` request. Multi-Mac speedup and production quality remain untested. Cost per correct answer needs actual costs. Monthly savings are projections.

## Tests

Run each integration check against a fresh local dashboard on port 8876. Browser checks require Playwright and Chromium. `browser.py` uses simulated responses. `live.py` and `acceptance.py` train with MLX. For a warmed forecast test, add `--expect-forecasts` to `live.py` after two matching runs in the same results directory. Add `--github` to `acceptance.py` to include an authorized private repository scan. The relay test requires integrated `main` and temporarily disables a logical node in round four.

```sh
.venv/bin/python -m pytest -q tests/test_product_*.py
.venv/bin/python tests/product/browser.py --url http://127.0.0.1:8876
.venv/bin/python tests/product/live.py --url http://127.0.0.1:8876
.venv/bin/python tests/product/acceptance.py --port 8876 --runs "$PWD/runs/product-demo"
.venv/bin/python tests/product/relay.py --port 8876
```

# Native-tool screening variant

This opt-in variant reuses [agentic-screening](../agentic-screening/README.md)'s
workload and verification. The original MCP/ToolBridge entrypoint is unchanged.
The native entrypoint is `miniapp_screening_native.py`; the registry is
`screening_native.tools:registry`.

## Ownership at a glance

**One Dragon runtime spans the whole allocation. AUTONMI manages execution
services through RHAPSODY, but the miniapp still owns its shared result storage
and composes the overall lifecycle.**

| Resource | Lifecycle owner | Execution/implementation |
|---|---|---|
| Inference pipelines and input queues | AUTONMI campaign | RHAPSODY → Dragon |
| Agent backend and distributed Batch | AUTONMI campaign | RHAPSODY → Dragon |
| Simulation queues and worker pools | AUTONMI task-pool context, entered by the miniapp | RHAPSODY → Dragon |
| Shared native-tool storage | Miniapp | Direct Dragon dictionary |
| Tools, physics, records and validation | Miniapp | Application code |

The default entrypoint performs this sequence:

```text
Create application storage
  → enter AUTONMI's native task-pool context
    → run the AUTONMI campaign and validate reports
  → exit the task-pool context (stop workers and destroy queues)
Destroy application storage
```

Simulation pools are **not yet registered with Campaign.start_services() /
stop_services()**. Storage is **not yet managed through AUTONMI/RHAPSODY**.
The entrypoint brings these pieces together; it is not a unified campaign-service
manager. The application contains no simulation queue server or ProcessGroup
creation code.

Launch Dragon once, not once per node. Dictionaries, pools, inference and Batch
all live inside that runtime. Slurm allocation, environment staging and model
snapshot preparation remain outside the miniapp. Normal cleanup is bounded;
SIGKILL or a broken runtime can still require site/job cleanup.

## Run (default)

Inside an already-prepared allocation, from the repository root:

```bash
export PYTHONPATH="$PWD/examples/agentic-screening:$PWD/examples/agentic-screening-native${PYTHONPATH:+:$PYTHONPATH}"
python -m dragon python examples/agentic-screening-native/miniapp_screening_native.py \
  --model /path/to/Muse-Glimmer-30B \
  --agents-per-node 512 --sim-workers-per-node 96 \
  --no-burn --report-receipt --run-dir runs/native-screening
```

`--run-dir` must be new or empty. The live directory descriptor and generated
remote configuration are written there as `native-services.json` and
`native-remote.json`. They are runtime capabilities, not reusable deployment
artifacts; do not copy them into another job.

Default-mode settings:

| Option | Default | Meaning |
|---|---:|---|
| `--agents-per-node` | 512 | Total requested agents divided by runtime node count |
| `--sim-workers-per-node` | 96 | Native simulation processes on each node, shared by populations |
| `--populations-per-node` | 4 | Logical population count per node |
| `--gpus-per-node` | 8 | GPUs used by each node's inference pipeline |
| `--engine` | dragon-batch | Agent backend; dragon is also supported |
| `--model` | required | Same readable Muse snapshot path on every node |

The managed entrypoint controls total `--agents`, `--populations`, `--workers`
and the local campaign runtime mode; do not pass these shared flags in managed
mode. The simulation-worker budget must divide evenly across populations. Existing
population engines are initialized but native simulations use the dedicated
ProcessGroup, not those engines. Agent placement need not be perfectly balanced.
Default Dragon concurrent-turn limits are unchanged by this entrypoint.

One inference pipeline per node is configured with host-local queues, 32768-token
context, 4096 output-token limit and GPU memory fraction 0.9. Template options use
Muse's reasoning_strength=low. The native store reserves 128 KiB per requested
agent, rounded up to GiB with at least 1 GiB/node. These are configuration/budget
choices, not measured memory requirements or guaranteed throughput.

## Slurm batch example

Prepare the environment/model before submission. REPO, ENV_PREFIX and MODEL must
be accessible at identical paths on every allocated node. Compiler/communication
modules must already be loaded/exported for that environment. Native execution
requires Dragon, the compatible GPU stack, AUTONMI with native_tools,
node-local-inference and native_task_pools support, and RHAPSODY with its new
dragon_tasks module. This example does not stage/install them.

Save this as `run_native.sbatch` outside the source tree:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=screening-native
#SBATCH --partition=batch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=01:00:00
set -euo pipefail
: "${REPO:?Set the workflow-mini-apps checkout}"
: "${ENV_PREFIX:?Set the prepared environment path}"
: "${MODEL:?Set the Muse snapshot path}"
: "${OUTPUT_DIR:?Set a NEW results directory}"
export PATH="$ENV_PREFIX/bin:$PATH"
export PYTHONPATH="$REPO/examples/agentic-screening:$REPO/examples/agentic-screening-native${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR=/tmp/$USER/$SLURM_JOB_ID/triton
srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
  --ntasks-per-node=1 --overlap bash -ec 'mkdir -p "$TRITON_CACHE_DIR"'

# One Dragon runtime; the entrypoint composes storage and AUTONMI execution services.
python -m dragon python \
  "$REPO/examples/agentic-screening-native/miniapp_screening_native.py" \
  --model "$MODEL" --agents-per-node 512 --sim-workers-per-node 96 \
  --no-burn --report-receipt --timeout 2700 --run-dir "$OUTPUT_DIR"
```

Submit on the login node after preparing modules/environment:

```bash
export PROJECT=your_project_account
export REPO=/path/to/workflow-mini-apps
export ENV_PREFIX=/path/to/prepared/environment
export MODEL=/path/to/Muse-Glimmer-30B
export OUTPUT_DIR=/shared/scratch/$USER/native-${RANDOM}
sbatch --export=ALL --account="$PROJECT" run_native.sbatch
# Add --reservation="$RESERVATION" if required by the site.
```

Adjust Slurm resources and leave room for model startup/shutdown inside its time
limit. The script is syntax checked, not a new GPU performance validation. The
miniapp preserves strict check/exit behavior: high report validity can still exit
nonzero for workflow conformance, including the native/AsyncFlow accounting mismatch.
The sweep's separate 95% acceptance policy is not applied by this entrypoint.

## External services (advanced, retained)

A supervisor can still own the services instead. Supply BOTH --native-services
and --remote, omit --model, and pass total --agents/--populations as shared options:

```bash
python examples/agentic-screening-native/miniapp_screening_native.py \
  --native-services native-services.json --remote remote.json \
  --agents 1024 --populations 8 --workers 24 --no-burn --report-receipt \
  --run-dir runs/native-external
```

native-services.json contains `{"directory": "<serialized live DDict>"}`. The
remote configuration must name a Dragon backend, registry
`screening_native.tools:registry`, and the same descriptor under
`native_tool_context.directory`. Add the usual pipeline/Batch configuration.
The entrypoint validates the match and does not create/destroy external services.

The directory must contain `native_store_spec` = `dragon-native:<DDict descriptor>`
and `queue/<execution hostname>` = the node's Dragon simulation queue. The
application writes benchmark/store configuration under `config`. Use one directory
per campaign, and keep it/workers alive until agents and admitted tool work settle.
Application task: `screening_native.tools.run_native_simulation`. An external
supervisor can use `autonmi.native_tasks.native_task_pools` to own its queue-serving
workers; the miniapp no longer implements a queue worker loop.

The API also supports constructing
`NativeScreening(benchmark, services=NativeServices(directory=descriptor))` directly.
Descriptors are instance-owned; do not assign class globals. Importing the definition
or lifecycle module does not require Dragon until services/tools are actually used.

## What this variant changes

- Reuses the original benchmark, physics, prompts, simulation computation and
  report verification. It does not monkeypatch the original Screening class.
- Runs tools locally in agent processes. Lookup emulates MCP data/latency; it does
  not exercise the MCP protocol. Tool schemas/descriptions can differ from MCP.
- Sends simulations directly to AUTONMI-owned native pools, not as individual
  Batch/AsyncFlow tasks. This does **not** provide AsyncFlow admission, task
  accounting, cancellation, retry or deduplication semantics. Admitted work can
  outlive a cancelled agent wait.
- Imports native records/reports from shared storage into campaign validation.
  Count native simulations from application rows, not generic task counters.
  Report validity is not workflow conformance; strict diagnostics remain intact.
- Requires shared native storage, not a process-local memory store. Notebook and
  thinking-gain configurations are currently unsupported.

## Validation

Tests cover both entrypoint modes, per-node sizing, one shared ProcessGroup,
host placement, reverse-order cleanup, startup/workflow exceptions and forced
shutdown after a graceful timeout. The original screening regression tests remain
applicable. New lifecycle tests use fake service objects, not a live runtime.

For real native-service validation in a prepared allocation, with both example
directories on PYTHONPATH, run:

```bash
python -m dragon python tests/integration/dragon_screening_services.py report.json
```

This helper submits one real simulation per allocation node, reads its tensor
from the shared store, and exits only after managed cleanup. It needs no model
or GPU inference. Run it under a valid site allocation/reservation; a successful
CPU test suite is not a substitute for this runtime test.

Existing deployed archives/payloads retain their old code. Rebuild them separately
if adopting this entrypoint; do not hot-swap a running job's application code.

# Native-tool screening variant

This opt-in variant reuses [agentic-screening](../agentic-screening/README.md)'s
workload and verification. The original MCP/ToolBridge entrypoint is unchanged.
The native entrypoint is `miniapp_screening_native.py`; the registry is
`screening_native.tools:registry`.

## One Dragon runtime, application-owned services

Launch Dragon ONCE over the allocation. Inside that runtime, this entrypoint:

1. Creates an application-owned shared Dragon dictionary.
2. Asks AUTONMI to own the native simulation queues and worker pools; RHAPSODY
   creates one allocation-wide ProcessGroup with a pool on each node.
3. Builds the native remote-agent configuration and invokes the screening workflow.
4. Stops simulation workers, destroys queues, then destroys the dictionary.

AUTONMI starts/stops the inference pipelines and distributed Batch in that SAME
runtime. Creating dictionaries, ProcessGroups and Batch does not create another
Dragon runtime. There is no nested Dragon launch or per-node `dragon -s`.

Normal shutdown first sends STOP messages and waits a bounded time. A graceful
join timeout escalates through ProcessGroup.stop/close. Workflow/startup exceptions
close the pool before queues/storage are released. SIGKILL or a broken runtime
can still prevent Python cleanup; cluster/job cleanup remains a site concern.

The `screening_native.services` context manager composes application-owned storage
with `autonmi.native_tasks.native_task_pools`. AUTONMI owns pool lifecycle;
RHAPSODY owns Dragon queue placement and process creation. The miniapp contains
no simulation queue server or ProcessGroup deployment code. It does not create Slurm allocations, install
packages, stage environments or download/deploy model snapshots.

## Run with managed services (default)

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

Managed-mode settings:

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

# Exactly one allocation-wide Dragon launch. The miniapp owns application services.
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

## Shared logic and limitations

Both variants reuse Benchmark, seeded physics, prompts, simulation computation,
analysis/report/receipt logic, Record schema, rows, ranking and verification.
Backwards-compatible hooks supply identity, simulation store and application factory.
No shared Screening class or store opener is monkeypatched. Native stores use
thread-local Dragon dictionary clients; process-local memory stores cannot connect
remote agents to the campaign and are refused. Reports/records are imported into
the original campaign verification path.

Lookup emulates deterministic MCP data/latency locally. Simulations bypass AsyncFlow
admission, cancellation, retry/deduplication and task telemetry. Admitted work can
outlive a cancelled agent wait. Generic task counters do not count native
simulations; application rows do. Keep strict diagnostics intact: report validity
is not workflow conformance. Native function-derived schemas/descriptions may
differ from MCP discovery. Notebook and thinking-gain settings are rejected.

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

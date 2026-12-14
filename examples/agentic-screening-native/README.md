# Native-tool screening variant

This is a separate, opt-in application variant of
[agentic-screening](../agentic-screening/README.md). The original MCP/ToolBridge
entrypoint remains `../agentic-screening/miniapp_screening.py`. This variant's
entrypoint is `miniapp_screening_native.py`; its registry is
`screening_native.tools:registry`.

## What is shared, and what differs

Both variants reuse the same Benchmark, seeded physics, prompts, simulation
computation, analysis/report/receipt logic, Record schema, rows, ranking and
verification. The common application exposes only three backwards-compatible hooks:
an identity provider for tool closures, an explicitly supplied simulation store,
and an application-definition factory for the launcher. Defaults preserve the
original application. There is no native identity shim or Dragon import in the
original application, and no monkeypatch of its Screening class or store opener.

The native variant owns its registry, native agent context, queue submission,
thread-local Dragon dictionary clients and record import. It emulates the
reference lookup's deterministic data/latency locally instead of contacting MCP.
Simulation results update the shared application Record via its original completion
callback; native records/reports are imported into the campaign store before the
original checks run.

This is NOT full AsyncFlow task conformance. Native simulations bypass AsyncFlow
admission, cancellation, retry/deduplication and task telemetry. Admitted work can
outlive a cancelled agent wait. Generic task counters do not count these native
simulations; application rows do. Keep strict diagnostics intact and distinguish
agent/report validity from conformance. Native function-derived tool descriptions
and schemas can differ from MCP discovery. Notebook and thinking-gain configurations
are currently rejected.

## Application API

With both sibling example directories on PYTHONPATH:

```python
from screening.benchmark import Benchmark
from screening_native import NativeScreening, NativeServices

application = NativeScreening(
    Benchmark(agents=1024, report_receipt=True),
    services=NativeServices(directory="<serialized live Dragon directory>"),
    remote=True,
)
```

The service descriptor belongs to this application instance, not a class global.
Construction and importing `screening_native` do not require Dragon or deploy
anything. Execution of native tools does require Dragon and AUTONMI's opt-in
native_tools support. Pass `application` to the normal AUTONMI Campaign API.

## External service contract

An external launcher/supervisor must already have deployed:

- The Dragon runtime and inference pipelines.
- Native simulation-worker processes and their queues.
- A shared Dragon directory dictionary, with `native_store_spec` set to
  `dragon-native:<serialized DDict descriptor>`, and `queue/<execution hostname>`
  entries containing the corresponding Dragon queue objects.

The application writes its benchmark/store configuration under `config` in that
directory during build. Use a separate directory per campaign: sharing one across
different campaigns would overwrite this configuration. The directory may also
back the native store, whose data uses a private `screening-store/` prefix. Clients
attach per calling thread. Process-local `memory:` stores are refused for native
execution; they cannot communicate between the agent and campaign processes.

The supervisor owns service sizing, placement and lifetime. Start services before
the application, and stop them only after the agents and admitted tool work have
settled. `screening_native.tools.simulation_worker(queue)` is the worker body,
not a deployer. It uses the shared simulation function with an explicit store;
it does not replace module globals. Pools must be shared, not created per agent.
This variant neither chooses a node count nor enforces a workers-per-node budget.

The AUTONMI remote configuration must specify:

```json
{
  "engine": "dragon-batch",
  "native_tools": "screening_native.tools:registry",
  "native_tool_context": {"directory": "<same serialized directory>"}
}
```

These are only the relevant fields: supply the normal inference pipelines, pipeline
selection and Batch settings too. `dragon` is also supported. No ToolBridge is
created for these tools. Each execution node must be able to import BOTH the shared
screening package and the native variant package.

## Separate entrypoint

Have the external launcher write `native-services.json` with:

```json
{"directory": "<serialized live Dragon directory>"}
```

Then, inside the already-prepared runtime/environment, invoke from the repository:

```bash
export PYTHONPATH="$PWD/examples/agentic-screening:$PWD/examples/agentic-screening-native${PYTHONPATH:+:$PYTHONPATH}"
python examples/agentic-screening-native/miniapp_screening_native.py \
  --native-services native-services.json --remote remote.json \
  --agents 1024 --populations 8 --workers 24 --no-burn --report-receipt \
  --run-dir runs/native-screening
```

The CLI refuses a different registry, non-Dragon engine, or a mismatch between the
service descriptor and native_tool_context. Other options use the shared launcher;
`--agents` here is the TOTAL campaign count, not agents/node. `--workers` configures
the original population engines; it does not deploy/resize the external native pool.

`python miniapp_screening_native.py --help` describes the variant's required flags.
Use `python ../agentic-screening/miniapp_screening.py --help` for shared workload
options. No Slurm/environment creation, model deployment or node-by-node setup
scripts are part of this variant.

## Slurm batch example

The example below is a minimal external supervisor in a batch script, not a
new deployment dependency of the miniapp. It runs two nodes with 512 agents/node,
four populations/node, eight GPUs/node, and 96 simulation processes/node. The
model/template options shown are for Muse Glimmer. Change the Slurm resources and
model options to match your site and model. Supply an environment containing Dragon,
the compatible GPU stack, and AUTONMI with native_tools and node-local-inference
support. This does not install packages, download weights or stage an environment.

Prerequisites on EVERY allocated node:

- REPO names the same readable workflow-mini-apps checkout, containing both examples.
- ENV_PREFIX names the same usable environment path (shared, or previously staged
  node-locally at an identical path).
- MODEL names the same accessible local model snapshot.
- Required compiler/communication modules and network configuration are already
  loaded in the submission environment and exported into the job.

Save the following as `run_native.sbatch` outside the source tree. OUTPUT_DIR must
be on a shared filesystem so the generated supervisor and results are visible.
For production, staging/logging optimizations belong in this supervisor layer.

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
: "${ENV_PREFIX:?Set the prepared Python environment path}"
: "${MODEL:?Set the model snapshot path}"
: "${OUTPUT_DIR:?Set a NEW shared results directory}"
[[ ! -e $OUTPUT_DIR ]] || { echo "Refusing to reuse $OUTPUT_DIR" >&2; exit 2; }
mkdir -p "$OUTPUT_DIR"
export OUTPUT_DIR REPO MODEL
export PATH="$ENV_PREFIX/bin:$PATH"
export PYTHONPATH="$REPO/examples/agentic-screening:$REPO/examples/agentic-screening-native${PYTHONPATH:+:$PYTHONPATH}"
export AGENTS_PER_NODE=${AGENTS_PER_NODE:-512}
export SIM_WORKERS_PER_NODE=${SIM_WORKERS_PER_NODE:-96}
export TRITON_CACHE_DIR=/tmp/$USER/$SLURM_JOB_ID/triton
# Create this path on every node, not only the batch host.
srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
  --ntasks-per-node=1 --overlap bash -ec 'mkdir -p "$TRITON_CACHE_DIR"'

cat > "$OUTPUT_DIR/supervise.py" <<'PY'
import json
import math
import os
from pathlib import Path

from dragon.data.ddict import DDict
from dragon.infrastructure.policy import Policy
from dragon.native.machine import Node, System
from dragon.native.process import ProcessTemplate
from dragon.native.process_group import ProcessGroup
from dragon.native.queue import Queue
from miniapp_screening_native import main
from screening_native.tools import simulation_worker

out = Path(os.environ['OUTPUT_DIR'])
hosts = [Node(uid).hostname for uid in System().nodes]
agents = int(os.environ['AGENTS_PER_NODE'])
workers = int(os.environ['SIM_WORKERS_PER_NODE'])
if agents < 1 or workers < 1:
    raise ValueError('Agent and worker counts must be positive')
# Capacity budget, not measured per-agent consumption.
size = len(hosts) * max(1, math.ceil(agents / 8192)) * 1024**3
directory = DDict(1, len(hosts), size)
directory['native_store_spec'] = 'dragon-native:' + directory.serialize()
pools, queues = [], []
try:
    for host in hosts:
        policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=host)
        queue = Queue(policy=policy)
        queues.append(queue)
        directory['queue/' + host] = queue
        pool = ProcessGroup()
        pools.append(pool)
        pool.add_process(nproc=workers, template=ProcessTemplate(
            target=simulation_worker, args=(queue,), policy=policy))
        pool.init()
        pool.start()

    services = {'directory': directory.serialize()}
    remote = {
        'engine': 'dragon-batch',
        'native_tools': 'screening_native.tools:registry',
        'native_tool_context': services,
        'node_local_inference': True,
        'pipelines': [{
            'name': f'model-{i}',
            'model': {'model_name': os.environ['MODEL'], 'max_tokens': 4096,
                      'max_model_len': 32768, 'gpu_memory_utilization': 0.9},
            'hardware': {'num_nodes': 1, 'num_gpus': 8, 'node_offset': i},
            'chat_template_kwargs': {'reasoning_strength': 'low'},
        } for i in range(len(hosts))],
        'pipeline': [f'model-{i}' for i in range(len(hosts)) for _ in range(4)],
        'batch': {'num_nodes': len(hosts), 'workers_per_node': 8,
                  'io_bound_slots_per_node': agents + 64},
        'turn_timeout_s': 900,
    }
    service_file, remote_file = out/'native-services.json', out/'remote.json'
    service_file.write_text(json.dumps(services))
    remote_file.write_text(json.dumps(remote))
    # These descriptors are live capabilities for THIS runtime, not reusable artifacts.
    raise SystemExit(main([
        '--native-services', str(service_file), '--remote', str(remote_file),
        '--agents', str(agents * len(hosts)), '--populations', str(4 * len(hosts)),
        '--workers', '24', '--no-burn', '--report-receipt',
        '--stagger-batch', '128', '--stagger-interval', '0',
        '--timeout', '2700', '--run-dir', str(out/'campaign'),
    ]))
finally:
    for queue in queues:
        for _ in range(workers):
            queue.put('STOP')
    for pool in pools:
        pool.join(timeout=30)
        pool.close()
    for queue in queues:
        queue.destroy()
    directory.destroy()
PY

# One Dragon runtime spans the allocation; do NOT launch one per Slurm task.
python -m dragon python "$OUTPUT_DIR/supervise.py"
```

Submit from a login node after preparing the environment/modules:

```bash
export PROJECT=your_project_account
export REPO=/path/to/workflow-mini-apps
export ENV_PREFIX=/path/to/prepared/environment
export MODEL=/path/to/Muse-Glimmer-30B
export OUTPUT_DIR=/shared/scratch/$USER/native-${RANDOM}
sbatch --export=ALL --account="$PROJECT" run_native.sbatch
# If needed, add --reservation="$RESERVATION" to sbatch.
```

The supervisor creates only application services. AUTONMI starts/stops the
inference pipelines described by remote.json; the miniapp itself consumes the
existing simulation queues/store and deploys neither. The supervisor must remain
alive for the entire campaign. Do not copy native-services.json into another job:
it references a dictionary owned by this runtime.

The workload's strict checks can return a nonzero exit even with high report
validity, including the expected native/AsyncFlow task-accounting mismatch. This
example preserves that exit code and does not apply the sweep's separate 95%
acceptance policy. Its timeout/resource values are illustrative; leave room for
model startup and shutdown inside the Slurm limit. Cleanup on process failure,
health checks, robust staging and scaling policies remain supervisor concerns.
The script is a syntax-checked example, not a newly GPU-validated scaling recipe.

## Tests and migration

Integration tests cover native tool results and record import, distinct stores,
instance-specific descriptors, explicit factory selection, a simulation store
injection without global mutation, and importing the definition without Dragon.
GPU performance and deployment tests remain external responsibilities.

The old experimental `screening.native` module was moved here. Update source-based
launchers to import `NativeScreening` from `screening_native`, supply NativeServices
explicitly, and use the new registry reference. Do not assign `Screening` or
`NativeScreening.directory` globally. Existing deployed archives/payloads retain
their old code and are not changed by this source refactor. Rebuild them separately
if adopting the new variant; do not hot-swap a running job's application code.

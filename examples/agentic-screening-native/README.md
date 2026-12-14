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

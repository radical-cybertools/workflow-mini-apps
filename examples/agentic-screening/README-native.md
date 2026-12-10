# Experimental native screening adapter

`screening.native` implements a Dragon ToolRegistry for the four screening tools.
It requires AUTONMI's opt-in native_tools support. The default application stays
unchanged. This is a screening-specific experiment, not a generic replacement for
Flowgentic's ToolRuntime.

The native adapter reuses Screening.build's simulation preparation and completion
callback, analyze, report and receipt logic. A small context-local identity shim in
agent.py lets those closures resolve a native agent's ID without changing
Flowgentic's private context. Simulation requests go to a node-local Dragon queue
served by a shared process pool. Results update the original Record fields, which
are persisted in a shared Dragon-backed native store and imported into the campaign's
rows/verification. The normal remote campaign uses a process-local memory store:
it must NOT be handed to native worker processes. The launcher publishes an explicit
shared native_store_spec; memory descriptors are rejected. Final report records are
copied back into the campaign's store before its original verification runs.
Blocking store operations in the reused inline tools run off the agent event loop.
Resources attach lazily once per agent execution process.

The lookup tool executes physics.lookup locally after the same emulated latency;
it does not contact a real MCP server. Native tools have the same app__ names and
argument types, but use native function-derived schemas/descriptions rather than
MCP discovery. These differences must be considered when interpreting model behavior.

Thinking-gain and notebook configurations are refused by this pilot. Simulation
execution bypasses AsyncFlow task admission, cancellation and task accounting;
TaskRecord-shaped callbacks here update application state only and do not claim
an AsyncFlow task executed. Native work that was admitted can outlive an agent's
cancelled wait. There is no native task retry/deduplication contract in this pilot.
Original strict task-accounting checks are retained and can fail; agent/report
validity is evaluated separately, and must never be substituted for an AsyncFlow
conformance result.

The native store uses Dragon's dictionary directly, with one client per calling
thread and a private key prefix. It does not require RaDEX. The startup smoke test
must run a simulation on each node and read its tensor from the campaign process
before model loading; a local-only test cannot catch isolated memory stores.

The service owner must provide a serialized directory descriptor in
native_tool_context['directory']. It contains the campaign store specification,
Benchmark dictionary and a queue per execution hostname. Node-local simulation
pools are owned and stopped by the experiment launcher, not one pool per agent.
The configured budget is 96 simulation processes per node, shared by populations.
Existing population engines are still initialized but are not used for native
simulation tasks, adding overhead that should be accounted for in measurements.

Tests exercise lookup, real simulation computation into a memory store, analysis,
report receipt, record round-tripping and budget enforcement. Native multi-node
transport and Muse throughput require compute-node experiments. No performance
improvement is claimed by this implementation alone.

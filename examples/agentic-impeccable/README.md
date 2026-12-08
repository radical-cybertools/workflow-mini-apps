# Agentic IMPECCABLE: a two-level steering mini-app

A steering mini-app shaped like IMPECCABLE, with synthetic evidence. It does not validate
IMPECCABLE's science.

IMPECCABLE is a drug-discovery campaign [1]. It runs a funnel: a machine-learned surrogate,
docking, then binding free-energy simulations. Only the most promising compounds go on to the
costlier stages. This mini-app keeps the funnel's shape, its cost ratios and its decisions, and
makes up the evidence from seeds. A run needs no chemistry code, and its evidence is the same
on every machine.

It is an instance of the Planner–Executor motif of AI-HPC applications. A planner reads the
evidence an HPC task returns and commits the next action; an executor runs it. The mini-app
measures how long a choice takes (decision latency), how much longer before the chosen work
starts (realization latency), and how both change when targets share an allocation.

| Path | What it holds |
|---|---|
| `miniapp_impeccable.py` | The command line: `run`, `probe`, `validate`, `analyze`, `plot` |
| `configs/` | `small.yaml` (4 targets, no kernel work, for tests) and `pilot.yaml` (the starting values) |
| `impeccable/run.py`, `driver.py` | One run: the engine, the agents, the warm-up and the targets |
| `impeccable/agents.py`, `commit.py` | The two levels' tools, and where each call is checked and committed |
| `impeccable/chem.py`, `workers.py` | The synthetic evidence, and the task bodies |
| `impeccable/transports.py`, `live.py`, `probe.py` | The planners: fixture, live (vLLM, OpenRouter) and replay; the probe |
| `impeccable/mcp_server.py` | The reference data's MCP server, one tool, `compound_info` |
| `impeccable/validate.py`, `metrics.py`, `measures.py`, `analyze.py`, `plot.py` | The validator, the metrics, the tables and the figures |

## The two levels

Both levels are Flowgentic agents. Their tasks run on the mini-app's AsyncFlow engine.

- **The coordinator.** One agent per target protein. It decides which compounds go to which
  stage, and when a lead is confirmed. Its tools:
  - `screen()`: ML1 on the next batch, a task;
  - `send(agent_id, message)`: an executor job. `agent_id` is the stage (`dock`, `cg` or `fg`)
    and `message` the compound ids, comma-separated;
  - `stop(lead)`: ends the target with a confirmed lead.
- **The executors.** One agent per `send`. It runs one stage on the job's compounds, refines
  them, then reports. Its tools:
  - `dock`, `esmacs_cg`, `ddmd_round` and `esmacs_fg`: tasks, one compound each. An executor
    may call one per compound in one reply, so a job fans out across workers;
  - `compound_info`: reference data over MCP;
  - `report(compounds)`: ends the job. Its numbers come from the recorded results, never from
    the model's text.

Every call is checked and committed before it runs: a line synced to `decisions.jsonl`, then a
`DecisionCommitted` event. A refused call goes back to the model with the reason. Every result
is validated and marked usable (`EvidenceUsable`) before its agent is told. An agent sees only
its own target.

The planner says who answers the agents:
- `fixture`: a rule per level, with no model. It runs on a laptop.
- `live`: models over the OpenAI API, on vLLM servers; the coordinator may use OpenRouter.
- `replay`: the decisions a live run committed (see [How replay works](#how-replay-works)).

The agents, tools, checks and tasks are the same under every planner.

## The funnel and its numbers

Each target has a seed and a virtual library of 100,000 compounds (`c000000`, ...). Each
compound has a hidden true binding free energy ΔG, in kcal/mol; lower binds better. It is drawn
with mean −7.0 and spread 1.2. A lead has ΔG ≤ θ_lead = −10.0, about 0.6% of the library.

Every stage returns an estimate of ΔG with its own error:

| Stage | Tool | One call | Error | Cost | Duration |
|---|---|---|---|---|---|
| ML1, the surrogate | `screen` | a batch of 2,000; returns its top 50 by estimate | σ 1.5 | 1 | 0.5 s |
| S1, docking | `dock` | one compound, exhaustiveness 1 or 4 | σ 1.0 or 0.6 | 0.05 or 0.2 | 0.05 or 0.2 s |
| S3-CG, coarse ESMACS | `esmacs_cg` | one replica set | σ 0.7 per set | 0.5 | 0.5 s |
| S2, DeepDriveMD | `ddmd_round` | one pose refinement round; returns `pose_shift` | noise 0.02 | 4 | 4 s |
| S3-FG, fine ESMACS | `esmacs_fg` | one replica set | σ 0.3 per set, plus the pose bias | 5 | 5 s |

Costs are in budget units. Durations are seconds on a rust node at `work_scale: 1`.

- **The pose bias.** S3-FG on an unrefined pose reads 1.0 kcal/mol too high. Each S2 round
  halves the bias, and reports a `pose_shift` that shrinks the same way. An executor that skips
  S2 underrates leads.
- **Refinement.** Another S3-CG set while the standard error is above 0.35. Another S2 round
  while `pose_shift` is above 0.1. Another S3-FG set while the standard error is above 0.25. A
  borderline compound may be re-docked at exhaustiveness 4.
- **Caps.** Per compound: 1 re-dock, 4 S3-CG sets, 4 S2 rounds, 4 S3-FG sets. Per `send`: 20
  compounds to `dock`, 5 to `cg`, 2 to `fg`.
- **Order.** Only screened compounds are docked. Only docked ones go to `cg`. Only those with
  an S3-CG estimate go to `fg`, which runs S2, then S3-FG.
- **Budget.** 120 units per target. An action that costs more than what is left is not
  allowed. When nothing is allowed, the target ends `budget_exhausted`.
- **The goal.** A confirmed lead: an S3-FG mean ≤ −10.0 with a standard error ≤ 0.25. Only that
  allows `stop`.

**Determinism.** Every random number comes from SplitMix64 on the target's seed, the compound,
the stage and the refinement index, with exact integer arithmetic. Every machine gives the same
bits, so evidence hashes match across nodes, and between a run and its replay.

**Work.** Each task runs a wfMiniAPI kernel (`kernel`, `kernel_size`) for its duration times
`work_scale`: that time divided by `kernel_s_per_rep` repetitions. The kernel never touches the
evidence. `pilot.yaml`'s `kernel_s_per_rep` is a placeholder: time one repetition on your
machine (`impeccable.workers.kernel_once`) and put it in your config. With `kernel: none` or
`work_scale: 0`, tasks do no work (`small.yaml`). ML1's kernel may run on a GPU
(`ml1_device: gpu`, with the `gpu` extra).

**The config** (YAML, `config_version: 2`) holds every value above, the planner's model and
decoding, and the fixture's thresholds. Every key is required, and an unknown key is refused.
`model` is the id the servers serve the model as, such as `Qwen/Qwen3-8B`; a filesystem path
(starting with `/`, `~` or `.`) is refused, so none is recorded. The config's hash is in
`run.json`.

**A target's outcome** is one of `stopped_lead`, `budget_exhausted`, `planner_invalid_output`,
`planner_service_failed`, `executor_failed`, `worker_failed`, `replay_mismatch` and `deadline`;
`interrupted` when the run was stopped from outside.

## Install

Python 3.12, in a clone of this repository. Flowgentic is pinned to a commit of its main branch.

```shell
git clone https://github.com/radical-cybertools/workflow-mini-apps
cd workflow-mini-apps
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[workflow,plot]" \
    "flowgentic[agents] @ git+https://github.com/stride-research/flowgentic@4f21af5e6098f284a9d92df94e683da2eba1da2b"
```

Add the `dragon` extra for the Dragon runtime (`".[workflow,plot,dragon]"`), `test` for the
tests, and `gpu` for ML1 on a GPU. `--otel` needs Flowgentic's `otlp` extra too.

## Commands

From the repository's root:

```shell
# The fixture planner: a laptop, no model, no GPU
python examples/agentic-impeccable/miniapp_impeccable.py run \
    --config examples/agentic-impeccable/configs/small.yaml --planner fixture --run-dir runs/fixture
# Its replay, here with one target at a time
python examples/agentic-impeccable/miniapp_impeccable.py run \
    --replay runs/fixture --admit 1 --run-dir runs/replay
# Judge a run, or a run and its replay
python examples/agentic-impeccable/miniapp_impeccable.py validate runs/fixture runs/replay
# The tables and the report, then the figures
python examples/agentic-impeccable/miniapp_impeccable.py analyze runs/fixture runs/replay --out runs/derived
python examples/agentic-impeccable/miniapp_impeccable.py plot runs/derived
# A live run on vLLM servers
python examples/agentic-impeccable/miniapp_impeccable.py run \
    --config examples/agentic-impeccable/configs/pilot.yaml --planner live \
    --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key --run-dir runs/live
# The same, with OpenRouter as the coordinator: add
#   --coordinator openrouter --coordinator-model MODEL --coordinator-key-file KEYFILE \
#   --coordinator-provider P1,P2
# The models' controlled check
python examples/agentic-impeccable/miniapp_impeccable.py probe \
    --config examples/agentic-impeccable/configs/pilot.yaml \
    --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key --repeats 2 --out runs/probe
```

`--help` on each command lists its options. Some of `run`'s:
- `--targets`, `--seed`, `--admit` (targets admitted at once): instead of the config's;
- `--deadline SECONDS`: after SECONDS from the run's start, the open targets end `deadline`,
  and the run ends. The run's start is the instant `run.json`'s `t_start` records, before the
  run launches its reference server and starts its runtime and engine;
- `--skip-complete`: leave a run directory whose run ended as it is; set an unfinished one
  aside (`<dir>.cut-<n>`) and run afresh;
- `--label`, `--allocation-file`: recorded in `run.json`, for the analysis;
- `--runtime concurrent|dragon`: where the tasks run (see [The Dragon runtime](#the-dragon-runtime));
- `--otel DIR`: Flowgentic's OpenTelemetry spans and metrics, off by default;
- `--delay TOOL:TARGET:SECONDS`: for tests.

**Exit status.** `run`: 0 when the validator passes and the telemetry is complete; 3 when the
telemetry is incomplete; 4 when a check failed; 1 when the run failed; 2 for a command it
refuses; 128 + the signal's number when a signal stopped it. `validate`: 0 for `valid` and
`valid, metric unavailable`, 1 otherwise.

## The live planner

- **The endpoints file** holds one OpenAI-compatible base URL per line, one per vLLM server:
  `http://HOST:PORT/v1`. Blank lines are skipped.
- **The key file** holds one line, the servers' key. Keys are read from their files and written
  nowhere.
- **The servers** need tool calling on; for Qwen3, vLLM's `hermes` tool parser. The config sets
  the model and the decoding: temperature 0, a fixed seed, `max_tokens`, `tool_choice:
  required`, thinking off.
- **`max_tokens` is 2048,** room for the largest legal reply: an executor's 20 dock calls, about
  800 of Qwen3's tokens. A reply cut off before its last tool call has none and is invalid. The
  model stops at its last tool call, so the room costs nothing.
- **Every reply** goes to `model/replies.jsonl`, as the server gave it. Each call's model,
  tokens, wait and service time are in its `ModelCall` event.
- **run.json's `versions.model`** says what served the models. Per level: each server's models
  (`GET /v1/models`: id, root, revision) and vLLM's version; on OpenRouter, the model and the
  pinned providers. It records no filesystem path: a path becomes its Hugging Face snapshot
  hash, or its last component.

**The probe** sends each level's model two observations that differ only in the evidence. The
coordinator's: a lead confirmed or not yet. An executor's: a standard error above or below the
refinement threshold. Each goes `--repeats` times to each endpoint. The probe writes every
reply to `DIR/probe.json`, with the choice it makes and whether the choice changed with the
evidence; no key or URL. Its exit status is 0 when every call got a reply, 1 otherwise, and 2
when it refuses.

**OpenRouter as the coordinator.** `--coordinator openrouter` sends the coordinator's calls to
OpenRouter, with its own key file, the model, and the providers pinned in order with no
fallback. The executors stay on the local servers. Prompts carry only synthetic data: the
mini-app's made-up compounds and values. Each reply's cost and provider are recorded. Its
latency includes the internet and the provider's queue, measured on the run's own clock.

## The reference data server

Every run starts the reference data's MCP server (`impeccable/mcp_server.py`), one process,
whatever the planner. The run launches it first and waits for it before the warm-up. So it is
up before `RunStarted`, and no lookup pays its start-up. Its output goes to `mcp-server.log`. It
stops at the run's end.

Only a live executor calls `compound_info`. It costs no budget and does not change the evidence.
A fixture or replay run starts the same server, but makes no lookups: a lookup is not a
committed decision, so a replay has none to repeat. `analyze` counts each run's lookups
(`runs.csv`'s `lookups`, and `report.md`).

## The Dragon runtime

`--runtime` says where the tasks run:
- `concurrent`, the default: threads of the run's process, a pool of the config's `workers`;
- `dragon`: RHAPSODY's `DragonNativeExecutionBackend`, with `workers_per_node` set to the
  config's `workers`. The run is launched under Dragon. `run.json` records the runtime and
  Dragon's version.

```shell
dragon python examples/agentic-impeccable/miniapp_impeccable.py run --config CONFIG \
    --planner live --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key \
    --runtime dragon --deadline SECONDS --run-dir RUN
```

In a Slurm job, give Dragon the site's transport and network, as for the other examples
(`dragon -w slurm -t tcp --network-prefix ...`).

- **What workers import.** Each task body runs in a worker process. RHAPSODY sends it with
  cloudpickle, and the body, `impeccable.workers.run_tool`, goes by name. So the workers import
  the `impeccable` package. The script puts the example's folder first on `PYTHONPATH` when it
  starts, keeping any entries already there, and the workers inherit it: the launcher need not
  set it. Without it, every task would fail with
  `ModuleNotFoundError: No module named 'impeccable'`. The workers also need wfMiniAPI, numpy,
  Flowgentic and cloudpickle, from the run's environment.
- **Clocks.** A task dates its start and its result on its worker's clock. On the run's node,
  that is the run's own clock domain. On another node it is not, and intervals across clock
  domains are unavailable. Run on one node for the decision intervals.
- **Signals.** The run handles SIGINT, SIGTERM and SIGHUP itself, also after the backend starts.
  A run stopped by one is not marked ended.
- **Ending in time.** At the deadline the run cuts its targets and shuts the backend down. Busy
  workers are killed at once and idle ones stopped: usually seconds. Each step of RHAPSODY's
  shutdown has its own deadline, so it ends in about 200 s at worst, every step at its
  deadline (RHAPSODY 0.8). An outer time limit must leave at least that much between
  `--deadline` and its own signal. An interrupt to the `dragon` launcher tears the runtime down
  and kills the run, which then has no `ended`; `--skip-complete` sets it aside next time.

## What a run writes

| Path | Contents |
|---|---|
| `run.json` | The manifest: run and pair ids, mode, planners, config hash, seeds, versions, runtime, allocation; `ended` and the outcomes once it ended |
| `config.yaml` | The effective config, whose hash is `run.json`'s `config_hash` |
| `decisions.jsonl` | One record per committed decision, in commit order |
| `results/<id>.json` | Each task's input and output, and each job's report, by logical id |
| `telemetry/` | The engine's checkpoint: RHAPSODY's, AsyncFlow's and the `impeccable.*` events, and `MiniApp`'s report |
| `model/replies.jsonl` | Every model reply, one line per attempt, warm-up included |
| `warmup.json` | The warm-up: the reference server's start-up, one task per tool, one call per fleet |
| `mcp-server.log` | The reference data server's output |

Logical ids are the same in a run and its replay. Target `T2` has coordinator decisions `T2/d0`,
`T2/d1`, ...; a `screen`'s task is `T2/d4/ml1`; a `send`'s job is `T2/d5`, with executor
decisions `T2/d5/r1.0`, ... (reply 1, call 0), each with one task, `T2/d5/r1.0/task`, and the
job's report `T2/d5/report`.

## Events and metrics

The events are RHAPSODY telemetry events named `impeccable.<Name>`, with the schema
`impeccable/1`, in the run's checkpoint. Each carries the run, target, level, agent,
`t_mono_ns`, `clock_domain` (the host and its boot), host and pid. Where they apply, it also
carries the decision, the task, the evidence ids, the hashes, the model and the tokens.

| Event | When |
|---|---|
| `RunStarted`, `TargetStarted` | The run's start, after the warm-up; each coordinator's start |
| `ModelCall` | Each model call: the reply, model, wait and service time, tokens |
| `DecisionRejected` | A call refused, with why |
| `DecisionCommitted` | A call committed, before it is submitted or sent |
| `ExecutorStarted` | An executor job's agent starts |
| `WorkerStarted` | A task's first instruction, in its worker |
| `ResultReady` | A task's output built; an executor job's report |
| `TaskDone`, `TaskFailed` | A task or job ends, per attempt |
| `EvidenceUsable` | A result validated, before its agent is told |
| `TargetEnded`, `RunEnded` | A target's outcome; the run's last event |

`analyze RUN... --out DERIVED` validates each run again, and writes `decisions.csv`,
`runs.csv`, `pairs.csv`, `metrics.csv` and `report.md`. Only the runs and pairs that pass enter
the numbers; the report says why the others are out. The metric IDs, at both levels where they
apply:

| ID | Here | Unit |
|---|---|---|
| ED6 | Delivery: `ResultReady` to `EvidenceUsable` (a task's result to its agent; a report to the coordinator) | s |
| EDec1 | Decision: the last required `EvidenceUsable` to `DecisionCommitted`. An executor's wait for its reply's slowest task is apart, as the barrier wait. An opening decision (a target's first, an executor's first reply) has no evidence to wait for: it counts as unavailable and is left out of the distribution | s |
| EDec2 | Realization: `DecisionCommitted` to `WorkerStarted` (a task) or `ExecutorStarted` (a `send`). A `send` to its job's first task is apart | s |
| EC4 | Ready-task wait: the run's admission of a task to its `WorkerStarted`, wall clock, for a worker on the run's node | s |
| EW1 | Elapsed time: the first task's start to the last task's end. `EW1_run`, `RunStarted` to the last `TargetEnded`, is beside it | s |
| ER3 | Allocated resource time: the allocation's CPUs and GPUs times the run's window, a shared reservation counted once. The window is `run.json`'s `t_start` to `ended`: from the run's start, the instant `--deadline` counts from, so the runtime's start-up (Dragon's worker pool) is inside it | core-hours, accelerator-hours |
| A2 | Time to target: `RunStarted` to a target's accepted `stop` | s |
| A8 | Iterations to target: the coordinator decisions through that `stop`. Its tasks, `A8_tasks`, are beside it | iterations |

IMPECCABLE's own measures are there too: compounds per second through each stage, confirmed
leads per hour, and targets per second. `plot DERIVED` draws a timeline per target and a
comparison across settings, each figure beside a CSV of the values it draws.

## The validator

`validate RUN` judges a run; `validate RUN REPLAY` also the pair. It prints one JSON object,
`{"outcome": ..., "reasons": [...]}`. The outcomes, by precedence:

- `incomplete`: a file, `run.json`'s `ended`, or an event a complete run must have is missing;
- `invalid`: a rule is broken. For example: a task or job does not link to exactly one
  committed decision of its own target and agent; its evidence was not usable before the
  commitment; a hash does not match; an eligibility rule or a cap was broken; `stop` came
  without a confirmed lead; a report was not built from its results; a target has no outcome.
  For a pair: other decisions, tasks, hashes or outcomes;
- `valid, metric unavailable`: a metric's inputs are missing or on different clock domains;
- `valid`.

A run passes at `valid` or `valid, metric unavailable`. `run` itself runs the validator, as
`MiniApp`'s check.

## How replay works

`run --replay RUN` runs an ended run again, with its recorded config and seed. Each agent gets
the tool calls the run committed for that agent and model call. First the replay checks that the
evidence ids and hashes in the new observation match the recorded ones. There is no inference
and no sleep. The calls are committed and run as in any run, on the same engine and services.
A `compound_info` lookup is not a committed call, so the replay makes none (see [Limits](#limits)).
Any difference ends the target `replay_mismatch`.

`--admit` may differ, so a replay can run the targets one at a time or all together. The
replay's `run.json` names its run (`replay_of`) and shares its `pair_id`. `pairs.csv` gives live
minus replay, in elapsed time and resource time.

## Tests

```shell
pip install -e ".[workflow,test,plot]" \
    "flowgentic[agents] @ git+https://github.com/stride-research/flowgentic@4f21af5e6098f284a9d92df94e683da2eba1da2b"
pytest -q tests/unit/test_impeccable_*.py tests/integration/test_agentic_impeccable.py \
    tests/integration/test_impeccable_boundaries.py
```

Without Flowgentic, the tests that need it skip. CI runs them all in the job
`agentic-impeccable`.

## Limits

- The evidence is synthetic. The numbers describe the runtime, not IMPECCABLE's science; none is
  a scientific result.
- A replay reproduces decisions, not model latency: it has no inference.
- A replay makes no reference lookups. So live minus replay (`pairs.csv`), and a live run's
  EDec1, include the live run's `compound_info` round trips and the model turns they add.
- EW1 in a run cut by its own deadline leaves out the tasks cut while running: the trace records
  no start for them. EW1 can then be shorter than the time the workers were busy.
- Intervals across clock domains are unavailable: tasks on another node, and OpenRouter's own
  timings.
- An OpenRouter coordinator reserves nothing. Only the local servers are the same in a run and
  its replay.
- A run stopped from outside is not resumed. `--skip-complete` sets it aside and runs afresh.

## References

1. A. Al Saadi et al., "IMPECCABLE: Integrated Modeling PipelinE for COVID Cure by Assessing
   Better LEads", Proceedings of the 50th International Conference on Parallel Processing
   (ICPP 2021).

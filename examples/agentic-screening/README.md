# Agentic screening: a mini-app of agents and many engines

A synthetic materials-screening campaign. One agent per candidate material. It:
- looks the material up, an MCP tool;
- runs simulations, each an AsyncFlow task;
- analyzes each result;
- reports the best synthesis conditions it found.

The physics is seeded, so every candidate's best is known and the run verifies itself.

For the explicit native-tool alternative, see
[agentic-screening-native](../agentic-screening-native/README.md). It shares this
workload and verification but bypasses MCP and AsyncFlow simulation-task dispatch.
This entrypoint retains the original behavior by default.

The agents run in populations. Each population is a node of the mini-app's AsyncFlow graph, with
an AsyncFlow engine of its own for its simulations. The run's `MiniApp` assembles and verifies the
whole run:
- each population's engine is a part of the run;
- the agents' OpenTelemetry export and the application's rows are components with verifiers;
- checks run across them.

So this example uses `MiniApp` for runs of many engines and components.

| Path | What it holds |
|---|---|
| `miniapp_screening.py` | The mini-app: the engine, its telemetry, `MiniApp`, the workflow and the script's shutdown |
| `screening/benchmark.py` | The benchmark's knobs (`Benchmark`): agents, simulations per agent, their duration, lookups, suspension, the seed |
| `screening/physics.py`, `prompts.py`, `verify.py` | The seeded workload: candidates and their best, the agent's instructions, the verification and ranking |
| `screening/sim.py`, `tools.py` | The simulation a task runs, its arguments, and the budget of simulations per agent |
| `screening/mcp_server.py` | The reference-data MCP server, one tool, `lookup_reference` |
| `screening/stub.py` | A model for runs without GPUs: it plays the workflow, so a run's per-agent results are known |
| `screening/agent.py` | The agent definition the AUTONMI framework runs |
| `screening/calls.py` | The check of the model calls, on the local side and the remote |
| `jobs/` | The scale ladder: the campaign at 1,000 to 300,000 agents, as a chain of Slurm jobs ([jobs/README.md](jobs/README.md)) |

The physics, the prompts, the benchmark, the verification and the check of the model calls need nothing outside the package.

## What it needs

- **The AUTONMI framework.** It runs populations of agents as nodes of an AsyncFlow graph, on Flowgentic's agent loop. It is open source ([radical-collaboration/autonmi](https://github.com/radical-collaboration/autonmi)) and on PyPI as `autonmi-py`. It brings Flowgentic, AsyncFlow, RHAPSODY, wfMiniAPI and the OpenTelemetry SDK.
- **This repository's `wfMiniAPI`,** with `MiniApp` for runs of many engines and components.
- **Under Dragon:** Dragon and RaDEX, as RHAPSODY's native backend uses them.

Without the framework, this repository's tests skip this example, apart from the benchmark's own test, the check of the pinned release, and the contract check, which reads its source.

**Install.** This example is tested on AUTONMI 0.1.1. Install it from PyPI, with Python 3.12, in a clone of this repository, which holds the example. With [uv](https://docs.astral.sh/uv/):

```shell
git clone https://github.com/radical-cybertools/workflow-mini-apps
cd workflow-mini-apps
uv venv --python 3.12 && source .venv/bin/activate
uv pip install autonmi-py==0.1.1 -e '.[workflow]'
```

`autonmi-py` would bring wfMiniAPI from PyPI; `-e .` installs this clone's instead, so that the example and the library come from the same commit. AUTONMI 0.1.1 needs RHAPSODY 0.8, AsyncFlow 0.8, Flowgentic 0.7 and wfMiniAPI 0.3, and this repository's `workflow` extra accepts them all. Across nodes under Dragon, the populations also need RHAPSODY's native backend with `hosts=`, which RHAPSODY 0.8 has.

**From a clone of AUTONMI,** to work on the framework: release 0.1.1 is commit `56da705c31ab38d401168cd0a7a898ae077f6254`, its tag `v0.1.1`. Its `requirements.txt` pins the versions AUTONMI is tested with, all from PyPI. From the directory that holds both clones:

```shell
git clone https://github.com/radical-collaboration/autonmi
git -C autonmi checkout 56da705c31ab38d401168cd0a7a898ae077f6254
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r autonmi/requirements.txt pytest
uv pip install -e autonmi -e 'workflow-mini-apps[workflow]'
```

The first install takes AUTONMI's pins (RHAPSODY 0.8.0, AsyncFlow 0.8.0, Flowgentic 0.7.1, wfMiniAPI 0.3.0); the second installs both clones over them and keeps the rest. These pins satisfy this repository's `workflow` extra, so neither install needs `--no-deps`.

**The pin.** `AUTONMI_VERSION` and `AUTONMI_COMMIT` in `screening/pin.py` are the release and its commit, and a test keeps them and this section equal. A run checks the AUTONMI it imports and records it in `<run-dir>/autonmi.json`:
- a release installed from PyPI is known by its version, and matches when it is 0.1.1;
- a clone is known by its commit: from git for an editable clone, from a `.git-commit` file at the root of a copy made without git (`git archive <commit> | tar -x -C DIR; echo <commit> > DIR/.git-commit`), or from the installer's record for a package installed from git.

Another release, another commit, an unknown commit (an install from a directory) or changed files under the package print a warning on stderr, and the run goes on.

## Running it

Locally, with the stub model: threads and a thread pool, no Dragon, no GPU.

```shell
python examples/agentic-screening/miniapp_screening.py --agents 200 --populations 2 \
    --sim-median 0.05 --no-burn
```

Under Dragon, with a model job's vLLM servers. The job writes `endpoints` (one base URL per server) and `api-key`.

```shell
python -m dragon -s examples/agentic-screening/miniapp_screening.py --runtime dragon \
    --populations 2 --workers 52 --model openai \
    --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key
```

The script puts `screening/` first on `PYTHONPATH`, so that the processes the run starts import it too: the MCP servers and, under Dragon, the populations and their workers.

`--help` lists every knob with its default, in groups:
- **the campaign:** `--agents`, `--seed`, `--populations`, `--runtime`, `--remote` (the remote side, below), `--timeout`;
- **what the agents do:**
  - simulation length (`--sim-median`, `--sim-sigma`, `--sim-distribution`, `--sim-range`);
  - the cost spread (`--sim-cost-sigma`), simulations per agent (`--sims-per-agent`, `--max-sims`), burn or sleep (`--no-burn`), a compute kernel (`--sim-kernel`, `--sim-kernel-size`, `--sim-kernel-device`);
  - simulation output (`--sim-out-elems`), reference lookups (`--lookup-calls`), MCP latency (`--mcp-latency-ms`);
  - planning calls (`--plan-calls`), long tool results (`--tool-result-tokens`), the report's receipt (`--report-receipt`), suspension (`--suspend-fraction`, `--no-suspend`);
  - the thinking knobs (`--think-budget`, `--think-policy`, `--think-budget-max`, `--think-gain`, `--think-gain-on`);
- **the model:** `--model`, the stub's `--stub-latency`, `--stub-replicas`, `--stub-kv-tokens`, `--stub-decode-rate`, `--stub-think-median` and `--stub-think-sigma`, the servers' `--endpoints-file`, `--model-name`, `--max-tokens` and `--tokenizer`;
- **admission:** the request cap (`--cap`), the token cap (`--cap-tokens`, `--reply-reserve`), `--admission`;
- **the system's processes:** `--workers`, the staggered start (`--start-batch`, `--start-interval`), `--mcp-servers`, `--toolservices`, `--mcp-clients`, `--mcp-per-client`, and RaDEX's `--managers` and `--manager-gib`;
- **telemetry:** `--span-ratio` (1 keeps every span), `--metrics-interval`.

**The reasoning knob.** A decision call follows a reference lookup or an analysis (with planning calls, after its N-th note), and chooses the next simulation or the report.
- **The budget.** With `--think-budget` B, each decision call may think for B tokens; with `--think-policy proportional`, for B times the candidate's cost scale, clipped at `--think-budget-max`. The other calls keep thinking off.
- **The gain.** With `--think-gain` above 0, the analysis of a simulation points closer to the optimum the more its decision call thought, so the agent needs fewer simulations. `--think-gain-on used` counts the thinking tokens used, when fewer than the budget; `asked` counts the budget.
- **With the stub,** a decision call thinks for min(budget, a seeded natural length): median `--stub-think-median`, shape `--stub-think-sigma`, at `--stub-decode-rate` tokens per second.
- **With vLLM,** a decision call turns the model's thinking on (Qwen3's `enable_thinking`) and sends `thinking_token_budget`, with room for it in `max_tokens`. The servers need a reasoning parser and a thinking budget enabled. vLLM's chat API doesn't count thinking tokens apart, so they are counted from the reasoning text the parser splits out: with the model's tokenizer when `--tokenizer` gives it, otherwise as the reasoning's share of the reply's characters, times its completion tokens.
- **The nudge.** A model sometimes answers in text where it should call `report`, more often when its thinking was cut at a small budget. Such an agent is told once to report, as the benchmark's agents are; the row counts its `nudges`, and the check of the model calls counts each nudge as one call more than the script's.
- **A wrong key.** A model sometimes passes `analyze` a key that `simulate` did not return. It gets back the keys it may use and calls again; the row lists its `wrong_keys`, and the check of the model calls counts each reply that had one (`wrong_key_calls`) as one call more than the script's.

**The report's receipt.** By default the workflow's last step asks the agent to reply with the word DONE once `report` returns. With `--report-receipt`, `report` also returns a receipt, six hex digits seeded by the run's seed, the agent and the values it reported (`{"saved": "report/mat-000003", "receipt": "R-3f9a1c"}`), and the last step asks the agent to reply with that receipt and nothing else. It is meant for agent loops that answer as soon as they have the data their answer needs, as Dragon's agents do. There it worked through the nudge, not in the first turn: on Dragon's agents no agent called `report` in its first turn, and some first answers made up a receipt of their own. After the nudge nearly all agents whose first turn did not fail called `report` and quoted the receipt it returned (see [On the remote side](#on-the-remote-side)).
- **The calls and the checks are the same:** `report`, then the answer. No row keeps the answer, so no check reads it.
- **Off, the prompt is the one earlier results used,** word for word.
- **Give the flag to every run you compare,** local or remote, so that they run the same prompt.

**A compute kernel in each simulation.** By default a simulation spins a CPU core for its drawn duration. With `--sim-kernel`, it runs one of wfMiniAPI's compute kernels instead, over and over for the same duration (at least once):
- **The kernels:** `matMulSimple2D` (size × size float32 matrices), `axpy`, `axpy_fast` and `generateRandomNumber` (size values).
- **The size:** `--sim-kernel-size`, 256 by default.
- **The device:** `--sim-kernel-device` is `cpu` (NumPy) or `gpu` (CuPy, the `gpu` extra).

The benchmark still sets how long each simulation takes, so the agents, the checks and the results are the same as without the kernel. The kernel gives the simulation a real footprint: floating-point work, memory traffic, NumPy's threads, or a GPU. Each agent's row counts its simulations' kernel calls (`kernel_calls`). For example:

```bash
python examples/agentic-screening/miniapp_screening.py --agents 30 --sim-median 1 \
    --sim-kernel matMulSimple2D --sim-kernel-size 512
```

**A simulation's duration is its cost, not a deadline.** A simulation runs at least as long as the benchmark draws, and a kernel call that ends after it overruns it. Each simulation's result gives the seconds asked (`seconds`) and taken (`seconds_taken`), and each agent's row lists them (`sim_seconds`). The run counts the overruns and gives the largest, but does not fail on them: its results would then depend on the machine's speed.

**Not in this example yet: cache-first admission.** `--admission` accepts only `fcfs`, and says so otherwise.

## Across nodes

A campaign across nodes runs under one Dragon runtime that spans the job's nodes. Give the job its
nodes, one task each (`sbatch -N 2 --ntasks-per-node=1 ...`), and Dragon the site's transport and the
network the nodes reach each other on:

```shell
dragon -w slurm -t tcp --network-prefix '<regex of the nodes' interfaces>' \
    examples/agentic-screening/miniapp_screening.py --runtime dragon \
    --agents 10000 --populations 4 --workers 44 --model openai \
    --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key
```

- The populations are placed on the nodes in contiguous blocks, the mini-app's node first. Each runs
  its simulations on `--workers` workers of its own node, so give each population its share of the
  node's CPUs. This needs RHAPSODY's native backend with `hosts=`.
- RaDEX's dictionary has `--managers` managers on every node.
- The MCP servers and the tool services stay on the mini-app's node.
- The summary records the nodes: `nodes`, and each population's `node`.

`jobs/scale` submits such campaigns at fixed sizes, from 1,000 agents on one CPU node to 300,000 on
30, with the model servers in a GPU job of their own and a report at the end: see
[jobs/README.md](jobs/README.md).

## Recipes

Each recipe loads one resource more than the others. The command lines run as they are; add `--agents`, `--populations` and `--workers` for the size you want.

- **CPU-heavy, the default setting.** Simulations of 10 s median, each spinning a core, two or three per agent; one lookup, and `lookups + 2 × simulations + 2` model calls per agent. The run is simulation-bound: cores set the time.

  ```shell
  python examples/agentic-screening/miniapp_screening.py --agents 1000 --populations 2 --workers 52
  ```

- **GPU-heavy.** Planning calls and long tool results, with short simulations: more model calls per agent, and long contexts that load the GPUs' prefill and KV cache. With vLLM servers:

  ```shell
  python examples/agentic-screening/miniapp_screening.py --model openai \
      --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key \
      --plan-calls 2 --tool-result-tokens 2000 --sim-median 1
  ```

  The recipe can add a thinking budget (`--think-budget 256`), and cache-first admission (`--admission cache`), which is not in this example yet.

- **Model-traffic-heavy.** Planning calls without long results, more lookups and short simulations: many short requests, so the request cap (`--cap`) binds before the token cap, and the agents' own CPU per call starts to count.

  ```shell
  python examples/agentic-screening/miniapp_screening.py --model openai \
      --endpoints-file FLEET/endpoints --api-key-file FLEET/api-key \
      --plan-calls 4 --lookup-calls 3 --sim-median 1
  ```

- **The reasoning trade-off.** A thinking budget B on every decision call, a gain that cuts simulations for the tokens spent, and a cost spread across the candidates, with the budget proportional to each candidate's cost; sweep B against `--sim-median`. More thinking costs model work and cuts simulations: the best B depends on how long the simulations are.

  ```shell
  python examples/agentic-screening/miniapp_screening.py --think-budget 256 --think-gain 1 \
      --sim-cost-sigma 0.5 --think-policy proportional
  ```

- **No GPUs.** The stub model keeps the workflow's shape on CPUs only: its latency per call, replicas per population and a prefix cache.

  ```shell
  python examples/agentic-screening/miniapp_screening.py --model stub --stub-latency 0.05 \
      --stub-replicas 2 --stub-kv-tokens 200000
  ```

  With a thinking budget, `--stub-decode-rate`, `--stub-think-median` and `--stub-think-sigma` shape the stub's thinking.

With the stub, every recipe's per-agent results are those of the benchmark's original LangGraph agents with the same knobs.

## What it writes

The run directory holds:

| Path | Contents |
|---|---|
| `launcher/` | The mini-app's checkpoint and `MiniApp`'s report |
| `populations/` | Each population's checkpoint and stats |
| `app/` | The per-agent rows, the checks and the ranking |
| `otel/` | The agents' OpenTelemetry export |
| `services/` | The MCP servers' and tool services' records |
| `vllm/` | With `--model openai`: the servers' counters over the run |
| `summary.json` | The run's figures |
| `autonmi.json` | The AUTONMI release or commit the run imported, where it was read, and whether it is the pinned one |

The run's checks:
- every agent verifies;
- the model calls are as the workflow scripts them;
- the simulations' results go to the store and back;
- each simulation ran its seconds: none ended more than 10 ms early; its detail counts the simulations that overran by more than that, and gives the largest overrun;
- each population's tasks equal its agents' simulations;
- the fleet's calls equal the rows';
- with `--model openai`, the tokens equal the servers' own counters.

The script exits 0 when every check passes and the telemetry is complete. Its last line is the command that verifies the run again from its files: `python -m wfMiniAPI.verify RUN`, where `RUN` is the run directory. It exits 0, 3 (incomplete telemetry) or 4 (a check failed) as the run did, and 5 when it finds no run there.

With the stub model, its per-agent results are identical to those of the benchmark's original LangGraph agents, agent for agent.

On the remote side the check of the model calls reads AUTONMI's turn counts, and the run compares no fleet's calls or servers' tokens: see [On the remote side](#on-the-remote-side).

## On the remote side

AUTONMI's remote-side agents (`PopulationConfig.remote`, experimental) run each agent on an engine, such as Dragon's agents, which holds its conversation and makes its model calls. The screening's tools reach the engine over AUTONMI's tool bridge. No AUTONMI release has them yet: they need AUTONMI with [radical-collaboration/autonmi#59](https://github.com/radical-collaboration/autonmi/pull/59) (remote-side agents) and [#60](https://github.com/radical-collaboration/autonmi/pull/60) (tools, which the screening's agents use), and [#61](https://github.com/radical-collaboration/autonmi/pull/61) for Dragon's engine. Release 0.1.1, which this example pins, runs only the local side, as before.

No fleet makes the model calls there, so the screening's listener on the fleet (`on_call`) hears none, and the thinking budget (`model_kwargs`) does not reach the model. The check of the model calls (`model_calls_as_scripted`, in `screening/calls.py`) reads what AUTONMI adds to each remote-side agent's row instead:

| Field | What the check does with it |
|---|---|
| `model_calls` | the engine's model calls, summed over the agent's turns: compared with the script's, as on the local side |
| `turns_failed` | must be 0 in every row: a failed turn's calls are not the script's |
| `usage_partial` | must be 0 in every row: a turn whose usage is missing or partial leaves calls uncounted |
| `turns`, `prompt_tokens`, `output_tokens`, `cached_prompt_tokens`, `session_ended`, `pipeline` | summed or counted in the check's detail |

A row without one of these fails the check, and so does a row where a count (`model_calls`, `turns`, `turns_failed`, the token counts or `usage_partial`) is not a whole number, 0 or more (None included). The detail counts the rows under `missing` or `not_whole_numbers`, by field. The other differences:

- **Which side.** The check reads the remote side when the rows carry AUTONMI's remote-side fields, which AUTONMI adds exactly when the population config sets `remote`. No flag is needed. `Screening(..., remote=True)` or `remote=False` sets the side whatever the rows carry.
- **Each agent.** The check compares each agent's calls with its own script, so one agent's slack cannot hide another's calls off the script. Its detail gives the campaign's totals and names up to ten agents for each reason it fails (`calls off the script`, `a turn failed`, `usage missing or partial`, `fields missing`, `fields not whole numbers`).
- **Wrong keys.** Nothing on the remote side says which reply carried a wrong key, and an engine's reply may carry several tool calls. So an agent with k wrong keys may make 1 to k calls more than its script; an agent with none must make exactly its script's calls. The detail gives the campaign's range, the sum of the agents' own: `scripted_least` to `scripted_most`. On the local side, where the listener knows which reply carried a wrong key, it gives one number, `scripted`, which the calls must equal.
- **One tool call per reply.** On both sides the check counts a model call for each of the script's tool calls and for each reply with a wrong key, as the stub model makes them. A model that puts two of the script's tool calls in one reply, or a wrong key beside one of them, makes fewer calls than that, and the check fails, naming the agent.
- **Thinking.** The engine reports no thinking tokens. A remote-side run that asks for a thinking budget (`--think-budget`) fails `thinking_budget_reaches_the_model`, as the budget never reaches the model. `RemoteAgents` passes no chat-template arguments to the engine, so a run cannot turn thinking on or off either. On Dragon's agents this leaves no room for thinking: Dragon's agent loop asks the model for a JSON reply through structured output. That loop also puts its own system prompt before the screening's, so a model may follow the workflow there differently from the local side, for example answering in text instead of calling `report` (the receipt, below). The check then names the agents whose calls leave their script.
- **The report's receipt.** Give `--report-receipt` on Dragon's agents. Dragon's agent loop asks the model for a JSON reply that is either a tool request or the final answer, and tells it to give the final answer once it has all the data the answer needs. Without the receipt, `report` returns only where it saved the report, which the answer DONE does not need. So once `analyze` converges the model answers in text and skips `report`, where on the local side the same model follows the script. With the receipt, the answer needs what only `report` returns. AUTONMI's toy example passes on Dragon's agents for the same reason: its `report` returns the total that its answer must give. The receipt works through the nudge, not in the first turn: the agents still answer their first turn without calling `report`, some with a receipt of their own making, and after the nudge most call `report` and quote the receipt it returned. `--remote` without `--report-receipt` warns. The runs' figures are in [#68](https://github.com/radical-cybertools/workflow-mini-apps/issues/68#issuecomment-7474145000).
- **A tool request cut off (Dragon 0.15).** Dragon's agent loop repairs a final answer whose JSON is cut off before its last closing brace, but not a tool request: such a reply fails its agent's turn. Such replies have run to the token limit (`max_tokens`). The checks stay strict: the failed turn counts in `turns_failed`, and the check of the model calls fails and names the agent (`a turn failed`).
- **The rows.** Where the listener heard none of an agent's replies but the agent called `simulate`, `analyze`, `note` or `report`, its row has None for what only the listener counts: `wrong_key_calls`, `thinking_tokens` and `think_calls`. On the local side the rows are as before.

**Explicit starting inputs.** Every task repeats the actual candidate ID and target property
in `MATERIAL_ID` and `TARGET_PROPERTY` fields and states that the ID is already supplied.
Lookup-based tasks request the first lookup with that exact ID; no-lookup tasks retain their
starting conditions and request a simulation. This addresses models asking for an identifier
that was already in the task. The prompt is the same for every engine, with no engine-specific
tool names or reply format. These are application prompt changes, not changes to AUTONMI or
the runtime. They do not supply simulation results or a report receipt, and all verification
checks remain in force.

**Run it.** `--remote FILE` runs the agents remote-side. FILE is a JSON object of AUTONMI's `RemoteAgents` fields (`autonmi.remote`, as in AUTONMI's `docs/concepts/remote-agents.md`): `pipelines` is a list of `Pipeline` fields, and `pipeline` a name, or a list of names, one per population. For Dragon's engine on one node with Qwen3-8B on one GPU:

```json
{
  "engine": "dragon",
  "pipelines": [
    {"name": "qwen", "model": {"model_name": "Qwen/Qwen3-8B", "max_tokens": 2048}, "hardware": {"num_gpus": 1}}
  ],
  "pipeline": "qwen",
  "batch": {"num_nodes": 1},
  "turn_timeout_s": 600
}
```

```shell
python -m dragon -s examples/agentic-screening/miniapp_screening.py --agents 16 --remote remote.json \
    --report-receipt
```

The runtime stays `local`: AUTONMI runs remote-side populations in the campaign's process, and the Dragon launcher runs the script. A model that needs a Hugging Face token reads it from `HF_TOKEN`, never from the file. The engine makes the model calls, so `--remote` refuses `--model openai`, and `--think-budget`, which would not reach the model; the fleet's and the stub's knobs (`--stub-*`, `--cap-*`, `--reply-reserve`) do nothing, and no agent suspends, as a turn in an engine runs to its end. Without `--report-receipt` it warns (the receipt, above). The script checks the file as it parses its flags, with AUTONMI's own check of what the engine needs (`autonmi.remote.require`), so a wrong field, an engine it cannot load, a missing Dragon or a `pipeline` list whose length is not `--populations` fails before anything starts. With `--remote` the run reads the remote side whatever the rows carry (`Screening(remote=True)`), so a row without AUTONMI's fields fails the check rather than passing as a local run's. Another script runs the screening remote-side by giving the campaign a `PopulationConfig(remote=RemoteAgents(...))`.

The tests run the screening remote-side on an engine that plays the stub model over the tool bridge (`tests/integration/screening_engine.py`). They need AUTONMI's remote side, installed with AUTONMI's `requirements-remote.txt`; without it they skip.

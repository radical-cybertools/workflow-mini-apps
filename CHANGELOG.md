# Changelog

## Unreleased

### Added

- **`examples/ddsim`: DeepDriveSim's AI-steered simulation mini-app** (`workflows/miniapps_workflow`
  at `9ff5c82`), in the shape of the other examples: `miniapp_ddsim.py` with
  `run_miniapp`/`miniapp_workflow` and `MiniApp`, scope `ddsim`, a `config.yaml` that keeps
  DeepDriveSim's key names in sections, and the task scripts in `tasks/`. `Replica` holds
  DeepDriveSim's `DDSimManager` and `MiniAppsWorkflow` logic; `--backend` picks Dragon or the
  Concurrent backend (default `$DDSIM_BACKEND`, else Concurrent). On the harness's tiny config
  it runs the same tasks and kernel calls as DeepDriveSim `9ff5c82`.
- **`examples/ddsim`: fixes and guards over DeepDriveSim's workflow.** Selection no longer
  reads and overwrites simulation `<iteration>`'s output (a run crashed when that simulation
  had been killed by prediction): it reads the trained model and writes to
  `model_output/select/`; prediction reads the trained model too; training reads the
  checkpoint of a simulation that has completed. Failed training, selection and prediction
  tasks are re-run up to `max_retries` times, then stop the run (`SteeringTaskError`) and every
  campaign; a campaign whose simulations all failed ends without training. Re-queuing is
  immediate, `free_resources_for_train` does nothing on Dragon, the config is checked before
  the run (unknown keys, ranges, an `outputs.dir` that would delete the user's files), and
  only the campaign directories are deleted at the end. `ruff check` in CI covers
  `examples/ddsim`.
- **Equivalence harness: steered examples.** `ddsim_example` is compared as multisets, like
  the DeepDriveSim case, in dry and real mode; its goldens are captured from this tree, as it
  has no baseline (`run_equiv.py capture` does so for a steered example; `pair` skips it). The
  static check covers its script, config and task scripts. Summaries replace this tree's path
  with `<TREE>`.
- **`tests/integration/test_ddsim_example.py`**: the campaign logic (commands, task
  descriptions, the training trigger, retries, re-queues, prediction kills, seeding, a whole
  campaign), with a stand-in engine; ported from DeepDriveSim's unit tests; plus the guards
  above, and the task scripts run on real files.

### Changed

- **README and docs:** the DeepDriveSim mini-app is listed as `examples/ddsim`, no longer only
  as living in DeepDriveSim.

## 0.3.1 (2026-12-01)

### Changed

- **Breaking: `python -m wfMiniAPI.verify` exits 5 when it has no run to verify.** That covers
  no manifest in the directory or up to three levels below it, an unknown `--session`, and
  several runs with no `--session`. It prints the reason on stderr and no report. Before, these
  exited 3 ("telemetry incomplete"), with a report. A script that reads exit 3 as "no run"
  should test for 5; 0, 3 and 4 keep their meaning.

### Fixed

- **`python -m wfMiniAPI.verify` takes the run directory a mini-app prints.** When the
  directory holds no manifest, it looks up to three levels below it: with one run there, it
  verifies it; with several, it names them, so you pass one's directory or `--session`. With
  no run to verify it exits 5 and says why on stderr; before, it exited 3 ("telemetry
  incomplete") with an empty report. A directory it cannot read, such as another user's run,
  exits 5 and says so, with no traceback; a checkpoint it cannot read makes the telemetry
  incomplete (exit 3). Its `--help` lists the exit codes. `find_run` and
  `NoRunFound` (`wfMiniAPI.telemetry.run`) do the search; `verify_run` uses them.
- **agentic-screening installs AUTONMI 0.1.1 from PyPI** (`autonmi-py`), now that AUTONMI is
  public; its README keeps a recipe from a clone of AUTONMI at the release's commit, with no
  `--no-deps`, as AUTONMI's pins and the `workflow` extra now agree. The example pins the
  release and its commit (`screening/pin.py`): AUTONMI from PyPI matches by its version,
  without the warning every install from PyPI printed before, and a clone still matches by
  its commit. The script's last line is the command that verifies the run again.
- **The scale report says "an unknown commit" in full** for AUTONMI installed from a
  directory; it printed "an unknown c".

## 0.3.0 (2026-11-30)

### Dependencies

- **The `workflow` and `dragon` extras install released AsyncFlow and RHAPSODY**:
  `radical.asyncflow>=0.8,<0.9` and `rhapsody-py>=0.7,<0.9`, instead of commits.
- **Each release carries a wheel and an sdist** (`.github/workflows/release.yml`), so
  wfMiniAPI installs from the release's URL.

### Runs of many engines and components

- **A run's composition is declared on its `MiniApp`** (`app.composition`, a
  `Composition`: its parameters, parts, components and checks); telemetry records and
  verifies it. `MiniApp(..., parameters=...)` declares the configuration at
  construction.
- **`app.part(name)`** hands another engine of the run a picklable `PartRef`; that
  engine's own `MiniApp(flow, telemetry, part_of=ref)`, in any process, reports into
  the run. The run's `verify()` requires a complete report from every part it handed out.
- **`app.component(name, files, verify=...)`** registers a component (a `Component`:
  its files and a verifier returning a `ComponentReport`);
  **`app.check(name, verify=... | ok=...)`** registers a check across the run (a `Run`);
  **`app.parameters(...)`** records the run's configuration (`wfminiapi.Parameters` and
  the report).
- **The report** gains `run_id`, `part`, `parameters`, `completed_by_executable`,
  `parts`, `components`, `checks` and `checks_pass`. `exit_hint` is `4` when telemetry is
  complete but a check failed (`3` still means incomplete telemetry).
- **`wfminiapi.RunStarted`** gains `run_id` and `part`.
- **`python -m wfMiniAPI.verify <dir> [--session <id>]`** verifies a run again offline
  from its manifest (`<session>.wfminiapi.manifest.json`, written only for runs that use
  the above; its paths are relative to it, so a run directory can be moved).
- A run of one engine that uses none of this sees no change.

### Examples

- **`examples/agentic-screening/`:** a synthetic materials-screening campaign of agents in
  populations, each population an AsyncFlow node with an engine of its own, assembled and
  verified by `MiniApp` as a run of many engines and components. Its agents run on the AUTONMI
  framework, installed separately, at the commit the example pins (`screening/pin.py`, `main`
  with its public API: `autonmi.mcp`, `ModelSettings`) and its README installs; a run warns
  when it imports another commit and records both in `<run-dir>/autonmi.json`. The contract check covers it; its run tests skip
  without the framework.
  Every knob of the benchmark's recipes is a flag, with its default in `--help`, and the
  README runs each recipe, the reasoning trade-off included (a thinking budget on each decision
  call, and its gain on the simulations); cache-first admission is not in it yet.
  A simulation can run one of wfMiniAPI's compute kernels for its duration (`--sim-kernel`,
  off by default). The duration is a cost, not a deadline: each simulation's result gives the
  seconds asked and taken, and a check reports the overruns without failing on them.
- **`examples/agentic-screening/jobs/`:** the scale ladder. `jobs/scale` runs the campaign at
  1,000, 10,000, 100,000 or 300,000 agents as one chain of Slurm jobs: a test under Dragon, the
  model servers on a GPU node, the campaign under one Dragon runtime across the CPU nodes, and a
  report that verifies every agent and says where the time went. Each site's settings are in a file
  of their own; the workers follow the site's CPUs per node, and the time limits follow the workers
  and cover the wait for the model servers, the start-up and the wind-down. The campaign starts only
  once the model job's servers answer, and the report fails a run of another size than the rung's.
  Submitting is safe to interrupt, and cancelling lets a Dragon job clean its nodes. The mini-app has
  run 1,000 and 10,000 agents, and 100,000 on 10 nodes of a private cluster; 300,000 is an untested
  estimate. Its tests need no Slurm and no GPU.
- **The model job on AMD GPUs:** where no variable names the job's GPUs and the node has no
  `nvidia-smi`, `jobs/model.sh` lists the node's GPUs with `amd-smi` and writes `gpu.csv` in
  `nvidia-smi`'s columns. Before, it took one GPU, so a rung of two GPUs on an AMD node stopped.
  `jobs/README.md` says how to run the model job on AMD GPUs.

### Fixed

- **agentic-screening's `model_calls_as_scripted` check** counts the call an agent makes again
  after naming a result key that `simulate` did not return, once per reply. It failed on
  real-model runs whose agents all verified (by 1 to 7 calls in 10,000-agent runs with Qwen3-8B).
- **motif_2, motif_3, motif_4 and motif_6** now run from a fresh directory and on
  parallel backends. Each script creates its input file `./data_0.h5` before the first
  task; every task reads it and writes its own file, named after the task (e.g.
  `data_0_simulate_3.h5`).
- **Equivalence harness:** the baseline carries the same change
  (`tests/equivalence/baseline/examples.patch`, applied to a copy of the export), and the
  five workflows' goldens are re-captured.

### Changed

- **The motif examples delete their `.h5` files at the end of the run**, also when it
  fails. `outputs: keep: true` in `config.yaml` keeps them. Each example's README states
  how much disk its files take with the default config (up to about 82 GiB for motif_6).

## 0.2.0 (2026-11-21)

The previous `main` is tagged `v0.1.0` (`55cd20f`).

### Design B: the script owns the shutdown; MiniApp records and verifies

- **Breaking: new script shape.** The script that builds the engine and telemetry now
  shuts them down, in a nested `finally`, and calls the new `app.verify()`
  The nesting keeps telemetry stopped and the report written when the engine's
  shutdown fails or a second Ctrl-C arrives. A script still using only
  `async with MiniApp(...)` no longer gets telemetry stopped or a report, and on Dragon
  it may not exit: update it to this shape.
- **Why:** AsyncFlow #125 makes `flow.shutdown()` stop telemetry. An exit that shut the
  engine down and then recorded `RunEnded` would have lost it on every run. The script
  shape works with and without #125 (`telemetry.stop()` after it does nothing).
- **`MiniApp`'s exit** only records `ended_by` and queues `wfminiapi.RunEnded`; it
  awaits nothing and shuts nothing down. The F2 machinery (the shielded exit task in
  the caller's Context, absorbed cancels, `uncancel()`) is removed, as is the exit
  barrier. `RunEnded` now comes before the engine's shutdown events, and its
  `duration_s` covers the block, not the shutdown.
- **`app.verify()`** (new) reads the checkpoint, sets `app.report` and writes the report
  file. It never raises (F11 closed): telemetry still running, an `AttachError`, a
  block never entered, or an error while reading the checkpoint become reasons.
- **The report's new `notes`:** facts that do not make telemetry incomplete, e.g.
  `RunEnded` lost because the engine's shutdown stopped telemetry before `MiniApp`'s
  exit. Telemetry stopped by hand while the engine still ran stays a reason
  (`stopped_before_exit`), and so does a `telemetry.stop()` that did not finish writing
  its queue (no `SessionEnded` seen).
- **A WARNING at interpreter exit** if a script never calls `app.verify()`.
- **The workflow cores changed by one line:** each core's last line,
  `await flow.shutdown()`, moved to the script; DeepDriveSim's patch moves its shutdown
  out of the block the same way. The static check proves nothing else changed: its
  core boundary now ends before that line, and the manifest was rebuilt (commit A)
  from a tree that still passed against the baseline manifest, before the line moved
  (commit B). `static_check.py build` now reads moved files the way `check` does.
- **Contract check:** expects the new script shape.
- **New docs page `docs/telemetry.md`:** what a run records (events, metrics, spans,
  the report), the settings, how to read the data, and the limits.
- **Docs look:** the Material theme, laid out like the RHAPSODY docs, with a warm beige
  palette and each page's contents in the left sidebar (`mkdocs-material` added to the
  `docs` extra). The Kernels and Home pages are rewritten with sections.

### Hardening: the exit and attach fixes of the SOE review (F1, F2, F3, F9, F10)

- **`MiniApp`'s exit joins AsyncFlow's shutdown.** It is now one `await flow.shutdown()`,
  relying on AsyncFlow's joinable `shutdown()` (radical.asyncflow #139): a shutdown the
  workflow, a signal or an engine error already started is waited for, not repeated. No more polling of backend states.
  - **F1:** a cancel from outside (`asyncio.timeout`, a `TaskGroup`, a supervisor) no
    longer waits 60 s for a signal shutdown that never started, and is no longer
    reported as a signal.
  - **F2:** a cancel that arrives during the exit no longer breaks it: the engine shuts
    down, then telemetry stops and the report is written, then the cancel is
    re-raised. If the workflow raised its own exception, that exception wins. On
    Dragon such a run used to hang.
  - **F10:** a backend kept with `flow.shutdown(skip_execution_backend=True)` stays
    running.
- **`shutdown_wait_s` is removed** (F9: it was never a bound). `MiniApp` sets no time
  limit; `docs/api/miniapp.md` explains how to bound a run.
- **The report's `ended_by` replaces `interrupted`:** `normal`, `exception`, `cancelled`
  or `engine_shutdown`, also in `wfminiapi.RunEnded`. The schema tag stays
  `wfminiapi/1`, which was never released; checkpoints written during development
  carry `interrupted` instead.
- **F3: new `AttachError` cases.** `telemetry` must be the manager the flow emits into
  (`flow.telemetry`): a manager built by hand, or one from an earlier
  `start_telemetry()` call, used to pass and report "complete" with no tasks. An
  AsyncFlow without the joinable shutdown is refused with an install hint.
- **Python ≥ 3.12** (was 3.11): the exit runs in the caller's Context
  (`Task.get_context()`), which RHAPSODY's OTel context detach needs.
- **Pins:** AsyncFlow `3f18cc8` (`main`, the merge of #139, after v0.7.0); RHAPSODY
  `142f396` (in v0.7.0). Both projects now tag releases.

### Phase 3: real backends, packaging, release

- **Scope:** in-task telemetry is out of scope for wfMiniAPI. `MiniApp` records the run
  and verifies AsyncFlow's task-level telemetry; nothing inside a task is recorded.
  `annotate_kernel` only registers kernels. The design record is now revision 4.
- **Packaging:** `dragon` extra (RHAPSODY's Dragon backend, dragonhpc 0.15.0) and `plot`
  extra; `wfminiapi.RunStarted` records the git commit of editable installs.
- **`tools/plot_run.py`:** task-level plot of a run from its telemetry checkpoint.
- **Real Dragon validation:** `WFMINI_EQUIV_BACKEND=dragon python
  tests/equivalence/run_equiv.py pair` runs the baseline and this tree on the same node
  and compares them (multisets). Every workflow matches on one node, dry and real.
- **On Dragon, a failing example now exits.** Before, a task failure skipped the core's
  `flow.shutdown()` and the process never exited; `MiniApp`'s exit shuts the engine down.
- **Lifecycle tests on Dragon:** `WFMINI_TEST_DRAGON=1 pytest -m dragon tests/integration`.
- **`tools/validate_node.sh`:** validation on an HPC node with Dragon and a GPU
  (`docs/testing/hpc-validation.md`).
- **Docs:** after an `AttachError`, the engine and telemetry are still the script's to
  shut down.

### Phase 2: explicit edge and MiniApp

- **`wfMiniAPI.api.MiniApp(flow, telemetry)`**: the mini-app's contact point. It
  attaches to the user-built engine and AsyncFlow telemetry, records
  `wfminiapi.RunStarted`/`RunEnded`, always stops telemetry after the engine has shut
  down, and verifies the checkpoint (`app.report`, plus
  `<session>.wfminiapi.report.json`). It owns no exit codes or signal handlers.
- **`wfMiniAPI.api.require_dragon()`**: optional preflight with a launch hint.
- **Example edges** (motif_2, motif_3 ×2, motif_4, motif_6, dragon-mpi): unversioned
  `DragonExecutionBackend`, `flow.start_telemetry(...)`, and
  `async with MiniApp(flow, telemetry), flow.workflow_scope("<name>")`. The outer
  function is now `run_miniapp(cfg)` (was `workflow`) and calls
  `miniapp_workflow(cfg, flow, logger)`, which holds the unchanged core. Every workflow
  still matches its baseline exactly.
- **DeepDriveSim**: the same edge in `run_workflow.py`, as
  `tests/equivalence/ddsim/run_workflow.patch`.
- **Tests:** `contract_check.py` (each workflow attaches `MiniApp`); integration
  scenarios (failures, signals, attach errors, early stop); layering and
  framework-drift tests.

### Phase 1: baseline and equivalence harness

Phase 1 of the telemetry-first MiniApp redesign (design record kept outside the repository):
baseline and equivalence harness. No workflow behaviour changes.

### Changed
- **Repository layout.** One package at the root (`pyproject.toml`, `src/wfMiniAPI/`).
  `cpp/`, `benchmarks/`, `tools/analyze/`, `docs/` and `tests/` moved to the top level;
  the Tutorial task scripts are in `examples/tutorial/`.
- **Kernels split by kind** into `wfMiniAPI.kernels` (`misc`, `io`, `comm`, `transfer`,
  `compute`, `registry`). `wfMiniAPI.kernel` re-exports every name it had before, in
  the same registration order, so existing imports keep working.
- **`import wfMiniAPI` has no side effects**; `kernel`, `kernels`, `registry` and `sim`
  load on first use.
- **Packaging:** `pyproject.toml`, Python ≥ 3.11, base dependency `numpy` only.
  Extras: `io`, `mpi`, `gpu`, `workflow` (AsyncFlow and RHAPSODY[telemetry], pinned by
  commit), `test`, `docs`, `dev`. `radical-pilot`, `dragonhpc` and `rhapsody-py[all]`
  are no longer installed by default.

### Fixed
- KR-01: importing the kernels no longer crashes without CuPy.
- KR-07 (import part): importing the kernels no longer prints to stdout.
- KR-06: `scatterAdd` works on NumPy ≥ 1.24 and uses in-range indices.

### Removed
- `examples/DeepDriveMD` (superseded by DeepDriveSim's `workflows/miniapps_workflow`).
- `setup.py`, `requirements*.txt`, `MANIFEST.in`, `VERSION`.

### Moved
- `examples/ExaLearn` → `examples/legacy/exalearn/` (old RADICAL-Pilot API; unmaintained).

### Added
- `tests/equivalence/`: static and dynamic equivalence checks with goldens for the six
  AsyncFlow examples, the Tutorial scripts and DeepDriveSim `0c4f0c2`.
- `tests/unit/`: kernel-surface tests. MkDocs site. CI workflow.

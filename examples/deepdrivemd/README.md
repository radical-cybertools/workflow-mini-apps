# DeepDriveMD mini-app

`examples/deepdrivemd/miniapp_deepdrivemd.py`, scope `deepdrivemd`. One run of the
DeepDriveMD loop, with the metrics of EO1 (per-operation timings) and ER (telemetry, GPU
placement) collected together.

```mermaid
flowchart LR
    subgraph k["iteration k (K times)"]
        direction LR
        S["simulate × N<br/>(k=0: initial;<br/>k>0: from selected)"] -.->|"train_after_sims<br/>finished"| T["train"] --> A["inference: score<br/>finished sims"]
        A -.->|"each still-running sim:<br/>kill with probability"| K["killed sims"]
        A --> SEL["select M<br/>highest scores"]
    end
    SEL -.->|"M starts seed<br/>the next N sims"| S
```

Every stage is an executable task running one script in `tasks/`. No task names a GPU: the Dragon
backend places the tasks, and the simulations, training and scoring all run as soon as they are
submitted.

Kill on prediction is DeepDriveSim's: once `train_after_sims` sims have finished, inference
scores the finished ones, and every sim still running is then killed with probability
`kill_probability`. A killed sim is not scored, so it cannot be selected. A sim still waiting for
a GPU when the kill happens is also killed; it never starts, so the telemetry does not count it.

```shell
cd examples/deepdrivemd
dragon -s miniapp_deepdrivemd.py                       # Dragon, one node
dragon miniapp_deepdrivemd.py                          # Dragon, every node of the allocation
python miniapp_deepdrivemd.py --backend concurrent     # Concurrent, CPU only
```

Needs `mpi4py` and `h5py` (the `io` and `mpi` extras) for the I/O kernels, and CuPy for the
GPU kernels. Without a GPU the kernels run on the CPU.

## What a run records

Each run writes to its own directory, `results_dir/<timestamp>/` (default `results/`), which
git ignores:

- `config.yaml`: a copy of the config the run used.
- `telemetry/`: the RHAPSODY checkpoint, all of it through RHAPSODY telemetry, and the MiniApp
  report (`*.wfminiapi.report.json`). The events are:
  - `deepdrivemd.OperationDuration` (EO1): one per operation, with `op`, `kind`
    (`compute`, `io`, `transfer`, `wait`), `stage` (`simulation`, `training`, `inference`,
    `selection`), `unit_id` (the sim id, or the iteration for the other stages), `iteration`,
    `index` (the epoch, where there is one), `duration_s`, `device` (`gpu` or `cpu`),
    `gpu_index` (the GPU the process used, as CuPy numbers it), `gpus`, and `pid`. The host is
    the event's `node_id`.
  - `deepdrivemd.StageTimer` (ER): the duration of each stage per iteration. `data_wait` is the
    time from the start of an iteration until enough sims have finished to train.
  - The RHAPSODY task events (`TaskStarted`, `TaskCompleted`, ...) and the node resources.
- `oplog.jsonl`: the same operations as the events, written by the tasks. The events are sent
  from it, so it is a copy of what is in telemetry.

The task stdout and stderr are not in `results/`: AsyncFlow writes them to
`asyncflow.session.<id>/` in the directory you run from. Read those when a task fails.

To plot a run's metrics, open `metrics.ipynb` (in this directory) in Jupyter. It reads the latest
run in `results/`, and its last cell says what is not plotted.

With `telemetry: false` in the config, the run has no RHAPSODY telemetry session and no MiniApp
report: no `telemetry/` directory, and the stage timings go to `stages.jsonl` (one line per stage
per iteration) instead of `StageTimer` events. The operation log `oplog.jsonl` is written either
way. `metrics.ipynb` reads the telemetry, so it needs `telemetry: true`.

## Config

| Key | Default | Meaning |
|---|---|---|
| `num_iterations` | 3 | K rounds of ensemble, train, score, select |
| `ensemble_size` | 4 | N simulations per round |
| `num_select` | 2 | M sims chosen as the next round's starts |
| `train_after_sims` | 2 | finished sims before training and scoring; at least `num_select` |
| `kill_probability` | 0.5 | chance each still-running sim is killed after scoring; 0 disables it |
| `mat_size`, `num_step` | 5000, 100 | simulation size and matrix steps |
| `training`, `inference` | see `config.yaml` | epochs, matrix products, preprocess wait per stage |

## Stand-ins

- The inference score is a seeded random number, not a model output, so which sims are selected
  is random. The loop, the data hand-off and the work per stage are real.
- Each simulation reads its parent's output (when it has one) and writes its own; training and
  inference reads one sim from the round, and selection reads the scores.
- The kernel sequences follow DeepDriveSim's `simulation.py`, `training.py`, `agent.py` and
  `selection.py` (commit `11ea001`), with the `--op_log` and the GPU pinning added.

## Limits

- The Concurrent backend runs CPU-only: it passes `--device cpu` to every task, so no task uses a
  GPU, even on a host with CuPy. It has no GPU placement, so this mode is for testing the loop.
- GPU placement is Dragon's. Dragon starts a process with GPU affinity only when it is asked for
  (`Policy(gpu_affinity=...)`), and this mini-app does not ask, so it does not choose the GPUs.
  The ER set C runs (Dragon, unpinned) put every GPU task on GCD 0, so expect the same here:
  all GPU tasks sharing one device, unless the site or Dragon sets it otherwise.
- The mini-app has only been linted and compiled; it has not been run on Dragon.
- A failed task stops the run: the loop awaits every stage, and nothing re-runs it.

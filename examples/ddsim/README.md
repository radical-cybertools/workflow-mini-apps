# DDSim Workflow Mini-app
Workflow mini-app of an AI-steered ensemble of simulations, ported from DeepDriveSim's
MiniApps workflow (`workflows/miniapps_workflow` at
[`9ff5c82`](https://github.com/radical-collaboration/DeepDriveSim/commit/9ff5c82)).

Each *campaign* (a replica) runs simulations from a queue, a few at a time. Each
simulation writes an early checkpoint at 10% of its steps, then its final output. When
`train_every_n_sims` new simulations have completed, the campaign trains a model on the
checkpoints, runs selection, which queues `sims_per_selection` new simulations (up to
`max_total_sims`), and scores the simulations with a prediction task: running ones that
score below `prediction_threshold` are cancelled. With `free_resources_for_train`, the
first training run cancels up to `training_cores` running simulations to free their
slots; they are queued again. A failed simulation is re-run up to `max_retries` times.
A campaign ends when every queued simulation has completed, been cancelled or failed;
`num_replicas` campaigns run side by side in one engine.

Every task is a separate process running a script in `tasks/` (`simulation.py`,
`training.py`, `agent.py` for prediction, `selection.py`); the scripts emulate the work
with wfMiniAPI kernels and use the GPU when CuPy finds one.

To execute the mini-app please follow these steps

### Load your modules
First load any modules you need for your environment.
We did our experiments on Delta, so your needed modules may change.
Generally

- `$ module load cudatoolkit/25.3_12.8`
- `$ module load python/3.13.5-gcc13.3.1`

### If using a venv, load the venv now

- `$ source path_to_venv/bin/activate`

If you have already installed wfMiniAPI, you can skip ahead to running the workflow.
### Installing wfMiniAPI and its dependencies
First clone the wfMiniAPI repository
- `$ git clone git@github.com:radical-cybertools/workflow-mini-apps.git`
- `$ cd workflow-mini-apps/`

For GPU tasks you need `cupy`; the version you need is determined by the CUDA version.
On Delta, with CUDA 12.8:
- `$ pip install cupy-cuda12x`

Now install the wfMiniAPI, with Dragon for runs on a node
- `$ pip install -e ".[workflow,io,dragon]"` (from the repository root)

### Files it writes
Each campaign writes under `outputs.dir` (`./ddsim_output` by default), in a directory
named after it (`min1`, `min2`, ...): the simulations' checkpoints and outputs in
`sim_output/phase<N>/`, the training and prediction outputs in `model_output/`, and the
prediction scores in `predictions.yaml`. A directory left by an earlier run is deleted
when its campaign starts. Every file is about 3.5 MB: two per simulation, and one per
training, prediction and selection run. With the default `config.yaml` (4 campaigns, up
to 30 simulations each) that is up to about 1.5 GB in all.

At the end of the run, also when it fails, the script deletes `outputs.dir`. To keep it,
set `keep: true` under `outputs` in `config.yaml`.

### Running the workflow
Navigate to the example and launch the workflow mini-app using Dragon
- `$ cd workflow-mini-apps/examples/ddsim`
- `$ dragon -s miniapp_ddsim.py`

This will launch the workflow using Dragon with a single node.
Remove the `-s` to run the workflow with more than one node.

To run it on a laptop, without Dragon, use the Concurrent backend:
- `$ python miniapp_ddsim.py --backend concurrent`

`--backend` defaults to `$DDSIM_BACKEND`, else `dragon`; `--config` picks another config
file. Training and prediction each sleep 20 s (`--preprocess_time` of their task
scripts), so even a small run takes a few minutes.

### Coming from DeepDriveSim
`config.yaml` keeps DeepDriveSim's key names, grouped in sections:

| DeepDriveSim key | Here |
|---|---|
| `num_replicas`, `total_num_sim`, `max_total_sims`, `sims_per_selection`, `max_sim_batch`, `training_cores`, `free_resources_for_train`, `train_every_n_sims`, `miniapps_data_ready`, `prediction_threshold`, `max_retries` | `campaign.*` |
| `sleep_time` (DDSimManager's 20 s) | `campaign.sleep_time` |
| `phase`, `num_step` | `simulation.*` |
| `num_epochs` | `training.num_epochs` |
| `num_mult` | `prediction.num_mult` |
| `gpus_per_node`, `gpu_id` | `dragon.*` |
| `executable`, `*_executable` | unchanged |
| `home_dir` | `outputs.dir` |
| `telemetry`, `telemetry_dir` | none: telemetry is always on, in `./telemetry` |
| `src_dir` | none: the task scripts are in `tasks/` |
| `DDSIM_BACKEND` | `--backend` (its default still reads `DDSIM_BACKEND`) |

The campaign logic is the same as DeepDriveSim's `DDSimManager` with `MiniAppsWorkflow`,
in one class, `Replica`; the equivalence harness checks that the tasks it runs, their
commands and their kernel calls are those of DeepDriveSim at `9ff5c82` on the harness's
tiny config. Left out: DeepDriveSim's `@flow.block` around each campaign (the tasks are
in the `ddsim` workflow scope instead), its stage-timer telemetry event
(`ddsim.MiniAppsStageTimer`; the task spans give the same durations) and its logger
(the example logs through AsyncFlow's).

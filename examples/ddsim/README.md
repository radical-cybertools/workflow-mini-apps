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
named after it (`min1`, `min2`, ...): the simulations' early checkpoints in
`sim_output/phase<N>/ckpt/` and their outputs in `sim_output/phase<N>/`, the training,
prediction and selection outputs in `model_output/train/`, `model_output/predict/` and
`model_output/select/`, and the prediction scores in `predictions.yaml`. A directory left
by an earlier run is deleted when its campaign starts. Every file is about 3.5 MB: two per
simulation, and one per training, prediction and selection run. With the default
`config.yaml` (4 campaigns, up to 30 simulations each) that is up to about 1.5 GB in all.

At the end of the run, also when it fails, the script deletes the campaign directories,
then `outputs.dir` if nothing else is in it. To keep them, set `keep: true` under `outputs`
in `config.yaml`. `outputs.dir` must be a directory of its own: the script refuses one
that is, or contains, the current directory, your home directory or the example.

### Running the workflow
Navigate to the example and run it on the Concurrent backend (a laptop or one node,
no Dragon needed):
- `$ cd workflow-mini-apps/examples/ddsim`
- `$ python miniapp_ddsim.py`

To launch it with Dragon on a single node:
- `$ dragon -s miniapp_ddsim.py --backend dragon`

Remove the `-s` to run the workflow with more than one node.

`--backend` defaults to `$DDSIM_BACKEND`, else `concurrent`; `--config` picks another
config file. Training and prediction each sleep 20 s (`--preprocess_time` of their task
scripts), so even a small run takes a few minutes.

### What it checks, and how it fails
Before anything starts, the script checks the config and stops with every problem it
finds: unknown keys (a typo, or a DeepDriveSim key in the wrong section), values out of
range (`max_total_sims` below `total_num_sim`, `prediction_threshold` outside 0–1,
`gpu_id` not below `gpus_per_node`, ...) and an unsafe `outputs.dir`.

A simulation that fails is re-run up to `max_retries` times, then counts as failed; the
campaign still ends normally. A training, selection or prediction task that fails is
re-run up to `max_retries` times too; if it still fails, the run stops with
`SteeringTaskError`, cancels every campaign's simulations and exits with an error. If
every simulation of a campaign fails, it ends without training.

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

The campaign logic is DeepDriveSim's `DDSimManager` with `MiniAppsWorkflow`, in one
class, `Replica`, with these fixes:

- **Selection** read and overwrote `sim_output/phase<N>/data_0_<iteration>.h5`, the output
  of simulation `<iteration>`: it clobbered that file, which prediction then scored, and it
  crashed the run when that simulation had been killed by prediction and never wrote it.
  It now reads the model training wrote and writes to `model_output/select/`.
- **Prediction** opened `sim_output/phase<N>/data_0_<iteration>.h5` the same way; it now
  opens the model training wrote.
- **Training** reads the early checkpoint of simulation `<iteration>` only when that
  simulation has completed, else of the latest that has (`--sim_index`).
- A simulation cancelled for resources is re-queued at once, so a campaign is never seen
  as idle while a re-run is pending; simulations cancelled at shutdown are not re-queued.
- `free_resources_for_train` cancels nothing on Dragon, as its config comment said.
- Training, selection and prediction are re-run on failure (see above); the task scripts
  take `--device auto|cpu|gpu`, and `prediction.num_mult_outlier` is in the config.

On the harness's tiny config it runs the same tasks and kernel calls as DeepDriveSim at
`9ff5c82`; the commands differ by the new arguments, and selection and prediction read
and write the files above. Left out: DeepDriveSim's `@flow.block` around each campaign (the tasks are
in the `ddsim` workflow scope instead), its stage-timer telemetry event
(`ddsim.MiniAppsStageTimer`; the task spans give the same durations) and its logger
(the example logs through AsyncFlow's).

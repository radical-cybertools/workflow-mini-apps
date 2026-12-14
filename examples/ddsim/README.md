# DDSim Workflow Mini-app
Workflow mini-app built based on an AI-steered ensemble of simulations, DeepDriveSim's
MiniApps workflow
([`workflows/miniapps_workflow`](https://github.com/radical-collaboration/DeepDriveSim/tree/devel/workflows/miniapps_workflow)).

Each *campaign* (a replica) runs simulations from a queue, a few at a time. Each
simulation writes an early checkpoint at 10% of its steps, then its final output. When
`train_every_n_sims` new simulations have completed, the campaign trains a model on the
checkpoints, runs selection, which queues `sims_per_selection` new simulations (up to
`max_total_sims`), and scores the simulations with a prediction task: running ones that
score below `prediction_threshold` are cancelled. With `free_resources_for_train`, the
first training run cancels up to `training_cores` running simulations to free their
slots; they are queued again. A campaign ends when every queued simulation has
completed, been cancelled or failed; `num_replicas` campaigns run side by side.
Every task is a separate process running a script in `tasks/`; the scripts emulate the
work with wfMiniAPI kernels and use the GPU when CuPy finds one.
The campaign sizes, thresholds and retries are all configured in `config.yaml`.

To execute the mini-app please follow these steps

### Load your modules
First load any modules you need for your environment, for example a CUDA toolkit and
Python 3.12 or later:

- `$ module load cudatoolkit`
- `$ module load python`

### If using a venv, load the venv now

- `$ source path_to_venv/bin/activate`

If you have already installed wfMiniAPI, you can skip ahead to running the workflow.
### Installing wfMiniAPI and its dependencies
First clone the wfMiniAPI repository
- `$ git clone git@github.com:radical-cybertools/workflow-mini-apps.git`
- `$ cd workflow-mini-apps/`

For GPU tasks you need `cupy`, which is not installed by `pip` with wfMiniAPI; the
version you need is determined by the CUDA version. For CUDA 12.x:
- `$ pip install cupy-cuda12x`

Now we can install the wfMiniAPI
- `$ pip install -e ".[workflow,io,mpi]"` (from the repository root)

To run the workflow with Dragon, add `dragon` to the extras: `".[workflow,io,mpi,dragon]"`.

### Files it writes
Each campaign writes under `outputs.dir` (`./ddsim_output` by default), in a directory
named after it (`min1`, `min2`, ...): the simulations' early checkpoints in
`sim_output/phase<N>/ckpt/` and their outputs in `sim_output/phase<N>/`, the training,
prediction and selection outputs in `model_output/train/`, `model_output/predict/` and
`model_output/select/`, and the prediction scores in `predictions.yaml`. Every file is
about 3.5 MB: two per simulation, and one per training, prediction and selection run.
With the default `config.yaml` (4 campaigns, up to 30 simulations each) that is up to
about 1.5 GB in all.

At the end of the run, also when it fails, the script deletes the campaign directories.
To keep them, set `keep: true` under `outputs` in `config.yaml`. `outputs.dir` must be a
directory of its own: the script refuses one that is, or contains, the current
directory, your home directory or the example.

### Running the workflow
Navigate to the example and launch the workflow mini-app on the Concurrent backend
(no Dragon needed)
- `$ cd workflow-mini-apps/examples/ddsim`
- `$ python miniapp_ddsim.py`

To launch it using Dragon with a single node
- `$ dragon -s miniapp_ddsim.py --backend dragon`

Remove the `-s` to run the workflow with more than one node. Dragon pins training and
prediction to `dragon.gpu_id` and the simulations to the node's other GPUs; on a node
without GPUs, set `gpus_per_node: 0` under `dragon` in `config.yaml` to pin nothing.
`--backend` defaults to `$DDSIM_BACKEND`, else `concurrent`. Training and prediction
each sleep 20 s, so even a small run takes a few minutes.

Before anything starts, the script checks `config.yaml` and stops with every problem it
finds (unknown keys, values out of range, an unsafe `outputs.dir`). A failed simulation
is re-run up to `max_retries` times, then counts as failed. A failed training, selection
or prediction task is re-run up to `max_retries` times too; if it still fails, the run
stops with an error.

### Running on an HPC cluster
- Run on a compute node (`srun`, `salloc` or a batch job), not on a login node: login
  nodes limit processes and threads, and the tasks fail as they start.
- With Dragon, limit each task to one BLAS thread before you launch:
  `$ export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
  Otherwise every task starts one thread per core of the node, and with many tasks
  running at once the job runs out of threads: the run slows to a crawl or stalls.
- Dragon does not show the script's log lines. At the end of a run the script prints
  a report (on every backend): per campaign, the simulations that ran to the end, were
  killed by prediction, failed, were seeded by selection, re-run or re-queued, and the
  training rounds, then `result: OK` or how many simulations failed. A run that stops
  with an error prints `DDSim run FAILED: ...`. The task files are in the newest
  `asyncflow.session.*/` directory: `task.*.stderr` holds a failed task's traceback.
- After an interrupted Dragon run, start a new job (`exit`, then `srun` again) before
  the next run: Dragon processes left on the node can break it. `dragon-cleanup`
  connects to the nodes over ssh, which a cluster may not allow.

### Coming from DeepDriveSim
`config.yaml` keeps DeepDriveSim's key names, grouped in sections:

| DeepDriveSim key | Here |
|---|---|
| `num_replicas`, `total_num_sim`, `max_total_sims`, `sims_per_selection`, `max_sim_batch`, `training_cores`, `free_resources_for_train`, `train_every_n_sims`, `miniapps_data_ready`, `prediction_threshold`, `max_retries`, `sleep_time` | `campaign.*` |
| `phase`, `num_step` | `simulation.*` |
| `num_epochs` | `training.num_epochs` |
| `num_mult` | `prediction.num_mult` |
| `gpus_per_node`, `gpu_id` | `dragon.*` |
| `executable`, `*_executable` | unchanged |
| `home_dir` | `outputs.dir` |
| `telemetry`, `telemetry_dir` | none: telemetry is always on, in `./telemetry` |
| `src_dir` | none: the task scripts are in `tasks/` |
| `DDSIM_BACKEND` | `--backend` (its default still reads `DDSIM_BACKEND`) |

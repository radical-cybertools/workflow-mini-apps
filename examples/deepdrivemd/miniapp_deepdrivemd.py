"""DeepDriveMD mini-app: ensemble -> train -> score -> select -> next ensemble, K times.

Iteration k runs N simulations (k=0 start from nothing; k>0 start from the M sims selected in
iteration k-1), trains a model on their outputs, scores them by inference, and selects the M
highest-scoring sims. Every stage is an executable task running one script in tasks/. No task
names a GPU: the Dragon backend places the tasks. Each run writes its results to
`results/<timestamp>/`: the per-operation timings (EO1, `oplog.jsonl`), the RHAPSODY telemetry
checkpoint and report (ER), and a copy of the config.

Runs on the Dragon backend (`dragon -s miniapp_deepdrivemd.py`), or on the Concurrent backend for
CPU-only runs (`python miniapp_deepdrivemd.py --backend concurrent`).
"""

import argparse
import asyncio
import contextlib
import json
import logging
import random
import shutil
import sys
import time
from pathlib import Path

import yaml
from radical.asyncflow import WorkflowEngine
from radical.asyncflow.logging import init_default_logger
from rhapsody.telemetry import define_event
from rhapsody.telemetry.events import make_event

from wfMiniAPI.api import MiniApp, require_dragon

TASKS = Path(__file__).resolve().parent / "tasks"

StageTimer = define_event(
    "deepdrivemd.StageTimer",
    stage=str,
    iteration=int,
    duration_ms=float,
)


def script_args(d):
    """Turn {'num_epochs': 100, 'op_log': ''} into '--num_epochs 100 --op_log ""'."""
    return " ".join(f"--{k} {v}" if v != "" else f'--{k} ""' for k, v in d.items())


def build_stages(flow, cfg, paths, device):
    py = sys.executable
    op_log = cfg.get("op_log", "")
    common = {"sim_dir": paths["sim"], "op_log": op_log, "device": device}
    tr, inf = cfg["training"], cfg["inference"]

    @flow.executable_task(capture_stdio=True)
    async def simulation(sim_id, parent_id, iteration):
        args = {
            **common,
            "sim_id": sim_id,
            "iteration": iteration,
            "parent_id": parent_id,
            "mat_size": cfg["mat_size"],
            "num_step": cfg["num_step"],
        }
        return f"{py} {TASKS}/simulation.py {script_args(args)}"

    @flow.executable_task(capture_stdio=True)
    async def training(iteration, sim_ids):
        args = {
            **common,
            "iteration": iteration,
            "sim_ids": ",".join(map(str, sim_ids)),
            "model_dir": paths["train"],
            "num_epochs": tr["num_epochs"],
            "num_mult": tr["num_mult"],
            "preprocess_time": tr["preprocess_time"],
        }
        return f"{py} {TASKS}/training.py {script_args(args)}"

    @flow.executable_task(capture_stdio=True)
    async def inference(iteration, sim_ids):
        args = {
            **common,
            "iteration": iteration,
            "sim_ids": ",".join(map(str, sim_ids)),
            "model_dir": paths["predict"],
            "output_file": paths["scores"].format(k=iteration),
            "num_epochs": inf["num_epochs"],
            "num_mult": inf["num_mult"],
            "preprocess_time": inf["preprocess_time"],
        }
        return f"{py} {TASKS}/inference.py {script_args(args)}"

    @flow.executable_task(capture_stdio=True)
    async def selection(iteration, sim_ids):
        args = {
            **common,
            "iteration": iteration,
            "scores_file": paths["scores"].format(k=iteration),
            "num_select": cfg["num_select"],
            "selected_file": paths["selected"].format(k=iteration),
            "sel_dir": paths["select"],
        }
        return f"{py} {TASKS}/selection.py {script_args(args)}"

    return simulation, training, inference, selection


OperationDuration = define_event(
    "deepdrivemd.OperationDuration",
    op=str,
    kind=str,
    stage=str,
    unit_id=int,
    iteration=int,
    index=int,
    duration_s=float,
    device=str,
    gpu_index=int,
    gpus=int,
    pid=int,
)


class StageRecorder:
    """Records the duration of each stage: a StageTimer event in RHAPSODY telemetry, or, when
    telemetry is off, a line of `path` (stages.jsonl)."""

    def __init__(self, telemetry, backend, path=None):
        self.telemetry = telemetry
        self.backend = backend
        self.path = Path(path) if path else None

    def record(self, stage, iteration, duration_ms):
        if self.telemetry is not None:
            self.telemetry.emit(
                make_event(
                    StageTimer,
                    session_id=self.telemetry.session_id,
                    backend=self.backend,
                    stage=stage,
                    iteration=iteration,
                    duration_ms=duration_ms,
                )
            )
        elif self.path is not None:
            with open(self.path, "a") as f:
                f.write(
                    json.dumps({"stage": stage, "iteration": iteration, "duration_ms": duration_ms})
                    + "\n"
                )


def _finished(task):
    return task.done() and not task.cancelled() and task.exception() is None


def _raise_failed(tasks):
    for t in tasks:
        if t.done() and not t.cancelled() and t.exception() is not None:
            raise t.exception()


async def wait_for_completed(sims, ready):
    """Return once `ready` sims have finished (or all of them have stopped)."""
    pending = set(sims.values())
    while pending and sum(_finished(t) for t in sims.values()) < ready:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        _raise_failed(done)


class OpLogReader:
    """Sends each operation of the per-operation log (EO1) to RHAPSODY telemetry as an
    OperationDuration event. The tasks write the log; this reads the lines written since the
    last call, so each operation is sent once. Only whole lines are read."""

    def __init__(self, path, telemetry, backend):
        self.path = Path(path)
        self.telemetry = telemetry
        self.backend = backend
        self.offset = 0

    def flush(self, iteration):
        if self.telemetry is None or not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.offset += end + 1
        for line in data[:end].split(b"\n"):
            rec = json.loads(line)
            self.telemetry.emit(
                make_event(
                    OperationDuration,
                    session_id=self.telemetry.session_id,
                    backend=self.backend,
                    node_id=rec["host"],
                    op=rec["op"],
                    kind=rec["kind"],
                    stage=rec["task"],
                    unit_id=int(rec["unit_id"]),
                    iteration=iteration,
                    index=int(rec.get("epoch", -1)),
                    duration_s=float(rec["duration_s"]),
                    device=rec["device"],
                    gpu_index=int(rec["gpu_index"]),
                    gpus=1 if rec["device"] == "gpu" else 0,
                    pid=int(rec["pid"]),
                )
            )


async def run_loop(cfg, flow, telemetry, home, backend, device):
    n_sim, n_iter = cfg["ensemble_size"], cfg["num_iterations"]
    ready, kill_p = cfg["train_after_sims"], cfg["kill_probability"]
    if ready < cfg["num_select"]:
        # selection picks from the sims scored at the trigger, so there must be enough of them
        raise ValueError("train_after_sims must be at least num_select")
    logger = logging.getLogger(__name__)
    paths = {
        "sim": str(home / "sim_output"),
        "train": str(home / "model_output" / "train"),
        "predict": str(home / "model_output" / "predict"),
        "select": str(home / "selection"),
        "scores": str(home / "scores_k{k}.yaml"),
        "selected": str(home / "selected_k{k}.yaml"),
    }
    simulation, training, inference, selection = build_stages(flow, cfg, paths, device)
    reader = OpLogReader(cfg["op_log"], telemetry, backend)
    recorder = StageRecorder(telemetry, backend, cfg.get("stage_log"))

    starts = [-1] * n_sim  # -1: no parent, the initial structures
    next_id = 0
    k = 0
    try:
        for k in range(n_iter):
            sims = {}
            t0 = time.time()
            for parent in starts:
                sims[next_id] = asyncio.ensure_future(simulation(next_id, parent, k))
                next_id += 1

            # Train and score once `ready` sims have finished, while the rest keep running.
            await wait_for_completed(sims, ready)
            recorder.record("data_wait", k, (time.time() - t0) * 1000)
            completed = [sid for sid, t in sims.items() if _finished(t)]
            t0 = time.time()
            await training(k, completed)
            recorder.record("training", k, (time.time() - t0) * 1000)
            t0 = time.time()
            await inference(k, completed)
            recorder.record("inference", k, (time.time() - t0) * 1000)

            # Kill on prediction: each sim still running is killed with probability kill_p.
            # A killed sim is not scored, so it cannot be selected.
            killed = []
            for sid, t in sims.items():
                if not t.done() and random.random() < kill_p:
                    t.cancel()
                    killed.append(sid)
            if killed:
                logger.info(f"iteration {k}: killed sims {killed} after prediction")
            await asyncio.gather(*sims.values(), return_exceptions=True)
            _raise_failed(sims.values())

            t0 = time.time()
            await selection(k, list(sims))
            recorder.record("selection", k, (time.time() - t0) * 1000)
            reader.flush(k)
            with open(paths["selected"].format(k=k)) as f:
                chosen = yaml.safe_load(f)
            starts = [chosen[i % len(chosen)] for i in range(n_sim)]
            logger.info(f"iteration {k}: next starts {starts}")
    finally:
        reader.flush(k)  # the operations of the last iteration, also when the run failed


async def run_miniapp(cfg, backend_name):
    logger = logging.getLogger(__name__)
    init_default_logger(logging.INFO)

    run_dir = Path(cfg.get("results_dir", "results")).expanduser() / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    cfg["op_log"] = str(run_dir / "oplog.jsonl")
    telemetry_on = bool(cfg.get("telemetry", True))
    cfg["stage_log"] = None if telemetry_on else str(run_dir / "stages.jsonl")
    logger.info(f"results: {run_dir}")

    if backend_name == "dragon":
        require_dragon()
        import multiprocessing as mp

        from rhapsody.backends import DragonExecutionBackend

        mp.set_start_method("dragon")
        backend = await DragonExecutionBackend()
        device = "auto"  # tasks use a GPU when one is visible to them
    else:
        from rhapsody.backends import ConcurrentExecutionBackend

        backend = await ConcurrentExecutionBackend()
        device = "cpu"  # the Concurrent backend runs CPU-only: no task uses a GPU
    flow = await WorkflowEngine.create(backend=backend)
    telemetry = app = None
    if telemetry_on:
        telemetry = await flow.start_telemetry(checkpoint_path=str(run_dir / "telemetry"))
        app = MiniApp(flow, telemetry)
    home = Path(cfg.get("home_dir", "MiniApps")).expanduser()
    shutil.rmtree(home, ignore_errors=True)
    try:
        try:
            async with contextlib.AsyncExitStack() as stack:
                if (
                    app is not None
                ):  # the MiniApp block is the outer one, as in `async with app, ...`
                    await stack.enter_async_context(app)
                await stack.enter_async_context(flow.workflow_scope("deepdrivemd"))
                await run_loop(cfg, flow, telemetry, home, backend_name, device)
        finally:
            try:
                await flow.shutdown()
            finally:
                if telemetry is not None:
                    await telemetry.stop()
                    app.verify()
    finally:
        if not cfg.get("outputs", {}).get("keep"):
            shutil.rmtree(home, ignore_errors=True)
        logger.info(f"run finished; data in {home}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DeepDriveMD mini-app")
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--backend", choices=["dragon", "concurrent"], default="dragon")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    asyncio.run(run_miniapp(cfg, args.backend))

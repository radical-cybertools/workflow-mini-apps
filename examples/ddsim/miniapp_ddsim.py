import argparse, asyncio, yaml, logging, os, shutil, sys
import time
from collections import OrderedDict
from pathlib import Path

from radical.asyncflow import WorkflowEngine
from radical.asyncflow.logging import init_default_logger

from wfMiniAPI.api import MiniApp

# the task scripts each executable task runs (one process per task)
TASKS = Path(__file__).resolve().parent / "tasks"

class Timer:
    def __init__(self): self.t0 = None
    def start(self): self.t0 = time.time(); return self
    def stop(self): return time.time() - self.t0

def load_cfg(path):
    with open(path, "r") as f: return yaml.safe_load(f)

class Replica:
    """One AI-steered campaign: DeepDriveSim's DDSimManager with its MiniApps workflow.

    Simulations run from a queue, at most ``max_sim_batch`` at once.  Whenever
    ``train_every_n_sims`` new simulations have completed, the campaign trains a model
    (optionally cancelling running simulations to free their slots; those are re-queued),
    runs selection, which queues ``sims_per_selection`` new simulations, and scores the
    running simulations with a prediction task: those below ``prediction_threshold`` are
    cancelled for good.  A failed simulation is re-run up to ``max_retries`` times.  The
    campaign ends when every queued simulation has completed, been cancelled or failed.

    Sim lifecycle
    -------------
    submitted  -> registered_sims  (task is running)
    completed  -> completed_sims   (task finished successfully)
    cancelled for resources        -> re-queued
    cancelled by prediction        -> counted as completed once the cancel is confirmed
    failed ``max_retries`` times   -> failed_sims
    """

    def __init__(self, cfg, flow, logger, name, home_dir, on_ready=None):
        camp = cfg["campaign"]
        self.flow = flow
        self.logger = logger
        self.name = name
        self.debug = bool(cfg.get("debug", False))
        self._on_ready = on_ready  # called once miniapps_data_ready sims are done

        self.registered_sims = OrderedDict()  # running: {sim_idx: task future}
        self.sim_task_queue = asyncio.Queue()  # pending sim inputs
        self.completed_sims: set = set()
        self.failed_sims: set = set()
        self.sim_predictions = {}
        self.sim_inputs = {}
        # sims killed by prediction: on their cancel they count as completed instead of
        # being re-queued like a sim cancelled to free resources
        self._perm_cancelled: set = set()
        self._retry_counts: dict = {}
        self.shutting_down = asyncio.Event()
        self.run_workflow = True

        self.max_sim_batch = int(camp.get("max_sim_batch", 4))
        self.training_cores = int(camp.get("training_cores", 1))
        self.sim_batch_size = self.max_sim_batch + self.training_cores
        self.max_retries = int(camp.get("max_retries", 2))
        self.free_resources_for_train = bool(camp.get("free_resources_for_train", True))
        self.total_num_sim = int(camp.get("total_num_sim", 25))
        self.sims_per_selection = int(camp.get("sims_per_selection", 2))
        self.max_total_sims = int(camp.get("max_total_sims", self.total_num_sim * 3))
        self.prediction_threshold = float(camp.get("prediction_threshold", 0.5))
        self.miniapps_data_ready = int(camp.get("miniapps_data_ready", 3))
        self._data_ready_signaled = False
        # new completed sims (since the last training run) to wait for; counts
        # prediction-cancelled sims too
        self.train_every_n_sims = int(
            camp.get("train_every_n_sims", camp.get("miniapps_data_ready", 3))
        )
        self._sims_at_last_train = 0
        self.sleep_time = float(camp.get("sleep_time", 20))

        self.iteration = 0
        self.phase = int(cfg.get("simulation", {}).get("phase", 0))
        self.num_step = int(cfg.get("simulation", {}).get("num_step", 1000))
        self.num_epochs = int(cfg.get("training", {}).get("num_epochs", 1000))
        self.num_mult = int(cfg.get("prediction", {}).get("num_mult", 1))

        self.engine = cfg.get("engine", "concurrent")
        self.gpus_per_node = int(cfg.get("dragon", {}).get("gpus_per_node", 4))
        self.gpu_id = int(cfg.get("dragon", {}).get("gpu_id", 0))

        self.home_dir = Path(home_dir) / name
        shutil.rmtree(self.home_dir, ignore_errors=True)
        self.sim_output_dir = self._ensure_dir(self.home_dir / "sim_output")
        self.model_dir = self._ensure_dir(self.home_dir / "model_output" / "train")
        self.prediction_dir = self._ensure_dir(self.home_dir / "model_output" / "predict")
        self.prediction_file = self.home_dir / "predictions.yaml"

        default_exe = os.path.expandvars(cfg.get("executable") or "") or sys.executable

        def exe(key):
            value = cfg.get(key)
            return os.path.expandvars(value) if value else default_exe

        self.sim_executable = exe("sim_executable")
        self.train_executable = exe("train_executable")
        self.predict_executable = exe("predict_executable")
        self.selection_executable = exe("selection_executable")

        self.register_tasks()

    @staticmethod
    def _ensure_dir(path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------ commands
    def _sim_cmd(self, sim_idx):
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--instance_index {sim_idx} "
            f"--phase {self.phase} "
            f"--num_step {self.num_step} "
        )
        return f"{self.sim_executable} {TASKS}/simulation.py {args}"

    def _training_cmd(self):
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--model_dir {self.model_dir} "
            f"--instance_index {self.iteration} "
            f"--phase {self.phase} "
            f"--num_epochs {self.num_epochs}"
        )
        return f"{self.train_executable} {TASKS}/training.py {args}"

    def _prediction_cmd(self):
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--model_dir {self.prediction_dir} "
            f"--instance_index {self.iteration} "
            f"--iteration {self.iteration} "
            f"--phase {self.phase} "
            f"--num_epochs {self.num_epochs} "
            f"--num_mult_outlier 1 "
            f"--num_mult {self.num_mult} "
            f"--output_file {self.prediction_file}"
        )
        return f"{self.predict_executable} {TASKS}/agent.py {args}"

    def _selection_cmd(self):
        args = (
            f"--data_root_dir {self.sim_output_dir} "
            f"--instance_index {self.iteration} "
            f"--phase {self.phase}"
        )
        return f"{self.selection_executable} {TASKS}/selection.py {args}"

    # --------------------------------------------------------------------- tasks
    def task_descriptions(self):
        """(simulation, training, prediction, selection) task descriptions.

        On Dragon, GPU affinity is pinned through a Policy: gpu_id is kept for training
        and prediction, simulations share the other GPUs, selection is one process with
        no GPU.  The Concurrent backend takes plain cpus/gpus counts.
        """
        if self.engine == "dragon":
            from dragon.infrastructure.policy import Policy

            sim_gpus = [g for g in range(self.gpus_per_node) if g != self.gpu_id]
            # one GPU on the node: no spare GPU, so Dragon places simulations freely
            sim_policy = Policy(gpu_affinity=sim_gpus) if sim_gpus else Policy()
            train_policy = Policy(gpu_affinity=[self.gpu_id])
            return (
                {"process_template": {"policy": sim_policy}},
                {"process_template": {"policy": train_policy}},
                {"process_template": {"policy": train_policy}},
                {"process_template": {"policy": Policy()}},
            )
        return (
            {"cpus": 1},
            {"cpus": self.training_cores, "gpus": 1},
            {"cpus": 1, "gpus": 1},
            {"cpus": 1},
        )

    def register_tasks(self):
        sim_desc, train_desc, pred_desc, sel_desc = self.task_descriptions()

        @self.flow.executable_task(capture_stdio=True)
        async def simulation(task_description=sim_desc, **kwargs):
            return self._sim_cmd(kwargs["sim_inputs"]["sim_idx"])

        @self.flow.executable_task(capture_stdio=True)
        async def training(task_description=train_desc):
            return self._training_cmd()

        @self.flow.executable_task(capture_stdio=True)
        async def prediction(task_description=pred_desc):
            return self._prediction_cmd()

        @self.flow.executable_task(capture_stdio=True)
        async def selection(task_description=sel_desc):
            return self._selection_cmd()

        self.simulation = simulation
        self.training = training
        self.prediction = prediction
        self.selection = selection

    # ------------------------------------------------------------ sim lifecycle
    def _on_sim_done(self, task, sim_idx):
        """Done-callback of every simulation task: free its slot, then sort it out."""
        self.registered_sims.pop(sim_idx, None)
        self.sim_batch_size += 1
        if self.max_sim_batch > 0:
            self.sim_batch_size = min(self.sim_batch_size, self.max_sim_batch)

        if task.cancelled():
            if sim_idx in self._perm_cancelled:
                # confirmed prediction kill: count it now that the task is gone
                self._perm_cancelled.discard(sim_idx)
                self.completed_sims.add(sim_idx)
            else:
                self.logger.info(f"{self.name}: sim {sim_idx} cancelled for resources, re-queuing")
                asyncio.ensure_future(self.add_sims_to_queue([sim_idx]))
            return
        # finished (or failed), possibly before a prediction cancel took effect
        self._perm_cancelled.discard(sim_idx)
        exc = task.exception()
        if exc is None:
            self.completed_sims.add(sim_idx)
            self.logger.debug(f"{self.name}: sim {sim_idx} completed")
            return
        retries = self._retry_counts.get(sim_idx, 0)
        if retries < self.max_retries:
            self._retry_counts[sim_idx] = retries + 1
            self.logger.warning(
                f"{self.name}: sim {sim_idx} failed (attempt {retries + 1}"
                f"/{self.max_retries}, re-queuing): {exc}"
            )
            asyncio.ensure_future(self.add_sims_to_queue([sim_idx]))
        else:
            self._retry_counts.pop(sim_idx, None)
            self.failed_sims.add(sim_idx)
            self.logger.error(
                f"{self.name}: sim {sim_idx} permanently failed after "
                f"{self.max_retries} retries: {exc}"
            )

    async def init_sim_queue(self):
        for sim_idx in range(self.total_num_sim):
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.sim_inputs[sim_idx] = sim_idx

    async def add_sims_to_queue(self, resubmitted_sims):
        for sim_idx in resubmitted_sims:
            if sim_idx not in self.sim_inputs:
                raise ValueError(f"Unable to add sim {sim_idx} to queue")
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.logger.info(f"{self.name}: re-added sim {sim_idx} to the queue")

    async def submit_sims(self):
        """Take inputs from the queue and start them while there are free slots."""
        while not self.shutting_down.is_set():
            if self.sim_batch_size <= 0:
                await asyncio.sleep(1)
                continue
            submitted = 0
            for _ in range(min(self.sim_batch_size, self.sim_task_queue.qsize())):
                try:
                    sim_inputs = self.sim_task_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                sim_idx = sim_inputs["sim_idx"]
                task = self.simulation(sim_inputs=sim_inputs)
                task.add_done_callback(lambda t, sid=sim_idx: self._on_sim_done(t, sid))
                self.registered_sims[sim_idx] = task
                submitted += 1
            if submitted:
                self.logger.debug(f"{self.name}: submitted {submitted} simulation(s)")
                self.sim_batch_size -= submitted
            await asyncio.sleep(0.1)

    async def free_resources_for_training(self):
        """Cancel up to training_cores running sims (they are re-queued), once."""
        cancelled = 0
        for sim_idx in list(self.registered_sims)[: self.training_cores]:
            task = self.registered_sims.get(sim_idx)
            if task is not None and not task.done():
                self.logger.info(
                    f"{self.name}: cancelling sim {sim_idx} to free resources for training"
                )
                task.cancel()
                cancelled += 1
        self.sim_batch_size -= cancelled
        self.free_resources_for_train = False

    # ------------------------------------------------------------------ steering
    async def check_train_status(self):
        n_new = len(self.completed_sims) - self._sims_at_last_train
        if n_new >= self.train_every_n_sims:
            return True
        # nothing running or queued: no new data will ever arrive
        if not self.registered_sims and self.sim_task_queue.empty():
            return True
        self.logger.info(
            f"{self.name}: waiting for training data: {n_new}/{self.train_every_n_sims} new sims"
        )
        return False

    async def monitor_training_data(self):
        while not await self.check_train_status():
            await asyncio.sleep(self.sleep_time)
        self.logger.info(f"{self.name}: training data ready")

    async def train_model(self):
        """Train, run selection, and queue the simulations selection seeds."""
        self._sims_at_last_train = len(self.completed_sims)
        self.iteration += 1
        self.logger.debug(
            f"{self.name}: training iteration {self.iteration}, "
            f"{len(self.registered_sims)} simulation(s) running"
        )
        await self.training()
        await self.selection()
        if self.total_num_sim >= self.max_total_sims:
            self.logger.debug(f"{self.name}: max_total_sims ({self.max_total_sims}) reached")
            return
        n_new = min(self.sims_per_selection, self.max_total_sims - self.total_num_sim)
        for sim_idx in range(self.total_num_sim, self.total_num_sim + n_new):
            await self.sim_task_queue.put({"sim_idx": sim_idx})
            self.sim_inputs[sim_idx] = sim_idx
        self.total_num_sim += n_new
        self.logger.debug(
            f"{self.name}: selection seeded {n_new} sim(s) (total_num_sim {self.total_num_sim})"
        )

    async def evaluate_simulations(self):
        """Score the sims with the prediction task; it writes prediction_file."""
        await self.prediction()
        try:
            with open(self.prediction_file) as f:
                self.sim_predictions = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError) as exc:
            self.logger.error(
                f"{self.name}: prediction file missing or unreadable: {exc}; no sims cancelled"
            )
            self.sim_predictions = {}

    def stop_simulation(self, prediction):
        return prediction < self.prediction_threshold

    async def cancel_sims(self):
        """Cancel, for good, the running sims whose prediction is below the threshold."""
        cancelled = []
        for sim_idx, pred in self.sim_predictions.items():
            self.logger.debug(f"{self.name}: sim {sim_idx} prediction {pred}")
            if sim_idx in self.registered_sims and self.stop_simulation(pred):
                self._perm_cancelled.add(sim_idx)
                task = self.registered_sims[sim_idx]
                task.cancel()
                cancelled.append(task)
                self.logger.info(f"{self.name}: sim {sim_idx} cancelled (prediction score {pred})")
        # let their done-callbacks run before finalize_results counts them
        if cancelled:
            await asyncio.gather(*cancelled, return_exceptions=True)

    async def finalize_results(self):
        n_done = len(self.completed_sims) + len(self.failed_sims)
        if not self._data_ready_signaled and n_done >= self.miniapps_data_ready:
            self._data_ready_signaled = True
            self.logger.info(
                f"{self.name}: {n_done} sims completed, ready for downstream workflows"
            )
            if self._on_ready is not None:
                result = self._on_ready()
                if asyncio.iscoroutine(result):
                    await result
        if n_done >= self.total_num_sim:
            self.shutting_down.set()
            self.run_workflow = False
            self.logger.info(f"{self.name}: all {n_done} sims done")
        else:
            self.logger.debug(f"{self.name}: {n_done} of {self.total_num_sim} sims done")

    async def run(self):
        """Submit sims, train, evaluate, cancel, finalize: until every sim is done."""
        await self.init_sim_queue()
        submit_task = asyncio.create_task(self.submit_sims())
        try:
            while self.run_workflow:
                await self.monitor_training_data()
                # sims are running now: free slots for training (DeepDriveSim #30)
                if self.free_resources_for_train:
                    await self.free_resources_for_training()
                await self.train_model()
                await self.evaluate_simulations()
                await self.cancel_sims()
                await self.finalize_results()
                await asyncio.sleep(1)
        finally:
            self.shutting_down.set()
            submit_task.cancel()
            try:
                await submit_task
            except (asyncio.CancelledError, Exception):
                pass
            if self.registered_sims:
                for task in list(self.registered_sims.values()):
                    task.cancel()
                await asyncio.gather(*self.registered_sims.values(), return_exceptions=True)
        return {
            "completed": len(self.completed_sims),
            "failed": len(self.failed_sims),
            "trainings": self.iteration,
        }

async def run_miniapp(cfg):
    logger = logging.getLogger(__name__)
    init_default_logger(logging.DEBUG if cfg.get("debug") else logging.INFO)

    if cfg["engine"] == "dragon":
        import multiprocessing as mp
        mp.set_start_method("dragon")
        from rhapsody.backends import DragonExecutionBackend
        backend = await DragonExecutionBackend()
    elif cfg["engine"] == "concurrent":
        from rhapsody.backends import ConcurrentExecutionBackend
        backend = await ConcurrentExecutionBackend()
    else:
        raise ValueError(f"backend {cfg['engine']!r}: expected 'dragon' or 'concurrent'")
    flow = await WorkflowEngine.create(backend=backend)
    telemetry = await flow.start_telemetry(checkpoint_path="telemetry")
    app = MiniApp(flow, telemetry)
    try:
        try:
            async with app, flow.workflow_scope("ddsim"):
                await miniapp_workflow(cfg, flow, logger)
        finally:
            try:
                await flow.shutdown()
            finally:
                await telemetry.stop()
                app.verify()
    finally:
        # delete what the campaigns wrote, unless the config keeps it
        if not cfg.get("outputs", {}).get("keep"):
            shutil.rmtree(cfg.get("outputs", {}).get("dir", "ddsim_output"), ignore_errors=True)

async def miniapp_workflow(cfg, flow, logger):
    home = Path(cfg.get("outputs", {}).get("dir", "ddsim_output"))
    replicas = [
        Replica(cfg, flow, logger, name=f"min{i + 1}", home_dir=home)
        for i in range(int(cfg["campaign"].get("num_replicas", 4)))
    ]
    results = await asyncio.gather(*(r.run() for r in replicas))
    for replica, result in zip(replicas, results):
        logger.info(
            f"{replica.name}: {result['completed']} sims completed, "
            f"{result['failed']} failed, {result['trainings']} training round(s)"
        )

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DDSim (AI-steered ensemble) Mini-App")
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--backend", choices=["dragon", "concurrent"],
                    default=os.environ.get("DDSIM_BACKEND", "concurrent"),
                    help="execution backend (default: $DDSIM_BACKEND, else concurrent)")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    cfg["engine"] = args.backend
    t = Timer().start()
    asyncio.run(run_miniapp(cfg))
    print(f"DONE in {t.stop():.3f}s")

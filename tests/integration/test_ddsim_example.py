"""The DDSim example (``examples/ddsim/``): the campaign logic of its ``Replica``.

The tests drive a ``Replica`` with a stand-in for the engine (``FakeFlow``), so they need
no backend and run in seconds.  They are ported from DeepDriveSim's
``tests/unit/test_miniapps_workflow.py`` and ``tests/unit/test_ddmd_manager.py`` (9ff5c82).
The example itself runs end to end in the equivalence harness (``ddsim_example``), whose
tiny config is chosen so the steering does not depend on timing; the timing-dependent
paths (re-queue, prediction kills, seeding, retries) are tested here, with the guards
the example adds: config validation, safe deletion of its outputs, re-run steering
tasks, and task scripts that read only files that exist (``TestTaskScripts`` runs them).
"""

import asyncio
import functools
import importlib.util
import inspect
import logging
import subprocess
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("radical.asyncflow")

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "examples" / "ddsim" / "miniapp_ddsim.py"


def _load():
    spec = importlib.util.spec_from_file_location("miniapp_ddsim", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ddsim = _load()


class FakeFlow:
    """Stands in for the WorkflowEngine: each task call is an asyncio task.

    ``hold``: sim indices whose first simulation attempt runs until it is cancelled.
    ``fail``: sim index, or task name ("training", ...) -> number of attempts that
    raise before one succeeds.
    ``effects``: task name -> callable run when the task finishes (e.g. writing
    the prediction file).
    """

    def __init__(self):
        self.calls = []  # (task name, command)
        self.descriptions = {}
        self.hold = set()
        self.fail = {}
        self.effects = {}

    def executable_task(self, **_options):
        def decorate(func):
            name = func.__name__
            self.descriptions[name] = inspect.signature(func).parameters["task_description"].default

            async def body(*args, **kwargs):
                command = await func(*args, **kwargs)
                self.calls.append((name, command))
                sim_idx = kwargs.get("sim_inputs", {}).get("sim_idx")
                if name == "simulation" and sim_idx in self.hold:
                    self.hold.discard(sim_idx)
                    await asyncio.Event().wait()  # until cancelled
                if name == "simulation" and self.fail.get(sim_idx, 0) > 0:
                    self.fail[sim_idx] -= 1
                    raise RuntimeError(f"sim {sim_idx} failed")
                if name != "simulation" and self.fail.get(name, 0) > 0:
                    self.fail[name] -= 1
                    raise RuntimeError(f"{name} failed")
                if name in self.effects:
                    self.effects[name]()
                return command

            def call(*args, **kwargs):
                return asyncio.ensure_future(body(*args, **kwargs))

            call.__name__ = name
            return call

        return decorate

    def count(self, name):
        return sum(1 for n, _ in self.calls if n == name)


def make_cfg(**campaign):
    cfg = {
        "engine": "concurrent",
        "campaign": {
            "num_replicas": 1,
            "total_num_sim": 4,
            "max_total_sims": 6,
            "sims_per_selection": 2,
            "max_sim_batch": 2,
            "training_cores": 1,
            "free_resources_for_train": False,
            "train_every_n_sims": 2,
            "miniapps_data_ready": 2,
            "prediction_threshold": 0.5,
            "max_retries": 2,
            "sleep_time": 0.01,
        },
        "simulation": {"phase": 0, "num_step": 7},
        "training": {"num_epochs": 5},
        "prediction": {"num_mult": 3},
        "dragon": {"gpus_per_node": 4, "gpu_id": 0},
        "executable": "",
    }
    cfg["campaign"].update(campaign)
    return cfg


def make_replica(tmp_path, cfg=None, flow=None, **kwargs):
    return ddsim.Replica(
        cfg or make_cfg(),
        flow or FakeFlow(),
        logging.getLogger("test_ddsim_example"),
        name="min1",
        home_dir=tmp_path,
        **kwargs,
    )


def run(coro):
    return asyncio.run(coro)


async def settle():
    """Let pending callbacks and the tasks they schedule run."""
    for _ in range(5):
        await asyncio.sleep(0)


# --------------------------------------------------------------------------- commands
class TestCommands:
    def test_sim_cmd(self, tmp_path):
        r = make_replica(tmp_path)
        cmd = r._sim_cmd(3)
        assert "tasks/simulation.py" in cmd
        assert "--instance_index 3 " in cmd
        assert "--phase 0 " in cmd
        assert "--num_step 7 " in cmd
        assert cmd.startswith(sys.executable + " ")

    def test_training_cmd_reads_iteration_at_call_time(self, tmp_path):
        r = make_replica(tmp_path)
        assert "--instance_index 0 " in r._training_cmd()
        r.iteration = 2
        cmd = r._training_cmd()
        assert "--instance_index 2 " in cmd
        assert "--num_epochs 5" in cmd
        assert "tasks/training.py" in cmd

    def test_training_and_prediction_write_to_their_own_dirs(self, tmp_path):
        r = make_replica(tmp_path)
        assert r.model_dir != r.sim_output_dir
        assert r.prediction_dir != r.model_dir
        assert f"--model_dir {r.model_dir} " in r._training_cmd()
        assert f"--model_dir {r.prediction_dir} " in r._prediction_cmd()

    def test_prediction_cmd(self, tmp_path):
        r = make_replica(tmp_path)
        r.iteration = 4
        cmd = r._prediction_cmd()
        assert "tasks/agent.py" in cmd
        assert "--iteration 4 " in cmd
        assert f"--output_file {r.prediction_file}" in cmd
        # num_mult comes from prediction.num_mult, not from num_epochs (DeepDriveSim #26)
        assert "--num_mult 3 " in cmd

    def test_selection_cmd(self, tmp_path):
        r = make_replica(tmp_path)
        r.iteration = 1
        cmd = r._selection_cmd()
        assert "tasks/selection.py" in cmd
        assert "--instance_index 1 " in cmd

    def test_selection_reads_the_model_and_writes_its_own_dir(self, tmp_path):
        # it used to read and overwrite phase<N>/data_0_<iteration>.h5: a sim's output
        r = make_replica(tmp_path)
        cmd = r._selection_cmd()
        assert f"--model_dir {r.model_dir} " in cmd
        assert f"--output_dir {r.selection_dir} " in cmd
        assert r.selection_dir not in (r.sim_output_dir, r.model_dir, r.prediction_dir)

    def test_prediction_reads_the_trained_model(self, tmp_path):
        r = make_replica(tmp_path)
        assert f"--train_dir {r.model_dir} " in r._prediction_cmd()

    def test_num_mult_outlier_is_configurable(self, tmp_path):
        cfg = make_cfg()
        assert "--num_mult_outlier 1 " in make_replica(tmp_path, cfg)._prediction_cmd()
        cfg["prediction"]["num_mult_outlier"] = 4
        assert "--num_mult_outlier 4 " in make_replica(tmp_path, cfg)._prediction_cmd()

    def test_training_reads_a_completed_sims_checkpoint(self, tmp_path):
        r = make_replica(tmp_path)
        assert r.data_sim() is None
        r.iteration = 2
        r.completed_sims = {0, 1, 2}
        r.finished_sims = {0, 1, 2}
        assert "--sim_index 2 " in r._training_cmd()  # sim <iteration>, as DeepDriveSim
        r.finished_sims = {0, 1}  # sim 2 was killed by prediction
        assert r.data_sim() == 1
        r.finished_sims = set()  # only prediction kills: their checkpoint exists
        assert r.data_sim() == 2
        r.iteration = 5
        assert r.data_sim() == 2

    def test_task_scripts_exist(self):
        for script in ("simulation", "training", "agent", "selection"):
            assert (ddsim.TASKS / f"{script}.py").is_file()

    def test_executable_expands_env_and_per_task_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VENV_PY", "/venv/bin/python")
        cfg = make_cfg()
        cfg["executable"] = "$VENV_PY"
        cfg["train_executable"] = "/other/python"
        r = make_replica(tmp_path, cfg)
        assert r.sim_executable == "/venv/bin/python"
        assert r.train_executable == "/other/python"

    def test_replica_dir_is_cleaned_at_start(self, tmp_path):
        stale = tmp_path / "min1" / "stale.txt"
        stale.parent.mkdir(parents=True)
        stale.write_text("old run")
        make_replica(tmp_path)
        assert not stale.exists()


# ------------------------------------------------------------------ task descriptions
class TestTaskDescriptions:
    def test_concurrent(self, tmp_path):
        flow = FakeFlow()
        make_replica(tmp_path, flow=flow)
        assert flow.descriptions["simulation"] == {"cpus": 1}
        assert flow.descriptions["training"] == {"cpus": 1, "gpus": 1}
        assert flow.descriptions["prediction"] == {"cpus": 1, "gpus": 1}
        assert flow.descriptions["selection"] == {"cpus": 1}

    @pytest.fixture()
    def dragon_policy(self, monkeypatch):
        class Policy:
            def __init__(self, gpu_affinity=None):
                self.gpu_affinity = gpu_affinity

        module = types.ModuleType("dragon.infrastructure.policy")
        module.Policy = Policy
        for name in ("dragon", "dragon.infrastructure"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "dragon.infrastructure.policy", module)

    def _dragon(self, tmp_path, gpus_per_node, gpu_id):
        cfg = make_cfg()
        cfg["engine"] = "dragon"
        cfg["dragon"] = {"gpus_per_node": gpus_per_node, "gpu_id": gpu_id}
        flow = FakeFlow()
        make_replica(tmp_path, cfg, flow)
        return {k: v["process_template"]["policy"] for k, v in flow.descriptions.items()}

    def test_training_and_prediction_use_gpu_id(self, tmp_path, dragon_policy):
        policies = self._dragon(tmp_path, 4, 2)
        assert policies["training"].gpu_affinity == [2]
        assert policies["prediction"].gpu_affinity == [2]

    def test_simulations_use_the_other_gpus(self, tmp_path, dragon_policy):
        assert self._dragon(tmp_path, 4, 2)["simulation"].gpu_affinity == [0, 1, 3]

    def test_single_gpu_node_places_simulations_freely(self, tmp_path, dragon_policy):
        assert self._dragon(tmp_path, 1, 0)["simulation"].gpu_affinity is None

    def test_selection_is_one_process_without_gpu(self, tmp_path, dragon_policy):
        assert self._dragon(tmp_path, 4, 0)["selection"].gpu_affinity is None

    def test_cpu_node_pins_nothing(self, tmp_path, dragon_policy):
        # gpus_per_node 0: Dragon would otherwise wait for a GPU that does not exist
        policies = self._dragon(tmp_path, 0, 0)
        assert all(p.gpu_affinity is None for p in policies.values())


# ------------------------------------------------------------------- training trigger
class TestCheckTrainStatus:
    def test_below_threshold_waits(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            await r.init_sim_queue()
            r.completed_sims = {0}
            return await r.check_train_status()

        assert run(go()) is False

    def test_threshold_reached(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            await r.init_sim_queue()
            r.completed_sims = {0, 1}
            return await r.check_train_status()

        assert run(go()) is True

    def test_counts_only_sims_since_last_training(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            await r.init_sim_queue()
            r.completed_sims = {0, 1}
            r._sims_at_last_train = 2
            first = await r.check_train_status()
            r.completed_sims |= {2, 3}
            return first, await r.check_train_status()

        assert run(go()) == (False, True)

    def test_nothing_running_or_queued_trains_anyway(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)  # queue empty, nothing registered
            return await r.check_train_status()

        assert run(go()) is True

    def test_defaults_to_miniapps_data_ready(self, tmp_path):
        cfg = make_cfg(miniapps_data_ready=5)
        del cfg["campaign"]["train_every_n_sims"]
        assert make_replica(tmp_path, cfg).train_every_n_sims == 5


# -------------------------------------------------------------------- queue and exit
class TestQueueAndFinalize:
    def test_init_sim_queue(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            await r.init_sim_queue()
            return r.sim_task_queue.qsize(), sorted(r.sim_inputs)

        assert run(go()) == (4, [0, 1, 2, 3])

    def test_unknown_sim_cannot_be_requeued(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            await r.add_sims_to_queue([9])

        with pytest.raises(ValueError):
            run(go())

    def test_exit_counts_completed_and_failed(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            r.completed_sims = {0, 1, 2}
            await r.finalize_results()
            still_running = r.run_workflow
            r.failed_sims = {3}
            await r.finalize_results()
            return still_running, r.run_workflow, r.shutting_down.is_set()

        assert run(go()) == (True, False, True)

    @pytest.mark.parametrize("is_async", [False, True])
    def test_on_ready_called_once(self, tmp_path, is_async):
        calls = []

        def on_ready():
            calls.append(1)

        async def on_ready_async():
            calls.append(1)

        async def go():
            r = make_replica(tmp_path, on_ready=on_ready_async if is_async else on_ready)
            r.completed_sims = {0}
            await r.finalize_results()
            r.completed_sims = {0, 1}
            await r.finalize_results()
            r.completed_sims = {0, 1, 2}
            await r.finalize_results()

        run(go())
        assert calls == [1]


# --------------------------------------------------------------------- sim lifecycle
class TestSimLifecycle:
    def test_submit_respects_free_slots(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.hold = {0, 1, 2, 3}
            r = make_replica(tmp_path, flow=flow)
            await r.init_sim_queue()
            submit = asyncio.create_task(r.submit_sims())
            await asyncio.sleep(0.3)
            running = sorted(r.registered_sims)
            r.shutting_down.set()
            submit.cancel()
            for t in r.registered_sims.values():
                t.cancel()
            return running, r.sim_batch_size

        # max_sim_batch + training_cores slots at the start: until a sim ends, sims also
        # use the training slots (DeepDriveSim's design; free_resources_for_train)
        assert run(go()) == ([0, 1, 2], 0)

    def test_completed_sim_frees_its_slot_capped(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            await r.init_sim_queue()
            task = r.simulation(sim_inputs={"sim_idx": 0})
            task.add_done_callback(lambda t: r._on_sim_done(t, 0))
            r.registered_sims[0] = task
            r.sim_batch_size = 2
            await task
            await settle()
            return r.completed_sims, r.registered_sims, r.sim_batch_size

        completed, registered, batch = run(go())
        assert completed == {0} and not registered
        assert batch == 2  # capped at max_sim_batch

    def test_failed_sim_is_retried_then_counted_failed(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.fail = {0: 3}  # fails more often than max_retries allows
            r = make_replica(tmp_path, flow=flow)
            r.sim_inputs[0] = 0
            for _ in range(3):
                task = r.simulation(sim_inputs={"sim_idx": 0})
                task.add_done_callback(lambda t: r._on_sim_done(t, 0))
                await asyncio.gather(task, return_exceptions=True)
                await settle()
            return r.sim_task_queue.qsize(), r.failed_sims, r.completed_sims

        requeued, failed, completed = run(go())
        assert requeued == 2  # max_retries re-runs
        assert failed == {0} and not completed

    def _cancelled(self):
        future = asyncio.get_running_loop().create_future()
        future.cancel()
        return future

    def test_requeue_is_immediate(self, tmp_path):
        # no window in which the sim is neither running nor queued
        async def go():
            r = make_replica(tmp_path)
            r.sim_inputs[1] = 1
            r._on_sim_done(self._cancelled(), 1)
            return r.sim_task_queue.qsize()

        assert run(go()) == 1

    def test_cancel_at_shutdown_is_not_requeued(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)
            r.sim_inputs[1] = 1
            r.shutting_down.set()
            r._on_sim_done(self._cancelled(), 1)
            return r.sim_task_queue.qsize(), r.completed_sims

        assert run(go()) == (0, set())

    def test_resource_cancel_requeues(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.hold = {1}
            r = make_replica(tmp_path, flow=flow)
            r.sim_inputs[1] = 1
            task = r.simulation(sim_inputs={"sim_idx": 1})
            task.add_done_callback(lambda t: r._on_sim_done(t, 1))
            r.registered_sims[1] = task
            await settle()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await settle()
            return r.sim_task_queue.qsize(), r.completed_sims

        assert run(go()) == (1, set())


# ---------------------------------------------------------------- freeing resources
class TestFreeResourcesForTraining:
    def test_no_running_sims_changes_nothing_but_the_flag(self, tmp_path):
        async def go():
            r = make_replica(tmp_path, make_cfg(free_resources_for_train=True))
            before = r.sim_batch_size
            await r.free_resources_for_training()
            return before, r.sim_batch_size, r.free_resources_for_train

        before, after, flag = run(go())
        assert after == before and flag is False

    def test_cancels_up_to_training_cores_running_sims(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.hold = {0, 1, 2}
            r = make_replica(tmp_path, make_cfg(training_cores=2), flow)
            for i in range(3):
                r.sim_inputs[i] = i
                task = r.simulation(sim_inputs={"sim_idx": i})
                task.add_done_callback(lambda t, sid=i: r._on_sim_done(t, sid))
                r.registered_sims[i] = task
            await settle()
            r.sim_batch_size = 0
            await r.free_resources_for_training()
            await settle()
            remaining = sorted(r.registered_sims)
            for t in list(r.registered_sims.values()):
                t.cancel()
            return remaining, r.sim_task_queue.qsize()

        remaining, requeued = run(go())
        assert remaining == [2]
        assert requeued == 2

    def test_dragon_cancels_nothing(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.hold = {0}
            r = make_replica(tmp_path, make_cfg(free_resources_for_train=True), flow)
            r.engine = "dragon"  # descriptions are built; only the engine name matters here
            task = r.simulation(sim_inputs={"sim_idx": 0})
            r.registered_sims[0] = task
            await settle()
            await r.free_resources_for_training()
            alive = not task.done()
            task.cancel()
            return alive, r.free_resources_for_train

        assert run(go()) == (True, False)

    def test_counts_only_running_tasks(self, tmp_path):
        async def go():
            flow = FakeFlow()
            r = make_replica(tmp_path, make_cfg(training_cores=2), flow)
            done = r.simulation(sim_inputs={"sim_idx": 0})
            await done
            r.registered_sims[0] = done  # finished, not yet unregistered
            r.sim_batch_size = 3
            await r.free_resources_for_training()
            return r.sim_batch_size

        assert run(go()) == 3


# ---------------------------------------------------------------- prediction kills
class TestCancelSims:
    def test_low_score_running_sim_is_counted_once(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.hold = {0, 1}
            r = make_replica(tmp_path, flow=flow)
            for i in (0, 1):
                task = r.simulation(sim_inputs={"sim_idx": i})
                task.add_done_callback(lambda t, sid=i: r._on_sim_done(t, sid))
                r.registered_sims[i] = task
            await settle()
            r.sim_predictions = {0: 0.1, 1: 0.9, 7: 0.0}  # 7 is not running
            await r.cancel_sims()
            await settle()
            kept = sorted(r.registered_sims)
            for t in list(r.registered_sims.values()):
                t.cancel()
            return kept, r.completed_sims, r.sim_task_queue.qsize()

        kept, completed, requeued = run(go())
        assert kept == [1]
        assert completed == {0}
        assert requeued == 0  # a prediction kill is not re-run

    def test_threshold_is_configurable(self, tmp_path):
        r = make_replica(tmp_path, make_cfg(prediction_threshold=0.2))
        assert r.stop_simulation(0.1) and not r.stop_simulation(0.3)

    def test_unreadable_prediction_file_cancels_nothing(self, tmp_path):
        async def go():
            r = make_replica(tmp_path)  # the fake prediction task writes no file
            r.sim_predictions = {0: 0.0}
            await r.evaluate_simulations()
            return r.sim_predictions

        assert run(go()) == {}


# ------------------------------------------------------------------------ selection
class TestTrainModel:
    def test_trains_selects_and_seeds(self, tmp_path):
        async def go():
            flow = FakeFlow()
            r = make_replica(tmp_path, flow=flow)
            await r.init_sim_queue()
            r.completed_sims = {0, 1}
            await r.train_model()
            return flow, r

        flow, r = run(go())
        assert [n for n, _ in flow.calls] == ["training", "selection"]
        assert r.iteration == 1 and r._sims_at_last_train == 2
        assert r.total_num_sim == 6 and r.sim_task_queue.qsize() == 6

    def test_seeding_stops_at_max_total_sims(self, tmp_path):
        async def go():
            r = make_replica(tmp_path, make_cfg(max_total_sims=5))
            await r.init_sim_queue()
            await r.train_model()
            await r.train_model()
            return r.total_num_sim, r.sim_task_queue.qsize()

        assert run(go()) == (5, 5)


# -------------------------------------------------------------------- steering tasks
class TestSteeringTasks:
    def test_failed_training_is_rerun(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.fail = {"training": 1}
            r = make_replica(tmp_path, flow=flow)
            await r.train_model()
            return flow.count("training"), flow.count("selection")

        assert run(go()) == (2, 1)

    @pytest.mark.parametrize("stage", ["training", "selection", "prediction"])
    def test_stage_failing_every_time_stops_the_campaign(self, tmp_path, stage):
        async def go():
            flow = FakeFlow()
            flow.fail = {stage: 99}
            r = make_replica(tmp_path, make_cfg(total_num_sim=2, max_total_sims=2), flow)
            flow.effects["prediction"] = lambda: r.prediction_file.write_text("{}\n")
            with pytest.raises(ddsim.SteeringTaskError, match=stage):
                await r.run()
            return flow.count(stage), r.registered_sims

        attempts, registered = run(go())
        assert attempts == 3  # max_retries re-runs
        assert not registered

    def test_failing_campaign_stops_the_others(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.fail = {"training": 99}
            cfg = make_cfg(num_replicas=2, total_num_sim=2, max_total_sims=2)
            cfg["outputs"] = {"dir": str(tmp_path / "out")}
            with pytest.raises(ddsim.SteeringTaskError):
                await ddsim.miniapp_workflow(cfg, flow, logging.getLogger("t"))
            await settle()
            return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

        assert run(go()) == []  # nothing left running


# ----------------------------------------------------------------------- whole campaign
class TestRun:
    def test_campaign_runs_to_the_end(self, tmp_path):
        async def go():
            flow = FakeFlow()
            r = make_replica(tmp_path, make_cfg(total_num_sim=3, max_total_sims=3), flow)
            flow.effects["prediction"] = lambda: r.prediction_file.write_text("{}\n")
            result = await r.run()
            return flow, result

        flow, result = run(go())
        assert result["completed"] == 3 and result["failed"] == 0
        assert flow.count("simulation") == 3
        assert flow.count("training") == result["trainings"] >= 1

    def test_sim_cancelled_for_training_runs_again(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.hold = {2}  # still running when the first training starts
            cfg = make_cfg(total_num_sim=3, max_total_sims=3, free_resources_for_train=True)
            r = make_replica(tmp_path, cfg, flow)
            flow.effects["prediction"] = lambda: r.prediction_file.write_text("{}\n")
            result = await r.run()
            return flow, result

        flow, result = run(go())
        assert result["completed"] == 3
        assert flow.count("simulation") == 4  # sim 2 twice

    def test_every_sim_failing_ends_without_training(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.fail = {0: 9, 1: 9, 2: 9}
            r = make_replica(tmp_path, make_cfg(total_num_sim=3, max_total_sims=3), flow)
            result = await r.run()
            return flow, result

        flow, result = run(go())
        assert result["completed"] == 0 and result["failed"] == 3
        assert result["trainings"] == 0 and result["retries"] == 6  # 2 re-runs each
        assert flow.count("training") == 0 and flow.count("simulation") == 9


# ------------------------------------------------------------------------ the report
class TestReport:
    def test_counts_kills_seeding_and_requeues(self, tmp_path):
        async def go():
            flow = FakeFlow()
            flow.hold = {2}  # running when the first training starts
            cfg = make_cfg(total_num_sim=3, max_total_sims=5, free_resources_for_train=True)
            r = make_replica(tmp_path, cfg, flow)
            # prediction kills sim 2's re-run, which is still running
            flow.effects["prediction"] = lambda: r.prediction_file.write_text("{}\n")
            return await r.run()

        result = run(go())
        assert result["seeded"] == 2  # max_total_sims 5 - 3 at the start
        assert result["requeued"] == 1  # sim 2, cancelled to free a slot
        assert result["completed"] == result["finished"] + result["killed"]

    def test_report_table(self, tmp_path):
        cfg = make_cfg()
        cfg["outputs"] = {"dir": str(tmp_path / "out")}
        one = {"completed": 22, "finished": 15, "killed": 7, "failed": 0, "seeded": 12,
               "retries": 1, "requeued": 1, "trainings": 6}
        report = ddsim.format_report({"min1": one, "min2": dict(one, failed=2)}, cfg)
        lines = report.splitlines()
        assert "DDSim run report" in lines
        header = next(line for line in lines if line.startswith("campaign"))
        assert header.split() == ["campaign", "sims", "ran", "to", "end", "killed", "failed",
                                  "seeded", "retries", "requeued", "trainings"]
        total = next(line for line in lines if line.startswith("total"))
        assert total.split() == ["total", "44", "30", "14", "2", "24", "2", "2", "12"]
        assert "result: 2 sim(s) failed on every attempt" in lines
        assert "outputs: deleted at the end (outputs.keep: false); telemetry: ./telemetry" in lines
        cfg["outputs"]["keep"] = True
        assert f"kept in {tmp_path / 'out'}" in ddsim.format_report({"min1": one}, cfg)
        assert "result: OK" in ddsim.format_report({"min1": one}, cfg)

    def test_the_run_prints_it(self, tmp_path, capsys):
        async def go():
            cfg = make_cfg(num_replicas=2, total_num_sim=2, max_total_sims=2)
            cfg["outputs"] = {"dir": str(tmp_path / "out")}
            await ddsim.miniapp_workflow(cfg, FakeFlow(), logging.getLogger("t"))

        run(go())
        out = capsys.readouterr().out  # printed, not logged: Dragon shows stdout
        assert "DDSim run report" in out and "min1" in out and "min2" in out
        assert "result: OK" in out


# ------------------------------------------------------------------------ the config
class TestConfig:
    def _cfg(self, tmp_path, **outputs):
        cfg = make_cfg()
        cfg["outputs"] = {"dir": str(tmp_path / "out"), **outputs}
        return cfg

    @pytest.mark.parametrize(
        "path",
        [
            ddsim.TASKS.parent / "config.yaml",
            REPO / "tests/equivalence/configs/ddsim_example.tiny.yaml",
        ],
    )
    def test_shipped_configs_are_valid(self, path):
        cfg = ddsim.load_cfg(path)
        cfg["engine"] = "concurrent"
        ddsim.validate_cfg(cfg)

    def test_reports_every_problem(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["total_num_sim"] = 5  # a DeepDriveSim (flat) key
        cfg["campaign"].update(max_total_sims=2, total_num_sim=4, prediction_threshold=2)
        cfg["campaign"]["typo_key"] = 1
        cfg["dragon"] = {"gpus_per_node": 2, "gpu_id": 2}
        ok = self._cfg(tmp_path)
        ok["dragon"] = {"gpus_per_node": 0, "gpu_id": 0}  # a CPU node
        ddsim.validate_cfg(ok)
        cfg["engine"] = "slurm"
        with pytest.raises(ValueError) as err:
            ddsim.validate_cfg(cfg)
        for text in (
            "unknown key 'total_num_sim'",
            "campaign.typo_key",
            "max_total_sims (2) < total_num_sim (4)",
            "prediction_threshold: 2.0 must be between",
            "gpu_id (2) must be < dragon.gpus_per_node (2)",
            "engine 'slurm'",
        ):
            assert text in str(err.value)

    def test_not_a_number(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["campaign"]["max_sim_batch"] = "four"
        with pytest.raises(ValueError, match="max_sim_batch: 'four' is not a number"):
            ddsim.validate_cfg(cfg)

    @pytest.mark.parametrize("bad", [".", "..", "~", "/"])
    def test_outputs_dir_that_holds_the_users_files_is_refused(self, tmp_path, bad):
        cfg = self._cfg(tmp_path)
        cfg["outputs"]["dir"] = bad
        with pytest.raises(ValueError, match="use a dedicated directory"):
            ddsim.validate_cfg(cfg)

    def test_remove_outputs_deletes_only_the_campaign_dirs(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["campaign"]["num_replicas"] = 2
        out = tmp_path / "out"
        for name in ("min1", "min2"):
            (out / name / "sim_output").mkdir(parents=True)
        (out / "notes.txt").write_text("the user's")
        ddsim.remove_outputs(cfg)
        assert sorted(p.name for p in out.iterdir()) == ["notes.txt"]
        (out / "notes.txt").unlink()
        ddsim.remove_outputs(cfg)
        assert not out.exists()  # removed once empty

    def test_script_exits_on_a_bad_config(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("campaign:\n  num_replicas: 0\noutputs:\n  dir: .\n")
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--config", str(bad)],
            capture_output=True, text=True, cwd=tmp_path, timeout=120,
        )
        assert proc.returncode != 0
        assert "num_replicas: 0 must be >= 1" in proc.stderr
        assert "use a dedicated directory" in proc.stderr
        assert not (tmp_path / "telemetry").exists()  # nothing started


# ---------------------------------------------------------------------- task scripts
@functools.lru_cache(maxsize=1)
def _mpi_runtime_available() -> bool:
    """True when mpi4py can load an MPI library.  The package installs without
    one (pip mpi4py on a laptop), and the task scripts' I/O kernels need it.
    Probed in a child process so the test process does not initialise MPI."""
    probe = subprocess.run(
        [sys.executable, "-c", "from mpi4py import MPI"], capture_output=True, timeout=60
    )
    return probe.returncode == 0


class TestTaskScripts:
    """The task scripts on real files: each reads only files that exist."""

    @pytest.fixture(autouse=True)
    def _needs_io(self):
        pytest.importorskip("h5py")
        pytest.importorskip("mpi4py")
        if not _mpi_runtime_available():
            pytest.skip("mpi4py is installed but no MPI library loads (e.g. libmpi)")

    def _h5(self, path):
        import h5py
        import numpy as np

        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f.create_dataset("data", data=np.zeros(16, dtype=np.float32))
        return path

    def _run(self, script, *args):
        proc = subprocess.run(
            [sys.executable, str(ddsim.TASKS / script), *map(str, args)],
            capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        return proc

    def test_selection_after_a_prediction_kill(self, tmp_path):
        # iteration 4 while sim 4 was killed by prediction: it has no final output
        sims, model, out = tmp_path / "sim_output", tmp_path / "train", tmp_path / "select"
        own = self._h5(sims / "phase0" / "data_0_1.h5").read_bytes()
        self._h5(model / "phase0" / "data_0_4.h5")
        self._run(
            "selection.py", "--data_root_dir", sims, "--model_dir", model,
            "--output_dir", out, "--instance_index", 4, "--read_size", 64, "--write_size", 64,
        )
        assert (out / "phase0" / "data_0_4.h5").is_file()
        assert sorted(p.name for p in (sims / "phase0").iterdir()) == ["data_0_1.h5"]
        assert (sims / "phase0" / "data_0_1.h5").read_bytes() == own

    def test_selection_never_writes_a_sims_output_by_default(self, tmp_path):
        sims = tmp_path / "sim_output"
        sim1 = self._h5(sims / "phase0" / "data_0_1.h5")
        own = sim1.read_bytes()
        self._run(
            "selection.py", "--data_root_dir", sims, "--instance_index", 1,
            "--read_size", 64, "--write_size", 128,
        )
        assert sim1.read_bytes() == own
        assert (sims / "phase0" / "selection" / "data_0_1.h5").is_file()

    def test_training_reads_the_given_sims_checkpoint(self, tmp_path):
        sims, model = tmp_path / "sim_output", tmp_path / "train"
        self._h5(sims / "phase0" / "ckpt" / "data_0_3.h5")  # no checkpoint of sim 5
        self._run(
            "training.py", "--data_root_dir", sims, "--model_dir", model,
            "--instance_index", 5, "--sim_index", 3, "--device", "cpu",
            "--preprocess_time", 0, "--num_epochs", 1, "--num_sample", 2,
            "--dense_dim_in", 4, "--dense_dim_out", 2, "--write_size", 64,
        )
        assert (model / "phase0" / "data_0_5.h5").is_file()

    def test_prediction_reads_the_model_and_scores_running_sims(self, tmp_path):
        import yaml

        sims, model, pred = tmp_path / "sim_output", tmp_path / "train", tmp_path / "pred"
        for i in (0, 1):  # running sims: early checkpoints only, no final output
            self._h5(sims / "phase0" / "ckpt" / f"data_0_{i}.h5")
        self._h5(model / "phase0" / "data_0_2.h5")
        scores = tmp_path / "predictions.yaml"
        self._run(
            "agent.py", "--data_root_dir", sims, "--model_dir", pred, "--train_dir", model,
            "--instance_index", 2, "--iteration", 2, "--output_file", scores,
            "--device", "cpu", "--preprocess_time", 0, "--num_epochs", 1, "--num_mult", 1,
            "--num_mult_outlier", 1, "--num_sample", 2, "--dense_dim_in", 4,
            "--dense_dim_out", 2, "--write_size", 64,
        )
        assert sorted(yaml.safe_load(scores.read_text())) == [0, 1]

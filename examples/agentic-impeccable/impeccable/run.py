"""One run of the mini-app: ``run_once`` builds the engine, its telemetry, ``MiniApp``, the two
fleets and the agents (``agents.build``), has the driver (``driver.py``) warm up and drive the
targets, and leaves a run directory the validator checks.

The run directory::

    run.json               the manifest (manifest.py); ``ended`` and ``outcomes`` once it ended
    config.yaml            the effective config, whose hash is run.json's config_hash
    decisions.jsonl        one record per committed decision, in commit order (decisions.py)
    results/<id>.json      each task's input and output, each job's report, by logical id
    telemetry/             the engine's checkpoint: RHAPSODY's, AsyncFlow's and the
                           ``impeccable.*`` events, and MiniApp's report
    model/replies.jsonl    every model reply, one line per attempt, warm-up included
    warmup.json            the warm-up: the reference service's start-up, tasks, model calls
    mcp-server.log         the reference data's MCP server's output

Every run, whatever its planner, has the reference data's MCP server (``mcp_server.py``), one
process, which the executors' ``compound_info`` reaches through Flowgentic's tool service in
the run's process. The run launches it first, so that it comes up while the engine does, and
the driver waits for its service before the warm-up, so that it is up before ``RunStarted`` in
every mode alike and no lookup pays its start-up among the targets; it is stopped at the run's
end. Only a live planner calls ``compound_info`` (the fixture's rule never does, and a replay
gives only committed calls, which a lookup is not); a fixture or replay run has the server all
the same, idle: a replay makes none of its live run's lookups.

The engine's backend comes from the run's runtime (``make_backend``, recorded in run.json):
``concurrent``, threads of the run's process; ``dragon``, RHAPSODY's
``DragonNativeExecutionBackend``, worker processes, for a run launched under ``dragon``; its
workers import this package, so the example's folder must be on their ``PYTHONPATH``
(``miniapp_impeccable.py`` puts it there).

After the driver, the run shuts the engine down, which ends any task still running (a
deadline's cut), so the task's ``TaskFailed`` comes before ``RunEnded``, the run's last event;
stops the telemetry, marks ``run.json`` ended and verifies the run: MiniApp's check
``validator`` is ``validate_run``, which passes at ``valid`` or ``valid, metric unavailable``.
The run starts when ``run_once`` does, before the reference server's launch, the runtime's and
the engine's start-up and the warm-up, which are all part of it: run.json's ``t_start`` (wall
clock; the start of ER3's window, which ends at ``ended``) and the deadline (``run --deadline``,
monotonic) count from that instant. When the deadline passes, the driver cuts the open targets,
and the run ends as any run does: ``RunEnded``, run.json ``ended``, the verdict.

``ended`` means the run ended by itself: normally, by its deadline, or by an error it handled.
A run stopped from outside (SIGINT, SIGTERM or SIGHUP, ``STOP_SIGNALS``; or a cancellation of
the task running it) did not: its running targets end ``interrupted``, one not admitted yet
never starts, the engine is shut down and the telemetry stopped as at any end (``RunEnded``
still last), what it wrote stays, but run.json gets no ``ended``. ``run_once`` raises
``Interrupted`` (the CLI exits 128 + the signal's number), and ``run --skip-complete`` sets
the directory aside and runs afresh.

The planners: each level's fleet comes from a maker ``(level, ctx) -> PlannerFleet``.
``fixture`` and ``replay`` have defaults (``fixture_fleet``; ``replay_fleet`` over the live
run's ``decisions.jsonl``); a ``live`` run needs both makers (``live.makers``), and its
``describe_models`` gives run.json's ``versions["model"]`` (``live.describe``). Only a run
that ended can be replayed, with its recorded config (``recorded_config``); past an agent's last
record, the replay ends the target where the live run ended it, if it ended there without a
final decision (``transports.LiveEnded``). A replay's ``run.json`` names the live run by its
``run_id`` in ``replay_of`` and copies its ``pair_id``.

OpenTelemetry is off by default. With ``otel`` (``run --otel DIR``, ``flowgentic[otlp]``),
Flowgentic writes its spans and metrics into DIR (``spans.jsonl``, ``metrics.jsonl``) and also
exports them over the network, OTLP/HTTP, to the collector OpenTelemetry's environment variables
name (``OTEL_EXPORTER_OTLP_ENDPOINT`` and the per-signal ones), else ``http://localhost:4318``.
Without a collector each export fails and is dropped, and the shutdown at the end of the run can
wait about twice the export timeout (``OTEL_EXPORTER_OTLP_TIMEOUT``, 10 s by default)."""

import asyncio
import dataclasses
import importlib.metadata
import json
import logging
import platform
import signal
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from .config import Config, config_hash, load
from .context import RunContext
from .decisions import DecisionLog
from .driver import (
    INTERRUPTED,  # noqa: F401  (re-exported: a stopped run's target outcome)
    drive,
    warmup,
)
from .events import Emitter
from .manifest import mark_ended, read_run_json, write_run_json
from .prompts import LEVELS
from .validate import PASSING

log = logging.getLogger(__name__)

MODES = ("fixture", "live", "replay")
RUNTIMES = ("concurrent", "dragon")  # where the tasks run: make_backend
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)  # those AsyncFlow's engine takes
FleetMaker = Callable[[str, RunContext], Any]
_otel: Any = None  # Flowgentic's OTel export, configured once per process


class Interrupted(BaseException):
    """The run was stopped by a signal (``STOP_SIGNALS``): it did not end, and its run.json is
    not marked ended. Like ``KeyboardInterrupt``, it is not an ``Exception``. ``exit_code``:
    128 + the signal's number, as a shell reports it (130 for SIGINT)."""

    def __init__(self, signum: int):
        self.signum = signum
        self.exit_code = 128 + signum
        super().__init__(f"the run was stopped by {signal.Signals(signum).name}")


def run_once(
    cfg: Config,
    mode: str,
    run_dir,
    *,
    replay_of=None,
    admit: int | None = None,
    coordinator: FleetMaker | None = None,
    executor: FleetMaker | None = None,
    label: str | None = None,
    otel=None,
    allocation: dict | None = None,
    delay: dict | None = None,
    deadline: float | None = None,
    runtime: str = "concurrent",
    describe_models: Callable[[], Awaitable[dict]] | None = None,
) -> int:
    """Run ``cfg``'s targets once into ``run_dir``; the exit code: MiniApp's exit hint (0 when
    the validator passes and the telemetry is complete), 1 when the run failed or one of its
    hooks did (a listener's error, a checked call not committed: logged with their count), 2
    when it is refused (``run_dir`` holds a run already, a live run without fleet makers, the
    replay of a run that has not ended). An error of a fleet maker, or of building the agents,
    is raised, after the engine is shut down. A signal (``STOP_SIGNALS``) stops the run: it is
    shut down as at any end, but run.json is not marked ended, and ``Interrupted`` is raised.

    ``mode``: ``fixture``, ``live`` or ``replay`` (with ``replay_of``, the live run's directory;
    ``cfg`` should be the live run's, ``recorded_config``). ``admit`` replaces ``cfg.admit``.
    ``coordinator`` and ``executor``: the levels' fleet makers, each ``(level, ctx) ->
    PlannerFleet``, by default the mode's. ``label``, ``allocation`` (``{cpus, gpus, gpu_name,
    node, job_id}``), ``delay`` (``{"tool", "target", "seconds"}``: that task tool's calls of
    that target sleep in their body, for testing) and ``runtime`` (one of ``RUNTIMES``: the
    engine's backend, ``make_backend``) are recorded in run.json. ``deadline``: seconds from
    now after which the open targets end ``deadline`` (``_cut``). ``otel``: a directory for
    Flowgentic's OpenTelemetry files (``flowgentic[otlp]``); it also exports over OTLP/HTTP
    (the module's docstring).
    ``describe_models``: for a live run, what served its models (``live.describe``), recorded
    as run.json's ``versions["model"]``."""
    start, t_start = time.monotonic(), time.time()  # the run's start (the module's docstring)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; use one of {list(MODES)}")
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {runtime!r}; use one of {list(RUNTIMES)}")
    if admit is not None:
        cfg = dataclasses.replace(cfg, admit=admit)
    run_dir = Path(run_dir)
    if (run_dir / "run.json").exists():
        print(f"{run_dir} holds a run already", file=sys.stderr)
        return 2
    live = None
    makers = {"coordinator": coordinator, "executor": executor}
    if mode == "replay":
        if replay_of is None:
            raise ValueError("a replay needs replay_of, the live run's directory")
        live = read_run_json(Path(replay_of) / "run.json")
        if live.get("ended") is None:
            print(f"{replay_of} has not ended: there is nothing to replay", file=sys.stderr)
            return 2
        decisions = DecisionLog.read(Path(replay_of) / "decisions.jsonl")
        default = _replay_maker(decisions, live.get("outcomes") or {})
    elif mode == "fixture":
        default = _fixture_maker
    else:
        default = None
    makers = {level: maker or default for level, maker in makers.items()}
    if None in makers.values():
        print("a live run needs a fleet maker for each level", file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{mode}-{uuid.uuid4().hex[:12]}"
    ids = {
        "run_id": run_id,
        "pair_id": live["pair_id"] if live else run_id,
        "replay_of": live["run_id"] if live else None,
    }
    _write_config(cfg, run_dir / "config.yaml")
    recorded = {"label": label, "runtime": runtime, "allocation": allocation, "delay": delay}
    deadline_at = None if deadline is None else start + deadline
    exporter = _configure_otel(otel, run_id) if otel is not None else None
    received: list[int] = []  # the stop signals the run received (_stop_on_signals)
    plan = _Plan(cfg, mode, run_dir, ids, makers, recorded, t_start, deadline_at, describe_models)
    try:
        return asyncio.run(_run(plan, received))
    except KeyboardInterrupt:  # SIGINT before the run took the signals (asyncio's own handler)
        raise Interrupted(signal.SIGINT) from None
    except asyncio.CancelledError:
        if not received:
            raise
        raise Interrupted(received[0]) from None
    finally:
        if exporter is not None:
            exporter.shutdown()


def recorded_config(run_dir) -> Config:
    """The config the run in ``run_dir`` ran with, for its replay: the file its run.json names
    (``config_path``, relative to the run directory or absolute), which must have the recorded
    ``config_hash``. ValueError for a run that has not ended or a config that is not the
    recorded one; OSError for a missing file."""
    run_dir = Path(run_dir)
    manifest = read_run_json(run_dir / "run.json")
    if not isinstance(manifest, dict) or manifest.get("ended") is None:
        raise ValueError(f"{run_dir} has not ended: there is nothing to replay")
    try:
        path = Path(manifest["config_path"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{run_dir}: run.json names no config_path") from exc
    cfg = load(path if path.is_absolute() else run_dir / path)
    if config_hash(cfg) != manifest.get("config_hash"):
        raise ValueError(f"{run_dir}: {path} is not the config the run recorded (config_hash)")
    return cfg


def skip_complete(run_dir) -> bool:
    """``run --skip-complete``: True when ``run_dir`` holds a run that ended (left as it is).
    Else whatever is there, a run cut short with or without its run.json, is set aside as
    ``<dir>.cut-<n>`` (``n`` the first free number from 1), and False: the run starts afresh."""
    run_dir = Path(run_dir)
    try:
        manifest = read_run_json(run_dir / "run.json")
        if isinstance(manifest, dict) and manifest.get("ended") is not None:
            return True
    except (OSError, ValueError):
        pass
    if run_dir.exists():
        n = 1
        while run_dir.with_name(f"{run_dir.name}.cut-{n}").exists():
            n += 1
        aside = run_dir.with_name(f"{run_dir.name}.cut-{n}")
        run_dir.rename(aside)
        log.warning("%s holds a run that did not end: set aside as %s", run_dir, aside)
    return False


async def make_backend(runtime: str, cfg: Config):
    """The engine's backend for ``runtime`` (one of ``RUNTIMES``), started. ``concurrent``:
    RHAPSODY's ``ConcurrentExecutionBackend``, ``cfg.workers`` threads of the run's process.
    ``dragon``: RHAPSODY's ``DragonNativeExecutionBackend``, a pool of ``cfg.workers`` worker
    processes per node (``workers_per_node``), for a run launched under ``dragon``; each task
    body runs in a worker, which imports this package (``workers.py``). The class is looked up
    here, so this module imports without Dragon."""
    if runtime == "dragon":
        from rhapsody.backends import DragonNativeExecutionBackend

        return await DragonNativeExecutionBackend(workers_per_node=cfg.workers)
    from rhapsody.backends import ConcurrentExecutionBackend

    return await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=cfg.workers))


def _fixture_maker(level: str, ctx: RunContext):
    from .transports import fixture_fleet

    return fixture_fleet(level, ctx.lookup, ctx.cfg, ctx.emit)


def _replay_maker(decisions: list[dict], outcomes: dict) -> FleetMaker:
    def make(level: str, ctx: RunContext):
        from .transports import replay_fleet

        return replay_fleet(level, decisions, ctx.cfg, ctx.emit, outcomes=outcomes)

    return make


def _write_config(cfg: Config, path: Path) -> None:
    """The effective config, as ``config.load`` reads it back: the same hash."""
    path.write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
    if config_hash(load(path)) != config_hash(cfg):
        raise RuntimeError(f"{path} does not read back as the run's config")


def _configure_otel(directory, run_id: str):
    """Flowgentic's OpenTelemetry export into ``directory``, and over OTLP/HTTP to the
    environment's collector or ``localhost:4318`` (the module's docstring), every agent sampled
    (``sample=1.0``: no agent's spans are dropped); once per process, as Flowgentic allows."""
    global _otel
    if _otel is not None:
        log.warning("OpenTelemetry is configured once per process: no export for this run")
        return None
    from flowgentic.otlp import configure

    Path(directory).mkdir(parents=True, exist_ok=True)
    _otel = configure(run=run_id, service="impeccable", sample=1.0, files=directory)
    return _otel


def _versions() -> dict:
    md = importlib.metadata
    out: dict[str, Any] = {"python": platform.python_version()}
    names = {
        "wfMiniAPI": "wfMiniAPI",
        "flowgentic": "flowgentic",
        "rhapsody": "rhapsody-py",
        "asyncflow": "radical.asyncflow",
        "dragon": "dragonhpc",  # None without Dragon
    }
    for key, dist in names.items():
        try:
            out[key] = md.version(dist)
        except md.PackageNotFoundError:
            out[key] = None
    try:
        direct = json.loads(md.distribution("flowgentic").read_text("direct_url.json") or "{}")
        commit = (direct.get("vcs_info") or {}).get("commit_id")
    except (md.PackageNotFoundError, ValueError):
        commit = None
    if commit:
        out["flowgentic_commit"] = commit
    return out


def _backend_name(fleet) -> str:
    listener = fleet.listener
    return f"{listener.actor}:{listener.provider}" if listener.provider else listener.actor


def _stop_on_signals(received: list[int]) -> None:
    """Make each of ``STOP_SIGNALS`` stop the run: until the task running ``_run`` is done, the
    signal cancels it, so that it does not mark run.json ended, and is appended to ``received``.
    These handlers replace those AsyncFlow's engine installs when it is created, which would
    shut the engine down under the running targets: they would end with made-up failures, and
    the run would count as ended. Only in the main thread, where the engine installs its own;
    closing the loop removes them. A signal in the moment between the engine's handlers and
    these still reaches the engine's. Called again after the warm-up (``_run_with``), so that
    these also replace any handlers a backend installs when it starts work or is first given
    tasks (the warm-up's), whatever the runtime."""
    if threading.current_thread() is not threading.main_thread():
        return
    loop, task = asyncio.get_running_loop(), asyncio.current_task()

    def stop(signum: int) -> None:
        if task.cancel():  # False once the task is done: the run ended by itself
            log.warning("%s: the run stops; it is not marked ended", signal.Signals(signum).name)
            received.append(signum)

    for signum in STOP_SIGNALS:
        loop.add_signal_handler(signum, stop, signum)


@dataclasses.dataclass(frozen=True)
class _Plan:
    """What ``run_once`` settled before the run's event loop starts."""

    cfg: Config
    mode: str
    run_dir: Path
    ids: dict
    makers: dict[str, FleetMaker]
    recorded: dict
    t_start: float  # the run's start, wall clock: run.json's t_start
    deadline_at: float | None  # the run's start + its deadline, monotonic
    describe_models: Callable[[], Awaitable[dict]] | None


async def _run(plan: _Plan, received: list[int]) -> int:
    """The run inside its reference data's MCP server, which stops last; its process is
    launched first, so that it comes up while the engine does. A launch that fails is logged
    and not tried again: the driver's wait meets its error and records it, the lookups fail
    with it, and the run goes on."""
    from .mcp_server import ReferenceServer

    run_dir = plan.run_dir
    reference = ReferenceServer(run_dir / "config.yaml", run_dir / "mcp-server.log")
    try:
        try:
            reference.launch()
        except Exception as exc:
            log.warning("the reference MCP server did not launch: %r", exc)
        return await _run_with(plan, reference, received)
    finally:
        await reference.stop()


async def _run_with(plan: _Plan, reference, received: list[int]) -> int:
    from radical.asyncflow import WorkflowEngine

    from wfMiniAPI.api import MiniApp

    from .agents import build
    from .validate import validate_run

    cfg, mode, run_dir, ids = plan.cfg, plan.mode, plan.run_dir, plan.ids
    backend = await make_backend(plan.recorded["runtime"], cfg)
    flow = await WorkflowEngine.create(backend=backend)
    _stop_on_signals(received)
    telemetry = await flow.start_telemetry(checkpoint_path=str(run_dir / "telemetry"))
    chash = config_hash(cfg)
    params = {"mode": mode, "run_id": ids["run_id"], "config_hash": chash, "admit": cfg.admit}
    app = MiniApp(flow, telemetry, parameters=params)
    verdicts = []

    def validator(_run) -> tuple[bool, str]:
        verdict = validate_run(run_dir)
        verdicts.append(verdict)
        detail = "; ".join([verdict.outcome, *verdict.reasons])
        return verdict.outcome in PASSING, detail[:4000]

    app.check("validator", verify=validator)
    emitter = Emitter(telemetry, {"mode": mode, "config_hash": chash, **ids})
    try:
        ctx = RunContext.create(cfg, run_dir, emitter.emit, delay=plan.recorded["delay"])
        fleets = {level: plan.makers[level](level, ctx) for level in LEVELS}
        agents = build(ctx, fleets, flow, telemetry, reference)
        versions = _versions()
        if plan.describe_models is not None:
            versions["model"] = await plan.describe_models()
    except BaseException:  # a fleet maker or the agents failed: no run, but no engine left behind
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
        raise
    manifest = {
        **ids,
        "mode": mode,
        "planner_backend": {level: _backend_name(fleet) for level, fleet in fleets.items()},
        "config_hash": chash,
        "config_path": "config.yaml",
        "seed": cfg.seed,
        "targets": list(ctx.targets),
        "admit": cfg.admit,
        **plan.recorded,
        "versions": versions,
        "t_start": plan.t_start,
        "outcomes": {},
    }
    write_run_json(run_dir / "run.json", manifest)
    failed = stopped = False
    task = asyncio.current_task()
    try:
        async with app, flow.workflow_scope("impeccable"):
            async with agents.exec_host, agents.coord_host:
                try:
                    await warmup(ctx, agents, plan.deadline_at, reference)
                    _stop_on_signals(received)  # the backend has had its first tasks
                    ctx.emit("RunStarted")
                    await drive(ctx, agents, plan.deadline_at)
                finally:
                    for fleet in fleets.values():
                        for transport in fleet.transports:
                            await transport.aclose()
    except Exception:
        failed = True
        log.exception("the run failed")
    except BaseException:  # stopped from outside (a signal, a cancellation): it did not end
        stopped = True
        raise
    finally:
        try:
            await flow.shutdown()  # it ends the tasks a deadline cut: their TaskFailed come first
        finally:
            try:
                ctx.emit("RunEnded")  # the run's last event
            finally:
                await telemetry.stop()
                ctx.drain_replies()
                outcomes = {tid: state.outcome for tid, state in ctx.targets.items()}
                # also stopped when the cancellation came during this end, or an error took its
                # place on the way out
                stopped = stopped or task.cancelling() > 0
                if stopped:
                    log.warning("the run was stopped before it ended: run.json has no ended")
                else:
                    mark_ended(run_dir / "run.json", outcomes, time.time())
                app.verify()
    if stopped:  # an error raised while it stopped took the cancellation's place
        raise asyncio.CancelledError
    report = app.report
    said = verdicts[-1].outcome if verdicts else "not run"
    print(
        f"[impeccable] {run_dir}: {outcomes}; validator {said}; telemetry "
        f"{'complete' if report.telemetry_complete else 'INCOMPLETE'}",
        flush=True,
    )
    if verdicts and verdicts[-1].outcome not in PASSING:
        print("\n".join(verdicts[-1].reasons), file=sys.stderr)
    return 1 if _errors(agents) or failed else report.exit_hint


def _errors(agents) -> int:
    """The hooks' errors, each already logged where it happened: the listeners' (a record they
    failed on, so the run's records may be incomplete) and the order's (a checked call it could
    not commit). Any of them fails the run."""
    fleets = sum(fleet.listener.errors for fleet in agents.fleets.values())
    listeners = agents.listener.errors + fleets
    if listeners:
        log.error(
            "%d listener error(s) (evidence %d, fleets %d): the run's records may be incomplete",
            listeners,
            agents.listener.errors,
            fleets,
        )
    if agents.order.errors:
        log.error("%d checked call(s) could not be committed", agents.order.errors)
    return listeners + agents.order.errors

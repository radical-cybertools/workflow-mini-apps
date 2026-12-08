"""One run of the mini-app: ``run_once`` builds the engine, its telemetry, ``MiniApp``, the two
fleets and the agents (``agents.build``), warms up, drives the targets, and leaves a run
directory the validator checks.

The run directory::

    run.json               the manifest (manifest.py); ``ended`` and ``outcomes`` once it ended
    config.yaml            the effective config, whose hash is run.json's config_hash
    decisions.jsonl        one record per committed decision, in commit order (decisions.py)
    results/<id>.json      each task's input and output, each job's report, by logical id
    telemetry/             the engine's checkpoint: RHAPSODY's, AsyncFlow's and the
                           ``impeccable.*`` events, and MiniApp's report
    model/replies.jsonl    every model reply, one line per attempt, warm-up included
    warmup.json            the warm-up's tasks and model calls
    mcp-server.log         the reference data's MCP server's output

Every run, whatever its planner, has the reference data's MCP server (``mcp_server.py``), one
process, which the executors' ``compound_info`` reaches through Flowgentic's tool service in
the run's process; it is stopped at the run's end. A live run launches it as it starts, and its
warm-up waits for the service; a fixture or replay run starts it at the first call, if any.

The driver runs, in order: one warm-up task per task tool (agent ``warmup``: committed, recorded
and applied nowhere), one warm-up call per fleet, at once (a live one that stays invalid is
logged and the run goes on), and in a live run the wait for the reference service, beside them
(one that does not come up is logged, and its calls fail); ``RunStarted``; the targets, at most
``cfg.admit`` at once, in target order:
``TargetStarted``, the coordinator agent (none when the target allows nothing: it ends
``budget_exhausted`` without a model call), ``TargetEnded`` with the target's outcome. Then it
shuts the engine down, which ends any task still running (a deadline's cut), so the task's
``TaskFailed`` comes before ``RunEnded``, the run's last event; stops the telemetry, marks
``run.json`` ended and verifies the run: MiniApp's check ``validator`` is ``validate_run``, which
passes at ``valid`` or ``valid, metric unavailable``.

A target's outcome is set where its end is known: ``stop`` (``stopped_lead``), the evidence
listener (``worker_failed``; an executor's failure, by ``commit.outcome_of``), the run's
deadline (``deadline``, ``_cut``), else the coordinator's own failure (``commit.outcome_of``:
``TargetEnd`` from ``trim``, ``InvalidOutput``, ``ReplayMismatch``, ``LiveEnded``, a model
service's error). ``TargetEnded`` gives the reason when the trace must say why (the trace
contract in ``metrics.py``).

The deadline (``run --deadline``) counts from the start of ``run_once``. When it passes with
targets still open, they end ``deadline``, a target not admitted yet starts no agent, the agents
are stopped, and the run ends as any run does: ``RunEnded``, run.json ``ended``, the verdict.

The warm-up is bounded, so that a model service that hangs cannot hold the run before its
targets start: its tasks by the deadline, when there is one; each of its model calls by the
warm-up's own bound, ``warmup_bound`` (the config's ``timeout_s`` + ``outage_s``: one request's
timeout and the outage the fleet waits out), or by the deadline when that comes first; the
reference service by its own start's bound (``mcp_server.STARTUP_S``) or the deadline. A call
cut there is logged and written to ``warmup.json`` ("timed out: ..."), and the run goes on to
its targets, whose own calls meet the service as it is.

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

from .commit import outcome_of, reason_of
from .config import Config, config_hash, load
from .context import RunContext
from .decisions import DecisionLog
from .events import Emitter
from .manifest import mark_ended, read_run_json, write_run_json
from .metrics import OWN_DEADLINE
from .prompts import LEVELS, WARMUP, coordinator_observation, warmup_observation
from .validate import PASSING

log = logging.getLogger(__name__)

MODES = ("fixture", "live", "replay")
RUNTIMES = ("concurrent",)  # RHAPSODY's concurrent backend; the Dragon runtime is to come
CUT_WAIT_S = 30.0  # how long the deadline's cut waits for the stopped jobs' sends to end
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)  # those AsyncFlow's engine takes
INTERRUPTED = "interrupted"  # TargetEnded's outcome for a target running when the run is stopped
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
    that target sleep in their body, for testing) and ``runtime`` (one of ``RUNTIMES``) are
    recorded in run.json. ``deadline``: seconds from now after which the open targets end
    ``deadline`` (``_cut``). ``otel``: a directory for Flowgentic's OpenTelemetry files
    (``flowgentic[otlp]``); it also exports over OTLP/HTTP (the module's docstring).
    ``describe_models``: for a live run, what served its models (``live.describe``), recorded
    as run.json's ``versions["model"]``."""
    start = time.monotonic()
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
    plan = _Plan(cfg, mode, run_dir, ids, makers, recorded, deadline_at, describe_models)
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
    (pre-flight F15); once per process, as Flowgentic allows."""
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
    these still reaches the engine's."""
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
    deadline_at: float | None
    describe_models: Callable[[], Awaitable[dict]] | None


async def _run(plan: _Plan, received: list[int]) -> int:
    """The run inside its reference data's MCP server, which stops last; a live run launches
    its process first, so that it comes up while the engine does."""
    from .mcp_server import ReferenceServer

    run_dir = plan.run_dir
    reference = ReferenceServer(run_dir / "config.yaml", run_dir / "mcp-server.log")
    if plan.mode == "live":
        reference.launch()
    try:
        return await _run_with(plan, reference, received)
    finally:
        await reference.stop()


async def _run_with(plan: _Plan, reference, received: list[int]) -> int:
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import ConcurrentExecutionBackend

    from wfMiniAPI.api import MiniApp

    from .agents import build
    from .validate import validate_run

    cfg, mode, run_dir, ids = plan.cfg, plan.mode, plan.run_dir, plan.ids
    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=cfg.workers))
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
        "t_start": time.time(),
        "outcomes": {},
    }
    write_run_json(run_dir / "run.json", manifest)
    failed = stopped = False
    task = asyncio.current_task()
    try:
        async with app, flow.workflow_scope("impeccable"):
            async with agents.exec_host, agents.coord_host:
                try:
                    waited = reference if mode == "live" else None
                    await _warmup(ctx, agents, plan.deadline_at, waited)
                    ctx.emit("RunStarted")
                    await _drive(ctx, agents, plan.deadline_at)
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


def warmup_bound(cfg: Config) -> float:
    """The warm-up's own bound on each of its model calls, in seconds: one request's timeout
    and the outage the fleet waits out (``timeout_s + outage_s``)."""
    return cfg.timeout_s + cfg.outage_s


async def _reference_up(reference, left: Callable[[], float | None]) -> str:
    """Wait for the reference service (``reference.client()``), within the deadline when there
    is one; what it came to, which is logged unless ``ok``."""
    try:
        await asyncio.wait_for(reference.client(), left())
        return "ok"
    except TimeoutError:
        said = "timed out: the reference service was not up before the run's deadline"
    except Exception as exc:  # its calls will fail with the same error: the run goes on
        said = f"{type(exc).__name__}: {exc}"
    log.warning("the reference service: %s", said)
    return said


async def _warmup(ctx: RunContext, agents, deadline_at: float | None, reference=None) -> None:
    """One task per task tool, then one call per fleet, at once, before any target starts;
    beside the calls, the wait for ``reference`` (``mcp_server.ReferenceServer``), when given.
    Bounded as the module's docstring says. What each call and the wait came to goes to
    ``warmup.json``."""
    from .agents import SYSTEMS

    def left() -> float | None:
        return None if deadline_at is None else max(0.0, deadline_at - time.monotonic())

    args = {"screen": {}, "dock": {"compound": "c000000", "exhaustiveness": 1}}
    jobs = {
        name: asyncio.ensure_future(
            agents.runtime.submit(
                tool, WARMUP, f"warmup-{name}", args.get(name, {"compound": "c000000"})
            )
        )
        for name, tool in agents.tasks.items()
    }
    _, cut = await asyncio.wait(jobs.values(), timeout=left())
    for job in cut:
        job.cancel()
    if cut:
        await asyncio.wait(cut, timeout=CUT_WAIT_S)
    for name, job in jobs.items():
        if job in cut:
            log.warning("the %s warm-up task was cut: the run's deadline passed", name)
        elif job.exception() is not None:  # its purpose is latency: the run goes on
            exc = job.exception()
            log.warning("the %s warm-up task failed: %s: %s", name, type(exc).__name__, exc)

    async def call(level: str, fleet) -> str:
        messages = [
            {"role": "system", "content": SYSTEMS[level]},
            {"role": "user", "content": warmup_observation(level)},
        ]
        bound = warmup_bound(ctx.cfg)
        until = f"within the warm-up's bound of {bound:g} s (timeout_s + outage_s)"
        rest = left()
        if rest is not None and rest <= bound:
            bound, until = rest, "before the run's deadline"
        if bound <= 0:
            said = "not sent: the run's deadline passed in the warm-up"
        else:
            try:
                invoke = fleet.ainvoke(WARMUP, messages, tools=agents.runners[level].tool_schemas)
                await asyncio.wait_for(invoke, bound)
                return "ok"
            except TimeoutError:
                said = f"timed out: no reply {until}"
            except Exception as exc:  # its purpose is latency, not validity (point 6)
                said = f"{type(exc).__name__}: {exc}"
        log.warning("the %s fleet's warm-up call: %s", level, said)
        return said

    levels = list(agents.fleets)
    waits = [call(level, agents.fleets[level]) for level in levels]
    if reference is not None:
        waits.append(_reference_up(reference, left))
    ended = await asyncio.gather(*waits)
    record = {"tasks": ctx.warmup, "calls": dict(zip(levels, ended, strict=False))}
    if reference is not None:
        record["reference"] = ended[-1]
    path = ctx.run_dir / "warmup.json"
    path.write_text(json.dumps(record, indent=2) + "\n")


async def _drive(ctx: RunContext, agents, deadline_at: float | None) -> None:
    """The targets, at most ``cfg.admit`` at once, started in target order; at ``deadline_at``
    (``time.monotonic()``), if they have not all ended, ``_cut``. Cancelled, it cancels the
    targets and waits for them before it raises."""
    gate = asyncio.Semaphore(ctx.cfg.admit)

    async def one(tid: str) -> None:
        async with gate:
            await _target(ctx, agents, tid)

    runs = asyncio.gather(*(one(tid) for tid in ctx.targets))
    try:
        left = None if deadline_at is None else max(0.0, deadline_at - time.monotonic())
        done, _ = await asyncio.wait({runs}, timeout=left)
        if not done:
            await _cut(ctx, agents)
        await runs
    except BaseException:  # stopped from outside, or the cut failed: no target runs on
        runs.cancel()  # a running one ends INTERRUPTED, one not admitted yet never starts
        await asyncio.wait({runs})  # their TargetEnded come before RunEnded
        raise


async def _cut(ctx: RunContext, agents) -> None:
    """The run's deadline passed. Each target that has no outcome yet ends ``deadline``, its
    ``TargetEnded`` saying why (``OWN_DEADLINE``); one not admitted yet starts no agent. The
    hosts stop at once: a running coordinator or executor is cancelled (a cut job's ``send``
    is a ``TaskFailed`` with ``reason="deadline"``, and has no report), a waiting one is
    withdrawn. The driver then waits, up to ``CUT_WAIT_S``, until every job's ``send`` has
    ended, so the trace has it. Tasks already running are not waited for: the engine's
    shutdown ends them (``TaskFailed``, ``reason="deadline"``), before ``RunEnded``, and with
    the concurrent runtime it waits for their threads."""
    open_ = [tid for tid, state in ctx.targets.items() if state.outcome is None]
    log.warning("the run's deadline passed: %s end deadline", ", ".join(open_) or "no target")
    for tid in open_:
        ctx.targets[tid].outcome = "deadline"
        ctx.reasons[tid] = OWN_DEADLINE
    await agents.coord_host.stop(drain=False)
    await agents.exec_host.stop(drain=False)
    until = time.monotonic() + CUT_WAIT_S
    while not set(ctx.jobs) <= ctx.ended_jobs:
        if time.monotonic() > until:
            left = sorted(set(ctx.jobs) - ctx.ended_jobs)
            log.error("after the deadline, the sends of %s never ended", ", ".join(left))
            return
        await asyncio.sleep(0.01)


async def _target(ctx: RunContext, agents, tid: str) -> None:
    from flowgentic.host import Agent

    state = ctx.targets[tid]
    who = {"target": tid, "level": "coordinator", "agent": tid}
    ctx.emit("TargetStarted", **who)
    try:
        if state.outcome is not None:  # the run's deadline ended it before it was admitted
            pass
        elif not state.allowed():
            state.outcome = "budget_exhausted"
        else:
            first = coordinator_observation(state)[0]
            result, _ = await agents.coord_host.submit(Agent(id=tid, input=first))
            if state.outcome is None and result.status == "failed":
                state.outcome = outcome_of(result.error, "coordinator")
                why = reason_of(result.error)
                if why:
                    ctx.reasons[tid] = why
            elif state.outcome is None:
                state.outcome = f"failed: the coordinator ended {result.status}"
    except asyncio.CancelledError:  # the run was stopped from outside (_drive): it does not end
        if state.outcome is None:
            state.outcome = INTERRUPTED
        raise
    except Exception as exc:
        log.exception("target %s failed", tid)
        if state.outcome is None:
            state.outcome = f"failed: {exc!r}"
    finally:
        reason = ctx.reasons.get(tid, "")
        ctx.emit("TargetEnded", outcome=str(state.outcome), reason=reason, **who)
        ctx.listeners["coordinator"].forget(tid)
        ctx.drain_replies()

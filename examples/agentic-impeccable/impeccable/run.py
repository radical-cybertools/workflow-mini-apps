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

The driver runs, in order: one warm-up task per task tool (agent ``warmup``: committed, recorded
and applied nowhere) and one warm-up call per fleet (a live one that stays invalid is logged and
the run goes on); ``RunStarted``; the targets, at most ``cfg.admit`` at once, in target order:
``TargetStarted``, the coordinator agent (none when the target allows nothing: it ends
``budget_exhausted`` without a model call), ``TargetEnded`` with the target's outcome;
``RunEnded``. Then, after the engine is shut down and the telemetry stopped, it marks
``run.json`` ended and verifies the run: MiniApp's check ``validator`` is ``validate_run``, which
passes at ``valid`` or ``valid, metric unavailable``.

A target's outcome is set where its end is known: ``stop`` (``stopped_lead``), the evidence
listener (``worker_failed``; an executor's failure, by ``commit.outcome_of``), else the
coordinator's own failure (``commit.outcome_of``: ``TargetEnd`` from ``trim``,
``InvalidOutput``, ``ReplayMismatch``, a model service's error).

The planners: each level's fleet comes from a maker ``(level, ctx) -> PlannerFleet``.
``fixture`` and ``replay`` have defaults (``fixture_fleet``; ``replay_fleet`` over the live
run's ``decisions.jsonl``); a ``live`` run needs both makers. A replay's ``run.json`` names the
live run by its ``run_id`` in ``replay_of`` and copies its ``pair_id``.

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
import sys
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from .commit import outcome_of
from .config import Config, config_hash, load
from .context import RunContext
from .decisions import DecisionLog
from .events import Emitter
from .manifest import mark_ended, read_run_json, write_run_json
from .prompts import LEVELS, WARMUP, coordinator_observation, warmup_observation

log = logging.getLogger(__name__)

MODES = ("fixture", "live", "replay")
PASSING = ("valid", "valid, metric unavailable")
FleetMaker = Callable[[str, RunContext], Any]
_otel: Any = None  # Flowgentic's OTel export, configured once per process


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
) -> int:
    """Run ``cfg``'s targets once into ``run_dir``; the exit code: MiniApp's exit hint (0 when
    the validator passes and the telemetry is complete), 1 when the run failed or one of its
    hooks did (a listener's error, a checked call not committed: logged with their count), 2
    when it is refused (``run_dir`` holds a run already, or a live run without fleet makers). An
    error of a fleet maker, or of building the agents, is raised, after the engine is shut down.

    ``mode``: ``fixture``, ``live`` or ``replay`` (with ``replay_of``, the live run's directory).
    ``admit`` replaces ``cfg.admit``. ``coordinator`` and ``executor``: the levels' fleet makers,
    each ``(level, ctx) -> PlannerFleet``, by default the mode's. ``label``: run.json's.
    ``otel``: a directory for Flowgentic's OpenTelemetry files (``flowgentic[otlp]``); it also
    exports over OTLP/HTTP (the module's docstring)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; use one of {list(MODES)}")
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
        decisions = DecisionLog.read(Path(replay_of) / "decisions.jsonl")
        default = _replay_maker(decisions)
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
    exporter = _configure_otel(otel, run_id) if otel is not None else None
    try:
        return asyncio.run(_run(cfg, mode, run_dir, ids, makers, label))
    finally:
        if exporter is not None:
            exporter.shutdown()


def _fixture_maker(level: str, ctx: RunContext):
    from .transports import fixture_fleet

    return fixture_fleet(level, ctx.lookup, ctx.cfg, ctx.emit)


def _replay_maker(decisions: list[dict]) -> FleetMaker:
    def make(level: str, ctx: RunContext):
        from .transports import replay_fleet

        return replay_fleet(level, decisions, ctx.cfg, ctx.emit)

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


async def _run(cfg: Config, mode: str, run_dir: Path, ids: dict, makers, label) -> int:
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import ConcurrentExecutionBackend

    from wfMiniAPI.api import MiniApp

    from .agents import build
    from .validate import validate_run

    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=cfg.workers))
    flow = await WorkflowEngine.create(backend=backend)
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
        ctx = RunContext.create(cfg, run_dir, emitter.emit)
        fleets = {level: makers[level](level, ctx) for level in LEVELS}
        agents = build(ctx, fleets, flow, telemetry)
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
        "label": label,
        "config_hash": chash,
        "config_path": "config.yaml",
        "seed": cfg.seed,
        "targets": list(ctx.targets),
        "admit": cfg.admit,
        "runtime": "concurrent",
        "allocation": None,
        "delay": None,
        "versions": _versions(),
        "t_start": time.time(),
        "outcomes": {},
    }
    write_run_json(run_dir / "run.json", manifest)
    failed = False
    try:
        async with app, flow.workflow_scope("impeccable"):
            async with agents.exec_host, agents.coord_host:
                try:
                    await _warmup(ctx, agents)
                    ctx.emit("RunStarted")
                    await _drive(ctx, agents)
                finally:
                    ctx.emit("RunEnded")
                    for fleet in fleets.values():
                        for transport in fleet.transports:
                            await transport.aclose()
    except Exception:
        failed = True
        log.exception("the run failed")
    finally:
        try:
            await flow.shutdown()
        finally:
            await telemetry.stop()
            ctx.drain_replies()
            outcomes = {tid: state.outcome for tid, state in ctx.targets.items()}
            mark_ended(run_dir / "run.json", outcomes, time.time())
            app.verify()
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


async def _warmup(ctx: RunContext, agents) -> None:
    """One task per task tool and one call per fleet, before any target starts."""
    from .agents import SYSTEMS

    args = {"screen": {}, "dock": {"compound": "c000000", "exhaustiveness": 1}}
    jobs = [
        agents.runtime.submit(
            tool, WARMUP, f"warmup-{name}", args.get(name, {"compound": "c000000"})
        )
        for name, tool in agents.tasks.items()
    ]
    ended = await asyncio.gather(*jobs, return_exceptions=True)
    for name, out in zip(agents.tasks, ended, strict=True):
        if isinstance(out, BaseException):  # its purpose is latency: the run goes on
            log.warning("the %s warm-up task failed: %s: %s", name, type(out).__name__, out)
    said = {}
    for level, fleet in agents.fleets.items():
        messages = [
            {"role": "system", "content": SYSTEMS[level]},
            {"role": "user", "content": warmup_observation(level)},
        ]
        try:
            await fleet.ainvoke(WARMUP, messages, tools=agents.runners[level].tool_schemas)
            said[level] = "ok"
        except Exception as exc:  # its purpose is latency, not validity (point 6)
            said[level] = f"{type(exc).__name__}: {exc}"
            log.warning("the %s fleet's warm-up call failed: %s", level, exc)
    path = ctx.run_dir / "warmup.json"
    path.write_text(json.dumps({"tasks": ctx.warmup, "calls": said}, indent=2) + "\n")


async def _drive(ctx: RunContext, agents) -> None:
    """The targets, at most ``cfg.admit`` at once, started in target order."""
    gate = asyncio.Semaphore(ctx.cfg.admit)

    async def one(tid: str) -> None:
        async with gate:
            await _target(ctx, agents, tid)

    await asyncio.gather(*(one(tid) for tid in ctx.targets))


async def _target(ctx: RunContext, agents, tid: str) -> None:
    from flowgentic.host import Agent

    state = ctx.targets[tid]
    who = {"target": tid, "level": "coordinator", "agent": tid}
    ctx.emit("TargetStarted", **who)
    try:
        if not state.allowed():
            state.outcome = "budget_exhausted"
        else:
            first = coordinator_observation(state)[0]
            result, _ = await agents.coord_host.submit(Agent(id=tid, input=first))
            if state.outcome is None:
                state.outcome = (
                    outcome_of(result.error, "coordinator")
                    if result.status == "failed"
                    else f"failed: the coordinator ended {result.status}"
                )
    except Exception as exc:
        log.exception("target %s failed", tid)
        if state.outcome is None:
            state.outcome = f"failed: {exc!r}"
    finally:
        ctx.emit("TargetEnded", outcome=str(state.outcome), **who)
        ctx.listeners["coordinator"].forget(tid)
        ctx.drain_replies()

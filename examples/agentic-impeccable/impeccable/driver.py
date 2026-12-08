"""The run's driver: between the agents being built and the engine being shut down
(``run.py``), it warms the run up and drives its targets.

The warm-up (``warmup``), before any target starts: the wait for the reference data's service
(``mcp_server.ReferenceServer``, which the run launched as it started), so that no lookup pays
its start-up after ``RunStarted``; one warm-up task per task tool (agent ``warmup``: committed,
recorded and applied nowhere); one warm-up call per fleet, at once (a live one that stays
invalid is logged and the run goes on). ``warmup.json`` records what each came to. Then the run
emits ``RunStarted``, and ``drive`` runs the targets, at most ``cfg.admit`` at once, in target
order: ``TargetStarted``, the coordinator agent (none when the target allows nothing: it ends
``budget_exhausted`` without a model call), ``TargetEnded`` with the target's outcome.

A target's outcome is set where its end is known: ``stop`` (``stopped_lead``), the evidence
listener (``worker_failed``; an executor's failure, by ``commit.outcome_of``), the run's
deadline (``deadline``, ``_cut``), else the coordinator's own failure (``commit.outcome_of``:
``TargetEnd`` from ``trim``, ``InvalidOutput``, ``ReplayMismatch``, ``LiveEnded``, a model
service's error, the model-call limit). The model-call limit on a target that allows nothing
is ``budget_exhausted``, as ``trim`` would have ended it (``_limit_past_the_end``).
``TargetEnded`` gives the reason when the trace must say why (the trace contract in
``metrics.py``).

When the run's deadline passes with targets still open, they end ``deadline``, a target not
admitted yet starts no agent, and the agents are stopped (``_cut``). A run stopped from outside
cancels the warm-up, which cancels its tasks and waits for them, or ``drive``: a running target
ends ``interrupted`` (``INTERRUPTED``), one not admitted yet never starts.

The warm-up is bounded, so that a service that hangs cannot hold the run before its targets
start: the reference service's wait by its own start's bound (``mcp_server.STARTUP_S``) or the
deadline; the tasks by the deadline, when there is one; each model call by the warm-up's own
bound, ``warmup_bound`` (the config's ``timeout_s`` + ``outage_s``: one request's timeout and
the outage the fleet waits out), or by the deadline when that comes first. What is cut there is
logged and written to ``warmup.json`` ("timed out: ..."), and the run goes on to its targets,
whose own calls meet the services as they are."""

import asyncio
import json
import logging
import time
from collections.abc import Callable

from .commit import outcome_of, reason_of
from .config import Config
from .context import RunContext
from .metrics import OWN_DEADLINE
from .prompts import WARMUP, coordinator_observation, warmup_observation
from .state import TargetState

log = logging.getLogger(__name__)

CUT_WAIT_S = 30.0  # how long the deadline's cut waits for the stopped jobs' sends to end
INTERRUPTED = "interrupted"  # TargetEnded's outcome for a target running when the run is stopped


def warmup_bound(cfg: Config) -> float:
    """The warm-up's own bound on each of its model calls, in seconds: one request's timeout
    and the outage the fleet waits out (``timeout_s + outage_s``)."""
    return cfg.timeout_s + cfg.outage_s


async def reference_up(reference, left: Callable[[], float | None]) -> dict:
    """Wait for the reference service (``reference.client()``), within the deadline when there
    is one. Its record in ``warmup.json``: ``outcome`` (``ok``, else what it came to, which is
    logged); ``t_launch``, ``t_wait`` and ``t_end`` (wall clock, all inside the run's window,
    after run.json's ``t_start``: the server's launch; the wait's start and end); ``startup_s``
    and ``wait_s`` (from the launch and from the wait's start to its end, monotonic). The
    launch's are None when the server was not launched."""
    t_wait, begun = time.time(), time.monotonic()
    try:
        await asyncio.wait_for(reference.client(), left())
        said = "ok"
    except TimeoutError:
        said = "timed out: the reference service was not up before the run's deadline"
    except Exception as exc:  # its calls will fail with the same error: the run goes on
        said = f"{type(exc).__name__}: {exc}"
    t_end, end = time.time(), time.monotonic()
    if said != "ok":
        log.warning("the reference service: %s", said)
    launched = reference.launched
    return {
        "outcome": said,
        "t_launch": launched[0] if launched else None,
        "t_wait": t_wait,
        "t_end": t_end,
        "startup_s": end - launched[1] if launched else None,
        "wait_s": end - begun,
    }


async def _cancel(jobs) -> None:
    """Cancel ``jobs`` and wait for them, up to ``CUT_WAIT_S``; the error of one that ended with
    one is retrieved (each is logged where it matters), so asyncio reports none as lost."""
    jobs = set(jobs)
    for job in jobs:
        job.cancel()
    if not jobs:
        return
    done, _ = await asyncio.wait(jobs, timeout=CUT_WAIT_S)
    for job in done:
        if not job.cancelled():
            job.exception()


async def warmup(ctx: RunContext, agents, deadline_at: float | None, reference) -> None:
    """The wait for ``reference`` (``mcp_server.ReferenceServer``), then one task per task tool,
    then one call per fleet, at once, before any target starts. Bounded as the module's
    docstring says. What each came to goes to ``warmup.json``."""
    from .agents import SYSTEMS

    def left() -> float | None:
        return None if deadline_at is None else max(0.0, deadline_at - time.monotonic())

    service = await reference_up(reference, left)
    args = {"screen": {}, "dock": {"compound": "c000000", "exhaustiveness": 1}}
    jobs = {
        name: asyncio.ensure_future(
            agents.runtime.submit(
                tool, WARMUP, f"warmup-{name}", args.get(name, {"compound": "c000000"})
            )
        )
        for name, tool in agents.tasks.items()
    }
    try:
        _, cut = await asyncio.wait(jobs.values(), timeout=left())
    except BaseException:  # the warm-up was cancelled (the run stopped): its tasks go with it
        await _cancel(jobs.values())
        raise
    await _cancel(cut)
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
            except Exception as exc:  # its purpose is latency, not validity
                said = f"{type(exc).__name__}: {exc}"
        log.warning("the %s fleet's warm-up call: %s", level, said)
        return said

    levels = list(agents.fleets)
    ended = await asyncio.gather(*(call(level, agents.fleets[level]) for level in levels))
    calls = dict(zip(levels, ended, strict=False))
    record = {"reference": service, "tasks": ctx.warmup, "calls": calls}
    path = ctx.run_dir / "warmup.json"
    path.write_text(json.dumps(record, indent=2) + "\n")


async def drive(ctx: RunContext, agents, deadline_at: float | None) -> None:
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


def _limit_past_the_end(state: TargetState, error: str | None) -> bool:
    """Did the coordinator fail on its model-call limit (``ModelCallLimitExceeded``, the error
    as ``commit.outcome_of`` reads it) where its target allows nothing? Flowgentic checks the
    limit before it calls ``trim``, so when the last allowed decision spent the budget, the
    limit refuses a model call that ``trim`` would not have let through: the target ended
    ``budget_exhausted``, as when its agent is under the limit. A replay, whose agent makes no
    model call for a refused reply, so fewer calls, ends it the same way."""
    name = (error or "").partition(":")[0].strip()
    return name == "ModelCallLimitExceeded" and state.outstanding is None and not state.allowed()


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
                if _limit_past_the_end(state, result.error):
                    state.outcome = "budget_exhausted"
                else:
                    state.outcome = outcome_of(result.error, "coordinator")
                why = reason_of(result.error)
                if why:
                    ctx.reasons[tid] = why
            elif state.outcome is None:
                state.outcome = f"failed: the coordinator ended {result.status}"
    except asyncio.CancelledError:  # the run was stopped from outside (drive): it does not end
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

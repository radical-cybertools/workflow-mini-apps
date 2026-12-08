"""The commitment and the evidence: the two hooks of the run's Flowgentic runtime.

``CommitOrder`` is the runtime's task order. Flowgentic calls its ``admit`` just before it
submits a task or sends a ``send``, after the model's reply arrived and the call's ``prepare``
built the task's input. ``commit`` checks the call against the funnel's rules (``state.py``),
numbers it, changes the state (budget, batch, the job's calls in flight, the coordinator's
outstanding action), then appends its record to ``decisions.jsonl`` (fsynced) and emits
``DecisionCommitted``; then Flowgentic goes on. A refused call raises ``state.Refused``, after a
``DecisionRejected``: the model reads the reason, and nothing is numbered or recorded. The inline
tools ``stop`` and ``report`` commit themselves through the same ``commit``.

The decision record's ``evidence_ids`` and ``obs_hash`` are those of the observation the reply
answered: the marker the level's fleet listener read from the request (``FleetListener.reply_of``,
pre-flight point 1), checked against the agent's evidence now. Numbers: a coordinator's ``T0/d<j>``
counts its committed decisions; an executor's ``<job>/r<r>.<i>`` counts the replies that
committed a call (``r`` from 1) and the committed calls within one (``i`` from 0), in the order
the calls are admitted, which is the reply's order (pre-flight F6).

``EvidenceListener`` is the runtime's listener. It gets a task's ``TaskRecord`` and a ``send``'s
``AgentCallRecord`` as they end, before the agent that made the call is told. For a task whose
worker returned, it emits ``WorkerStarted`` and ``ResultReady`` (dated by the worker), then
checks the result; a valid one is recorded under ``results/<logical id>.json``, applied to the
state, and followed by ``TaskDone`` and ``EvidenceUsable``. A ``send`` that ended with the job's
report (``input_required``, the job's normal end) applies the report to the target. Failures
are ``TaskFailed``: ``outcome`` is Flowgentic's (``error``, ``lost``, ``cancelled``; a
``send``'s reply status), or ``invalid`` for a result that is not the evidence its decision
asked for; a cancelled call's ``reason`` is ``cancelled``. It never raises: its errors are
logged and counted in ``errors``.

What the events carry is the trace contract in ``metrics.py``."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import chem, clock
from .canon import digest
from .config import Config, target_seed
from .decisions import DecisionLog
from .metrics import send_compounds
from .prompts import WARMUP, JobRegistry
from .state import JobState, Refused, TargetState
from .workers import TaskInput, make_input

log = logging.getLogger(__name__)

TASK_TOOLS = ("dock", "esmacs_cg", "ddmd_round", "esmacs_fg")
# Flowgentic's fleet errors that outlived the fleet's Recovery: the model service failed
SERVICE_ERRORS = (
    "ModelServerError",
    "ServerUnavailable",
    "AuthenticationFailed",
    "RequestRejected",
)


def outcome_of(error: str | None, level: str) -> str:
    """A target's outcome from how one of its agents failed: ``error`` is Flowgentic's text for
    the run's error, ``"<exception type>: <message>"``. A cause of the model's own gets the same
    outcome at both levels: a reply that stays invalid (``InvalidOutput``) and an agent the model
    never ends within ``max_model_calls`` (``ModelCallLimitExceeded``) are both
    ``planner_invalid_output``; the model service's errors are ``planner_service_failed``. An
    executor's other failure is ``executor_failed``; a coordinator's is not a terminal outcome,
    so the validator calls the run invalid and the error shows."""
    name, _, said = (error or "").partition(":")
    name, said = name.strip(), said.strip()
    if name == "TargetEnd" and said:
        return said
    if name in ("InvalidOutput", "ModelCallLimitExceeded"):
        return "planner_invalid_output"
    if name == "ReplayMismatch":
        return "replay_mismatch"
    if name in SERVICE_ERRORS:
        return "planner_service_failed"
    if level == "executor":
        return "executor_failed"
    return f"failed: {error}"


def task_input(cfg: Config, target: TargetState, job: JobState | None, tool: str, args: dict):
    """The input of a task call (``workers.make_input``) from the agent's state now: a screen's
    batch is the next one; a dock's ``attempt``, a set's ``k`` and an S2 round's number count
    the compound's results and calls in flight; the parents are the agent's evidence."""
    parents = (job if job is not None else target).evidence
    if tool == "screen":
        batch = target.next_batch
        return make_input(seed=target.seed, tool="ml1", cfg=cfg, batch=batch, parents=parents)
    cid = args["compound"]
    raw = job.raw(cid) if cid in job.compounds else {"values": [], "rounds": []}
    fly = job.in_flight(tool, cid)
    sets, rounds = len(raw["values"]), len(raw["rounds"])
    common = {"seed": target.seed, "tool": tool, "cfg": cfg, "cid": cid, "parents": parents}
    if tool == "dock":
        exh = args["exhaustiveness"]
        return make_input(**common, exhaustiveness=exh, attempt=sets + fly)
    if tool == "esmacs_cg":
        return make_input(**common, k=len(target.cg.get(cid, [])) + sets + fly)
    if tool == "ddmd_round":
        return make_input(**common, k=len(target.rounds.get(cid, [])) + rounds + fly + 1)
    if tool == "esmacs_fg":
        done = len(target.rounds.get(cid, [])) + rounds
        return make_input(**common, k=len(target.fg.get(cid, [])) + sets + fly, rounds_done=done)
    raise ValueError(f"unknown task tool {tool!r}")


def warmup_input(cfg: Config, tool: str) -> TaskInput:
    """A warm-up task's input: the tool on target 0's first compound or batch, nobody's evidence."""
    seed = target_seed(cfg, 0)
    if tool == "screen":
        return make_input(seed=seed, tool="ml1", cfg=cfg, batch=0)
    extra = {
        "dock": {"exhaustiveness": 1, "attempt": 0},
        "esmacs_cg": {"k": 0},
        "ddmd_round": {"k": 1},
        "esmacs_fg": {"k": 0, "rounds_done": 0},
    }[tool]
    return make_input(seed=seed, tool=tool, cfg=cfg, cid="c000000", **extra)


@dataclass
class _Replies:
    """An executor job's committing replies so far: the latest one's Flowgentic ``seq``, its
    number ``r``, its last call's ``index``, and the compounds its calls named."""

    seq: int | None = None
    r: int = 0
    index: int = -1
    compounds: set = field(default_factory=set)


@dataclass
class RunContext:
    """What both hooks, the tools and the driver share in one run: the config, the run
    directory, ``emit`` (``Emitter.emit``), the decision log, the targets' and jobs' states, the
    executors' run ids (``registry``), the fleets' listeners by level, and what the hooks keep
    between calls."""

    cfg: Config
    run_dir: Path
    emit: Callable[..., Any]
    log: DecisionLog
    targets: dict[str, TargetState]
    registry: JobRegistry = field(default_factory=JobRegistry)
    jobs: dict[str, JobState] = field(default_factory=dict)
    listeners: dict[str, Any] = field(default_factory=dict)  # level -> FleetListener
    job_by_key: dict[str, str] = field(default_factory=dict)  # a send's runtime key -> its job
    records: dict[str, dict] = field(default_factory=dict)  # runtime key -> decision record
    reports: dict[str, dict] = field(default_factory=dict)  # job id -> its report
    replies: dict[str, _Replies] = field(default_factory=dict)  # job id -> its numbering
    warmup: list[dict] = field(default_factory=list)  # the warm-up tasks' records

    @classmethod
    def create(cls, cfg: Config, run_dir: Path, emit: Callable[..., Any]) -> "RunContext":
        path = run_dir / "decisions.jsonl"
        path.touch()
        targets = {f"T{t}": TargetState(t, target_seed(cfg, t), cfg) for t in range(cfg.targets)}
        return cls(cfg, run_dir, emit, DecisionLog(path), targets)

    def lookup(self, agent: str) -> TargetState | JobState:
        """An agent's state by its logical id: a target (``T0``) or a job (``T0/d3``)."""
        if agent in self.targets:
            return self.targets[agent]
        return self.jobs[agent]

    def who(self, agent_id: str) -> tuple[str, TargetState, JobState | None]:
        """Flowgentic's agent id as ``(level, target, job)``: a coordinator's id is its target's;
        an executor's run id is paired with its job by its first ``trim``."""
        if agent_id in self.targets:
            return "coordinator", self.targets[agent_id], None
        job = self.jobs.get(self.registry.job_of(agent_id) or "")
        if job is None:
            raise Refused(f"no target or job runs as agent {agent_id}")
        return "executor", job.target, job

    def prepared(self, agent_id: str, tool: str, args: dict) -> TaskInput | None:
        """A task call's input, for its tool's ``prepare``; None when it cannot be built, and
        then admission refuses the call."""
        try:
            if agent_id == WARMUP:
                return warmup_input(self.cfg, tool)
            _, target, job = self.who(agent_id)
            return task_input(self.cfg, target, job, tool, args)
        except (KeyError, Refused, TypeError, ValueError) as exc:
            log.warning(
                "no input for %s's %s %s: %s: %s", agent_id, tool, args, type(exc).__name__, exc
            )
            return None

    def write_result(self, lid: str, data: dict) -> None:
        path = self.run_dir / "results" / f"{lid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, sort_keys=True) + "\n")

    def drain_replies(self) -> None:
        """Append the fleets' raw replies kept so far to ``model/replies.jsonl``."""
        rows = [r for listener in self.listeners.values() for r in listener.drain_replies()]
        if not rows:
            return
        path = self.run_dir / "model" / "replies.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def _stamp(at) -> bool:
    """Is ``at`` a time as ``clock.now()`` gives it, which an event can be dated by?"""
    kinds = {"t_mono_ns": int, "t_wall": float, "clock_domain": str, "host": str, "pid": int}
    return isinstance(at, dict) and all(isinstance(at.get(k), t) for k, t in kinds.items())


def _child(did: str, tool: str) -> str:
    if tool == "screen":
        return f"{did}/ml1"
    if tool in TASK_TOOLS:
        return f"{did}/task"
    return did if tool == "send" else ""


class CommitOrder:
    """The runtime's task order: every task call and ``send`` is committed in ``admit``. See
    the module's docstring. ``errors`` counts the checked calls it could not commit (logged,
    refused): the state could not take one, or its record could not be written."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.errors = 0

    async def admit(self, info) -> None:
        """Commit the call (``commit``), or raise ``Refused``. A warm-up task commits nothing; a
        call already committed (its runtime key in the log) is not committed again."""
        if info.agent_id == WARMUP or self.ctx.log.seen(info.key):
            return
        kwargs = dict(info.kwargs or {})
        args = kwargs if info.tool == "send" else dict(info.args)
        self.commit(info.agent_id, info.call_id, info.tool, args, key=info.key, inp=kwargs)

    def done(self, info) -> None:
        """Nothing: Flowgentic calls it as the call ends, before the listener has the record, so
        the coordinator's outstanding action is released by the evidence (the listener), not
        here."""

    def commit(
        self,
        agent_id: str,
        call_id: str,
        tool: str,
        args: dict,
        *,
        key: str | None = None,
        inp: dict | None = None,
    ) -> dict:
        """Check, number, apply and record one call of ``agent_id``'s latest reply; return its
        decision record. ``key``: the runtime's key of the call (an inline tool's is made from
        its reply); ``inp``: a task call's prepared keywords, whose ``inp`` is checked against
        the input the state gives now. The state takes the call before its record is written,
        so ``decisions.jsonl`` never holds a decision the state did not take; a call it could
        not take, or whose record could not be written, is refused (``DecisionRejected``) and
        counted in ``errors``."""
        ctx = self.ctx
        level, target, job = ctx.who(agent_id)
        agent = f"T{target.t}" if job is None else job.job_id
        listener = ctx.listeners[level]
        found = listener.reply_of(agent_id, call_id)
        rc = found[0] if found else None
        try:
            if rc is None:
                raise Refused(f"no reply of the model holds the call {call_id}")
            if rc.agent != agent:
                raise Refused(f"the call answers an observation of {rc.agent}, not of {agent}")
            self._check(level, target, job, tool, args, rc, inp)
        except Refused as exc:
            self.rejected(level, agent, tool, str(exc), rc, call_id)
            raise
        key = key or f"{agent_id}/inline-{rc.seq}/{call_id}"
        if level == "coordinator":
            r, i = target.decisions, 0
            did = f"{agent}/d{r}"
        else:
            n = ctx.replies.setdefault(job.job_id, _Replies())
            r, i = (n.r, n.index + 1) if n.seq == rc.seq else (n.r + 1, 0)
            did = f"{agent}/r{r}.{i}"
        try:
            stage, compounds = self._apply(level, target, job, did, tool, args, key, rc)
            at = clock.now()
            rec = {
                "decision_id": did,
                "target": f"T{target.t}",
                "level": level,
                "agent": agent,
                "reply": r,
                "index": i,
                "tool": tool,
                "args": dict(args),
                "evidence_ids": list(rc.evidence_ids),
                "obs_hash": rc.obs_hash,
                "key": key,
                "attempt": rc.attempt,
                "t_mono_ns": at["t_mono_ns"],
                "t_wall": at["t_wall"],
                "clock_domain": at["clock_domain"],
            }
            ctx.log.append(rec)
        except Exception as exc:
            self.errors += 1
            log.exception("%s's %s %s was checked but not committed", agent, tool, args)
            reason = f"not committed: {type(exc).__name__}: {exc}"
            self.rejected(level, agent, tool, reason, rc, call_id)
            raise Refused(reason) from exc
        ctx.records[key] = rec
        ctx.emit(
            "DecisionCommitted",
            at=at,
            target=rec["target"],
            level=level,
            agent=agent,
            decision_id=did,
            action=tool,
            stage=stage,
            compounds=compounds,
            evidence_ids=list(rc.evidence_ids),
            logical_task_id=_child(did, tool),
            tool_call_id=call_id,
            actor=listener.actor,
            attempt=rc.attempt,
        )
        return rec

    def _check(self, level, target, job, tool, args, rc, inp) -> None:
        state = job if job is not None else target
        now = [eid for eid, _ in state.evidence]
        if list(rc.evidence_ids) != now:
            raise Refused(
                f"the observation is out of date: it cites {list(rc.evidence_ids)}, "
                f"the latest evidence is {now}"
            )
        if level == "coordinator":
            if tool == "screen":
                target.check_screen()
            elif tool == "send":
                target.check_send(args.get("agent_id"), send_compounds(args))
            elif tool == "stop":
                target.check_stop(args.get("lead"))
            else:
                raise Refused(f"{tool} is not a coordinator's action")
        elif tool == "report":
            if len(rc.calls) != 1:
                raise Refused("report goes alone in its reply")
            job.check_report(list(args.get("compounds") or []))
        elif tool in TASK_TOOLS:
            cid = args.get("compound")
            job.check_tool(tool, cid, **{k: v for k, v in args.items() if k != "compound"})
            n = self.ctx.replies.get(job.job_id)
            if n is not None and n.seq == rc.seq and cid in n.compounds:
                raise Refused(f"{cid} has a call in this reply already: one call per compound")
        else:
            raise Refused(f"{tool} is not an executor's action")
        if tool == "screen" or tool in TASK_TOOLS:
            given = (inp or {}).get("inp") or {}
            want = task_input(self.ctx.cfg, target, job, tool, args)
            if given.get("input_hash") != want["input_hash"]:
                raise Refused(f"the input of this {tool} call is out of date: call it again")

    def _apply(self, level, target, job, did, tool, args, key, rc) -> tuple[str, list]:
        """The state changes of a committed call; its stage and compounds, for the event. What
        can fail (the charge, a new job) comes before anything changes, so a call the state
        cannot take changes nothing."""
        ctx = self.ctx
        if level == "coordinator":
            if tool == "screen":
                target.charge(chem.cost("ml1", ctx.cfg))
                target.decisions += 1
                target.outstanding = did
                target.next_batch += 1
                return "ml1", []
            if tool == "send":
                stage, cids = args["agent_id"], send_compounds(args)
                new = JobState(did, target, stage, cids)
                target.decisions += 1
                target.outstanding = did
                ctx.jobs[did] = new
                ctx.job_by_key[key] = did
                return stage, cids
            target.decisions += 1
            return "", [args["lead"]]
        cid, extra = args.get("compound"), {k: v for k, v in args.items() if k != "compound"}
        if tool != "report":
            target.charge(job._cost(tool, **extra))
        n = ctx.replies[job.job_id]
        if n.seq != rc.seq:
            n.seq, n.r, n.index, n.compounds = rc.seq, n.r + 1, 0, set()
        else:
            n.index += 1
        if tool == "report":
            return job.stage, list(args["compounds"])
        n.compounds.add(cid)
        job.commit(tool, cid, extra)
        return job.stage, [cid]

    def rejected(self, level, agent, tool, reason, rc, call_id) -> None:
        """A refused call's ``DecisionRejected``; it never raises."""
        try:
            self.ctx.emit(
                "DecisionRejected",
                target=agent.split("/")[0],
                level=level,
                agent=agent,
                action=tool,
                reason=f"refused: {reason}",
                actor=self.ctx.listeners[level].actor,
                attempt=rc.attempt if rc is not None else 0,
                evidence_ids=list(rc.evidence_ids) if rc is not None else [],
                tool_call_id=call_id,
            )
        except Exception:
            log.exception("DecisionRejected for %s %s not emitted", agent, tool)


class EvidenceListener:
    """The runtime's listener: see the module's docstring. ``errors`` counts records it failed
    on (logged); it never raises, as a raising listener would fail the call."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.errors = 0

    def __call__(self, record) -> None:
        try:
            if hasattr(record, "callee"):
                self._agent_call(record)
            else:
                self._task(record)
        except Exception:
            self.errors += 1
            log.exception("the evidence listener failed on %s", record.info.key)

    def _task(self, record) -> None:
        ctx, info = self.ctx, record.info
        if info.agent_id == WARMUP:
            self._warmup(record)
            return
        if record.outcome == "refused":  # a DecisionRejected was emitted at admission (F35)
            return
        rec = ctx.records.get(info.key)
        if rec is None:
            log.warning("a task record without a committed decision: %s", info.key)
            return
        did, tool = rec["decision_id"], rec["tool"]
        target = ctx.targets[rec["target"]]
        job = ctx.jobs.get(rec["agent"]) if rec["level"] == "executor" else None
        lid = _child(did, tool)
        who = {
            "target": rec["target"],
            "level": rec["level"],
            "agent": rec["agent"],
            "decision_id": did,
            "logical_task_id": lid,
            "action": tool,
            "task_id": record.uid,
            "attempt": record.attempt,
        }
        inp = (info.kwargs or {}).get("inp") or {}
        outcome = record.outcome
        if outcome == "ok":
            self._worker_ran(who, record.value)
            why = self._invalid(rec, target, inp, record.value)
            if why is None:
                self._deliver(rec, target, job, lid, who, inp, record)
                return
            reason, outcome = f"invalid result: {why}", "invalid"
        else:
            reason = "cancelled" if outcome == "cancelled" else record.error or "failed"
        ctx.emit("TaskFailed", reason=reason, outcome=outcome, **who)
        if job is not None:
            job.release(tool, rec["args"]["compound"])
        if record.outcome != "cancelled" and target.outcome is None:
            target.outcome = "worker_failed"

    @staticmethod
    def _invalid(rec: dict, target: TargetState, inp: dict, out) -> str | None:
        """Why a task's result is not the evidence its decision asked for, or None."""
        if not isinstance(out, dict) or "value" not in out:
            return "no value"
        if out.get("payload_hash") != digest(out["value"]):
            return "its payload hash is not its value's"
        if out.get("input_hash") != inp.get("input_hash"):
            return "the worker ran another input"
        if inp.get("target_seed") != target.seed:
            return "another target's seed"
        tool = "ml1" if rec["tool"] == "screen" else rec["tool"]
        if inp.get("tool") != tool or (tool != "ml1" and inp.get("cid") != rec["args"]["compound"]):
            return "another call's input"
        if [p for p, _ in inp.get("parents", [])] != rec["evidence_ids"]:
            return "its parents are not its decision's evidence"
        return None

    def _worker_ran(self, who: dict, out) -> None:
        """The worker's ``WorkerStarted`` and ``ResultReady``, dated by the worker, whenever it
        returned its stamps: before the result is judged, so an invalid result has them too."""
        if not isinstance(out, dict) or not all(_stamp(out.get(k)) for k in ("started", "ready")):
            return
        h = out.get("payload_hash")
        self.ctx.emit("WorkerStarted", at=out["started"], actor="worker", **who)
        self.ctx.emit(
            "ResultReady",
            at=out["ready"],
            actor="worker",
            payload_hash=h if isinstance(h, str) else "",
            **who,
        )

    def _deliver(self, rec, target, job, lid, who, inp, record) -> None:
        ctx, out = self.ctx, record.value
        h = out["payload_hash"]
        ctx.write_result(lid, {"input": inp, "output": out})
        if job is None:
            top = [(cid, est) for cid, est in out["value"]["top"]]
            target.apply_screen(top, evidence=(lid, h))
        else:
            job.apply(rec["tool"], rec["args"]["compound"], out["value"], evidence=(lid, h))
        ctx.emit("TaskDone", t_admit_wall=float(record.t_admit), **who)
        ctx.emit("EvidenceUsable", payload_hash=h, **who)

    def _agent_call(self, record) -> None:
        ctx, info = self.ctx, record.info
        if info.tool != "send" or record.outcome == "refused":
            return
        did = ctx.job_by_key.get(info.key)
        if did is None:
            log.warning("a send record without a committed decision: %s", info.key)
            return
        job = ctx.jobs[did]
        target, tid = job.target, f"T{job.target.t}"
        who = {"target": tid, "level": "coordinator", "agent": tid, "decision_id": did}
        who.update(action="send", stage=job.stage, outcome=record.outcome)
        report = ctx.reports.get(did)
        if record.outcome in ("input_required", "completed") and report is not None:
            lid, h = f"{did}/report", digest(report)
            if digest(job.finish(evidence=(lid, h))) != h:
                log.error("the report of %s changed after it was recorded", did)
            ctx.emit("EvidenceUsable", logical_task_id=lid, payload_hash=h, **who)
        elif record.outcome == "canceled":  # stopped from outside: whoever stopped it ends it
            ctx.emit("TaskFailed", logical_task_id=did, reason="cancelled", **who)
        else:
            if target.outcome is None:
                said = record.reply.text if record.reply is not None else record.outcome
                failed = record.outcome == "failed"
                target.outcome = outcome_of(said, "executor") if failed else "executor_failed"
            ctx.emit("TaskFailed", logical_task_id=did, reason=target.outcome, **who)
        run_id = ctx.registry.run_of(did)
        if run_id is not None and "executor" in ctx.listeners:
            ctx.listeners["executor"].forget(run_id)

    def _warmup(self, record) -> None:
        out = record.value if record.outcome == "ok" and isinstance(record.value, dict) else {}
        self.ctx.warmup.append(
            {
                "tool": record.info.tool,
                "outcome": record.outcome,
                "error": record.error,
                "task_id": record.uid,
                "t_submit": record.t_submit,
                "t_admit": record.t_admit,
                "t_start": record.t_start,
                "t_end": record.t_end,
                "payload_hash": out.get("payload_hash"),
            }
        )

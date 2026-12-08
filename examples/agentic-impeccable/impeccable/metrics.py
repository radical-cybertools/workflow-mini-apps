"""The paper's intervals per decision and metrics per run, from a run's records.

A run directory holds ``run.json`` (``manifest.py``), ``decisions.jsonl`` (``decisions.py``, one
record per committed decision, in commit order), RHAPSODY's checkpoint
``telemetry/*.telemetry.jsonl`` (the ``impeccable.*`` lines with ``section == "event"``), the
results ``results/<logical id>.json`` (a task's ``{"input": TaskInput, "output": run_tool's
output}``; a job's ``{"report": {compound: entry}}``), and the config ``run.json`` names in
``config_path`` (relative to the run directory, or absolute), as run, whose ``config_hash`` is
the one in ``run.json``.

Logical ids (the design's "Identities"): coordinator decision ``T0/d3``; a ``screen``'s task
``T0/d3/ml1``; a ``send``'s job ``T0/d3`` and its report ``T0/d3/report``; an executor decision
``T0/d3/r1.0`` and its task ``T0/d3/r1.0/task``. A task's or report's id is its evidence id.

What the events must carry, besides ``target``, ``level``, ``agent``, ``t_mono_ns``,
``clock_domain`` and ``host``:

- ``DecisionCommitted``: ``decision_id`` (the record's), ``action``.
- ``ExecutorStarted``: ``decision_id`` = the ``send``'s; ``agent`` = the job.
- ``WorkerStarted``, ``ResultReady``, ``TaskDone``, ``TaskFailed``: ``decision_id`` (the call's),
  ``logical_task_id``, ``task_id`` (the AsyncFlow uid, shared by an attempt's events);
  ``ResultReady`` the ``payload_hash``; ``TaskDone`` the driver's ``t_admit_wall``. A cancelled
  task is a ``TaskFailed`` with ``outcome="cancelled"`` and ``reason="cancelled"``; a failed or
  cancelled ``send`` a ``TaskFailed`` with the ``send``'s ``decision_id`` and ``agent``, whose
  ``logical_task_id`` is the job. The trace spells it ``cancelled`` only: Flowgentic's
  ``canceled`` (a stopped agent call) is written so. A task or ``send`` the run's own deadline
  cut has ``reason="deadline"`` (not one whose target a replay ended ``deadline`` where its live
  run did: that is ``cancelled``). A refused call reaches no runtime: a ``DecisionRejected`` and
  no record.
- ``RunEnded`` is the run's last event: the engine is shut down first, so a task it ended
  (a deadline's cut) has its ``TaskFailed`` before it.
- A report's ``ResultReady`` comes from the ``report`` decision, at the executor level.
- ``EvidenceUsable``: ``logical_task_id`` = the evidence id; ``decision_id`` and ``agent`` of the
  decision it answers (the task's call; for a report, the ``send``), so ``agent`` is the agent
  it is delivered to; ``payload_hash``. For a report ``outcome`` may give the agent call's
  status: ``input_required`` is a job's normal end, as ``completed`` is.
- ``TargetEnded``: ``outcome``, the target's (``interrupted`` for one running when the run was
  stopped from outside, which leaves run.json without ``ended``); ``reason`` why it ended there
  when the run's records must say: ``OWN_DEADLINE`` for a target the run's own ``--deadline``
  ended, ``LIVE_ENDED`` (with the outcome) for a replay's target that ended where its live run
  ended it, having used every recorded decision of its agent; else empty.

Intervals use ``t_mono_ns`` of two events on one ``clock_domain``; otherwise they are None and
the row says why. Nothing here writes; only ``load_run`` reads files."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config, config_hash, load
from .decisions import RECORD_KEYS, DecisionLog
from .manifest import read_run_json

PREFIX = "impeccable."
TASK_TOOLS = ("dock", "esmacs_cg", "ddmd_round", "esmacs_fg")
TASK_ACTIONS = ("screen", *TASK_TOOLS)  # decisions whose child is one task
CHILDLESS = ("stop", "report")
# TargetEnded's reasons (the trace contract above)
OWN_DEADLINE = "the run's own deadline passed"
LIVE_ENDED = "replay: live ended here ({})"
DOMAINS = "clock domains differ"
# Why an ``opening`` decision has no EDec1, in the analysis (not a missing input)
OPENING = "opening decision: no evidence before it"
EC4_CLOCK = "wall"  # EC4 is a wall-clock interval (driver's admission to the worker's start)
UNITS = {
    "EDec1": "s",
    "EDec2": "s",
    "ED6": "s",
    "EC4": "s",
    "EW1": "s",
    "EW1_run": "s",
    "ER3_core_h": "core-hours",
    "ER3_accel_h": "accelerator-hours",
    "A2": "s",
    "A8": "iterations",
    "A8_tasks": "tasks",
}

COORD_ID = re.compile(r"^(?P<target>[^/]+)/d(?P<j>\d+)$")
EXEC_ID = re.compile(r"^(?P<job>[^/]+/d\d+)/r(?P<r>\d+)\.(?P<i>\d+)$")

# The fields, and their types, that every event needs here; a run-level event has no target,
# level or agent. An event without them is set aside (``Index.malformed``), never read.
EVENT_FIELDS = {
    "event_type": str,
    "t_mono_ns": int,
    "clock_domain": str,
    "host": str,
    "event_time": (int, float),
}
AGENT_FIELDS = {"target": str, "level": str, "agent": str}
ID_FIELDS = ("decision_id", "logical_task_id")  # a string when present
RUN_LEVEL = ("RunStarted", "RunEnded")


@dataclass
class Run:
    """A run's records. ``events``, ``decisions`` or ``manifest`` is None when its file is
    missing or unreadable; ``problems`` says which, and why the config is missing."""

    events: list[dict] | None
    decisions: list[dict] | None
    manifest: dict | None
    results: dict[str, dict] = field(default_factory=dict)
    config: Config | None = None
    problems: list[str] = field(default_factory=list)
    run_dir: Path | None = None


def _read_events(path: Path) -> list[dict]:
    """The ``impeccable.*`` events of one checkpoint file. Bytes after the last newline are a
    batch still being written, never an event; an invalid complete line raises ValueError."""
    *lines, _unterminated = path.read_text(encoding="utf-8").split("\n")
    out = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}: line {n} is not valid JSON") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"{path.name}: line {n} is not a JSON object")
        if rec.get("section") == "event" and str(rec.get("event_type", "")).startswith(PREFIX):
            out.append(rec)
    return out


def _load_config(run_dir: Path, manifest: dict, problems: list[str]) -> Config | None:
    name = manifest.get("config_path")
    if not name:
        problems.append("config missing: run.json names no config_path")
        return None
    path = Path(name) if Path(name).is_absolute() else run_dir / name
    try:
        cfg = load(path)
    except (OSError, ValueError) as exc:
        problems.append(f"config missing: {exc}")
        return None
    if config_hash(cfg) != manifest.get("config_hash"):
        problems.append(f"config {name} does not match run.json's config_hash")
        return None
    return cfg


def load_run(run_dir) -> Run:
    """Read a run directory. Never raises for a missing or damaged part: it is None and the
    reason is in ``problems``."""
    run_dir = Path(run_dir)
    problems: list[str] = []
    manifest = None
    if (run_dir / "run.json").exists():
        try:
            manifest = read_run_json(run_dir / "run.json")
        except (OSError, ValueError) as exc:
            problems.append(f"run.json unreadable: {exc}")
    else:
        problems.append("run.json missing")
    decisions = None
    if (run_dir / "decisions.jsonl").exists():
        try:
            decisions = DecisionLog.read(run_dir / "decisions.jsonl")
            for n, rec in enumerate(decisions, 1):
                if not isinstance(rec, dict) or any(k not in rec for k in RECORD_KEYS):
                    raise ValueError(f"record {n} lacks keys of {RECORD_KEYS}")
        except (OSError, ValueError) as exc:
            decisions = None
            problems.append(f"decisions.jsonl unreadable: {exc}")
    else:
        problems.append("decisions.jsonl missing")
    events = None
    files = sorted((run_dir / "telemetry").glob("*.telemetry.jsonl"))
    if files:
        try:
            events = [e for f in files for e in _read_events(f)]
        except (OSError, ValueError) as exc:
            problems.append(f"telemetry unreadable: {exc}")
    else:
        problems.append("telemetry missing")
    results = {}
    base = run_dir / "results"
    for f in sorted(base.rglob("*.json")):
        try:
            res = json.loads(f.read_text())
            if not isinstance(res, dict):
                raise ValueError("not a JSON object")
            results[f.relative_to(base).with_suffix("").as_posix()] = res
        except (OSError, ValueError) as exc:
            problems.append(f"results file unreadable: {f.relative_to(run_dir)}: {exc}")
    config = _load_config(run_dir, manifest, problems) if manifest is not None else None
    return Run(events, decisions, manifest, results, config, problems, run_dir)


# ---- shared lookups


def name_of(event: dict) -> str:
    return event["event_type"].removeprefix(PREFIX)


def malformed(event) -> list[str]:
    """The fields of ``EVENT_FIELDS`` (and, but for a run-level event, ``AGENT_FIELDS``) that an
    event lacks or carries with another type, and the ``ID_FIELDS`` it carries as a non-string."""
    if not isinstance(event, dict):
        return ["all fields"]
    need = dict(EVENT_FIELDS)
    if str(event.get("event_type", "")).removeprefix(PREFIX) not in RUN_LEVEL:
        need.update(AGENT_FIELDS)
    bad = [
        k
        for k, kind in need.items()
        if not isinstance(event.get(k), kind) or isinstance(event.get(k), bool)
    ]
    return bad + [
        k for k in ID_FIELDS if event.get(k) is not None and not isinstance(event[k], str)
    ]


def describe(event) -> str:
    """An event by its name and the id it is about, for a reason."""
    if not isinstance(event, dict):
        return repr(event)[:60]
    name = str(event.get("event_type", "")).removeprefix(PREFIX) or "event"
    about = event.get("logical_task_id") or event.get("decision_id") or event.get("target")
    return " ".join(str(x) for x in (name, about) if x) + f" (event {event.get('event_id')})"


def child_id(rec: dict) -> str | None:
    """The logical id of a decision's child: its task, or a ``send``'s job."""
    tool = rec["tool"]
    if tool == "screen":
        return f"{rec['decision_id']}/ml1"
    if tool in TASK_TOOLS:
        return f"{rec['decision_id']}/task"
    if tool == "send":
        return rec["decision_id"]
    return None


def evidence_id(rec: dict) -> str | None:
    """The evidence a decision's child produces: its task's result, or the job's report."""
    if rec["tool"] == "send":
        return f"{rec['decision_id']}/report"
    return child_id(rec)


def send_compounds(args: dict) -> list[str]:
    """A ``send``'s compounds: its ``message``, compound ids separated by commas."""
    return [c.strip() for c in str(args.get("message", "")).split(",") if c.strip()]


class Index:
    """A run's events grouped for lookup, and its decision records by id and agent. An event
    without the fields every event needs is not indexed; ``malformed`` says which and why."""

    def __init__(self, run: Run):
        self.by_name: dict[str, list[dict]] = defaultdict(list)
        self.malformed: list[str] = []
        for e in run.events or []:
            lacks = malformed(e)
            if lacks:
                self.malformed.append(f"{describe(e)}: no valid {', '.join(lacks)}")
            else:
                self.by_name[name_of(e)].append(e)
        self.records = list(run.decisions or [])
        self.record: dict[str, dict] = {}
        self.by_agent: dict[str, list[dict]] = defaultdict(list)
        self.replies: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for rec in self.records:
            self.record.setdefault(rec["decision_id"], rec)
            self.by_agent[rec["agent"]].append(rec)
            m = EXEC_ID.match(rec["decision_id"])
            if m:
                self.replies[(m["job"], int(m["r"]))].append(rec)
        self.committed = self._group("DecisionCommitted", "decision_id")
        self.executor = self._group("ExecutorStarted", "decision_id")
        self.started = self._group("WorkerStarted", "logical_task_id")
        self.ready = self._group("ResultReady", "logical_task_id")
        self.done = self._group("TaskDone", "logical_task_id")
        self.failed = self._group("TaskFailed", "logical_task_id")
        self.usable = self._group("EvidenceUsable", "logical_task_id")

    def _group(self, name: str, key: str) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = defaultdict(list)
        for e in self.by_name[name]:
            out[e.get(key) or ""].append(e)
        return out

    @staticmethod
    def first(table: dict[str, list[dict]], key) -> dict | None:
        found = table.get(key)
        return found[0] if found else None

    def stage(self, rec: dict) -> str:
        if rec["tool"] == "screen":
            return "ml1"
        if rec["tool"] == "send":
            return str(rec["args"].get("agent_id", ""))
        job = self.record.get(rec["agent"])
        if rec["level"] == "executor" and job is not None:
            return str(job["args"].get("agent_id", ""))
        return ""


def span(a: dict | None, b: dict | None, why: list[str], a_name: str, b_name: str):
    """Seconds from event ``a`` to event ``b`` on one clock domain, else None and a reason."""
    if a is None:
        why.append(f"no {a_name}")
        return None
    if b is None:
        why.append(f"no {b_name}")
        return None
    if a["clock_domain"] != b["clock_domain"]:
        why.append(DOMAINS)
        return None
    return (b["t_mono_ns"] - a["t_mono_ns"]) / 1e9


def opens(rec: dict) -> bool:
    """Is this a target's first decision (``T/d0``) or one of a job's first reply (``r1.*``),
    the only decisions that have no evidence to cite?"""
    c, e = COORD_ID.match(rec["decision_id"]), EXEC_ID.match(rec["decision_id"])
    return bool((c and int(c["j"]) == 0) or (e and int(e["r"]) == 1))


def opening(rec: dict) -> bool:
    """A decision that ``opens`` a target or job and cites no evidence: it has no EDec1, as it
    has no evidence to wait for. That is no missing input, so ``decision_rows`` gives it no
    reason and the validator does not count it; the analysis counts it as unavailable, with
    the reason ``OPENING`` (``measures.decisions``)."""
    return opens(rec) and not rec.get("evidence_ids")


def _edec1(ix: Index, rec: dict, commit: dict | None, why: list[str]):
    """Commit minus the latest ``EvidenceUsable`` among the decision's evidence ids. None with
    no reason for an ``opening`` decision; any other decision citing no evidence is None with
    the reason "no evidence ids"."""
    ids = rec.get("evidence_ids") or []
    if not ids:
        if not opening(rec):
            why.append("no evidence ids")
        return None
    usable = [ix.first(ix.usable, e) for e in ids]
    if any(u is None for u in usable):
        why.append("no EvidenceUsable")
        return None
    if commit is not None and any(u["clock_domain"] != commit["clock_domain"] for u in usable):
        why.append(DOMAINS)
        return None
    latest = max(usable, key=lambda u: u["t_mono_ns"])
    return span(latest, commit, why, "EvidenceUsable", "DecisionCommitted")


def _first_task_start(ix: Index, rec: dict, commit: dict | None, why: list[str]):
    """A ``send``'s commitment to its job's first ``WorkerStarted`` (reported apart from EDec2)."""
    tasks = [
        child_id(r) for r in ix.by_agent.get(rec["decision_id"], []) if r["tool"] in TASK_TOOLS
    ]
    if not tasks:
        return None
    starts = [ix.first(ix.started, t) for t in tasks]
    starts = [s for s in starts if s is not None]
    if not starts:
        why.append("no WorkerStarted")
        return None
    if commit is not None and any(s["clock_domain"] != commit["clock_domain"] for s in starts):
        why.append(DOMAINS)
        return None
    first = min(starts, key=lambda s: s["t_mono_ns"])
    return span(commit, first, why, "DecisionCommitted", "WorkerStarted")


def _ec4(ix: Index, task: str, why: list[str]):
    """Ready-task wait: the driver's admission (``TaskDone.t_admit_wall``) to the worker's start
    (``WorkerStarted.event_time``), wall clock, only when the worker ran on the driver's host."""
    done = ix.first(ix.done, task)
    if done is None:
        why.append("no TaskDone")
        return None
    started = [s for s in ix.started.get(task, []) if s.get("task_id") == done.get("task_id")]
    if not started:
        why.append("no WorkerStarted")
        return None
    admitted = done.get("t_admit_wall")
    if not isinstance(admitted, (int, float)) or isinstance(admitted, bool) or not admitted:
        why.append("no admission time")
        return None
    if started[0]["host"] != done["host"]:
        why.append("worker on another host")
        return None
    return started[0]["event_time"] - admitted


def _barrier(ix: Index, rec: dict, why: list[str]):
    """The previous reply's last result minus its first: the wait for its slowest task. One
    value per reply, on its first decision (``r<r>.0``, ``r`` from 2); None on the others."""
    m = EXEC_ID.match(rec["decision_id"])
    if not m or int(m["r"]) < 2 or int(m["i"]) != 0:
        return None
    prev = ix.replies.get((m["job"], int(m["r"]) - 1), [])
    ids = [evidence_id(p) for p in prev if p["tool"] in TASK_TOOLS]
    if not ids:
        why.append("no previous reply")
        return None
    usable = [ix.first(ix.usable, e) for e in ids]
    if any(u is None for u in usable):
        why.append("no EvidenceUsable")
        return None
    if len({u["clock_domain"] for u in usable}) > 1:
        why.append(DOMAINS)
        return None
    ts = [u["t_mono_ns"] for u in usable]
    return (max(ts) - min(ts)) / 1e9


def decision_rows(run: Run) -> list[dict]:
    """One row per committed decision, both levels, in commit order: EDec1, EDec2 (and a
    ``send``'s commitment to its job's first task start), ED6, EC4 (wall clock) and the
    barrier wait, in seconds; ``unavailable`` says why an interval that applies is None."""
    ix = Index(run)
    rows = []
    for rec in ix.records:
        did, action = rec["decision_id"], rec["tool"]
        why: list[str] = []
        commit = ix.first(ix.committed, did)
        if commit is None:
            why.append("no DecisionCommitted")
        edec2 = first_task = ec4 = None
        if action in TASK_ACTIONS:
            start = ix.first(ix.started, child_id(rec))
            edec2 = span(commit, start, why, "DecisionCommitted", "WorkerStarted")
            ec4 = _ec4(ix, child_id(rec), why)
        elif action == "send":
            start = ix.first(ix.executor, did)
            edec2 = span(commit, start, why, "DecisionCommitted", "ExecutorStarted")
            first_task = _first_task_start(ix, rec, commit, why)
        ed6, ev = None, evidence_id(rec)
        if ev is not None:
            ready, usable = ix.first(ix.ready, ev), ix.first(ix.usable, ev)
            ed6 = span(ready, usable, why, "ResultReady", "EvidenceUsable")
        rows.append(
            {
                "level": rec["level"],
                "target": rec["target"],
                "agent": rec["agent"],
                "decision_id": did,
                "action": action,
                "stage": ix.stage(rec),
                "args": rec["args"],
                "edec1_s": _edec1(ix, rec, commit, why),
                "edec2_s": edec2,
                "edec2_first_task_s": first_task,
                "ed6_s": ed6,
                "ec4_s": ec4,
                "ec4_clock": EC4_CLOCK if action in TASK_ACTIONS else None,
                "barrier_wait_s": _barrier(ix, rec, why),
                "unavailable": "; ".join(dict.fromkeys(why)),
            }
        )
    return rows


# ---- per run


def _targets(run: Run, ix: Index) -> list[str]:
    if run.manifest and isinstance(run.manifest.get("targets"), list):
        return list(run.manifest["targets"])
    return list(dict.fromkeys(r["target"] for r in ix.records))


def run_metrics(run: Run) -> dict:
    """The paper's per-run metric IDs (units in ``UNITS``): EW1 (first task start to last task
    end: a task's ``ResultReady``, or, for a task that started and gave none, cut or failed,
    its ``TaskFailed``; the trace records no start, no ``WorkerStarted``, for a task cut,
    cancelled or failed while running, so such a task does not end EW1, and in a run cut by its
    own deadline EW1 can be shorter than the time the workers were busy) with EW1_run
    (``RunStarted`` to the last ``TargetEnded``) beside it; ER3 from ``run.json``'s allocation
    × the run's wall time, None without an allocation; per target A2 (``RunStarted`` to its
    accepted ``stop``) and A8 (coordinator decisions through that stop), with its tasks counted
    beside (A8_tasks), None for a target with no stop. ``unavailable`` names each metric whose
    inputs are missing or on different clock domains."""
    ix = Index(run)
    why: dict[str, str] = {}
    out: dict = {}

    tasks = {child_id(r) for r in ix.records if r["tool"] in TASK_ACTIONS}
    starts = [e for t in tasks for e in ix.started.get(t, [])]
    ends = [
        e
        for t in tasks
        for e in (ix.ready.get(t) or (ix.failed.get(t, []) if ix.started.get(t) else []))
    ]
    out["EW1"] = None
    if starts and ends:
        if len({e["clock_domain"] for e in starts + ends}) > 1:
            why["EW1"] = DOMAINS
        else:
            first = min(e["t_mono_ns"] for e in starts)
            out["EW1"] = (max(e["t_mono_ns"] for e in ends) - first) / 1e9

    run_start = ix.first(ix.by_name, "RunStarted")
    target_ends = ix.by_name.get("TargetEnded", [])
    out["EW1_run"] = None
    if run_start is not None and target_ends:
        if any(e["clock_domain"] != run_start["clock_domain"] for e in target_ends):
            why["EW1_run"] = DOMAINS
        else:
            last = max(target_ends, key=lambda e: e["t_mono_ns"])
            out["EW1_run"] = (last["t_mono_ns"] - run_start["t_mono_ns"]) / 1e9

    manifest = run.manifest or {}
    alloc = manifest.get("allocation") or {}
    hours = None
    if manifest.get("ended") is not None and manifest.get("t_start") is not None:
        hours = (manifest["ended"] - manifest["t_start"]) / 3600
    for key, unit in (("ER3_core_h", "cpus"), ("ER3_accel_h", "gpus")):
        has = alloc.get(unit) is not None and hours is not None
        out[key] = alloc[unit] * hours if has else None

    out["A2"], out["A8"], out["A8_tasks"] = {}, {}, {}
    for t in _targets(run, ix):
        out["A2"][t] = out["A8"][t] = out["A8_tasks"][t] = None
        mine = [r for r in ix.records if r["target"] == t]
        stops = [k for k, r in enumerate(mine) if r["tool"] == "stop"]
        if not stops:
            continue
        upto = mine[: stops[0] + 1]
        out["A8"][t] = sum(1 for r in upto if r["level"] == "coordinator")
        out["A8_tasks"][t] = sum(1 for r in upto if r["tool"] in TASK_ACTIONS)
        a2_why: list[str] = []
        commit = ix.first(ix.committed, upto[-1]["decision_id"])
        out["A2"][t] = span(run_start, commit, a2_why, "RunStarted", "DecisionCommitted")
        if a2_why:
            why[f"A2 {t}"] = "; ".join(a2_why)
    out["unavailable"] = why
    return out

"""The analysis's numbers, event to event: per decision (``decisions``), per run
(``run_numbers``, with ER3's ``shares``), and the distributions of both (``summary``). The
trace they read is the contract in ``metrics.py``; ``analyze.py`` makes the tables and report.

Per decision, at both levels (``metrics.decision_rows``, in seconds):

- EDec1 (decision): the latest ``EvidenceUsable`` among the decision's evidence to its
  ``DecisionCommitted``. An opening decision (a target's first, or one of a job's first reply)
  has no evidence to wait for: it counts as unavailable, with the reason ``OPENING``, and is
  left out of EDec1's distribution. For an executor, that evidence is its previous reply's
  results; ``barrier_wait`` (that reply's last result minus its first) is apart, one value per
  reply.
- EDec2 (realization): ``DecisionCommitted`` to the child's ``WorkerStarted`` (a task) or
  ``ExecutorStarted`` (a ``send``); ``EDec2_first_task``, a ``send``'s commitment to its job's
  first ``WorkerStarted``, apart; none for ``stop`` and ``report``.
- ED6 (delivery): ``ResultReady`` to ``EvidenceUsable`` of the decision's evidence: a task's
  result to its agent, a job's report to the coordinator (on the ``send``'s row).
- EC4 (ready-task wait): the driver's admission of a task to its ``WorkerStarted``, wall clock,
  only for a worker on the driver's host.
- The model call that gave the decision, for a live level only: its agent's ``ModelCall``
  with the decision's attempt and evidence ids (the observation the model was shown: every
  decision of a reply cites it), the latest such at or before the commitment (``model_link``
  ``exact``). Failing that, by time alone among the calls that carry no evidence ids (an older
  trace): its latest call with the attempt, at or after the latest evidence was usable and at
  or before the commitment (``model_link`` ``time window``). A call whose evidence ids differ
  is never linked. Both on the commitment's clock domain.
- The times of its events, from the run's ``RunStarted``: the latest evidence usable, the
  commitment, the child's start, its result ready and usable.

Per run:

- EW1: the first task's start to the last task's end: its result (``ResultReady``), or, for a
  task that started and gave none (cut or failed), its ``TaskFailed``. The trace records no
  start (no ``WorkerStarted``) for a task cut, cancelled or failed while running, so such a
  task does not end EW1: in a run cut by its own deadline, EW1 ends at the last task that
  returned a result or had started and failed, and can be shorter than the time the workers
  were busy. ``EW1_run``: ``RunStarted`` to the last ``TargetEnded``.
- ER3: the allocation's CPUs (core-hours) and GPUs (accelerator-hours) × the run's window,
  run.json's ``t_start`` to ``ended`` (from the run's start, before its runtime and engine
  start, to its end), × the run's share of the reservation: runs that share
  one (the same ``job_id`` on the same ``node``) are counted once, each charged ``1/k`` of the
  capacity while ``k`` of them are in it; so the runs of one reservation add up to its
  capacity × the union of their windows.
- A2: ``RunStarted`` to a target's accepted ``stop``; A8: the coordinator decisions it took to
  get there, with its tasks (``A8_tasks``) beside; only for targets that stopped.
- ``targets_per_s``: targets that ended, other than by the run's deadline, per second of
  ``EW1_run`` (the paper's first root release to last loop termination);
  ``compounds_per_s``: per stage, the compounds whose task finished (ML1: finished screens ×
  the batch size) per second of EW1; ``leads_per_h``: confirmed leads per hour of EW1.
- Counts: tasks per stage (committed), compounds per stage (finished), branches (decisions by
  action; for a task tool, a compound's first and its repeats, ``_again``: a re-dock, a
  refinement), tasks that gave no result by how they ended (``TASK_ENDS``: failed, invalid,
  cancelled, cut by the run's deadline), refused calls; coverage, the part of the decisions
  an interval applies to that has it, and of a live level's decisions those with their model
  call; OpenRouter's tokens and cost, every attempt and the warm-up included.
- ``lookups``: the reference lookups (``compound_info`` calls) of the run's accepted model
  replies, from ``model/replies.jsonl``. A replay makes none, so live minus replay holds a live
  run's lookups and the model turns they add.
- The warm-up, apart (it is inside the run's window, before ``RunStarted``): from the run's
  ``warmup.json``, its wait for the run's reference MCP server (seconds), then its tasks (how
  many; first submission to last end, wall clock); and its model calls from the trace (how
  many; their wait plus service time)."""

import json
import math
from collections import Counter, defaultdict

from .metrics import (
    EXEC_ID,
    OPENING,
    TASK_ACTIONS,
    TASK_TOOLS,
    UNITS,
    Index,
    Run,
    child_id,
    decision_rows,
    evidence_id,
    opening,
    run_metrics,
)

LEVELS = ("coordinator", "executor")
WARMUP = "warmup"  # a warm-up model call's actor: not a decision
LOOKUP = "compound_info"  # an executor's reference lookup: not a decision
STAGE_TOOLS = ("ml1", *TASK_TOOLS)  # each task's tool; ml1 is the screen's
SEND_STAGES = ("dock", "cg", "fg")
INTERVALS = ("edec1_s", "edec2_s", "edec2_first_task_s", "ed6_s", "ec4_s", "barrier_wait_s")
MODEL_COLUMNS = (
    "model_wait_s",
    "model_service_s",
    "model",
    "provider",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "model_link",  # how the call was found: "exact" (by evidence ids) or "time window"
)
TIMES = ("t_evidence_s", "t_commit_s", "t_start_s", "t_ready_s", "t_usable_s")
# A task that gave no result, by its TaskFailed (the trace contract in metrics.py): the worker
# raised or was lost; its result was not the evidence asked for; the call was cancelled; the
# run's own deadline cut it.
TASK_ENDS = ("tasks_failed", "tasks_invalid", "tasks_cancelled", "tasks_cut_deadline")
BRANCHES = [
    "branch_screen",
    *(f"branch_send_{s}" for s in SEND_STAGES),
    "branch_stop",
    *(b for t in TASK_TOOLS for b in (f"branch_{t}", f"branch_{t}_again")),
    "branch_report",
]
COUNTED = [
    *(f"tasks_{t}" for t in STAGE_TOOLS),
    *TASK_ENDS,
    *(f"compounds_{t}" for t in STAGE_TOOLS),
    *BRANCHES,
    "rejected",
]
COVERED = ("EDec1", "EDec2", "ED6", "EC4")  # the intervals whose coverage runs.csv gives
UNIT = {
    **UNITS,
    "EDec2_first_task": "s",
    "barrier_wait": "s",
    "targets_per_s": "targets/s",
    "compounds_per_s": "compounds/s",
    "leads_per_h": "leads/h",
}


def _task_or_send(row: dict) -> bool:
    return row["action"] in TASK_ACTIONS or row["action"] == "send"


def _later_reply(row: dict) -> bool:
    """The first decision of an executor's second or later reply: one barrier per reply."""
    m = EXEC_ID.match(row["decision_id"])
    return bool(m) and int(m["r"]) >= 2 and int(m["i"]) == 0


# (metric ID, the decision row's column, the decisions it applies to); EDec1 to every one, an
# opening decision counted as unavailable (OPENING)
DECISION_METRICS = (
    ("EDec1", "edec1_s", lambda r: True),
    ("EDec2", "edec2_s", _task_or_send),
    ("EDec2_first_task", "edec2_first_task_s", lambda r: r["action"] == "send"),
    ("ED6", "ed6_s", _task_or_send),
    ("EC4", "ec4_s", lambda r: r["action"] in TASK_ACTIONS),
    ("barrier_wait", "barrier_wait_s", _later_reply),
)
RUN_METRICS = ("EW1", "EW1_run", "ER3_core_h", "ER3_accel_h", "targets_per_s", "leads_per_h")
TARGET_METRICS = ("A2", "A8", "A8_tasks")


def backend(manifest: dict | None, level: str | None = None) -> str:
    """The planner backend of a level (run.json's ``planner_backend``), or of the run: the one
    name when both levels share it, else both."""
    pb = (manifest or {}).get("planner_backend")
    if isinstance(pb, str):
        return pb
    pb = pb if isinstance(pb, dict) else {}
    if level is not None:
        return str(pb.get(level, "unknown"))
    names = [str(pb.get(lv, "unknown")) for lv in LEVELS]
    return names[0] if names[0] == names[1] else f"coordinator {names[0]}, executor {names[1]}"


def summary(values) -> dict:
    """``n``, median, p95 (linear between ranks), min and max, as floats; None for each with
    no value."""
    xs = sorted(float(v) for v in values)
    if not xs:
        return {"n": 0, "median": None, "p95": None, "min": None, "max": None}

    def quantile(q):
        pos = q * (len(xs) - 1)
        lo = math.floor(pos)
        hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

    return {
        "n": len(xs),
        "median": quantile(0.5),
        "p95": quantile(0.95),
        "min": xs[0],
        "max": xs[-1],
    }


# ---- per decision


def _at(event: dict | None, t0: dict | None):
    """Seconds from the run's start to ``event``, on its clock domain, else None."""
    if event is None or t0 is None or event["clock_domain"] != t0["clock_domain"]:
        return None
    return (event["t_mono_ns"] - t0["t_mono_ns"]) / 1e9


def _latest_evidence(ix: Index, rec: dict, t0: dict | None) -> dict | None:
    """The ``EvidenceUsable`` of the decision's evidence that came last, when all are on the
    run's clock domain."""
    usable = [ix.first(ix.usable, e) for e in rec.get("evidence_ids") or []]
    if usable and all(_at(u, t0) is not None for u in usable):
        return max(usable, key=lambda u: u["t_mono_ns"])
    return None


def _times(ix: Index, rec: dict, t0: dict | None) -> dict:
    did, ev = rec["decision_id"], evidence_id(rec)
    latest = _latest_evidence(ix, rec, t0)
    start = None
    if rec["tool"] == "send":
        start = ix.first(ix.executor, did)
    elif rec["tool"] in TASK_ACTIONS:
        start = ix.first(ix.started, child_id(rec))
    return {
        "t_evidence_s": _at(latest, t0),
        "t_commit_s": _at(ix.first(ix.committed, did), t0),
        "t_start_s": _at(start, t0),
        "t_ready_s": _at(ix.first(ix.ready, ev), t0) if ev else None,
        "t_usable_s": _at(ix.first(ix.usable, ev), t0) if ev else None,
    }


def _model_calls(ix: Index) -> dict[str, list[dict]]:
    """Each agent's model calls, warm-up aside, in time order."""
    calls = defaultdict(list)
    for e in ix.by_name.get("ModelCall", []):
        if e.get("actor") != WARMUP:
            calls[e["agent"]].append(e)
    for agent_calls in calls.values():
        agent_calls.sort(key=lambda e: e["t_mono_ns"])
    return calls


def _model(calls: dict, rec: dict, commit, evidence, level_backend: str, why: list) -> dict:
    """The model call that gave the decision (see the module's docstring): by the agent, the
    attempt and the evidence ids; by time alone only among calls that carry no evidence ids.
    Only a live level has one."""
    out = dict.fromkeys(MODEL_COLUMNS)
    if not level_backend.startswith("live"):
        why.append(f"model call: none (planner backend {level_backend})")
        return out
    before = [
        c
        for c in calls.get(rec["agent"], [])
        if commit is not None
        and c.get("attempt") == rec.get("attempt")
        and c["clock_domain"] == commit["clock_domain"]
        and c["t_mono_ns"] <= commit["t_mono_ns"]
    ]
    cited = list(rec.get("evidence_ids") or [])
    exact = [c for c in before if c.get("evidence_ids") is not None]
    exact = [c for c in exact if list(c["evidence_ids"]) == cited]
    after = evidence["t_mono_ns"] if evidence is not None else None
    timed = [
        c
        for c in before
        if c.get("evidence_ids") is None and (after is None or c["t_mono_ns"] >= after)
    ]
    if exact:
        call, out["model_link"] = exact[-1], "exact"
    elif timed:
        call, out["model_link"] = timed[-1], "time window"
    else:
        why.append("no ModelCall with its attempt and evidence")
        return out
    out.update({k: call.get(k) for k in MODEL_COLUMNS[2:-1]})
    out.update(model_wait_s=call.get("wait_s"), model_service_s=call.get("service_s"))
    return out


def decisions(run: Run) -> list[dict]:
    """One row per committed decision, in commit order: who, ``metrics.decision_rows``'s
    intervals, the attempts, the model call (``MODEL_COLUMNS``), the event times (``TIMES``),
    and ``unavailable``: why an interval or the model call is missing."""
    ix = Index(run)
    t0 = ix.first(ix.by_name, "RunStarted")
    calls = _model_calls(ix)
    rows = []
    for rec, row in zip(ix.records, decision_rows(run), strict=True):
        why = [row["unavailable"]] if row["unavailable"] else []
        if opening(rec):
            why.append(OPENING)
        level_backend = backend(run.manifest, rec["level"])
        commit = ix.first(ix.committed, rec["decision_id"])
        evidence = _latest_evidence(ix, rec, t0)
        model = _model(calls, rec, commit, evidence, level_backend, why)
        rows.append(
            {
                "mode": (run.manifest or {}).get("mode"),
                "planner_backend": level_backend,
                **{k: row[k] for k in ("target", "level", "agent", "decision_id", "action")},
                "stage": row["stage"],
                "attempts": rec.get("attempt"),
                **{k: row[k] for k in INTERVALS},
                **model,
                **_times(ix, rec, t0),
                "unavailable": "; ".join(why),
            }
        )
    return rows


# ---- per run


def window(manifest: dict | None):
    """The run's wall-clock window, run.json's ``t_start`` to ``ended``, or None."""
    start, end = (manifest or {}).get("t_start"), (manifest or {}).get("ended")
    ok = all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in (start, end))
    return (start, end) if ok and end >= start else None


def shares(manifests: list[dict | None]) -> list[float]:
    """Each run's share of its reservation, by position: the part of its window it had the
    reservation for, ``1/k`` where ``k`` runs of the same job on the same node overlap. A run
    with no window or no job id is alone (1)."""
    groups: dict[tuple, list] = defaultdict(list)
    for n, m in enumerate(manifests):
        alloc = (m or {}).get("allocation") or {}
        if window(m) is not None and alloc.get("job_id"):
            groups[alloc["job_id"], alloc.get("node")].append((n, window(m)))
    out = [1.0] * len(manifests)
    for members in groups.values():
        cuts = sorted({t for _, w in members for t in w})
        for n, (a, b) in members:
            if b == a:
                continue
            mine = 0.0
            for lo, hi in zip(cuts, cuts[1:], strict=False):
                if a <= lo and hi <= b:
                    k = sum(1 for _, (x, y) in members if x <= lo and hi <= y)
                    mine += (hi - lo) / k
            out[n] = mine / (b - a)
    return out


def union_h(windows) -> float:
    """Hours the union of the wall-clock windows covers."""
    total, end = 0.0, None
    for a, b in sorted(windows):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total / 3600


def _replies(run: Run) -> list:
    """``model/replies.jsonl``'s records: every model reply, one per attempt. OSError,
    TypeError (no run directory) or ValueError when it cannot be read."""
    text = (run.run_dir / "model" / "replies.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def lookups(run: Run) -> int | None:
    """The run's reference lookups: the ``compound_info`` calls (``LOOKUP``) of its accepted
    model replies, the warm-up's aside, a refused one included. A replay makes none, as a
    lookup is no committed decision. None when ``model/replies.jsonl`` cannot be read."""
    try:
        replies = _replies(run)
    except (OSError, TypeError, ValueError):
        return None
    accepted = [
        r for r in replies if isinstance(r, dict) and r.get("accepted") and r.get("actor") != WARMUP
    ]
    calls = [c for r in accepted for c in r.get("tool_calls") or () if isinstance(c, dict)]
    return sum(c.get("name") == LOOKUP for c in calls)


def _er3_why(manifest: dict, unit: str) -> str:
    alloc = manifest.get("allocation")
    if not alloc:
        return "no allocation in run.json"
    if alloc.get(unit) is None:
        return f"allocation's {unit} unknown"
    return "run has not ended"


def _openrouter(run: Run, ix: Index, why: dict) -> dict:
    """Tokens (the ``ModelCall`` events) and cost (``model/replies.jsonl``) of the levels on
    OpenRouter, every attempt and the warm-up included: what the run spent."""
    keys = ("openrouter_prompt_tokens", "openrouter_completion_tokens", "openrouter_cost_usd")
    out = dict.fromkeys(keys)
    levels = [lv for lv in LEVELS if "openrouter" in backend(run.manifest, lv)]
    if not levels:
        why["OpenRouter"] = "no level on OpenRouter"
        return out
    calls = [c for c in ix.by_name.get("ModelCall", []) if c.get("level") in levels]
    out["openrouter_prompt_tokens"] = sum(c.get("prompt_tokens") or 0 for c in calls)
    out["openrouter_completion_tokens"] = sum(c.get("completion_tokens") or 0 for c in calls)
    try:
        replies = _replies(run)
    except (OSError, TypeError, ValueError) as exc:
        why["OpenRouter cost"] = f"model/replies.jsonl unreadable: {exc}"
        return out
    costs = [r.get("cost") for r in replies if isinstance(r, dict) and r.get("level") in levels]
    costs = [c for c in costs if isinstance(c, (int, float)) and not isinstance(c, bool)]
    if costs:
        out["openrouter_cost_usd"] = sum(costs)
    else:
        why["OpenRouter cost"] = "no cost in the replies"
    return out


def _counts(run: Run, ix: Index) -> Counter:
    """``COUNTED``: tasks and compounds per stage, branches, the tasks that gave no result by
    how they ended (a task that ended with ``TaskDone`` after a failed attempt gave one), and
    refused calls."""
    out = Counter()
    done = {d.get("logical_task_id") for d in ix.by_name.get("TaskDone", [])}
    compounds, seen = defaultdict(set), Counter()
    for rec in ix.records:
        tool = rec["tool"]
        if tool == "send":
            out[f"branch_send_{rec['args'].get('agent_id')}"] += 1
            continue
        if tool not in TASK_ACTIONS:
            out[f"branch_{tool}"] += 1
            continue
        if tool == "screen":
            stage, compound = "ml1", rec["decision_id"]  # a batch; counted × its size below
            out["branch_screen"] += 1
        else:
            stage, compound = tool, (rec["target"], rec["args"].get("compound"))
            out[f"branch_{tool}_again" if seen[stage, compound] else f"branch_{tool}"] += 1
            seen[stage, compound] += 1
        out[f"tasks_{stage}"] += 1
        if child_id(rec) in done:
            compounds[stage].add(compound)
    batch = run.config.ml1_batch if run.config else None
    for stage in STAGE_TOOLS:
        n = len(compounds[stage])
        out[f"compounds_{stage}"] = n * batch if stage == "ml1" and batch is not None else n
    ended = {}  # each task that gave no result: its last TaskFailed
    for f in sorted(ix.by_name.get("TaskFailed", []), key=lambda e: e["t_mono_ns"]):
        lid = str(f.get("logical_task_id"))
        if lid.endswith(("/task", "/ml1")) and lid not in done:
            ended[lid] = f
    for f in ended.values():
        out[_task_end(f)] += 1
    for key in TASK_ENDS:
        out[key] += 0  # present, at 0, in every run
    out["rejected"] = len(ix.by_name.get("DecisionRejected", []))
    return out


def _task_end(failed: dict) -> str:
    """Which of ``TASK_ENDS`` a task's ``TaskFailed`` says."""
    if failed.get("outcome") == "cancelled":
        return "tasks_cut_deadline" if failed.get("reason") == "deadline" else "tasks_cancelled"
    return "tasks_invalid" if failed.get("outcome") == "invalid" else "tasks_failed"


def coverage(rows: list[dict]) -> dict:
    """Of the decisions each interval of ``COVERED`` applies to: (how many have it, how many);
    ``model_call``: of the decisions of a live level, how many have their model call."""
    out = {}
    for metric, col, applies in DECISION_METRICS:
        if metric in COVERED:
            app = [r for r in rows if applies(r)]
            out[metric] = (sum(r[col] is not None for r in app), len(app))
    live = [r for r in rows if str(r["planner_backend"]).startswith("live")]
    out["model_call"] = (sum(r["model_link"] is not None for r in live), len(live))
    return out


def openings(rows: list[dict]) -> dict[str, int]:
    """Per level, the ``decisions`` rows without EDec1 because they open a target or job: those
    whose ``unavailable`` gives ``OPENING``."""
    said = [r["level"] for r in rows if OPENING in r["unavailable"]]
    return {lv: said.count(lv) for lv in LEVELS}


def warmup(run: Run, ix: Index, why: dict) -> dict:
    """The run's warm-up, apart: its wait for the run's reference MCP server (``warmup.json``'s
    ``reference``: the seconds it waited, ``wait_s``), its tasks (``warmup.json``: how many,
    first submission to last end) and its model calls (the trace's: how many, wait plus service
    time)."""
    calls = [c for c in ix.by_name.get("ModelCall", []) if c.get("actor") == WARMUP]
    times = [(c.get("wait_s"), c.get("service_s")) for c in calls]
    known = all(isinstance(t, (int, float)) for pair in times for t in pair)
    out = {
        "warmup_reference_s": None,
        "warmup_tasks": None,
        "warmup_tasks_s": None,
        "warmup_model_calls": len(calls),
        "warmup_model_s": sum(a + b for a, b in times) if known else None,
    }
    if not known:
        why["warm-up model"] = "a warm-up call without its wait or service time"
    try:
        record = json.loads((run.run_dir / "warmup.json").read_text(encoding="utf-8"))
        tasks = record["tasks"]
        out["warmup_tasks"] = len(tasks)
        if tasks:
            span = max(t["t_end"] for t in tasks) - min(t["t_submit"] for t in tasks)
            out["warmup_tasks_s"] = span
    except (OSError, TypeError, ValueError, KeyError) as exc:
        missing = run.run_dir is None or isinstance(exc, FileNotFoundError)
        why["warm-up"] = "no warmup.json" if missing else f"warmup.json unreadable: {exc}"
        return out
    waited = (record.get("reference") or {}).get("wait_s")
    if isinstance(waited, (int, float)) and not isinstance(waited, bool):
        out["warmup_reference_s"] = waited
    else:
        why["warm-up reference"] = "no reference record in warmup.json"
    return out


def run_numbers(run: Run, rows: list[dict], share: float) -> dict:
    """A run's numbers (see the module's docstring) from its records, its ``decisions`` rows
    and its share of the reservation; ``why`` says why one is missing."""
    ix = Index(run)
    manifest = run.manifest or {}
    m = run_metrics(run)
    why = dict(m["unavailable"])
    out = {k: m[k] for k in ("EW1", "EW1_run", *TARGET_METRICS)}
    span = window(manifest)
    out["wall_s"] = span[1] - span[0] if span else None
    out["er3_share"] = share
    for key, unit in (("ER3_core_h", "cpus"), ("ER3_accel_h", "gpus")):
        out[key] = m[key] * share if m[key] is not None else None
        if out[key] is None:
            why[key] = _er3_why(manifest, unit)
    counts = out["counts"] = _counts(run, ix)
    outcomes = out["outcomes"] = Counter((manifest.get("outcomes") or {}).values())
    ended = sum(n for o, n in outcomes.items() if o != "deadline")
    ew1, ew1_run = out["EW1"], out["EW1_run"]
    out["targets_per_s"] = ended / ew1_run if ew1_run else None
    out["leads_per_h"] = outcomes["stopped_lead"] / (ew1 / 3600) if ew1 else None
    out["compounds_per_s"] = {
        s: counts[f"compounds_{s}"] / ew1 if ew1 else None for s in STAGE_TOOLS
    }
    if not ew1_run:
        why["targets_per_s"] = why.get("EW1_run", "no EW1_run")
    if not ew1:
        why["leads_per_h"] = why["compounds_per_s"] = why.get("EW1", "no EW1")
    out["coverage"] = coverage(rows)
    out["model_calls_linked_by_time"] = sum(r["model_link"] == "time window" for r in rows)
    out["openrouter"] = _openrouter(run, ix, why)
    out["warmup"] = warmup(run, ix, why)
    out["why"] = why
    return out

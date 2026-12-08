"""Is a run, or a live run and its replay, trustworthy enough to analyse?

Outcomes, by precedence: ``incomplete`` (a file, ``run.json``'s ``ended``, or an event a complete
run must have is missing, or an event lacks a field every event needs) beats ``invalid`` (a
rule of the design's "The validator" is broken) beats ``valid, metric unavailable`` (a
metric's inputs are missing or on different clock domains) beats ``valid``. Every reason found
is listed. Each rule has its own reason text, the constants below; details follow it after a
colon. What a run directory and its events must carry is in ``metrics``."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Literal

from .canon import digest
from .metrics import (
    COORD_ID,
    EXEC_ID,
    OWN_DEADLINE,
    PREFIX,
    TASK_ACTIONS,
    TASK_TOOLS,
    Index,
    Run,
    child_id,
    decision_rows,
    evidence_id,
    load_run,
    run_metrics,
    send_compounds,
)
from .state import SEND_CAPS, STAGE_TOOLS, STAGES, JobState, TargetState
from .workers import _hash as input_hash_of

Outcome = Literal["valid", "valid, metric unavailable", "incomplete", "invalid"]
PASSING = ("valid", "valid, metric unavailable")  # the verdicts a run or a pair passes with

# One reason per rule of the design's "The validator"
LINK = "does not link to exactly one committed decision of its own target and agent"
ONCE = "decision committed more than once"
UNRECORDED = "decision committed without a record in decisions.jsonl"
IDS = "decision id does not count committed decisions in order"  # pre-flight F6
EVIDENCE_TARGET = "evidence belongs to another target"
EVIDENCE_AGENT = "evidence belongs to another agent"
EVIDENCE_LATE = "committed before its evidence was usable"
MORE_CHILDREN = "decision has more children than its action allows"
FEWER_CHILDREN = "decision has fewer children than its action allows"
INPUT_HASH = "input hash does not match its parent's evidence"
INPUT_DECISION = "task input does not match its decision"
PAYLOAD = "delivered evidence differs from its recorded result"
ELIGIBLE = "compound not eligible for its stage"
CAP = "cap exceeded"
STOP = "stop without a confirmed lead"
REPORT = "executor report differs from its tasks' results"
OUTSTANDING = "more than one coordinator action outstanding"
PARENT_TARGET = "parent from another target"
TERMINAL = "target has no terminal outcome"
MALFORMED = "malformed event"
# ... and per pair
REPLAY_OF = "replay_of does not name the live run"
PAIR_ID = "pair_id is not the live run's"
SAME_TARGETS = "targets or seeds differ"
SAME_CONFIG = "configs differ apart from the admission limit"
SAME_DECISIONS = "decisions differ"
SAME_TASKS = "task hashes differ"
SAME_OUTCOMES = "outcomes differ"
REPLAY_CUT = "replay cut by its own deadline"

TERMINAL_OUTCOMES = (
    "stopped_lead",
    "budget_exhausted",
    "planner_invalid_output",
    "planner_service_failed",
    "executor_failed",
    "worker_failed",
    "replay_mismatch",
    "deadline",
)
# The decision fields a replay must repeat: logical ones, not Flowgentic's key, attempts or times.
LOGICAL = ("target", "level", "agent", "reply", "index", "tool", "args", "evidence_ids", "obs_hash")
_CHILD_EVENTS = ("WorkerStarted", "ResultReady", "TaskDone", "TaskFailed", "EvidenceUsable")


@dataclass
class Verdict:
    outcome: Outcome
    reasons: list[str]


class _Found:
    def __init__(self):
        self.incomplete: list[str] = []
        self.invalid: list[str] = []
        self.unavailable: list[str] = []

    def verdict(self) -> Verdict:
        if self.incomplete:
            outcome = "incomplete"
        elif self.invalid:
            outcome = "invalid"
        elif self.unavailable:
            outcome = "valid, metric unavailable"
        else:
            outcome = "valid"
        reasons = list(dict.fromkeys(self.incomplete + self.invalid + self.unavailable))
        return Verdict(outcome, reasons)


def _before(a: dict, b: dict, found: _Found, what: str) -> bool:
    """Was event ``a`` at or before event ``b``? Unverifiable across clock domains: say so and
    accept."""
    if a["clock_domain"] != b["clock_domain"]:
        found.unavailable.append(f"cannot order {what}: clock domains differ")
        return True
    return a["t_mono_ns"] <= b["t_mono_ns"]


# ---- completeness


def _complete(run: Run, ix: Index, found: _Found) -> None:
    found.incomplete += run.problems
    ended = run.manifest.get("ended") is not None
    if not ended:
        found.incomplete.append("run has not ended")
    for name in ("RunStarted", "RunEnded"):
        if not ix.by_name.get(name):
            found.incomplete.append(f"no {name}")
    targets = run.manifest.get("targets") or []
    for name in ("TargetStarted", "TargetEnded"):
        seen = {e["target"] for e in ix.by_name.get(name, [])}
        found.incomplete += [f"no {name} for {t}" for t in targets if t not in seen]
    outcomes = run.manifest.get("outcomes") or {}
    for t in targets if ended else ():
        if outcomes.get(t) not in TERMINAL_OUTCOMES:
            found.invalid.append(f"{TERMINAL}: {t} ({outcomes.get(t)})")


def _committed_once(ix: Index, found: _Found) -> None:
    counts = Counter(r["decision_id"] for r in ix.records)
    found.invalid += [f"{ONCE}: {d} logged {n} times" for d, n in counts.items() if n > 1]
    for did in counts:
        n = len(ix.committed.get(did, []))
        if n == 0:
            found.incomplete.append(f"no DecisionCommitted for {did}")
        elif n > 1:
            found.invalid.append(f"{ONCE}: {did} has {n} DecisionCommitted events")
    found.invalid += [f"{UNRECORDED}: {d}" for d in ix.committed if d not in counts]


def _ids(ix: Index, found: _Found) -> None:
    """Coordinator decisions ``T/d0, d1, ...`` in commit order; executor decisions
    ``<job>/r<r>.<i>`` with replies from 1 and calls from 0, counting committed ones only."""
    coord: dict[str, list[int]] = defaultdict(list)
    calls: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for rec in ix.records:
        did = rec["decision_id"]
        c, e = COORD_ID.match(did), EXEC_ID.match(did)
        if rec["level"] == "coordinator" and c and c["target"] == rec["target"] == rec["agent"]:
            coord[rec["target"]].append(int(c["j"]))
            continue
        job = ix.record.get(e["job"]) if e else None
        if (
            rec["level"] == "executor"
            and job is not None
            and rec["agent"] == e["job"]
            and job["tool"] == "send"
            and job["target"] == rec["target"]
        ):
            calls[e["job"]][int(e["r"])].append(int(e["i"]))
            continue
        found.invalid.append(f"{IDS}: {did} as a {rec['level']} decision of {rec['agent']}")
    for target, js in coord.items():
        if js != list(range(len(js))):
            found.invalid.append(f"{IDS}: {target} has coordinator decisions {js}")
    for job, replies in calls.items():
        ok = sorted(replies) == list(range(1, len(replies) + 1)) and all(
            sorted(i) == list(range(len(i))) for i in replies.values()
        )
        if not ok:
            found.invalid.append(f"{IDS}: {job} has replies {dict(sorted(replies.items()))}")


# ---- links, children, evidence


def _links(ix: Index, found: _Found) -> None:
    """Each task links to one committed decision of its target and agent; each executor job to
    the committed ``send`` whose id it carries."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for name in _CHILD_EVENTS:
        for e in ix.by_name.get(name, []):
            lid = e.get("logical_task_id") or ""
            if not lid.endswith("/report"):
                by_task[lid].append(e)
    for lid, evs in by_task.items():
        dids = {e.get("decision_id") for e in evs}
        rec = ix.record.get(next(iter(dids))) if len(dids) == 1 else None
        if rec is None or any(
            (e["target"], e["agent"]) != (rec["target"], rec["agent"]) for e in evs
        ):
            found.invalid.append(f"task {lid} {LINK} (decisions {sorted(map(str, dids))})")
    for e in ix.by_name.get("ExecutorStarted", []):
        rec = ix.record.get(e.get("decision_id"))
        ok = rec is not None and rec["tool"] == "send" and rec["target"] == e["target"]
        if not ok or e["agent"] != e["decision_id"]:
            found.invalid.append(f"job {e['agent']} {LINK} ({e.get('decision_id')})")


def _children(ix: Index, found: _Found) -> None:
    kids: dict[str, set[str]] = defaultdict(set)
    for name in ("WorkerStarted", "TaskDone", "TaskFailed"):
        for e in ix.by_name.get(name, []):
            kids[e.get("decision_id") or ""].add(e.get("logical_task_id") or "")
    for e in ix.by_name.get("ExecutorStarted", []):
        kids[e.get("decision_id") or ""].add(e["agent"])
    for rec in ix.records:
        did = rec["decision_id"]
        allowed = 0 if child_id(rec) is None else 1
        n = len(kids.get(did, ()))
        if n > allowed:
            found.invalid.append(f"{MORE_CHILDREN}: {did} ({rec['tool']}) has {n}")
        elif n < allowed:
            found.incomplete.append(f"{FEWER_CHILDREN}: {did} ({rec['tool']}) has none")


def _evidence(ix: Index, found: _Found) -> None:
    for rec in ix.records:
        did, commit = rec["decision_id"], ix.first(ix.committed, rec["decision_id"])
        for eid in rec.get("evidence_ids") or []:
            eu = ix.first(ix.usable, eid)
            if eu is None:
                found.invalid.append(f"{EVIDENCE_LATE}: {did} used {eid}, never usable")
                continue
            if eu["target"] != rec["target"]:
                found.invalid.append(f"{EVIDENCE_TARGET}: {did} used {eid} of {eu['target']}")
            elif eu["agent"] != rec["agent"]:
                found.invalid.append(f"{EVIDENCE_AGENT}: {did} used {eid} of {eu['agent']}")
            if commit is not None and not _before(eu, commit, found, f"{eid} and {did}"):
                found.invalid.append(f"{EVIDENCE_LATE}: {did} before {eid}")


def _outstanding(ix: Index, found: _Found) -> None:
    """A coordinator commits its next action only once the last one's evidence is usable."""
    coord: dict[str, list[dict]] = defaultdict(list)
    for rec in ix.records:
        if rec["level"] == "coordinator":
            coord[rec["target"]].append(rec)
    for recs in coord.values():
        for prev, rec in zip(recs, recs[1:]):
            did, commit = rec["decision_id"], ix.first(ix.committed, rec["decision_id"])
            ev = evidence_id(prev)
            eu = ix.first(ix.usable, ev) if ev else None
            if ev is None:
                found.invalid.append(f"{OUTSTANDING}: {did} after {prev['tool']}")
            elif eu is None:
                found.invalid.append(f"{OUTSTANDING}: {did} while {ev} never became usable")
            elif commit is not None and not _before(eu, commit, found, f"{ev} and {did}"):
                found.invalid.append(f"{OUTSTANDING}: {did} before {ev} was usable")


def _asked(rec: dict, inp: dict, batch: int) -> list[str]:
    """How a task's recorded input differs from the call its decision committed: the tool, the
    compound (for a screen the batch: the target's earlier screens, as each commit advances
    it), a dock's exhaustiveness, and the parents, which are the decision's evidence ids."""
    tool, args = rec["tool"], rec["args"]
    want = {"tool": "ml1" if tool == "screen" else tool}
    if tool == "screen":
        want["batch"] = batch
    else:
        want["cid"] = args.get("compound")
    diffs = [f"{k} {inp.get(k)!r} for {v!r}" for k, v in want.items() if inp.get(k) != v]
    exh = inp["args"].get("exhaustiveness")
    if tool == "dock" and exh != args.get("exhaustiveness"):
        diffs.append(f"exhaustiveness {exh!r} for {args.get('exhaustiveness')!r}")
    parents, evidence = [p for p, _ in inp["parents"]], list(rec.get("evidence_ids") or [])
    if parents != evidence:
        diffs.append(f"parents {parents} for evidence {evidence}")
    return diffs


def _inputs(run: Run, ix: Index, found: _Found) -> None:
    """Each finished task's input is the call its decision committed (``_asked``), and its input
    hash, recomputed with its parents' evidence as recorded in the events, equals the hash the
    input and the worker carry; no parent from another target."""
    screens: Counter = Counter()
    for rec in ix.records:
        lid = child_id(rec) if rec["tool"] in TASK_ACTIONS else None
        batch = screens[rec["target"]]
        screens[rec["target"]] += rec["tool"] == "screen"
        if lid is None or not ix.done.get(lid):
            continue
        res = run.results.get(lid)
        if res is None:
            found.incomplete.append(f"results file missing for {lid}")
            continue
        try:
            inp, out = res["input"], res["output"]
            diffs = _asked(rec, inp, batch)
            parents = []
            for pid, h in inp["parents"]:
                eu = ix.first(ix.usable, pid)
                if eu is None:
                    found.invalid.append(f"{INPUT_HASH}: {lid}: parent {pid} never usable")
                elif eu["target"] != rec["target"]:
                    found.invalid.append(f"{PARENT_TARGET}: {lid}: {pid}")
                parents.append([pid, eu.get("payload_hash") if eu else h])
            expected = input_hash_of({**inp, "parents": parents})
            ok = expected == inp["input_hash"] == out["input_hash"]
        except (AttributeError, KeyError, TypeError, ValueError):
            found.invalid.append(f"{INPUT_HASH}: {lid}: input or output unreadable")
            continue
        if diffs:
            found.invalid.append(f"{INPUT_DECISION}: {lid}: {'; '.join(diffs)}")
        if not ok:
            found.invalid.append(f"{INPUT_HASH}: {lid}")


def _payloads(run: Run, ix: Index, found: _Found) -> None:
    """The evidence delivered is the result recorded. A finished or delivered task's output
    carries the digest of its value, and so do its ``ResultReady`` and ``EvidenceUsable``; a
    delivered report's events carry the digest of the recorded report, which ``_report``
    rebuilds from its job's results."""
    for rec in ix.records:
        lid = evidence_id(rec)
        if rec["tool"] in TASK_ACTIONS:
            if not (ix.done.get(lid) or ix.usable.get(lid)):
                continue
            res = run.results.get(lid)
            if res is None:
                found.incomplete.append(f"results file missing for {lid}")
                continue
            out = res.get("output")
            if not isinstance(out, dict) or "value" not in out:
                found.invalid.append(f"{PAYLOAD}: {lid}: no recorded value")
                continue
            h = digest(out["value"])
            if out.get("payload_hash") != h:
                found.invalid.append(f"{PAYLOAD}: {lid}: its results file")
        elif rec["tool"] == "send":
            if not (ix.ready.get(lid) or ix.usable.get(lid)):
                continue
            report = (run.results.get(lid) or {}).get("report")
            if report is None:
                found.incomplete.append(f"results file missing for {lid}")
                continue
            h = digest(report)
        else:
            continue
        for name, table in (("ResultReady", ix.ready), ("EvidenceUsable", ix.usable)):
            if any(e.get("payload_hash") != h for e in table.get(lid, [])):
                found.invalid.append(f"{PAYLOAD}: {lid}: its {name}")


# ---- the funnel's rules, replayed over the recorded results


def _value(run: Run, ix: Index, rec: dict) -> tuple[bool, dict | None]:
    """Was a task decision's result applied (usable as evidence), and its recorded value: None
    when its results file is missing, which ``_inputs`` reports."""
    lid = child_id(rec)
    if not ix.usable.get(lid):
        return False, None
    out = (run.results.get(lid) or {}).get("output")
    return True, out.get("value") if isinstance(out, dict) else None


def _failed(ix: Index, rec: dict) -> bool:
    lid = child_id(rec)
    return bool(ix.failed.get(lid)) and not ix.done.get(lid)


def _funnel(run: Run, ix: Index, found: _Found) -> None:
    """Eligibility (screened before docked, docked before S3-CG, S3-CG before fg; a job's tools
    on its own compounds, a re-dock after a first result), caps, ``stop`` only on a confirmed
    lead, and each report built from its job's results. Caps, the lead and the report need the
    config; without it only eligibility is checked. A target (or job) with an applied result
    whose file is missing is "blind": what depends on that result is not judged."""
    cfg = run.config
    seen = defaultdict(
        lambda: {"screened": set(), "docked": set(), "cg": set(), "fg": {}, "blind": False}
    )
    jobs: dict[str, dict] = {}
    count: Counter = Counter()
    for rec in ix.records:
        did, tool, args, tgt = rec["decision_id"], rec["tool"], rec["args"], rec["target"]
        s = seen[tgt]
        if tool == "screen":
            applied, value = _value(run, ix, rec)
            s["blind"] |= applied and value is None
            for cid, _ in (value or {}).get("top", []):
                s["screened"].add(cid)
        elif tool == "send":
            stage, cids = args.get("agent_id"), send_compounds(args)
            jobs[did] = {"stage": stage, "cids": cids, "first": {}, "applied": [], "blind": False}
            if stage not in STAGES:
                found.invalid.append(f"{ELIGIBLE}: {did}: unknown stage {stage!r}")
                continue
            need = {"dock": "screened", "cg": "docked", "fg": "cg"}[stage]
            for cid in cids if not s["blind"] else ():
                if cid not in s[need] or (stage == "dock" and cid in s["docked"]):
                    found.invalid.append(f"{ELIGIBLE}: {did}: {cid} sent to {stage}, not {need}")
            if cfg is not None and len(cids) > getattr(cfg, SEND_CAPS[stage]):
                found.invalid.append(f"{CAP}: {did}: {len(cids)} compounds to {stage}")
        elif tool == "stop" and cfg is not None and not s["blind"]:
            lead = args.get("lead")
            state = TargetState(0, 0, cfg)
            if s["fg"].get(lead):
                state.fg[lead] = s["fg"][lead]
            if not state.lead_confirmed(lead):
                found.invalid.append(f"{STOP}: {did}: {lead}")
        elif tool == "report" and rec["agent"] in jobs:
            _report(run, ix, rec, jobs[rec["agent"]], found)
        elif tool in TASK_TOOLS and rec["agent"] in jobs:
            job = jobs[rec["agent"]]
            cid = args.get("compound")
            if tool not in STAGE_TOOLS.get(job["stage"], ()) or cid not in job["cids"]:
                found.invalid.append(f"{ELIGIBLE}: {did}: {tool} on {cid} in a {job['stage']} job")
                continue
            if tool == "dock":
                _dock(ix, rec, job, found)
            if not _failed(ix, rec):
                count[(tgt, cid, "redock" if args.get("exhaustiveness") == 4 else tool)] += 1
            applied, value = _value(run, ix, rec)
            if applied and value is None:
                s["blind"] = job["blind"] = True
            elif value is not None:
                job["applied"].append((tool, cid, value))
                key = {"dock": "docked", "esmacs_cg": "cg"}.get(tool)
                if key:
                    s[key].add(cid)
                if tool == "esmacs_fg" and "estimate" in value:
                    s["fg"].setdefault(cid, []).append(value["estimate"])
    if cfg is not None:
        caps = {
            "redock": cfg.max_redock,
            "esmacs_cg": cfg.max_cg_sets,
            "ddmd_round": cfg.max_s2_rounds,
            "esmacs_fg": cfg.max_fg_sets,
        }
        for (tgt, cid, kind), n in count.items():
            if kind in caps and n > caps[kind]:
                found.invalid.append(f"{CAP}: {tgt}: {cid} ran {kind} {n} times (cap {caps[kind]})")


def _dock(ix: Index, rec: dict, job: dict, found: _Found) -> None:
    """A first dock at exhaustiveness 1, once; a re-dock at 4 only after the first's result. A
    failed or cancelled call is released: it is not a dock, and the compound may be docked at
    exhaustiveness 1 again."""
    did, args = rec["decision_id"], rec["args"]
    cid, exh = args.get("compound"), args.get("exhaustiveness")
    if exh == 1:
        if _failed(ix, rec):
            return
        if cid in job["first"]:
            found.invalid.append(f"{ELIGIBLE}: {did}: {cid} docked twice at exhaustiveness 1")
        job["first"][cid] = ix.first(ix.usable, child_id(rec))
        return
    first, commit = job["first"].get(cid), ix.first(ix.committed, did)
    if exh != 4 or first is None or (commit and not _before(first, commit, found, did)):
        found.invalid.append(f"{ELIGIBLE}: {did}: {cid} at exhaustiveness {exh}")


def _report(run: Run, ix: Index, rec: dict, job: dict, found: _Found) -> None:
    """The recorded report is the one the job's applied results build; ``_payloads`` checks that
    it is the one delivered."""
    if run.config is None or job["stage"] not in STAGES or job["blind"]:
        return
    rid = f"{rec['agent']}/report"
    recorded = (run.results.get(rid) or {}).get("report")
    if recorded is None:
        found.incomplete.append(f"results file missing for {rid}")
        return
    state = JobState(rec["agent"], TargetState(0, 0, run.config), job["stage"], job["cids"])
    try:
        for tool, cid, value in job["applied"]:
            state.apply(tool, cid, value)
        rebuilt = state.report()
    except (KeyError, TypeError, ValueError) as exc:
        found.invalid.append(f"{REPORT}: {rid}: {exc}")
        return
    if rebuilt != recorded:
        found.invalid.append(f"{REPORT}: {rid}")


# ---- metrics


def _metrics(run: Run, found: _Found) -> None:
    for row in decision_rows(run):
        if row["unavailable"]:
            found.unavailable.append(f"{row['decision_id']}: {row['unavailable']}")
    for metric, why in run_metrics(run)["unavailable"].items():
        found.unavailable.append(f"{metric}: {why}")


def check_run(run: Run) -> Verdict:
    """The verdict on a loaded run; ``validate_run`` loads and checks."""
    found = _Found()
    if run.manifest is None or run.decisions is None or run.events is None:
        found.incomplete += run.problems
        return found.verdict()
    ix = Index(run)
    found.incomplete += [f"{MALFORMED}: {m}" for m in ix.malformed]
    _complete(run, ix, found)
    _committed_once(ix, found)
    _ids(ix, found)
    _links(ix, found)
    _children(ix, found)
    _evidence(ix, found)
    _outstanding(ix, found)
    _inputs(run, ix, found)
    _payloads(run, ix, found)
    _funnel(run, ix, found)
    _metrics(run, found)
    return found.verdict()


def validate_run(run_dir) -> Verdict:
    return check_run(load_run(run_dir))


# ---- pairs


def _tasks(run: Run) -> dict[str, tuple]:
    """Each task's input hash and the digest of its recorded value (not the hash its file
    declares), by logical id."""
    return {
        lid: (res["input"].get("input_hash"), digest(res["output"].get("value")))
        for lid, res in run.results.items()
        if isinstance(res.get("input"), dict) and isinstance(res.get("output"), dict)
    }


def _named(run: Run, name: str) -> list[dict]:
    return [e for e in run.events or [] if e.get("event_type") == PREFIX + name]


def _differ(found: _Found, rule: str, live: dict, replay: dict, what) -> None:
    for key in sorted(set(live) | set(replay)):
        if key not in replay:
            found.invalid.append(f"{rule}: {key} missing in the replay")
        elif key not in live:
            found.invalid.append(f"{rule}: {key} not in the live run")
        elif live[key] != replay[key]:
            found.invalid.append(f"{rule}: {key}{what(live[key], replay[key])}")


def check_pair(live: Run, replay: Run) -> Verdict:
    """Both runs at least ``valid, metric unavailable`` on their own, and the replay repeats the
    live run: it names it, the same targets, seeds and config (the admission limit aside), the
    same committed decisions, the same tasks with the same input and evidence hashes, the same
    outcomes. Times, admission limit, delay and Flowgentic's keys may differ. The replay names
    its live run by ids, never by path, so runs can be moved: its ``replay_of`` is the live
    run's ``run_id`` and its ``pair_id`` the live run's.

    A task the live run never finished (a ``TaskFailed`` and no result: its deadline cut it, its
    worker failed) has no evidence to compare, so the replay may have run it. A target the
    replay's own deadline ended (``TargetEnded``'s reason ``OWN_DEADLINE``) makes the pair
    ``incomplete`` (``REPLAY_CUT``): what the replay did is compared, not what it never got to
    nor that target's outcome."""
    found = _Found()
    for name, run in (("live", live), ("replay", replay)):
        v = check_run(run)
        reasons = [f"{name}: {r}" for r in v.reasons]
        if v.outcome == "incomplete":
            found.incomplete += reasons
        elif v.outcome == "invalid":
            found.invalid += reasons
        else:
            found.unavailable += reasons
    if None in (live.manifest, replay.manifest, live.decisions, replay.decisions):
        return found.verdict()
    named, pair = replay.manifest.get("replay_of"), replay.manifest.get("pair_id")
    if not named or named != live.manifest.get("run_id"):
        found.invalid.append(f"{REPLAY_OF}: {named}")
    if not pair or pair != live.manifest.get("pair_id"):
        found.invalid.append(f"{PAIR_ID}: {pair}")
    for key in ("targets", "seed"):
        if live.manifest.get(key) != replay.manifest.get(key):
            found.invalid.append(f"{SAME_TARGETS}: {key}")
    if (
        live.config
        and replay.config
        and replace(live.config, admit=0) != replace(replay.config, admit=0)
    ):
        found.invalid.append(SAME_CONFIG)

    def logical(run):
        return {r["decision_id"]: {k: r.get(k) for k in LOGICAL} for r in run.decisions}

    def fields(a, b):
        return ": " + ", ".join(k for k in a if a[k] != b[k])

    ends = _named(replay, "TargetEnded")
    cut = {e.get("target") for e in ends if e.get("reason") == OWN_DEADLINE}
    found.incomplete += [f"{REPLAY_CUT}: {t}" for t in sorted(cut)]

    def reached(part: dict, replayed: dict) -> dict:
        """The live run's ``part`` (by decision, task or target id) less what a cut target of
        the replay never got to."""
        return {k: v for k, v in part.items() if k in replayed or k.split("/")[0] not in cut}

    replayed = logical(replay)
    _differ(found, SAME_DECISIONS, reached(logical(live), replayed), replayed, fields)
    finished = _tasks(live)
    unfinished = {e.get("logical_task_id") for e in _named(live, "TaskFailed")} - set(finished)
    replayed = {k: v for k, v in _tasks(replay).items() if k not in unfinished}
    _differ(found, SAME_TASKS, reached(finished, replayed), replayed, lambda a, b: "")
    live_out, replay_out = (
        {t: o for t, o in (run.manifest.get("outcomes") or {}).items() if t not in cut}
        for run in (live, replay)
    )
    _differ(found, SAME_OUTCOMES, live_out, replay_out, lambda a, b: f": {a} then {b}")
    return found.verdict()


def validate_pair(live_dir, replay_dir) -> Verdict:
    return check_pair(load_run(live_dir), load_run(replay_dir))

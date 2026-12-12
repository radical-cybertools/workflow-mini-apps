"""Analysis of agentic-impeccable runs: the tables, the report and the figures' values, from
hand-built runs whose event times are chosen so every number can be checked by hand.

The validator is not what is tested here: each run is given its verdict, as ``analyze.load``
would give it after re-running the validator."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable import analyze, measures  # noqa: E402
from impeccable.config import load  # noqa: E402
from impeccable.metrics import Run  # noqa: E402
from impeccable.validate import Verdict  # noqa: E402

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)

needs_matplotlib = pytest.mark.skipif(
    importlib.util.find_spec("matplotlib") is None, reason="needs matplotlib (the plot extra)"
)

MS = 1_000_000  # ns
WALL0 = 5000.0  # the wall time at t_mono_ns 0
DOMAIN, HOST = "node0/boot0", "node0"
VALID = Verdict("valid", [])


def ev(name, ms, **fields):
    """An ``impeccable.*`` event as the checkpoint has it, at ``ms`` on the one clock."""
    return {
        "section": "event",
        "event_type": f"impeccable.{name}",
        "event_id": f"{name}@{ms}",
        "t_mono_ns": round(ms * MS),
        "clock_domain": DOMAIN,
        "host": HOST,
        "event_time": WALL0 + ms / 1000,
        **fields,
    }


def rec(did, tool, args, evidence=(), attempt=1):
    """A ``decisions.jsonl`` record."""
    target = did.split("/")[0]
    parts = did.split("/")
    if len(parts) == 3:
        level, agent = "executor", "/".join(parts[:2])
        reply, index = (int(x) for x in parts[2][1:].split("."))
    else:
        level, agent, reply, index = "coordinator", target, int(parts[1][1:]), 0
    return {
        "decision_id": did,
        "target": target,
        "level": level,
        "agent": agent,
        "reply": reply,
        "index": index,
        "tool": tool,
        "args": args,
        "evidence_ids": list(evidence),
        "obs_hash": "sha256:0",
        "key": did,
        "attempt": attempt,
    }


def who(did):
    """The target, level and agent of a decision id, as its events carry them."""
    r = rec(did, "x", {})
    return dict(target=r["target"], level=r["level"], agent=r["agent"])


def commit(did, ms, action):
    return ev("DecisionCommitted", ms, decision_id=did, action=action, **who(did))


def task(did, lid, *, start, ready, done, usable, admitted):
    """A task's four events; ``admitted`` is the driver's admission (ms), for EC4."""
    common = dict(decision_id=did, logical_task_id=lid, task_id=f"uid.{lid}", **who(did))
    return [
        ev("WorkerStarted", start, **common),
        ev("ResultReady", ready, payload_hash="h", **common),
        ev("TaskDone", done, t_admit_wall=WALL0 + admitted / 1000, **common),
        ev("EvidenceUsable", usable, payload_hash="h", **common),
    ]


def hand_run(*, run_id="fixture-1", label="S1.live", mode="fixture", backend=None, alloc=None):
    """One target, every number checkable by hand (ms on one clock; RunStarted at 0):

    | decision | evidence usable | commit | child starts | child ready | child usable |
    |---|---|---|---|---|---|
    | T0/d0 screen | (opens) | 10 | 12 (ML1 task; admitted 11) | 112 | 115 |
    | T0/d1 send dock c1,c2 | 115 | 120 | 123 (executor) | 191 (report) | 193 |
    | T0/d1/r1.0 dock c1 | (opens) | 130 | 134 (admitted 131) | 154 | 156 |
    | T0/d1/r1.1 dock c2 | (opens) | 131 | 135 (admitted 131) | 175 | 178 |
    | T0/d1/r2.0 report | 156, 178 | 190 | | | |
    | T0/d2 stop c2 | 193 | 200 | | | |

    So EDec1 5 (d1), 12 (report), 7 (stop); EDec2 2 (screen), 3 (send), 4 and 4 (docks); the
    send's first task 14; ED6 3 (screen), 2 (send: report 191 to 193), 2 and 3 (docks); EC4 1,
    3 and 4; the report's barrier wait 178 - 156 = 22. EW1: 12 to 175, 163 ms; EW1_run: 0 to
    the TargetEnded at 201; A2: 0 to the stop's commit, 200 ms; A8: 3 coordinator decisions,
    with 3 tasks."""
    decisions = [
        rec("T0/d0", "screen", {}),
        rec("T0/d1", "send", {"agent_id": "dock", "message": "c1,c2"}, ["T0/d0/ml1"]),
        rec("T0/d1/r1.0", "dock", {"compound": "c1", "exhaustiveness": 1}),
        rec("T0/d1/r1.1", "dock", {"compound": "c2", "exhaustiveness": 1}),
        rec(
            "T0/d1/r2.0",
            "report",
            {"compounds": ["c1", "c2"]},
            ["T0/d1/r1.0/task", "T0/d1/r1.1/task"],
        ),
        rec("T0/d2", "stop", {"lead": "c2"}, ["T0/d1/report"]),
    ]
    tgt = dict(target="T0", level="coordinator", agent="T0")
    events = [
        ev("RunStarted", 0),
        ev("TargetStarted", 1, **tgt),
        commit("T0/d0", 10, "screen"),
        *task("T0/d0", "T0/d0/ml1", start=12, ready=112, done=113, usable=115, admitted=11),
        commit("T0/d1", 120, "send"),
        ev(
            "ExecutorStarted",
            123,
            decision_id="T0/d1",
            target="T0",
            level="executor",
            agent="T0/d1",
        ),
        commit("T0/d1/r1.0", 130, "dock"),
        commit("T0/d1/r1.1", 131, "dock"),
        *task(
            "T0/d1/r1.0",
            "T0/d1/r1.0/task",
            start=134,
            ready=154,
            done=155,
            usable=156,
            admitted=131,
        ),
        *task(
            "T0/d1/r1.1",
            "T0/d1/r1.1/task",
            start=135,
            ready=175,
            done=176,
            usable=178,
            admitted=131,
        ),
        commit("T0/d1/r2.0", 190, "report"),
        ev(
            "ResultReady",
            191,
            decision_id="T0/d1/r2.0",
            logical_task_id="T0/d1/report",
            payload_hash="h",
            target="T0",
            level="executor",
            agent="T0/d1",
        ),
        ev(
            "EvidenceUsable",
            193,
            decision_id="T0/d1",
            logical_task_id="T0/d1/report",
            payload_hash="h",
            outcome="input_required",
            **tgt,
        ),
        commit("T0/d2", 200, "stop"),
        ev("TargetEnded", 201, outcome="stopped_lead", **tgt),
        ev("RunEnded", 205),
    ]
    events.sort(key=lambda e: e["t_mono_ns"])  # as the checkpoint has them
    manifest = {
        "run_id": run_id,
        "pair_id": run_id if mode != "replay" else "fixture-1",
        "mode": mode,
        "planner_backend": backend or {"coordinator": mode, "executor": mode},
        "label": label,
        "replay_of": "fixture-1" if mode == "replay" else None,
        "config_hash": "h",
        "config_path": "config.yaml",
        "seed": SMALL.seed,
        "targets": ["T0"],
        "admit": 1,
        "runtime": "concurrent",
        "allocation": alloc,
        "delay": None,
        "versions": {},
        "t_start": WALL0,
        "outcomes": {"T0": "stopped_lead"},
        "ended": WALL0 + 0.205,
    }
    return Run(events, decisions, manifest, {}, SMALL, [], None)


def hand_run_with_reply_2_of_two_calls(**kw):
    """The hand run with a second reply of two calls before the report: re-docks of c1 and c2
    (r2.0, r2.1); the report is now r3.0, and cites r2.1's result before r2.0's:

    | decision | evidence usable | commit | starts | ready | usable |
    |---|---|---|---|---|---|
    | T0/d1/r2.0 dock c1 | 156, 178 | 180 | 182 | 185 | 187 |
    | T0/d1/r2.1 dock c2 | 156, 178 | 181 | 183 | 187 | 189 |
    | T0/d1/r3.0 report | 189 (r2.1), 187 (r2.0) | 190 | | | |

    So the barrier wait is 178 - 156 = 22 on r2.0 alone (r2.1 is the same reply) and
    189 - 187 = 2 on r3.0; EDec1 is 2 (r2.0), 3 (r2.1) and 1 (r3.0: from its latest
    evidence, listed first, not its last listed)."""
    run = hand_run(**kw)
    first = ["T0/d1/r1.0/task", "T0/d1/r1.1/task"]
    at = [r["decision_id"] for r in run.decisions].index("T0/d1/r2.0")
    run.decisions[at : at + 1] = [
        rec("T0/d1/r2.0", "dock", {"compound": "c1", "exhaustiveness": 2}, first),
        rec("T0/d1/r2.1", "dock", {"compound": "c2", "exhaustiveness": 2}, first),
        rec(
            "T0/d1/r3.0",
            "report",
            {"compounds": ["c1", "c2"]},
            ["T0/d1/r2.1/task", "T0/d1/r2.0/task"],
        ),
    ]
    events = [e for e in run.events if e.get("decision_id") != "T0/d1/r2.0"]
    events += [
        commit("T0/d1/r2.0", 180, "dock"),
        commit("T0/d1/r2.1", 181, "dock"),
        *task(
            "T0/d1/r2.0",
            "T0/d1/r2.0/task",
            start=182,
            ready=185,
            done=186,
            usable=187,
            admitted=181,
        ),
        *task(
            "T0/d1/r2.1",
            "T0/d1/r2.1/task",
            start=183,
            ready=187,
            done=188,
            usable=189,
            admitted=181,
        ),
        commit("T0/d1/r3.0", 190, "report"),
        ev(
            "ResultReady",
            191,
            decision_id="T0/d1/r3.0",
            logical_task_id="T0/d1/report",
            payload_hash="h",
            **who("T0/d1/r3.0"),
        ),
    ]
    events.sort(key=lambda e: e["t_mono_ns"])
    return Run(events, run.decisions, run.manifest, {}, SMALL, [], None)


def failed(did, ms, outcome, reason, lid=None):
    """A ``TaskFailed`` of the decision's task (or of ``lid``)."""
    lid = lid or f"{did}/task"
    common = dict(decision_id=did, logical_task_id=lid, task_id=f"uid.{lid}", **who(did))
    return ev("TaskFailed", ms, outcome=outcome, reason=reason, **common)


def hand_run_with_failed_tasks(started_cut_at=None):
    """The hand run with five more docks in reply 1 (r1.2 to r1.6, committed at 132 to 136),
    none of which gives a result, one per way a task ends without one: the worker raised
    (``error``), the worker was lost (``lost``), its result was not the evidence asked for
    (``invalid``, after its stamps came back: started 140, ready 160), the call was cancelled
    (``cancelled``), the run's deadline cut it (``cancelled``, reason ``deadline``). With
    ``started_cut_at``, the cut task has a ``WorkerStarted`` at 137 and its ``TaskFailed`` at
    ``started_cut_at`` (today's trace has no start for a cut task). The job's own ``TaskFailed``
    (a ``send``'s) is not a task's."""
    run = hand_run()
    ways = [
        ("r1.2", "error", "boom"),
        ("r1.3", "lost", "worker lost"),
        ("r1.4", "invalid", "invalid result: not the compound asked for"),
        ("r1.5", "cancelled", "cancelled"),
        ("r1.6", "cancelled", "deadline"),
    ]
    at = [r["decision_id"] for r in run.decisions].index("T0/d1/r1.1") + 1
    events = list(run.events)
    for n, (r, outcome, reason) in enumerate(ways):
        did = f"T0/d1/{r}"
        run.decisions.insert(at + n, rec(did, "dock", {"compound": f"c{n + 3}"}))
        events.append(commit(did, 132 + n, "dock"))
        if outcome == "invalid":
            common = dict(decision_id=did, logical_task_id=f"{did}/task", **who(did))
            events += [ev("WorkerStarted", 140, **common), ev("ResultReady", 160, **common)]
        if reason == "deadline" and started_cut_at is not None:
            common = dict(decision_id=did, logical_task_id=f"{did}/task", **who(did))
            events.append(ev("WorkerStarted", 137, **common))
            events.append(failed(did, started_cut_at, outcome, reason))
        else:
            events.append(failed(did, 161 + n, outcome, reason))
    events.append(failed("T0/d1", 194, "error", "executor_failed", lid="T0/d1"))
    events.sort(key=lambda e: e["t_mono_ns"])
    return Run(events, run.decisions, run.manifest, {}, SMALL, [], None)


def entry(run, verdict=VALID, path=None):
    return analyze.Entry(Path(path or run.manifest["label"]), run, verdict)


def one(rows, **match):
    found = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    assert len(found) == 1, (match, found)
    return found[0]


# ---- the metric definitions, event to event


def test_decision_rows_interval_by_interval():
    rows = analyze.decision_table([entry(hand_run())])
    assert [r["decision_id"] for r in rows] == [
        "T0/d0",
        "T0/d1",
        "T0/d1/r1.0",
        "T0/d1/r1.1",
        "T0/d1/r2.0",
        "T0/d2",
    ]
    approx = pytest.approx
    screen, send, dock0, dock1, report, stop = rows
    assert (screen["edec1_s"], screen["edec2_s"]) == (None, approx(0.002))
    assert (screen["ed6_s"], screen["ec4_s"]) == (approx(0.003), approx(0.001))
    assert (send["edec1_s"], send["edec2_s"]) == (approx(0.005), approx(0.003))
    assert send["edec2_first_task_s"] == approx(0.014) and send["ed6_s"] == approx(0.002)
    assert send["ec4_s"] is None
    assert (dock0["edec1_s"], dock0["edec2_s"], dock0["ed6_s"]) == (
        None,
        approx(0.004),
        approx(0.002),
    )
    assert (dock1["edec2_s"], dock1["ed6_s"], dock1["ec4_s"]) == (
        approx(0.004),
        approx(0.003),
        approx(0.004),
    )
    assert dock0["ec4_s"] == approx(0.003)
    assert report["edec1_s"] == approx(0.012) and report["barrier_wait_s"] == approx(0.022)
    assert report["edec2_s"] is None and report["ed6_s"] is None
    assert stop["edec1_s"] == approx(0.007) and stop["edec2_s"] is None
    # who and what
    assert (send["setting"], send["run_id"], send["mode"]) == ("S1.live", "fixture-1", "fixture")
    assert (dock0["level"], dock0["agent"], dock0["stage"], dock0["action"]) == (
        "executor",
        "T0/d1",
        "dock",
        "dock",
    )
    assert send["planner_backend"] == "fixture" and send["attempts"] == 1


def test_decision_rows_carry_times_from_the_runs_start():
    rows = analyze.decision_table([entry(hand_run())])
    send = one(rows, decision_id="T0/d1")
    times = [
        send[k] for k in ("t_evidence_s", "t_commit_s", "t_start_s", "t_ready_s", "t_usable_s")
    ]
    assert times == pytest.approx([0.115, 0.120, 0.123, 0.191, 0.193])
    dock = one(rows, decision_id="T0/d1/r1.1")
    times = [
        dock[k] for k in ("t_evidence_s", "t_commit_s", "t_start_s", "t_ready_s", "t_usable_s")
    ]
    assert times[0] is None and times[1:] == pytest.approx([0.131, 0.135, 0.175, 0.178])
    report = one(rows, decision_id="T0/d1/r2.0")
    assert report["t_evidence_s"] == pytest.approx(0.178) and report["t_start_s"] is None


def test_no_model_columns_without_a_live_planner():
    rows = analyze.decision_table([entry(hand_run())])
    for r in rows:
        assert all(r[k] is None for k in analyze.MODEL_COLUMNS)
        assert "model call: none (planner backend fixture)" in r["unavailable"]


def test_run_row_numbers():
    e = entry(hand_run())
    (row,) = analyze.run_table([e])
    approx = pytest.approx
    assert row["validator"] == "valid" and row["included"] is True and row["excluded_because"] == ""
    assert row["ew1_s"] == approx(0.163) and row["ew1_run_s"] == approx(0.201)
    assert row["wall_s"] == approx(0.205)
    assert row["targets_per_s"] == approx(1 / 0.201)
    assert (row["tasks_ml1"], row["tasks_dock"], row["tasks_esmacs_cg"]) == (1, 2, 0)
    assert row["compounds_ml1"] == SMALL.ml1_batch and row["compounds_dock"] == 2
    assert (row["branch_screen"], row["branch_send_dock"], row["branch_stop"]) == (1, 1, 1)
    assert (row["branch_dock"], row["branch_dock_again"], row["branch_report"]) == (2, 0, 1)
    assert row["outcome_stopped_lead"] == 1 and row["outcome_budget_exhausted"] == 0
    # EDec1: 3 of the 6 decisions (d1, report, stop), the 3 opening ones have none; EC4: the
    # 3 tasks
    assert row["coverage_edec1"] == 0.5 and row["coverage_ec4"] == 1.0
    assert row["coverage_edec2"] == 1.0 and row["coverage_ed6"] == 1.0
    assert row["er3_core_h"] is None and "no allocation" in row["unavailable"]
    assert row["planner_backend_coordinator"] == "fixture"


def test_metrics_by_level_action_and_setting():
    rows = analyze.metric_table([entry(hand_run())])
    approx = pytest.approx

    def m(scope, metric, level="", action=""):
        return one(rows, scope=scope, metric=metric, level=level, action=action)

    edec1 = m("setting", "EDec1", "coordinator", "all")  # d1 5 ms, stop 7 ms
    assert (edec1["n"], edec1["median"], edec1["p95"]) == (2, approx(0.006), approx(0.0069))
    assert (edec1["min"], edec1["max"], edec1["unit"]) == (approx(0.005), approx(0.007), "s")
    assert edec1["planner_backend"] == "fixture" and edec1["setting"] == "S1.live"
    assert m("run", "EDec1", "coordinator", "send")["median"] == approx(0.005)
    assert m("run", "EDec2", "executor", "dock")["median"] == approx(0.004)
    ed6 = m("setting", "ED6", "coordinator", "all")  # screen 3 ms, send 2 ms
    assert (ed6["n"], ed6["median"]) == (2, approx(0.0025))
    assert m("setting", "EC4", "executor", "dock")["max"] == approx(0.004)
    assert m("setting", "EDec2_first_task", "coordinator", "send")["median"] == approx(0.014)
    assert m("setting", "barrier_wait", "executor", "all")["median"] == approx(0.022)
    assert m("run", "EW1")["median"] == approx(0.163) and m("run", "EW1")["unit"] == "s"
    assert m("run", "EW1_run")["median"] == approx(0.201)
    assert m("run", "A2")["median"] == approx(0.200) and m("run", "A8")["median"] == 3
    assert m("run", "A8")["unit"] == "iterations" and m("run", "A8_tasks")["median"] == 3
    assert m("run", "targets_per_s")["median"] == approx(1 / 0.201)
    assert m("run", "compounds_per_s", action="dock")["median"] == approx(2 / 0.163)
    assert m("run", "leads_per_h")["median"] == approx(3600 / 0.163)
    er3 = m("run", "ER3_core_h")
    assert er3["n"] == 0 and er3["median"] is None and "no allocation" in er3["unavailable"]
    assert m("setting", "ER3_accel_h")["unit"] == "accelerator-hours"
    assert m("setting", "EW1")["n"] == 1


def test_opening_decisions_count_as_edec1_unavailable():
    """An opening decision (a target's first, T0/d0; one of a job's first reply, r1.0 and r1.1)
    has no evidence to wait for. At both levels, EDec1's coverage counts it as unavailable,
    with that reason in decisions.csv, and EDec1's distribution leaves it out; the report says
    how many there are at each level."""
    rows = analyze.decision_table([entry(hand_run())])
    opening = {"coordinator": {"T0/d0"}, "executor": {"T0/d1/r1.0", "T0/d1/r1.1"}}
    for level, ids in opening.items():
        mine = [r for r in rows if r["level"] == level]
        assert measures.coverage(mine)["EDec1"] == (3 - len(ids), 3), level
        for r in mine:
            said = measures.OPENING in r["unavailable"]
            assert said == (r["decision_id"] in ids), r
            if said:
                assert r["edec1_s"] is None
    metrics = analyze.metric_table([entry(hand_run())])
    edec1 = one(metrics, scope="setting", metric="EDec1", level="executor", action="all")
    assert (edec1["n"], edec1["median"]) == (1, pytest.approx(0.012))  # the report's alone
    assert edec1["unavailable"] == "2 of 3 unavailable"
    report = analyze.report([entry(hand_run())])
    coverage = report.split("## Coverage")[1].split("\n## ")[0]
    assert "`S1.live`: coordinator 1, executor 2" in coverage
    assert measures.OPENING in coverage


def test_summary_median_p95_and_range():
    s = measures.summary([4.0, 1.0, 3.0, 2.0])
    assert (s["n"], s["median"], s["min"], s["max"]) == (4, 2.5, 1.0, 4.0)
    assert s["p95"] == pytest.approx(3.85)  # linear between the 3rd and 4th of 4
    assert measures.summary([]) == {"n": 0, "median": None, "p95": None, "min": None, "max": None}
    assert measures.summary([7.0])["p95"] == 7.0


# ---- ER3: a shared reservation counted once


def alloc(job_id="9", cpus=10, gpus=2):
    return {"cpus": cpus, "gpus": gpus, "gpu_name": None, "node": "n0", "job_id": job_id}


def windowed(run_id, start_h, end_h, allocation):
    run = hand_run(run_id=run_id, label=run_id, alloc=allocation)
    run.manifest.update(t_start=WALL0 + start_h * 3600, ended=WALL0 + end_h * 3600)
    return entry(run)


def test_a_shared_allocation_is_counted_once():
    """Runs a (0-2 h) and b (1-3 h) share job 9: each had the node alone for 1 h and shared it
    for 1 h, so each is charged 1.5 h, and together the 3 h the job was held. c is on another
    job, alone."""
    a = windowed("a", 0, 2, alloc())
    b = windowed("b", 1, 3, alloc())
    c = windowed("c", 1, 3, alloc(job_id="10"))
    rows = {r["run_id"]: r for r in analyze.run_table([a, b, c])}
    assert rows["a"]["er3_share"] == pytest.approx(0.75)
    assert rows["a"]["er3_core_h"] == pytest.approx(15.0)
    assert rows["b"]["er3_accel_h"] == pytest.approx(3.0)
    assert rows["c"]["er3_share"] == 1.0 and rows["c"]["er3_core_h"] == pytest.approx(20.0)
    total = rows["a"]["er3_core_h"] + rows["b"]["er3_core_h"]
    assert total == pytest.approx(10 * 3)


def test_er3_unavailable_where_the_allocation_does_not_say():
    gpus_unknown = windowed("g", 0, 1, alloc(gpus=None))
    (row,) = analyze.run_table([gpus_unknown])
    assert row["er3_core_h"] == pytest.approx(10.0) and row["er3_accel_h"] is None
    assert "allocation's gpus unknown" in row["unavailable"]


# ---- the model's columns, for a live level


def live_run(tmp_path):
    """The hand run, its coordinator on OpenRouter and its executors on a local model. A
    decision's model call is its agent's call with the decision's attempt and evidence ids:

    - the screen's at 8 (no evidence); the send's at 118, its attempt 2 (117 was attempt 1);
    - the job's first reply's at 128 carries no evidence ids (an older trace): both docks are
      linked to it by time alone, the agent's latest call with their attempt before the commit;
    - the report has none (128 came before its evidence);
    - the stop's at 195 (the report's evidence), although another call of the agent, at 198,
      on other evidence, is later and still before the stop's commitment at 200."""
    backend = {"coordinator": "live:openrouter", "executor": "live:local"}
    run = hand_run(run_id="live-1", label="S1.or", mode="live", backend=backend)

    def call(ms, agent, attempt, **fields):
        level = "executor" if "/" in agent else "coordinator"
        base = dict(target="T0", level=level, agent=agent, attempt=attempt, actor="live")
        return ev("ModelCall", ms, **base, **fields)

    usage = dict(prompt_tokens=100, completion_tokens=10, cached_tokens=None)
    ml1, report = ["T0/d0/ml1"], ["T0/d1/report"]
    run.events += [
        ev(
            "ModelCall",
            -5,
            target="",
            level="coordinator",
            agent="warmup",
            actor="warmup",
            attempt=1,
            wait_s=0.0,
            service_s=0.9,
            model="m",
            provider="p",
            prompt_tokens=7,
            completion_tokens=1,
        ),
        call(8, "T0", 1, evidence_ids=[], wait_s=0.5, service_s=1.5, model="or-model", **usage),
        call(117, "T0", 1, evidence_ids=ml1, wait_s=0.0, service_s=0.2, model="or-model", **usage),
        call(
            118,
            "T0",
            2,
            evidence_ids=ml1,
            wait_s=0.1,
            service_s=0.3,
            model="or-model",
            prompt_tokens=200,
            completion_tokens=20,
            cached_tokens=50,
        ),
        call(128, "T0/d1", 1, wait_s=0.01, service_s=0.02, model="qwen", provider="local", **usage),
        call(195, "T0", 1, evidence_ids=report, wait_s=0.05, service_s=0.1, model="or-model"),
        call(198, "T0", 1, evidence_ids=["T0/d9/report"], wait_s=9.0, service_s=9.0, model="x"),
    ]
    for e in run.events:
        if e["event_type"] == "impeccable.ModelCall" and e["agent"] == "T0":
            e["provider"] = "Prov"
    run.events.sort(key=lambda e: e["t_mono_ns"])
    run.decisions[1]["attempt"] = 2  # the send came from the second attempt
    run.run_dir = tmp_path
    (tmp_path / "model").mkdir(parents=True)
    replies = [
        {"level": "coordinator", "actor": "warmup", "cost": 0.001},
        {"level": "coordinator", "actor": "live", "cost": 0.002},
        {"level": "coordinator", "actor": "live", "cost": None},
        {"level": "coordinator", "actor": "live", "cost": 0.004},
        {"level": "executor", "actor": "live", "cost": None},
    ]
    lines = "".join(json.dumps(r) + "\n" for r in replies)
    (tmp_path / "model" / "replies.jsonl").write_text(lines)
    return run


def test_model_columns_from_the_decisions_model_call(tmp_path):
    rows = analyze.decision_table([entry(live_run(tmp_path))])
    screen = one(rows, decision_id="T0/d0")
    assert (screen["model_wait_s"], screen["model_service_s"]) == (0.5, 1.5)
    assert (screen["model"], screen["provider"], screen["prompt_tokens"]) == (
        "or-model",
        "Prov",
        100,
    )
    send = one(rows, decision_id="T0/d1")  # attempt 2: the call at 118, not the one at 117
    assert (send["model_service_s"], send["prompt_tokens"], send["cached_tokens"]) == (0.3, 200, 50)
    assert send["attempts"] == 2 and send["planner_backend"] == "live:openrouter"
    for did in ("T0/d1/r1.0", "T0/d1/r1.1"):  # one reply, two decisions
        dock = one(rows, decision_id=did)
        assert (dock["model"], dock["model_service_s"]) == ("qwen", 0.02)
    # the job's only call (128) came before the report's evidence (178): not the report's
    report = one(rows, decision_id="T0/d1/r2.0")
    assert report["model"] is None and "no ModelCall" in report["unavailable"]
    assert "model call: none" not in screen["unavailable"]


def test_a_decision_is_linked_to_its_model_call_by_its_evidence(tmp_path):
    """By agent, attempt and evidence ids; by time alone only where the call carries no
    evidence ids, and then said so (``model_link``)."""
    rows = analyze.decision_table([entry(live_run(tmp_path))])
    stop = one(rows, decision_id="T0/d2")  # 195, on its evidence; not the later 198
    assert (stop["model_service_s"], stop["model"], stop["model_link"]) == (
        0.1,
        "or-model",
        "exact",
    )
    links = {r["decision_id"]: r["model_link"] for r in rows}
    assert links == {
        "T0/d0": "exact",
        "T0/d1": "exact",
        "T0/d1/r1.0": "time window",
        "T0/d1/r1.1": "time window",
        "T0/d1/r2.0": None,
        "T0/d2": "exact",
    }
    assert all(r["model_link"] is None for r in analyze.decision_table([entry(hand_run())]))


def test_model_call_coverage(tmp_path):
    """The decisions of a live level that have their model call, in runs.csv and the
    report's coverage, with how many were linked by time alone; none for a fixture run."""
    (row,) = analyze.run_table([entry(live_run(tmp_path))])
    assert row["coverage_model_call"] == pytest.approx(5 / 6)
    assert row["model_calls_linked_by_time"] == 2
    report = analyze.report([entry(live_run(tmp_path / "again"))])
    coverage = report.split("## Coverage")[1].split("\n## ")[0]
    assert "| `S1.or` | 3 of 6 | 4 of 4 | 4 of 4 | 3 of 3 | 5 of 6 |" in coverage
    assert "2 of them by time alone" in coverage
    (fixture,) = analyze.run_table([entry(hand_run())])
    assert fixture["coverage_model_call"] is None and fixture["model_calls_linked_by_time"] == 0
    fixture_report = analyze.report([entry(hand_run())])
    assert "| `S1.live` | 3 of 6 | 4 of 4 | 4 of 4 | 3 of 3 | – |" in fixture_report


def test_openrouter_tokens_and_cost_per_run(tmp_path):
    (row,) = analyze.run_table([entry(live_run(tmp_path))])
    # the coordinator's calls, warm-up included: they were spent
    assert row["openrouter_prompt_tokens"] == 7 + 100 + 100 + 200
    assert row["openrouter_completion_tokens"] == 1 + 10 + 10 + 20
    assert row["openrouter_cost_usd"] == pytest.approx(0.007)
    assert row["warmup_model_calls"] == 1


def test_no_openrouter_columns_for_a_fixture_run():
    (row,) = analyze.run_table([entry(hand_run())])
    assert row["openrouter_cost_usd"] is None and row["openrouter_prompt_tokens"] is None
    assert "OpenRouter: no level on OpenRouter" in row["unavailable"]


# ---- which runs count


def replay_entry(verdict=VALID, pair=VALID, admit=1):
    run = hand_run(run_id="replay-1", label="S1.replay", mode="replay")
    run.manifest["admit"] = admit
    e = entry(run, verdict)
    e.pair = pair
    return e


def test_only_passing_runs_and_pairs_enter_the_distributions():
    """Four attempted runs: a valid live run; its replay, valid on its own, but the pair is
    invalid; a run cut short (incomplete); an invalid run. Only the live run gives decision
    rows and numbers; every run is in runs.csv and the report, with why it is out."""
    live = entry(hand_run())
    replay = replay_entry(pair=Verdict("invalid", ["decisions differ: T0/d1: args"]))
    replay.live = live
    cut = hand_run(run_id="fixture-2", label="S1.cut")
    del cut.manifest["ended"]
    cut = entry(cut, Verdict("incomplete", ["run has not ended"]))
    bad = entry(
        hand_run(run_id="fixture-3", label="S1.bad"),
        Verdict("invalid", ["evidence belongs to another target: T0/d1"]),
    )
    entries = [live, replay, cut, bad]
    assert [e.included for e in entries] == [True, False, False, False]

    assert {r["run_id"] for r in analyze.decision_table(entries)} == {"fixture-1"}
    metrics = analyze.metric_table(entries)
    assert {r["setting"] for r in metrics} == {"S1.live"}
    assert one(metrics, scope="setting", metric="EW1")["n"] == 1

    runs = {r["run_id"]: r for r in analyze.run_table(entries)}
    assert set(runs) == {"fixture-1", "replay-1", "fixture-2", "fixture-3"}
    assert runs["fixture-2"]["validator"] == "incomplete" and runs["fixture-2"]["included"] is False
    assert runs["fixture-2"]["excluded_because"] == "incomplete: run has not ended"
    assert runs["fixture-2"]["ew1_s"] is None  # an excluded run's numbers are not given
    assert runs["replay-1"]["validator"] == "valid"
    assert runs["replay-1"]["excluded_because"].startswith("its pair with S1.live is invalid")

    report = analyze.report(entries)
    assert "## Exclusions" in report
    for text in (
        "`S1.cut`",
        "incomplete: run has not ended",
        "invalid: evidence belongs to another target: T0/d1",
        "its pair with S1.live is invalid: decisions differ: T0/d1: args",
    ):
        assert text in report
    assert "planner backend: fixture" in report
    assert "no number in this report is a scientific result" in report.lower()


def test_pairs_live_minus_replay():
    live = entry(hand_run())
    replay = replay_entry(admit=4)
    replay.live = live
    # the replay took longer: shift every event after the run's start by 10 ms
    for e in replay.run.events:
        if e["event_type"] != "impeccable.RunStarted":
            e["t_mono_ns"] += 10 * MS
    (pair,) = analyze.pair_table([live, replay])
    assert (pair["pair_id"], pair["live_run_id"], pair["replay_run_id"]) == (
        "fixture-1",
        "fixture-1",
        "replay-1",
    )
    assert (pair["live_admit"], pair["replay_admit"], pair["validity"]) == (1, 4, "valid")
    assert pair["ew1_live_s"] == pytest.approx(0.163) and pair["ew1_delta_s"] == pytest.approx(0)
    assert pair["ew1_run_replay_s"] == pytest.approx(0.211)
    assert pair["ew1_run_delta_s"] == pytest.approx(-0.010)
    bad = replay_entry(pair=Verdict("invalid", ["outcomes differ: T0"]))
    bad.live = live
    (pair,) = analyze.pair_table([live, bad])
    assert pair["validity"] == "invalid" and pair["ew1_delta_s"] is None
    assert pair["reasons"] == "outcomes differ: T0"


def _replies(run_dir, replies):
    (run_dir / "model").mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(r) + "\n" for r in replies)
    (run_dir / "model" / "replies.jsonl").write_text(lines)


def test_a_live_runs_lookups_and_its_replay_has_none(tmp_path):
    """The reference lookups each run made, as its records give them: the ``compound_info``
    calls of its accepted model replies (model/replies.jsonl), a warm-up's and a rejected
    reply's aside. In runs.csv and per run in report.md, whose pairs say that live minus
    replay holds them, as a replay makes none."""
    info = {"name": "compound_info", "args": {"compound": "c1"}}
    dock = {"name": "dock", "args": {"compound": "c1", "exhaustiveness": 1}}
    live = entry(live_run(tmp_path / "live"))
    _replies(
        tmp_path / "live",
        [
            {"level": "executor", "actor": "warmup", "accepted": True, "tool_calls": [info]},
            {"level": "executor", "actor": "live", "accepted": True, "tool_calls": [info, info]},
            {"level": "executor", "actor": "live", "accepted": False, "tool_calls": [info]},
            {"level": "executor", "actor": "live", "accepted": True, "tool_calls": [dock, info]},
            {"level": "coordinator", "actor": "live", "accepted": True, "tool_calls": []},
        ],
    )
    replay = replay_entry()
    replay.run.run_dir = tmp_path / "replay"
    _replies(
        tmp_path / "replay",
        [{"level": "executor", "actor": "replay", "accepted": True, "tool_calls": [dock]}],
    )
    replay.live = live
    runs = {r["run_id"]: r for r in analyze.run_table([live, replay])}
    assert (runs["live-1"]["lookups"], runs["replay-1"]["lookups"]) == (3, 0)
    (fixture,) = analyze.run_table([entry(hand_run())])  # no replies file: not known
    assert fixture["lookups"] is None
    report = analyze.report([live, replay])
    listed = report.split("## Runs")[1].split("\n## ")[0]
    assert "`S1.or` (S1.or): run live-1" in listed and "reference lookups 3" in listed
    assert "reference lookups 0" in listed
    pairs = report.split("## Pairs")[1].split("\n## ")[0]
    assert "A replay makes no reference lookups" in pairs


def test_write_puts_the_five_files(tmp_path):
    out = tmp_path / "derived"
    analyze.write([entry(hand_run())], out)
    assert sorted(p.name for p in out.iterdir()) == [
        "decisions.csv",
        "metrics.csv",
        "pairs.csv",
        "report.md",
        "runs.csv",
    ]
    with open(out / "decisions.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == analyze.DECISION_COLUMNS
    assert rows[1]["edec1_s"] == "0.005" and rows[0]["edec1_s"] == ""
    with open(out / "runs.csv", newline="") as f:
        assert list(csv.DictReader(f))[0]["included"] == "true"
    with open(out / "pairs.csv", newline="") as f:
        assert next(csv.reader(f)) == analyze.PAIR_COLUMNS


# ---- the figures' values


def derived(tmp_path):
    """A derived directory from the hand run and a replay of it 10 ms slower."""
    live = entry(hand_run())
    replay = replay_entry()
    replay.live = live
    for e in replay.run.events:
        if e["event_type"] != "impeccable.RunStarted":
            e["t_mono_ns"] += 10 * MS
    out = tmp_path / "derived"
    analyze.write([live, replay], out)
    return out


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_timeline_values_live_above_its_replay(tmp_path):
    from impeccable import plot

    out = derived(tmp_path)
    rows = plot.timeline_rows(*plot.read_tables(out))
    assert [r["role"] for r in rows][:1] == ["live"]
    live = [r for r in rows if r["role"] == "live"]
    replay = [r for r in rows if r["role"] == "replay"]
    assert len(live) == len(replay) == 6  # every decision of the one target
    send = one(live, decision_id="T0/d1")
    assert (send["lane"], send["child_lane"]) == ("coordinator", "S1")
    assert [send[k] for k in ("evidence_s", "commit_s", "start_s", "end_s")] == pytest.approx(
        [0.115, 0.120, 0.123, 0.193]
    )
    dock = one(live, decision_id="T0/d1/r1.0")
    assert (dock["lane"], dock["child_lane"], dock["end_s"]) == ("S1", "S1", pytest.approx(0.154))
    screen = one(live, decision_id="T0/d0")
    assert (screen["child_lane"], screen["end_s"]) == ("ML1", pytest.approx(0.112))
    assert one(replay, decision_id="T0/d0")["commit_s"] == pytest.approx(0.020)
    assert one(live, decision_id="T0/d1/r2.0")["lane"] == "S1"  # a dock job's report


def test_settings_values_from_the_tables(tmp_path):
    from impeccable import plot

    out = derived(tmp_path)
    rows = plot.settings_rows(*plot.read_tables(out))
    edec1 = one(rows, panel="EDec1 coordinator", row="S1.live", series="send")
    assert (edec1["n"], edec1["median"]) == (1, pytest.approx(0.005))
    edec2 = one(rows, panel="EDec2 executor", row="S1.replay", series="dock")
    assert edec2["median"] == pytest.approx(0.004)
    assert not [r for r in rows if r["panel"] == "EDec2 coordinator" and r["series"] == "stop"]
    ew1 = one(rows, panel="elapsed EW1 per pair", row="S1.live / S1.replay", series="replay")
    assert ew1["value"] == pytest.approx(0.163)
    tput = one(rows, panel="targets per second per pair", row="S1.live / S1.replay", series="live")
    assert tput["value"] == pytest.approx(1 / 0.201)


@needs_matplotlib
def test_plot_writes_each_figure_beside_its_values(tmp_path):
    from impeccable import plot

    out = derived(tmp_path)
    written = plot.plot(out)
    assert sorted(p.name for p in written) == [
        "settings.csv",
        "settings.png",
        "timeline.csv",
        "timeline.png",
    ]
    assert (out / "timeline.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(read_csv(out / "timeline.csv")) == 12
    assert read_csv(out / "settings.csv")


def test_plot_names_the_runs_it_draws(tmp_path):
    from impeccable import plot

    out = derived(tmp_path)
    tables = plot.read_tables(out)
    assert plot.pick(tables[1], live=None, replay=None) == ("fixture-1", "replay-1")
    assert plot.pick(tables[1], live="S1.live", replay=None) == ("fixture-1", "replay-1")
    with pytest.raises(ValueError, match="no included run nope"):
        plot.pick(tables[1], live="nope", replay=None)


def test_figures_leave_out_a_replay_whose_pair_failed(tmp_path):
    from impeccable import plot

    live = entry(hand_run())
    replay = replay_entry(pair=Verdict("invalid", ["outcomes differ: T0"]))
    replay.live = live
    out = tmp_path / "derived"
    analyze.write([live, replay], out)
    tables = plot.read_tables(out)
    assert plot.pick(tables[1]) == ("fixture-1", None)
    assert {r["role"] for r in plot.timeline_rows(*tables)} == {"live"}
    rows = plot.settings_rows(*tables)
    assert {r["row"] for r in rows} == {"S1.live"}  # no pair panel rows, no replay setting
    with pytest.raises(ValueError, match="no included run S1.replay"):
        plot.pick(tables[1], replay="S1.replay")


# ---- fix round 1


def test_barrier_wait_once_per_reply():
    """One value per reply, on the reply's first decision; the reply's other decisions
    leave it empty, in decisions.csv as in metrics.csv."""
    e = entry(hand_run_with_reply_2_of_two_calls())
    rows = {r["decision_id"]: r for r in analyze.decision_table([e])}
    assert rows["T0/d1/r2.0"]["barrier_wait_s"] == pytest.approx(0.022)
    assert rows["T0/d1/r2.1"]["barrier_wait_s"] is None  # the same reply as r2.0
    assert rows["T0/d1/r3.0"]["barrier_wait_s"] == pytest.approx(0.002)
    others = ("T0/d0", "T0/d1", "T0/d1/r1.0", "T0/d1/r1.1", "T0/d2")
    assert all(rows[d]["barrier_wait_s"] is None for d in others)
    barrier = one(
        analyze.metric_table([e]),
        scope="run",
        metric="barrier_wait",
        level="executor",
        action="all",
    )
    assert (barrier["n"], barrier["unavailable"]) == (2, "")


def test_edec1_from_the_latest_evidence_not_the_last_listed():
    rows = {
        r["decision_id"]: r
        for r in analyze.decision_table([entry(hand_run_with_reply_2_of_two_calls())])
    }
    assert rows["T0/d1/r3.0"]["edec1_s"] == pytest.approx(0.001)  # 190 - 189, not 190 - 187
    assert rows["T0/d1/r3.0"]["t_evidence_s"] == pytest.approx(0.189)
    assert rows["T0/d1/r2.1"]["edec1_s"] == pytest.approx(0.003)


def test_ew1_ends_at_a_started_task_that_was_cut():
    """EW1 ends at the last task end: a task's ResultReady, or its TaskFailed when it had a
    WorkerStarted (started, then cut or failed). A task with no WorkerStarted (every cut task
    in today's trace) does not move it."""
    (row,) = analyze.run_table([entry(hand_run_with_failed_tasks())])
    assert row["ew1_s"] == pytest.approx(0.163)  # 12 to 175, as the hand run's
    (row,) = analyze.run_table([entry(hand_run_with_failed_tasks(started_cut_at=199))])
    assert row["ew1_s"] == pytest.approx(0.187)  # 12 to the cut at 199


def test_report_says_which_task_ends_ew1_cannot_see():
    """The report's EW1 note states the limitation: the trace records no start for a task
    cut, cancelled or failed while running, so such a task does not end EW1, and a run cut by
    its own deadline can have an EW1 shorter than its workers were busy."""
    report = analyze.report([entry(hand_run())])
    note = next(line for line in report.splitlines() if line.startswith("- EW1 "))
    assert "records no start for a task cut, cancelled or failed while running" in note
    assert "does not end EW1" in note
    assert "shorter than the time the workers were busy" in note


def test_task_ends_counted_by_reason():
    """runs.csv tells a failure from a cancellation and from a cut by the run's deadline;
    a send's TaskFailed is not a task's."""
    (row,) = analyze.run_table([entry(hand_run_with_failed_tasks())])
    counts = {k: row[k] for k in measures.TASK_ENDS}
    assert counts == {
        "tasks_failed": 2,  # error, lost
        "tasks_invalid": 1,
        "tasks_cancelled": 1,
        "tasks_cut_deadline": 1,
    }
    assert "tasks_failed" in analyze.RUN_COLUMNS and "tasks_cut_deadline" in analyze.RUN_COLUMNS


def test_targets_per_second_leaves_out_the_targets_the_deadline_ended():
    run = hand_run()
    run.manifest.update(targets=["T0", "T1"], outcomes={"T0": "stopped_lead", "T1": "deadline"})
    (row,) = analyze.run_table([entry(run)])
    assert row["outcome_deadline"] == 1
    assert row["targets_per_s"] == pytest.approx(1 / 0.201)  # T0 only


def test_a_replay_without_its_live_run_is_included_and_said_so():
    rep = replay_entry()  # its live run, fixture-1, not given
    assert rep.included and rep.live is None
    exclusions = analyze.report([rep]).split("## Exclusions")[1].split("\n## ")[0]
    assert "Replays without their live run:" in exclusions
    assert "`S1.replay` (S1.replay): a replay of run fixture-1, which was not given" in exclusions


def test_a_run_given_twice_counts_once():
    """The same run_id given again (the same directory, or a copy) is listed and excluded
    as a repeat; the first is kept, and ER3 charges its window once, not half of it twice."""
    a = windowed("a", 0, 2, alloc())
    again = windowed("a", 0, 2, alloc())
    again.path = Path("copies/a")
    entries = analyze.relate([a, again])
    rows = analyze.run_table(entries)
    assert [r["included"] for r in rows] == [True, False]
    assert rows[1]["excluded_because"] == "a repeat of run a, given first as a"
    assert rows[0]["er3_share"] == 1.0 and rows[0]["er3_core_h"] == pytest.approx(20.0)
    assert rows[1]["er3_core_h"] is None
    report = analyze.report(entries)
    assert "- `a` (copies/a): a repeat of run a, given first as a" in report
    er3 = report.split("## Allocated resource time (ER3)")[1].split("\n## ")[0]
    assert "1 run (`a`)" in er3 and ": 20 core-hours" in er3


def test_a_run_and_its_replay_are_paired_by_ids():
    live, rep = entry(hand_run()), replay_entry()
    analyze.relate([rep, live])
    assert rep.live is live and rep.pair is not None and live.live is None


def warmed_up(tmp_path, reference=True):
    """The hand run with its warmup.json (the wait for the reference MCP server, 0.625 s; two
    tasks, 4999.00 to 4999.75 wall clock) and two warm-up model calls (0.25 + 0.5 s and
    0.125 + 0.125 s). ``reference=False``: a warmup.json without the reference record."""
    run = hand_run()
    run.run_dir = tmp_path
    tasks = [
        {"tool": "dock", "outcome": "ok", "t_submit": 4999.0, "t_end": 4999.5},
        {"tool": "screen", "outcome": "ok", "t_submit": 4999.25, "t_end": 4999.75},
    ]
    calls = {"coordinator": "ok", "executor": "ok"}
    record = {"tasks": tasks, "calls": calls}
    if reference:
        record["reference"] = {
            "outcome": "ok",
            "t_launch": 4997.5,
            "t_wait": 4998.25,
            "t_end": 4998.875,
            "startup_s": 1.375,
            "wait_s": 0.625,
        }
    (tmp_path / "warmup.json").write_text(json.dumps(record))
    warm = ((-9, "coordinator", 0.25, 0.5), (-8, "executor", 0.125, 0.125))
    for ms, level, wait, service in warm:
        run.events.insert(
            0,
            ev(
                "ModelCall",
                ms,
                target="",
                level=level,
                agent="warmup",
                actor="warmup",
                attempt=1,
                evidence_ids=[],
                wait_s=wait,
                service_s=service,
            ),
        )
    run.events.sort(key=lambda e: e["t_mono_ns"])
    return run


def test_warm_up_reported_apart(tmp_path):
    """Each run's warm-up from its own warmup.json (the wait for its reference MCP server,
    seconds; tasks: how many, first submission to last end) and its warm-up model calls (how
    many, wait plus service), in runs.csv and the report; the report says that the window and
    the warm-up hold the wait for the reference MCP server, the same in every mode, and that the
    model service's start-up is in no run's window."""
    (row,) = analyze.run_table([entry(warmed_up(tmp_path))])
    assert row["warmup_reference_s"] == pytest.approx(0.625)
    assert (row["warmup_tasks"], row["warmup_tasks_s"]) == (2, pytest.approx(0.75))
    assert (row["warmup_model_calls"], row["warmup_model_s"]) == (2, pytest.approx(1.0))
    assert "warmup_reference_s" in analyze.RUN_COLUMNS
    report = analyze.report([entry(warmed_up(tmp_path))])
    er3 = report.split("## Allocated resource time (ER3)")[1].split("\n## ")[0]
    assert "| run | reference s | warm-up tasks | tasks s |" in er3
    assert "| `S1.live` | 0.625 | 2 | 0.750 | 2 | 1 |" in er3
    window, warm = er3.split("\n\n")[1], er3.split("Each included run's warm-up")[1]
    for said in (window, warm):
        assert "the wait for the run's reference MCP server" in said
        assert "the same in every mode" in said
    assert "The model service's start-up (a server loading its model) is in no run's window" in er3
    assert "the run's own warm-up" in er3
    assert "Only a run with `ended` has a window" in er3
    (bare,) = analyze.run_table([entry(hand_run())])
    assert bare["warmup_tasks"] is None and "warm-up: no warmup.json" in bare["unavailable"]
    assert bare["warmup_reference_s"] is None


def test_a_warm_up_without_its_reference_record(tmp_path):
    """A warmup.json without the reference record (a run from before the record): no
    ``warmup_reference_s``, and why; its tasks are still read."""
    (row,) = analyze.run_table([entry(warmed_up(tmp_path, reference=False))])
    assert row["warmup_reference_s"] is None and row["warmup_tasks"] == 2
    assert "warm-up reference: no reference record in warmup.json" in row["unavailable"]


def test_metrics_csv_gives_a_rows_numbers_in_one_form(tmp_path):
    """Median, p95, min and max of a row are written alike (A8's 3 iterations: 3.0
    everywhere, not 3.0 and 3)."""
    out = tmp_path / "d"
    analyze.write([entry(hand_run())], out)
    for r in read_csv(out / "metrics.csv"):
        forms = {"." in r[k] or "e" in r[k] for k in ("median", "p95", "min", "max") if r[k]}
        assert len(forms) <= 1, r
    a8 = one(read_csv(out / "metrics.csv"), scope="run", metric="A8")
    assert [a8[k] for k in ("median", "min", "max")] == ["3.0", "3.0", "3.0"]
    assert "| A8 | iterations | 1 | 3 | 3 | 3 to 3 |" in (out / "report.md").read_text()


def test_timeline_leaves_out_decisions_it_has_no_lane_for(tmp_path, caplog):
    """A decision whose action the timeline has no lane for is left out of the figure and
    its CSV, and a warning says how many and which actions."""
    from impeccable import plot

    out = derived(tmp_path)
    decisions, *rest = plot.read_tables(out)
    for d in decisions:
        if (d["run_id"], d["decision_id"]) == ("fixture-1", "T0/d1/r1.0"):
            d["action"] = "think"
    with caplog.at_level("WARNING", logger="impeccable.plot"):
        rows = plot.timeline_rows(decisions, *rest)
    live = {r["decision_id"] for r in rows if r["role"] == "live"}
    assert len(rows) == 11 and "T0/d1/r1.0" not in live
    assert "1 decision with no lane left out of the timeline (think)" in caplog.text


@needs_matplotlib
def test_plot_draws_a_trace_with_an_unknown_action(tmp_path):
    from impeccable import plot

    out = derived(tmp_path)
    path = out / "decisions.csv"
    path.write_text(path.read_text().replace(",dock,dock,", ",think,dock,", 1))
    plot.plot(out)
    assert len(read_csv(out / "timeline.csv")) == 11


def test_hand_run_is_what_its_docstring_says():
    """The builder's own check: one record per decision, events in time order."""
    run = hand_run()
    times = [e["t_mono_ns"] for e in run.events]
    assert times == sorted(times) and len(run.decisions) == 6

"""Metrics and validator on hand-built traces (agentic-impeccable)."""

import asyncio
import copy
import dataclasses
import json
import re
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from rhapsody.telemetry.manager import TelemetryManager

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.canon import digest  # noqa: E402
from impeccable.config import config_hash, load, target_seed  # noqa: E402
from impeccable.decisions import DecisionLog  # noqa: E402
from impeccable.events import Emitter  # noqa: E402
from impeccable.manifest import write_run_json  # noqa: E402
from impeccable.metrics import Run, decision_rows, load_run, run_metrics  # noqa: E402
from impeccable.state import JobState, TargetState  # noqa: E402
from impeccable.validate import validate_pair, validate_run  # noqa: E402
from impeccable.workers import make_input  # noqa: E402

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)

MS = 1_000_000  # ns
STEP = 100_000  # ns between two events whose times are not pinned
WALL0 = 1000.0  # the wall time at t_mono_ns 0
HOST, DOMAIN = "node0", "node0/boot0"
TOP = {
    "T0": [["c000011", -8.9], ["c000012", -9.3], ["c000013", -8.1]],
    "T1": [["c000021", -8.6], ["c000022", -7.9]],
}
# The decision each level's timing tests look at, and the labels of its events.
FOCAL = {
    "coordinator": {
        "id": "T0/d1",
        "usable": "T0/d0/ml1:usable",
        "commit": "T0/d1:commit",
        "start": "T0/d1:start",
    },
    "executor": {
        "id": "T0/d1/r2.0",
        "first_usable": "T0/d1/r1.0/task:usable",
        "usable": "T0/d1/r1.1/task:usable",
        "commit": "T0/d1/r2.0:commit",
        "start": "T0/d1/r2.0/task:start",
    },
}


class FakeTelemetry:
    session_id = "s"

    def __init__(self):
        self.emit = lambda event: None


def checkpoint_line(event) -> dict:
    """An event as RHAPSODY's checkpoint writer puts it on a line."""
    line = dataclasses.asdict(event)
    line.update(trace_id=None, span_id=None, name=event.event_type, section="event")
    return line


def _who(did: str) -> tuple[str, str, str]:
    """(target, level, agent) of a decision id."""
    target = did.split("/")[0]
    if re.search(r"/r\d+\.\d+$", did):
        return target, "executor", did.rsplit("/", 1)[0]
    return target, "coordinator", target


class Builder:
    """A run's events, decisions and results, built in time order. ``pins`` fixes the time (ms)
    of the event with that label; ``domains`` and ``hosts`` move a labelled event elsewhere."""

    def __init__(self, mode, cfg, pins, domains, hosts, telemetry):
        self.mode, self.cfg = mode, cfg
        self.pins, self.domains, self.hosts = pins, domains, hosts
        self.t = 0
        ctx = {"mode": mode, "run_id": f"{mode}-1", "pair_id": "p1", "config_hash": "h"}
        self.em = Emitter(telemetry, ctx)
        self.objs, self.decisions, self.results = [], [], {}
        self.payload = {}  # evidence id -> payload hash
        self.calls = {}  # decision id -> what the task needs
        self.jobs = {}  # job id -> (stage, compounds, applied results)

    def emit(self, name, label=None, **fields):
        if label in self.pins:
            t = round(self.pins[label] * MS)
            assert t > self.t, f"{label} pinned at {self.pins[label]} ms, before {self.t / MS}"
            self.t = t
        else:
            self.t += STEP
        at = {
            "t_mono_ns": self.t,
            "t_wall": WALL0 + self.t / 1e9,
            "clock_domain": self.domains.get(label, DOMAIN),
            "host": self.hosts.get(label, HOST),
            "pid": 1,
        }
        self.objs.append(self.em.emit(name, at=at, **fields))
        return at

    def commit(self, did, tool, args, evidence=(), **inp):
        target, level, agent = _who(did)
        at = self.emit(
            "DecisionCommitted",
            f"{did}:commit",
            target=target,
            level=level,
            agent=agent,
            decision_id=did,
            action=tool,
            evidence_ids=list(evidence),
        )
        m = re.search(r"r(\d+)\.(\d+)$", did)
        reply, index = (int(m[1]), int(m[2])) if m else (int(did.split("/d")[1]), 0)
        parents = [[e, self.payload[e]] for e in evidence]
        self.decisions.append(
            {
                "decision_id": did,
                "target": target,
                "level": level,
                "agent": agent,
                "reply": reply,
                "index": index,
                "tool": tool,
                "args": args,
                "evidence_ids": list(evidence),
                "obs_hash": digest({"agent": agent, "evidence": parents}),
                "key": f"{self.mode}:{len(self.decisions)}",
                "attempt": 1,
                "t_mono_ns": at["t_mono_ns"],
                "t_wall": at["t_wall"],
                "clock_domain": at["clock_domain"],
            }
        )
        lid = f"{did}/ml1" if tool == "screen" else f"{did}/task"
        seed = target_seed(self.cfg, int(target[1:]))
        made = dict(seed=seed, tool="ml1" if tool == "screen" else tool, cfg=self.cfg)
        self.calls[did] = dict(lid=lid, admit=at["t_wall"], inp={**made, **inp, "parents": parents})

    def _task(self, did):
        target, level, agent = _who(did)
        lid = self.calls[did]["lid"]
        return lid, dict(
            task_id=f"uid.{lid}",
            target=target,
            level=level,
            agent=agent,
            decision_id=did,
            logical_task_id=lid,
        )

    def start(self, did):
        lid, common = self._task(did)
        self.emit("WorkerStarted", f"{lid}:start", **common)

    def finish(self, did, value):
        lid, common = self._task(did)
        inp = make_input(**self.calls[did]["inp"])
        out = {"value": value, "payload_hash": digest(value), "input_hash": inp["input_hash"]}
        h = out["payload_hash"]
        self.emit("ResultReady", f"{lid}:ready", payload_hash=h, **common)
        self.emit("TaskDone", f"{lid}:done", t_admit_wall=self.calls[did]["admit"], **common)
        self.emit("EvidenceUsable", f"{lid}:usable", payload_hash=h, **common)
        self.results[lid] = {"input": inp, "output": out}
        self.payload[lid] = h
        if common["level"] == "executor":
            tool = self.calls[did]["inp"]["tool"]
            self.jobs[common["agent"]][2].append((tool, self.calls[did]["inp"]["cid"], value))

    def cancel(self, did, reason="cancelled"):
        lid, common = self._task(did)
        self.emit("TaskFailed", f"{lid}:failed", reason=reason, **common)

    def task(self, did, tool, args, evidence, value, **inp):
        self.commit(did, tool, args, evidence, **inp)
        self.start(did)
        self.finish(did, value)

    def send(self, did, stage, compounds, evidence):
        self.commit(did, "send", {"agent_id": stage, "message": ",".join(compounds)}, evidence)
        target = did.split("/")[0]
        self.emit(
            "ExecutorStarted",
            f"{did}:start",
            target=target,
            level="executor",
            agent=did,
            decision_id=did,
        )
        self.jobs[did] = (stage, list(compounds), [])

    def report(self, did, evidence):
        target, _, job = _who(did)
        stage, compounds, applied = self.jobs[job]
        self.commit(did, "report", {"compounds": compounds}, evidence)
        js = JobState(job, TargetState(0, 0, self.cfg), stage, compounds)
        for tool, cid, value in applied:
            js.apply(tool, cid, value)
        report = js.report()
        h = digest(report)
        rid = f"{job}/report"
        self.emit(
            "ResultReady",
            f"{rid}:ready",
            target=target,
            level="executor",
            agent=job,
            decision_id=did,
            logical_task_id=rid,
            payload_hash=h,
        )
        self.emit(
            "EvidenceUsable",
            f"{rid}:usable",
            target=target,
            level="coordinator",
            agent=target,
            decision_id=job,
            logical_task_id=rid,
            payload_hash=h,
            outcome="input_required",
        )
        self.results[rid] = {"report": report}
        self.payload[rid] = h

    def reject(self, agent, reason):
        self.emit(
            "DecisionRejected",
            target=agent.split("/")[0],
            level="coordinator",
            agent=agent,
            reason=reason,
        )

    def end_target(self, target, outcome):
        self.emit(
            "TargetEnded",
            f"{target}:end",
            target=target,
            level="coordinator",
            agent=target,
            outcome=outcome,
        )


def trace(
    level="coordinator",
    usable_ms=None,
    commit_ms=None,
    start_ms=None,
    first_usable_ms=None,
    start_domain=None,
    worker_host=None,
    *,
    mode="fixture",
    cfg=SMALL,
    pins=None,
    t1="invalid_output",
    redocks=1,
    redock_value=-8.95,
    telemetry=None,
) -> Run:
    """A valid two-target run. T0 screens, docks two compounds (one borderline re-dock in a
    reply of its own), runs S3-CG, S2 and S3-FG on one and stops on it as a confirmed lead. T1
    screens, then its planner fails twice (``planner_invalid_output``); with
    ``t1="cancelled"`` its first dock is cancelled at the deadline; with ``t1="retried"`` one of
    its two first docks fails, the executor docks that compound again at exhaustiveness 1 and
    reports, and the deadline ends it; with ``t1="docked"`` its first dock ends and the deadline
    ends it before the job reports. One clock domain, times in ns, unless pinned (ms) or
    moved. The keyword times pin the focal decision of ``level``."""
    focal = FOCAL[level]
    pins = dict(pins or {})
    given = dict(usable=usable_ms, commit=commit_ms, start=start_ms, first_usable=first_usable_ms)
    pins.update({focal[k]: ms for k, ms in given.items() if ms is not None})
    domains = {focal["start"]: start_domain} if start_domain else {}
    hosts = {focal["start"]: worker_host} if worker_host else {}
    b = Builder(mode, cfg, pins, domains, hosts, telemetry or FakeTelemetry())

    run_start = b.emit("RunStarted", "run:start")
    for t in ("T0", "T1"):
        b.emit("TargetStarted", target=t, level="coordinator", agent=t)

    b.task("T0/d0", "screen", {}, (), {"top": TOP["T0"]}, batch=0)
    b.send("T0/d1", "dock", ["c000011", "c000012"], ["T0/d0/ml1"])
    first = {"c000011": -8.7, "c000012": -9.4}
    for i, cid in enumerate(first):
        dock = {"compound": cid, "exhaustiveness": 1}
        b.commit(f"T0/d1/r1.{i}", "dock", dock, (), cid=cid, exhaustiveness=1, attempt=0)
    for i in range(len(first)):
        b.start(f"T0/d1/r1.{i}")
    for i, est in enumerate(first.values()):
        b.finish(f"T0/d1/r1.{i}", {"estimate": est})
    reply1 = ["T0/d1/r1.0/task", "T0/d1/r1.1/task"]
    redock = {"compound": "c000011", "exhaustiveness": 4}
    for i in range(redocks):
        b.commit(
            f"T0/d1/r2.{i}", "dock", redock, reply1, cid="c000011", exhaustiveness=4, attempt=1
        )
    for i in range(redocks):
        b.start(f"T0/d1/r2.{i}")
    for i in range(redocks):
        b.finish(f"T0/d1/r2.{i}", {"estimate": redock_value})
    b.report("T0/d1/r3.0", [f"T0/d1/r2.{i}/task" for i in range(redocks)])

    c12 = {"compound": "c000012"}
    b.send("T0/d2", "cg", ["c000012"], ["T0/d1/report"])
    b.task("T0/d2/r1.0", "esmacs_cg", c12, (), {"estimate": -10.2}, cid="c000012", k=0)
    b.task(
        "T0/d2/r2.0",
        "esmacs_cg",
        c12,
        ["T0/d2/r1.0/task"],
        {"estimate": -10.0},
        cid="c000012",
        k=1,
    )
    b.report("T0/d2/r3.0", ["T0/d2/r2.0/task"])

    b.send("T0/d3", "fg", ["c000012"], ["T0/d2/report"])
    b.task("T0/d3/r1.0", "ddmd_round", c12, (), {"pose_shift": 0.05}, cid="c000012", k=1)
    fg = {"cid": "c000012", "rounds_done": 1}
    b.task("T0/d3/r2.0", "esmacs_fg", c12, ["T0/d3/r1.0/task"], {"estimate": -10.3}, k=0, **fg)
    b.task("T0/d3/r3.0", "esmacs_fg", c12, ["T0/d3/r2.0/task"], {"estimate": -10.5}, k=1, **fg)
    b.report("T0/d3/r4.0", ["T0/d3/r3.0/task"])
    b.commit("T0/d4", "stop", {"lead": "c000012"}, ["T0/d3/report"])
    b.end_target("T0", "stopped_lead")

    if t1 == "invalid_output":
        b.reject("T1", "the reply has no tool call")
        b.task("T1/d0", "screen", {}, (), {"top": TOP["T1"]}, batch=0)
        b.reject("T1", "the reply has no tool call")
        b.reject("T1", "unknown tool 'dok'")
        outcome = "planner_invalid_output"
    elif t1 == "retried":
        b.task("T1/d0", "screen", {}, (), {"top": TOP["T1"]}, batch=0)
        b.send("T1/d1", "dock", ["c000021", "c000022"], ["T1/d0/ml1"])
        for i, cid in enumerate(("c000021", "c000022")):
            dock = {"compound": cid, "exhaustiveness": 1}
            b.commit(f"T1/d1/r1.{i}", "dock", dock, (), cid=cid, exhaustiveness=1, attempt=0)
            b.start(f"T1/d1/r1.{i}")
        b.cancel("T1/d1/r1.0", reason="worker failed")
        b.finish("T1/d1/r1.1", {"estimate": -8.0})
        again = {"compound": "c000021", "exhaustiveness": 1}
        b.task(
            "T1/d1/r2.0",
            "dock",
            again,
            ["T1/d1/r1.1/task"],
            {"estimate": -8.8},
            cid="c000021",
            exhaustiveness=1,
            attempt=0,
        )
        b.report("T1/d1/r3.0", ["T1/d1/r2.0/task"])
        outcome = "deadline"
    elif t1 == "docked":
        b.task("T1/d0", "screen", {}, (), {"top": TOP["T1"]}, batch=0)
        b.send("T1/d1", "dock", ["c000021"], ["T1/d0/ml1"])
        dock = {"compound": "c000021", "exhaustiveness": 1}
        b.task(
            "T1/d1/r1.0",
            "dock",
            dock,
            (),
            {"estimate": -8.8},
            cid="c000021",
            exhaustiveness=1,
            attempt=0,
        )
        outcome = "deadline"
    else:
        b.task("T1/d0", "screen", {}, (), {"top": TOP["T1"]}, batch=0)
        b.send("T1/d1", "dock", ["c000021"], ["T1/d0/ml1"])
        dock = {"compound": "c000021", "exhaustiveness": 1}
        b.commit("T1/d1/r1.0", "dock", dock, (), cid="c000021", exhaustiveness=1, attempt=0)
        b.cancel("T1/d1/r1.0")
        outcome = "deadline"
    b.end_target("T1", outcome)
    end = b.emit("RunEnded", "run:end")

    manifest = {
        "run_id": f"{mode}-1",
        "pair_id": "p1",
        "mode": mode,
        "planner_backend": "fixture",
        "label": "test",
        "replay_of": None,
        "config_hash": config_hash(cfg),
        "config_path": "config.yaml",
        "seed": cfg.seed,
        "targets": ["T0", "T1"],
        "admit": cfg.admit,
        "runtime": "concurrent",
        "allocation": None,
        "delay": None,
        "versions": {"python": "3.12"},
        "t_start": run_start["t_wall"],
        "outcomes": {"T0": "stopped_lead", "T1": outcome},
        "ended": end["t_wall"],
    }
    events = [checkpoint_line(e) for e in b.objs]
    return Run(events, b.decisions, manifest, b.results, cfg)


def write_trace(path, run: Run) -> Path:
    """Lay a run out as a run directory; a part that is None is not written."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if run.manifest is not None:
        write_run_json(path / "run.json", run.manifest)
    if run.decisions is not None:
        log = DecisionLog(path / "decisions.jsonl")
        for rec in run.decisions:
            log.append(rec)
    if run.events is not None:
        (path / "telemetry").mkdir(exist_ok=True)
        lines = "".join(json.dumps(e) + "\n" for e in run.events)
        (path / "telemetry" / "s.1000.telemetry.jsonl").write_text(lines)
    for lid, res in run.results.items():
        f = path / "results" / f"{lid}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res))
    if run.config is not None:
        (path / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(run.config)))
    return path


# ---- mutations: each breaks one thing in a valid trace


def events(run, name, **match):
    return [
        e
        for e in run.events
        if e["event_type"] == f"impeccable.{name}" and all(e.get(k) == v for k, v in match.items())
    ]


def record(run, did):
    return next(r for r in run.decisions if r["decision_id"] == did)


def _set_input(run, lid, parents=None, **change):
    """Rebuild a task's recorded input with other parents or fields, its hashes consistent."""
    res = run.results[lid]
    inp = res["input"]
    kw = {k: inp[k] for k in ("tool", "cid", "batch", "k", "rounds_done")}
    kw.update(inp["args"], **change)
    parents = inp["parents"] if parents is None else parents
    res["input"] = make_input(seed=inp["target_seed"], cfg=SMALL, parents=parents, **kw)
    res["output"]["input_hash"] = res["input"]["input_hash"]


def _set_parents(run, lid, parents):
    _set_input(run, lid, parents)


def _delivered(run, lid, payload_hash):
    """The hash a result or report is delivered with, on its ResultReady and EvidenceUsable."""
    for name in ("ResultReady", "EvidenceUsable"):
        for e in events(run, name, logical_task_id=lid):
            e["payload_hash"] = payload_hash


def _rename(run, old, new):
    rec = record(run, old)
    rec["decision_id"], rec["reply"] = new, int(re.search(r"r(\d+)\.", new)[1])
    for e in run.events:
        if e["decision_id"] == old:
            e["decision_id"] = new


def _two_outstanding(run):
    record(run, "T0/d2")["evidence_ids"] = ["T0/d0/ml1"]
    sent = events(run, "DecisionCommitted", decision_id="T0/d1")[0]
    events(run, "DecisionCommitted", decision_id="T0/d2")[0]["t_mono_ns"] = sent["t_mono_ns"] + 1


def _copy_event(run, name, match, **change):
    e = copy.deepcopy(events(run, name, **match)[0])
    e.update(change)
    run.events.append(e)


ZEROS = "sha256:" + "0" * 64
MUTATIONS = {
    "evidence_from_other_target": lambda r: record(r, "T0/d1").update(evidence_ids=["T1/d0/ml1"]),
    "evidence_from_other_agent": lambda r: record(r, "T0/d1/r2.0").update(
        evidence_ids=["T0/d0/ml1"]
    ),
    "commit_before_evidence": lambda r: events(r, "DecisionCommitted", decision_id="T0/d1")[
        0
    ].update(
        t_mono_ns=events(r, "EvidenceUsable", logical_task_id="T0/d0/ml1")[0]["t_mono_ns"] - 1
    ),
    "two_jobs_from_one_send": lambda r: _copy_event(
        r, "ExecutorStarted", {"decision_id": "T0/d1"}, agent="T0/d1b"
    ),
    "orphan_task": lambda r: _copy_event(
        r,
        "WorkerStarted",
        {"logical_task_id": "T0/d0/ml1"},
        decision_id="T0/d9",
        logical_task_id="T0/d9/ml1",
    ),
    "task_links_to_two_decisions": lambda r: events(
        r, "TaskDone", logical_task_id="T0/d1/r1.0/task"
    )[0].update(decision_id="T0/d1/r1.1"),
    "send_without_job": lambda r: r.events.remove(
        events(r, "ExecutorStarted", decision_id="T0/d1")[0]
    ),
    "wrong_input_hash": lambda r: r.results["T0/d1/r2.0/task"]["input"].update(input_hash=ZEROS),
    "stale_parent": lambda r: _set_parents(
        r,
        "T0/d1/r2.0/task",
        [[p, ZEROS] for p, _ in r.results["T0/d1/r2.0/task"]["input"]["parents"]],
    ),
    "parent_from_other_target": lambda r: _set_parents(
        r, "T0/d1/r2.0/task", [["T1/d0/ml1", r.results["T1/d0/ml1"]["output"]["payload_hash"]]]
    ),
    "report_numbers_differ": lambda r: r.results["T0/d2/report"]["report"]["c000012"].update(
        estimate=-10.6
    ),
    "dock_before_screen": lambda r: record(r, "T0/d1")["args"].update(
        message="c000011,c000012,c000099"
    ),
    "stop_unconfirmed": lambda r: record(r, "T0/d4")["args"].update(lead="c000011"),
    "two_actions_outstanding": _two_outstanding,
    "target_without_outcome": lambda r: r.manifest["outcomes"].pop("T1"),
    "ordinal_skipped": lambda r: _rename(r, "T0/d1/r3.0", "T0/d1/r4.0"),
    "decision_logged_twice": lambda r: r.decisions.append(copy.deepcopy(record(r, "T0/d4"))),
    "commit_without_record": lambda r: r.decisions.remove(record(r, "T0/d4")),
    "missing_worker_start": lambda r: r.events.remove(
        events(r, "WorkerStarted", logical_task_id="T0/d1/r2.0/task")[0]
    ),
    "missing_decisions_file": lambda r: setattr(r, "decisions", None),
    "missing_run_json": lambda r: setattr(r, "manifest", None),
    "missing_telemetry": lambda r: setattr(r, "events", None),
    "run_not_ended": lambda r: r.manifest.pop("ended"),
    "no_target_ended": lambda r: r.events.remove(events(r, "TargetEnded", target="T1")[0]),
    "missing_results_file": lambda r: r.results.pop("T0/d0/ml1"),
    "config_changed": lambda r: r.manifest.update(config_hash=ZEROS),
    # the evidence delivered is the result recorded
    "report_delivered_otherwise": lambda r: _delivered(r, "T0/d2/report", ZEROS),
    "task_delivered_otherwise": lambda r: _delivered(r, "T0/d3/r3.0/task", ZEROS),
    "result_file_hash_wrong": lambda r: r.results["T0/d1/r1.0/task"]["output"].update(
        payload_hash=ZEROS
    ),
    # a task's input is its decision's
    "task_parents_not_its_evidence": lambda r: _set_parents(r, "T0/d1/r2.0/task", []),
    "task_on_another_compound": lambda r: _set_input(r, "T0/d1/r2.0/task", cid="c000012"),
    "task_at_another_exhaustiveness": lambda r: _set_input(r, "T0/d1/r2.0/task", exhaustiveness=1),
    "task_runs_another_tool": lambda r: _set_input(r, "T0/d2/r1.0/task", tool="esmacs_fg"),
    "screen_of_another_batch": lambda r: _set_input(r, "T1/d0/ml1", batch=1),
    "later_decision_without_evidence": lambda r: record(r, "T0/d2").update(evidence_ids=[]),
}


def mutate(run: Run, *names) -> Run:
    run = copy.deepcopy(run)
    for name in names:
        MUTATIONS[name](run)
    return run


def by_id(rows, did):
    return next(r for r in rows if r["decision_id"] == did)


# ---- the intervals


def test_arithmetic_7_and_12_at_each_level():
    for level in ("coordinator", "executor"):
        rows = decision_rows(trace(level=level, usable_ms=10, commit_ms=17, start_ms=29))
        row = by_id(rows, FOCAL[level]["id"])
        assert row["edec1_s"] == pytest.approx(0.007) and row["edec2_s"] == pytest.approx(0.012)
        assert row["unavailable"] == ""


def test_replay_uses_its_own_times():
    rows = decision_rows(trace(mode="replay", usable_ms=110, commit_ms=111, start_ms=140))
    row = by_id(rows, "T0/d1")
    assert row["edec1_s"] == pytest.approx(0.001) and row["edec2_s"] == pytest.approx(0.029)


def test_cross_domain_interval_unavailable():
    row = by_id(decision_rows(trace(start_domain="other/boot")), "T0/d1")
    assert row["edec2_s"] is None and row["unavailable"] == "clock domains differ"
    assert row["edec1_s"] is not None


def test_first_decision_has_no_edec1_and_no_reason():
    """An opening decision has no EDec1, which is no missing input: the validator's rows give
    no reason, so the run stays ``valid``; the analysis counts it (``measures.decisions``)."""
    rows = decision_rows(trace())
    for did in ("T0/d0", "T0/d1/r1.0"):
        row = by_id(rows, did)
        assert row["edec1_s"] is None and row["unavailable"] == ""


def test_a_later_decision_without_evidence_says_so():
    run = mutate(trace(), "later_decision_without_evidence")
    record(run, "T0/d1/r2.0")["evidence_ids"] = []
    rows = decision_rows(run)
    for did in ("T0/d2", "T0/d1/r2.0"):
        row = by_id(rows, did)
        assert row["edec1_s"] is None and row["unavailable"] == "no evidence ids", row


def test_rows_carry_args_and_ec4_wall_interval():
    rows = decision_rows(trace(level="executor", commit_ms=17, start_ms=29))
    row = by_id(rows, "T0/d1/r2.0")
    assert row["args"] == {"compound": "c000011", "exhaustiveness": 4}
    assert row["action"] == "dock" and row["stage"] == "dock" and row["level"] == "executor"
    assert row["ec4_s"] == pytest.approx(0.012) and row["ec4_clock"] == "wall"
    send = by_id(rows, "T0/d1")
    assert send["args"] == {"agent_id": "dock", "message": "c000011,c000012"}
    assert send["ec4_s"] is None and send["ec4_clock"] is None
    assert send["edec2_first_task_s"] is not None
    assert by_id(rows, "T0/d4")["edec2_s"] is None and by_id(rows, "T0/d4")["unavailable"] == ""


def test_ec4_unavailable_when_the_worker_is_on_another_host():
    run = trace(level="executor", start_domain="node1/boot0", worker_host="node1")
    row = by_id(decision_rows(run), "T0/d1/r2.0")
    assert row["ec4_s"] is None and "worker on another host" in row["unavailable"]


def test_barrier_wait_is_the_previous_replys_last_result_minus_its_first():
    rows = decision_rows(trace(level="executor", first_usable_ms=40, usable_ms=55))
    assert by_id(rows, "T0/d1/r2.0")["barrier_wait_s"] == pytest.approx(0.015)
    assert by_id(rows, "T0/d1/r3.0")["barrier_wait_s"] == 0.0  # one task in reply 2
    assert by_id(rows, "T0/d1/r1.0")["barrier_wait_s"] is None
    assert by_id(rows, "T0/d1")["barrier_wait_s"] is None


def test_delivery_ed6_of_a_task_and_of_a_report():
    pins = {"T0/d0/ml1:ready": 5, "T0/d0/ml1:usable": 8, "T0/d1/report:ready": 50}
    pins["T0/d1/report:usable"] = 53.5
    rows = decision_rows(trace(pins=pins))
    assert by_id(rows, "T0/d0")["ed6_s"] == pytest.approx(0.003)
    assert by_id(rows, "T0/d1")["ed6_s"] == pytest.approx(0.0035)
    assert by_id(rows, "T0/d1/r3.0")["ed6_s"] is None  # the report's delivery is the send's


def test_run_metrics():
    pins = {"run:start": 1, "T0/d0/ml1:start": 2, "T0/d4:commit": 300}
    pins.update({"T1/d0/ml1:ready": 400, "T1:end": 450})
    m = run_metrics(trace(pins=pins))
    assert m["EW1"] == pytest.approx(0.398) and m["EW1_run"] == pytest.approx(0.449)
    assert m["A2"] == {"T0": pytest.approx(0.299), "T1": None}
    assert m["A8"] == {"T0": 5, "T1": None}
    assert m["A8_tasks"] == {"T0": 9, "T1": None}
    assert m["ER3_core_h"] is None and m["ER3_accel_h"] is None  # no allocation
    assert m["unavailable"] == {}


def test_er3_from_the_allocation_and_run_wall_time():
    run = trace()
    alloc = {"cpus": 64, "gpus": 2, "gpu_name": "RTX", "node": "n", "job_id": "1"}
    run.manifest.update(allocation=alloc, t_start=WALL0, ended=WALL0 + 2 * 3600)
    m = run_metrics(run)
    assert m["ER3_core_h"] == pytest.approx(128.0) and m["ER3_accel_h"] == pytest.approx(4.0)


def test_load_run_reads_the_rhapsody_checkpoint(tmp_path):
    async def write():
        tel = TelemetryManager(session_id="s", checkpoint_path=str(tmp_path / "telemetry"))
        await tel.start()
        try:
            return trace(telemetry=tel)
        finally:
            await tel.stop()

    built = asyncio.run(write())
    write_trace(tmp_path, dataclasses.replace(built, events=None))
    run = load_run(tmp_path)
    assert run.problems == []
    assert [e["event_type"] for e in run.events] == [e["event_type"] for e in built.events]
    assert decision_rows(run) == decision_rows(built)
    assert validate_run(tmp_path).outcome == "valid"


# ---- the validator


def test_the_trace_is_valid(tmp_path):
    run = trace()
    names = {e["event_type"] for e in run.events}
    assert "impeccable.DecisionRejected" in names  # re-asks are not decisions (F5)
    assert run.manifest["outcomes"]["T1"] == "planner_invalid_output"
    jobs = events(run, "EvidenceUsable", logical_task_id="T0/d1/report")
    assert jobs[0]["outcome"] == "input_required"  # a job's normal end (F2)
    v = validate_run(write_trace(tmp_path, run))
    assert (v.outcome, v.reasons) == ("valid", [])


@pytest.mark.parametrize(
    "mutation, outcome, reason",
    [
        ("evidence_from_other_target", "invalid", "evidence belongs to another target"),
        ("commit_before_evidence", "invalid", "committed before its evidence was usable"),
        ("two_jobs_from_one_send", "invalid", "decision has more children than its action allows"),
        ("wrong_input_hash", "invalid", "input hash does not match its parent's evidence"),
        ("report_numbers_differ", "invalid", "executor report differs from its tasks' results"),
        ("missing_worker_start", "valid, metric unavailable", "no WorkerStarted"),
        ("missing_decisions_file", "incomplete", "decisions.jsonl missing"),
    ],
)
def test_bad_traces(tmp_path, mutation, outcome, reason):
    v = validate_run(write_trace(tmp_path, mutate(trace(), mutation)))
    assert v.outcome == outcome and any(reason in r for r in v.reasons), v


# One case per rule of the design's "The validator" that the table above does not cover, and
# the completeness checks.
@pytest.mark.parametrize(
    "mutation, outcome, reason",
    [
        ("orphan_task", "invalid", "does not link to exactly one committed decision"),
        ("task_links_to_two_decisions", "invalid", "does not link to exactly one committed"),
        ("evidence_from_other_agent", "invalid", "evidence belongs to another agent"),
        ("send_without_job", "incomplete", "decision has fewer children than its action allows"),
        ("stale_parent", "invalid", "input hash does not match its parent's evidence"),
        ("parent_from_other_target", "invalid", "parent from another target"),
        ("dock_before_screen", "invalid", "compound not eligible for its stage"),
        ("stop_unconfirmed", "invalid", "stop without a confirmed lead"),
        ("two_actions_outstanding", "invalid", "more than one coordinator action outstanding"),
        ("target_without_outcome", "invalid", "target has no terminal outcome"),
        ("decision_logged_twice", "invalid", "decision committed more than once"),
        ("commit_without_record", "invalid", "committed without a record in decisions.jsonl"),
        ("ordinal_skipped", "invalid", "decision id does not count committed decisions"),
        ("run_not_ended", "incomplete", "run has not ended"),
        ("missing_run_json", "incomplete", "run.json missing"),
        ("missing_telemetry", "incomplete", "telemetry missing"),
        ("no_target_ended", "incomplete", "no TargetEnded for T1"),
        ("missing_results_file", "incomplete", "results file missing for T0/d0/ml1"),
        ("config_changed", "incomplete", "does not match run.json's config_hash"),
        ("report_delivered_otherwise", "invalid", "delivered evidence differs from its recorded"),
        ("task_delivered_otherwise", "invalid", "delivered evidence differs from its recorded"),
        ("result_file_hash_wrong", "invalid", "delivered evidence differs from its recorded"),
        ("task_parents_not_its_evidence", "invalid", "task input does not match its decision"),
        ("task_on_another_compound", "invalid", "task input does not match its decision"),
        ("task_at_another_exhaustiveness", "invalid", "task input does not match its decision"),
        ("task_runs_another_tool", "invalid", "task input does not match its decision"),
        ("screen_of_another_batch", "invalid", "task input does not match its decision"),
        ("later_decision_without_evidence", "valid, metric unavailable", "T0/d2: no evidence ids"),
    ],
)
def test_each_rule(tmp_path, mutation, outcome, reason):
    v = validate_run(write_trace(tmp_path, mutate(trace(), mutation)))
    assert v.outcome == outcome and any(reason in r for r in v.reasons), v


def test_caps(tmp_path):
    v = validate_run(write_trace(tmp_path, trace(redocks=2)))
    assert v.outcome == "invalid" and any("cap exceeded" in r for r in v.reasons), v


def test_a_record_without_its_keys_is_an_unreadable_log(tmp_path):
    path = write_trace(tmp_path, trace())
    with (path / "decisions.jsonl").open("a") as f:
        f.write(json.dumps({"decision_id": "T0/d5"}) + "\n")
    v = validate_run(path)
    assert v.outcome == "incomplete"
    assert any(r.startswith("decisions.jsonl unreadable") for r in v.reasons), v


def test_cancelled_task_leaves_its_intervals_unavailable(tmp_path):
    v = validate_run(write_trace(tmp_path, trace(t1="cancelled")))
    assert v.outcome == "valid, metric unavailable", v
    assert any(r.startswith("T1/d1/r1.0: no WorkerStarted") for r in v.reasons), v


def test_a_failed_first_dock_may_be_retried(tmp_path):
    """A failed call is released, so its compound may be docked at exhaustiveness 1 again. The
    failed task has no result, so its own row and the next reply's barrier wait are
    unavailable; nothing is invalid."""
    v = validate_run(write_trace(tmp_path, trace(t1="retried")))
    assert v.outcome == "valid, metric unavailable", v
    assert not any("compound not eligible" in r for r in v.reasons), v
    assert "T1/d1/r1.0: no TaskDone; no ResultReady" in v.reasons, v


MALFORMED = [
    ("WorkerStarted", "T0/d1/r2.0/task", "clock_domain", None),
    ("EvidenceUsable", "T0/d0/ml1", "target", None),
    ("ResultReady", "T0/d2/r1.0/task", "t_mono_ns", "12"),
]


@pytest.mark.parametrize("name, lid, key, value", MALFORMED)
def test_a_malformed_event_makes_the_run_incomplete(tmp_path, name, lid, key, value):
    run = copy.deepcopy(trace())
    event = events(run, name, logical_task_id=lid)[0]
    if value is None:
        del event[key]
    else:
        event[key] = value
    path = write_trace(tmp_path, run)
    loaded = load_run(path)
    decision_rows(loaded), run_metrics(loaded)  # neither raises
    v = validate_run(path)
    assert v.outcome == "incomplete", v
    want = f"malformed event: {name} {lid}"
    assert any(r.startswith(want) and key in r for r in v.reasons), v


def test_outcome_precedence_lists_every_reason(tmp_path):
    both = mutate(trace(), "report_numbers_differ", "missing_worker_start")
    v = validate_run(write_trace(tmp_path / "a", both))
    assert v.outcome == "invalid"
    assert any("executor report differs" in r for r in v.reasons)
    assert any("no WorkerStarted" in r for r in v.reasons)
    three = mutate(trace(), "run_not_ended", "report_numbers_differ", "missing_worker_start")
    v = validate_run(write_trace(tmp_path / "b", three))
    assert v.outcome == "incomplete"
    for reason in ("run has not ended", "executor report differs", "no WorkerStarted"):
        assert any(reason in r for r in v.reasons), (reason, v)


# ---- pairs


def replay_of(cfg=None, *, names="fixture-1", pair_id="p1", **kw) -> Run:
    """A replay of ``trace()``: its own times, admission limit 1 and a delay; same decisions. It
    names its live run by run id (``names``) and shares its ``pair_id``."""
    run = trace(
        mode="replay",
        cfg=cfg or dataclasses.replace(SMALL, admit=1),
        usable_ms=110,
        commit_ms=111,
        start_ms=140,
        **kw,
    )
    run.manifest.update(replay_of=names, pair_id=pair_id, delay="esmacs_cg:T1:0.5")
    return run


def test_pair_valid(tmp_path):
    live = write_trace(tmp_path / "live", trace())
    rep = write_trace(tmp_path / "rep", replay_of())
    v = validate_pair(live, rep)
    assert (v.outcome, v.reasons) == ("valid", [])


def test_pair_still_valid_after_both_runs_move(tmp_path, monkeypatch):
    write_trace(tmp_path / "a" / "live", trace())
    write_trace(tmp_path / "a" / "rep", replay_of())
    shutil.move(tmp_path / "a", tmp_path / "archive")
    monkeypatch.chdir(tmp_path / "archive")
    v = validate_pair("live", "rep")
    assert (v.outcome, v.reasons) == ("valid", [])


def test_pair_with_other_evidence_is_invalid(tmp_path):
    live = write_trace(tmp_path / "live", trace())
    rep = write_trace(tmp_path / "rep", replay_of(redock_value=-8.9))
    assert validate_run(rep).outcome == "valid"
    v = validate_pair(live, rep)
    assert v.outcome == "invalid"
    assert any("task hashes differ" in r and "T0/d1/r2.0/task" in r for r in v.reasons), v
    assert any("decisions differ" in r for r in v.reasons), v


def test_pair_compares_the_recorded_values_not_the_hashes_files_declare(tmp_path):
    live_run = trace()
    lid = "T0/d1/r2.0/task"
    declared = live_run.results[lid]["output"]["payload_hash"]
    live = write_trace(tmp_path / "live", live_run)
    rep_run = replay_of(redock_value=-8.9)
    rep_run.results[lid]["output"]["payload_hash"] = declared
    _delivered(rep_run, lid, declared)
    v = validate_pair(live, write_trace(tmp_path / "rep", rep_run))
    assert v.outcome == "invalid", v
    assert any(r.startswith("replay: delivered evidence differs") for r in v.reasons), v
    assert any("task hashes differ" in r and lid in r for r in v.reasons), v


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"seed": SMALL.seed + 1}, "targets or seeds differ: seed"),
        ({"targets": ["T0"]}, "targets or seeds differ: targets"),
        ({"outcomes": {"T0": "stopped_lead", "T1": "deadline"}}, "outcomes differ: T1"),
    ],
)
def test_pair_needs_the_same_targets_seeds_and_outcomes(tmp_path, change, reason):
    live = write_trace(tmp_path / "live", trace())
    rep = replay_of()
    rep.manifest.update(change)
    rep_dir = write_trace(tmp_path / "rep", rep)
    assert validate_run(rep_dir).outcome == "valid"
    v = validate_pair(live, rep_dir)
    assert v.outcome == "invalid" and any(reason in r for r in v.reasons), v


def test_pair_configs_may_differ_only_in_the_admission_limit(tmp_path):
    live = write_trace(tmp_path / "live", trace())
    cfg = dataclasses.replace(SMALL, admit=1, budget=100.0)
    v = validate_pair(live, write_trace(tmp_path / "rep", replay_of(cfg)))
    assert v.outcome == "invalid", v
    assert "configs differ apart from the admission limit" in v.reasons, v


@pytest.mark.parametrize(
    "ids, reason",
    [
        ({"names": "fixture-2"}, "replay_of does not name the live run: fixture-2"),
        ({"names": None}, "replay_of does not name the live run: None"),
        ({"pair_id": "p2"}, "pair_id is not the live run's: p2"),
    ],
)
def test_pair_replay_names_its_live_run_by_ids(tmp_path, ids, reason):
    live = write_trace(tmp_path / "live", trace())
    v = validate_pair(live, write_trace(tmp_path / "rep", replay_of(**ids)))
    assert v.outcome == "invalid" and reason in v.reasons, v


def test_pair_carries_each_runs_verdict(tmp_path):
    live = write_trace(tmp_path / "live", mutate(trace(), "run_not_ended"))
    rep = write_trace(tmp_path / "rep", replay_of())
    v = validate_pair(live, rep)
    assert v.outcome == "incomplete" and "live: run has not ended" in v.reasons


def _ended_as(run: Run, target: str, outcome: str, reason: str) -> Run:
    """``run``, whose ``target`` ended ``outcome`` with its ``TargetEnded`` giving ``reason``."""
    (ended,) = events(run, "TargetEnded", target=target)
    ended.update(outcome=outcome, reason=reason)
    run.manifest["outcomes"][target] = outcome
    return run


@pytest.mark.parametrize("live_t1", ["cancelled", "invalid_output"])
def test_pair_cut_by_the_replays_own_deadline_is_incomplete(tmp_path, live_t1):
    """Ruling R2: the replay's own deadline ended T1 before its records ran out, so the pair is
    incomplete, with the reason, never valid or invalid. What the cut replay did not do (the
    live run's dock job; the live run's own outcome) is not compared."""
    from impeccable.metrics import OWN_DEADLINE
    from impeccable.validate import REPLAY_CUT

    live = write_trace(tmp_path / "live", trace(t1=live_t1))
    rep = _ended_as(replay_of(), "T1", "deadline", OWN_DEADLINE)
    v = validate_pair(live, write_trace(tmp_path / "rep", rep))
    assert v.outcome == "incomplete"
    # the cut live dock job leaves the live run's metrics for it unavailable, as on its own
    assert [r for r in v.reasons if not r.startswith("live: ")] == [f"{REPLAY_CUT}: T1"]


def test_pair_leaves_out_a_task_the_live_run_never_finished(tmp_path):
    """Ruling R1: the live run's deadline cut T1's dock (a ``TaskFailed``, no result); its replay
    ran that dock to its end, then ended T1 where the live run ended. The live run has no
    evidence to compare it with, so it is no difference: the pair passes, with each run's own
    verdict (``valid, metric unavailable``: the cut dock and the unreported job have no times)."""
    from impeccable.metrics import LIVE_ENDED

    live = write_trace(tmp_path / "live", trace(t1="cancelled"))
    rep = _ended_as(replay_of(t1="docked"), "T1", "deadline", LIVE_ENDED.format("deadline"))
    rep = write_trace(tmp_path / "rep", rep)
    v = validate_pair(live, rep)
    assert v.outcome == "valid, metric unavailable"
    runs = (("live", live), ("replay", rep))
    assert v.reasons == [f"{name}: {r}" for name, d in runs for r in validate_run(d).reasons]


def test_pair_still_compares_a_task_the_live_run_never_committed(tmp_path):
    """A task only the replay has, which the live run never committed (so it has no failure for
    it), is still a difference, as its decisions are."""
    from impeccable.metrics import LIVE_ENDED
    from impeccable.validate import SAME_DECISIONS, SAME_TASKS

    live = write_trace(tmp_path / "live", trace())
    rep = _ended_as(replay_of(t1="docked"), "T1", "deadline", LIVE_ENDED.format("deadline"))
    v = validate_pair(live, write_trace(tmp_path / "rep", rep))
    assert v.outcome == "invalid", v
    assert f"{SAME_TASKS}: T1/d1/r1.0/task not in the live run" in v.reasons, v
    assert f"{SAME_DECISIONS}: T1/d1/r1.0 not in the live run" in v.reasons, v

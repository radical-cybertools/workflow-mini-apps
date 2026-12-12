"""The agentic-impeccable example (``examples/agentic-impeccable/``) with Flowgentic: the model
transports of its three modes (fixture, live, replay), the validating transport around each, the
fleets' listener and the fleet builders; then whole runs of the mini-app with the fixture planner
(``miniapp_impeccable.py run``), checked by the validator; last, the live planner against a fake
model server (``impeccable_fake_openai``), the reference data's MCP lookup, and the probe.

Flowgentic is installed separately, so this module imports nothing from it at the top: the tests
that need it are marked ``needs_flowgentic`` and import ``impeccable.transports``,
``impeccable.run`` or ``miniapp_impeccable`` inside, and CI's plain job collects the module
without Flowgentic.
"""

import asyncio
import csv
import importlib.util
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.canon import digest  # noqa: E402
from impeccable.chem import ml1_batch  # noqa: E402
from impeccable.config import load, target_seed  # noqa: E402
from impeccable.prompts import executor_observation  # noqa: E402
from impeccable.state import JobState, TargetState  # noqa: E402
from impeccable_fake_openai import COST, MODEL, PROVIDER, ROOT, VLLM, FakeOpenAI  # noqa: E402

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)


def _installed(*modules: str) -> bool:
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except ModuleNotFoundError:
        return False


needs_flowgentic = pytest.mark.skipif(
    not _installed("flowgentic.fleet", "flowgentic.loop", "jsonschema", "radical.asyncflow"),
    reason="needs Flowgentic (installed separately)",
)


# ---- messages and tools as the loop sends them

SYS = {"role": "system", "content": "You coordinate a funnel."}


def obs_msg(agent, evidence=(), obs="sha256:0"):
    """An observation whose last line is the marker, as ``trim`` builds it."""
    marker = f"[[impeccable agent={agent} evidence={','.join(evidence)} obs={obs}]]"
    return {"role": "user", "content": f"Observation of {agent}.\n{marker}"}


def _tool(name, props=None, required=()):
    params = {"type": "object", "properties": props or {}, "required": list(required)}
    return {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": params},
    }


CID = {"type": "string"}
COORD_TOOLS = [
    _tool("screen"),
    _tool(
        "send",
        {"agent_id": {"type": "string", "enum": ["dock", "cg", "fg"]}, "message": CID},
        ["agent_id", "message"],
    ),
    _tool("stop", {"lead": CID}, ["lead"]),
]
EXEC_TOOLS = [
    _tool(
        "dock",
        {"compound": CID, "exhaustiveness": {"type": "integer", "enum": [1, 4]}},
        ["compound", "exhaustiveness"],
    ),
    _tool("esmacs_cg", {"compound": CID}, ["compound"]),
    _tool("ddmd_round", {"compound": CID}, ["compound"]),
    _tool("esmacs_fg", {"compound": CID}, ["compound"]),
    _tool("compound_info", {"compound": CID}, ["compound"]),
    _tool("report", {"compounds": {"type": "array", "items": CID}}, ["compounds"]),
]


class Recorder:
    """An ``emit`` that keeps the events: ``(name, fields)``."""

    def __init__(self):
        self.events = []

    def __call__(self, name, **fields):
        self.events.append((name, fields))

    def named(self, name):
        return [f for n, f in self.events if n == name]


# ---- funnel states


def fresh_target(t=0):
    return TargetState(t, target_seed(SMALL, t), SMALL)


def target_after_screen(t=0):
    s = fresh_target(t)
    top = ml1_batch(s.seed, 0, SMALL)
    s.apply_screen(top, evidence=(f"T{t}/d0/ml1", digest({"top": [[c, e] for c, e in top]})))
    s.next_batch = 1
    s.decisions = 1
    return s


def by_ml1(s):
    return sorted(s.screened, key=lambda c: (s.screened[c], c))


def target_with_docks():
    """After a screen and one dock job: 20 docked, the best seven at or below -8.5."""
    s = target_after_screen()
    for i, cid in enumerate(by_ml1(s)[:20]):
        s.docked[cid] = round(-9.4 + 0.1 * i, 6) if i < 7 else round(-8.0 + 0.1 * i, 6)
    return s


CG_SETS = [[-9.5, -9.3], [-9.3, -9.1], [-9.0, -8.9], [-8.9, -8.7], [-8.7, -8.5]]


def target_with_cg():
    """Docked compounds and S3-CG sets: means -9.4, -9.2, -8.95, -8.8, -8.6, so two at or below
    -9.0."""
    s = target_with_docks()
    ranked = sorted(s.docked, key=lambda c: (s.docked[c], c))
    for cid, sets in zip(ranked, CG_SETS):
        s.cg[cid] = list(sets)
    return s


def target_with_lead():
    s = target_with_cg()
    ranked = sorted(s.cg, key=lambda c: (sum(s.cg[c]), c))
    s.fg[ranked[0]] = [-10.4, -10.3, -10.35]  # a confirmed lead
    s.fg[ranked[1]] = [-9.9]
    return s, ranked[0]


def job_of(stage, compounds, target=None, job_id="T0/d3"):
    s = target or target_with_docks()
    for cid in compounds:
        s.screened.setdefault(cid, -9.0)
    return JobState(job_id, s, stage, list(compounds))


def lookup_of(*states):
    """The ``lookup`` the driver gives: agent id to its state."""
    table = {}
    for st in states:
        table[f"T{st.t}" if isinstance(st, TargetState) else st.job_id] = st
    return table.__getitem__


def ask(transport, agent, tools=None):
    """One call of ``transport`` with the agent's observation, as the loop makes it."""
    return asyncio.run(transport.complete([SYS, obs_msg(agent)], tools))


def calls_of(reply):
    return [(c.name, c.args) for c in reply.tool_calls]


# ---- the fixture: the coordinator's rule


@needs_flowgentic
def test_fixture_coordinator_rule():
    from impeccable.transports import FixtureTransport

    t = FixtureTransport("coordinator", lookup=lookup_of(target_after_screen()), cfg=SMALL)
    r = asyncio.run(t.complete([SYS, obs_msg("T0")]))
    assert [c.name for c in r.tool_calls] == ["send"] and r.tool_calls[0].args["agent_id"] == "dock"


@needs_flowgentic
def test_fixture_coordinator_walks_the_funnel():
    """Confirmed lead -> stop; S3-CG <= -9.0 not in fg -> fg, best 2; docked <= -8.5 not in cg ->
    cg, best 5; screened, undocked -> dock, best 20 by ML1; else screen."""
    from impeccable.transports import FixtureTransport

    def decide(state):
        reply = ask(FixtureTransport("coordinator", lookup_of(state), SMALL), "T0")
        assert len(reply.tool_calls) == 1
        return calls_of(reply)[0]

    assert decide(fresh_target()) == ("screen", {})

    s = target_after_screen()
    assert decide(s) == ("send", {"agent_id": "dock", "message": ",".join(by_ml1(s)[:20])})

    s = target_with_docks()
    best = sorted(s.docked, key=lambda c: (s.docked[c], c))[:5]
    assert decide(s) == ("send", {"agent_id": "cg", "message": ",".join(best)})

    s = target_with_cg()
    ranked = sorted(s.cg, key=lambda c: (sum(s.cg[c]) / 2, c))
    assert decide(s) == ("send", {"agent_id": "fg", "message": ",".join(ranked[:2])})
    s.fg[ranked[0]] = [-9.6]  # in fg, not confirmed: the next S3-CG compound goes alone
    assert decide(s) == ("send", {"agent_id": "fg", "message": ranked[1]})

    s, lead = target_with_lead()
    assert decide(s) == ("stop", {"lead": lead})


def coordinate(state):
    """The fixture coordinator's calls for the target's state."""
    from impeccable.transports import FixtureTransport

    return calls_of(ask(FixtureTransport("coordinator", lookup_of(state), SMALL), "T0"))


@needs_flowgentic
def test_fixture_coordinator_cg_threshold_below_the_send_cap():
    """Fewer docked compounds at or below -8.5 than the send cap (5): only they go, -8.5 itself
    included and -8.49 left out."""
    s = target_after_screen()
    a, b, c, d = by_ml1(s)[:4]
    s.docked.update({a: -9.0, b: -8.5, c: -8.49, d: -7.0})
    assert coordinate(s) == [("send", {"agent_id": "cg", "message": f"{a},{b}"})]


@needs_flowgentic
def test_fixture_coordinator_stops_on_the_best_confirmed_lead():
    """stop names the best confirmed lead, not a better S3-FG mean that is not confirmed."""
    s, lead = target_with_lead()  # the lead: mean -10.35, SE within 0.25
    better = next(c for c in s.cg if c not in s.fg)
    s.fg[better] = [-11.0]  # one set: SE 0.3, not confirmed
    assert s.best("FG", 1) == [better] and not s.lead_confirmed(better)
    assert coordinate(s) == [("stop", {"lead": lead})]


def target_without_a_rule():
    """Only send to cg is allowed, and no docked compound is at or below -8.5."""
    s = target_with_docks()
    for cid in s.screened:
        s.docked.setdefault(cid, -7.0)  # every screened compound docked
    for cid in s.docked:
        s.docked[cid] = max(s.docked[cid], -8.0)  # none <= -8.5
    s.budget_left = 0.6  # a cg set (0.5) fits, a screen (1.0) does not
    assert s.allowed() == {"send"} and s.send_stages() == ["cg"]
    return s


@needs_flowgentic
def test_fixture_coordinator_without_a_rule_gives_no_call():
    """Nothing the rule chain names is allowed, though something is: no tool call, which the
    validating transport refuses (no fallback action)."""
    from impeccable.transports import FixtureTransport

    s = target_without_a_rule()
    reply = ask(FixtureTransport("coordinator", lookup_of(s), SMALL), "T0")
    assert reply.tool_calls == () and "no rule" in reply.content


@needs_flowgentic
def test_fixture_without_a_rule_fails_with_its_reason():
    """The fixture's reason, not just "no tool call", reaches each DecisionRejected and
    InvalidOutput."""
    from impeccable.transports import InvalidOutput, fixture_fleet

    emit = Recorder()
    fleet = fixture_fleet("coordinator", lookup_of(target_without_a_rule()), SMALL, emit)
    with pytest.raises(InvalidOutput) as caught:
        invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    why = (
        "fixture: no rule applies: T0 allows send (to cg), and no compound passes the "
        "fixture's thresholds"
    )
    assert caught.value.reasons == [why] * SMALL.max_attempts
    rejected = emit.named("DecisionRejected")
    assert [f["reason"] for f in rejected] == [f"invalid reply: {why}"] * SMALL.max_attempts


@needs_flowgentic
def test_fixture_call_ids_are_deterministic():
    from impeccable.transports import FixtureTransport

    job = job_of("dock", ["c090001", "c090002"])
    t = FixtureTransport("executor", lookup_of(target_after_screen(), job), SMALL)
    first = ask(t, "T0/d3")
    assert [c.id for c in first.tool_calls] == ["call_T0/d3_1_0", "call_T0/d3_1_1"]
    assert [c.id for c in ask(t, "T0/d3").tool_calls] == ["call_T0/d3_2_0", "call_T0/d3_2_1"]
    coordinator = FixtureTransport("coordinator", lookup_of(target_after_screen()), SMALL)
    assert [c.id for c in ask(coordinator, "T0").tool_calls] == ["call_T0_0_0"]


# ---- the warm-up


def warmup_msg(level):
    """A warm-up call's observation, as the driver sends it."""
    from impeccable.prompts import warmup_observation

    return {"role": "user", "content": warmup_observation(level)}


@needs_flowgentic
def test_warmup_changes_nothing_in_a_fixture_fleet():
    """The fixture answers a warm-up with the level's fixed call: no lookup (the table has no
    ``warmup``), no reply counter (the agents' call ids are those of a run without it). Its
    ModelCall says actor warmup, with no target."""
    from impeccable.transports import fixture_fleet

    emit = Recorder()
    job = job_of("dock", ["c090001", "c090002"])
    fleet = fixture_fleet("executor", lookup_of(target_after_screen(), job), SMALL, emit)
    for _ in range(2):
        warm = invoke(fleet, "warmup", [SYS, warmup_msg("executor")], EXEC_TOOLS)
        assert calls_of(warm) == [("report", {"compounds": []})]
        assert [c.id for c in warm.tool_calls] == ["call_warmup_0_0"]
    reply = invoke(fleet, "T0/d3", [SYS, obs_msg("T0/d3")], EXEC_TOOLS, "dock:1")
    assert [c.id for c in reply.tool_calls] == ["call_T0/d3_1_0", "call_T0/d3_1_1"]
    assert [f["actor"] for f in emit.named("ModelCall")] == ["warmup", "warmup", "fixture"]
    warm_call = emit.named("ModelCall")[0]
    assert warm_call["agent"] == "warmup" and warm_call["target"] == ""
    assert fleet.listener.reply_of("warmup", "call_warmup_0_0") is None  # nothing to commit

    fleet = fixture_fleet("coordinator", lookup_of(target_after_screen()), SMALL, Recorder())
    warm = invoke(fleet, "warmup", [SYS, warmup_msg("coordinator")], COORD_TOOLS)
    assert calls_of(warm) == [("screen", {})]
    reply = invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    assert [c.id for c in reply.tool_calls] == ["call_T0_0_0"]


@needs_flowgentic
def test_warmup_consumes_no_replay_record():
    """A replay fleet answers a warm-up without reading the log: the first real decision of each
    agent is still the live run's first."""
    from impeccable.transports import replay_fleet

    emit = Recorder()
    fleet = replay_fleet("coordinator", DECISIONS, SMALL, emit)
    warm = invoke(fleet, "warmup", [SYS, warmup_msg("coordinator")], COORD_TOOLS)
    assert calls_of(warm) == [("screen", {})]
    first = invoke(fleet, "T0", [SYS, obs_msg("T0", obs=H0)], COORD_TOOLS)
    assert calls_of(first) == [("screen", {})] and first.tool_calls[0].id == "call_T0_0_0"
    second = invoke(fleet, "T0", [SYS, obs_msg("T0", ["T0/d0/ml1"], H1)], COORD_TOOLS)
    assert calls_of(second) == [("send", {"agent_id": "dock", "message": "c1,c2"})]
    assert [f["actor"] for f in emit.named("ModelCall")] == ["warmup", "replay", "replay"]

    fleet = replay_fleet("executor", DECISIONS, SMALL, Recorder())
    warm = invoke(fleet, "warmup", [SYS, warmup_msg("executor")], EXEC_TOOLS)
    assert calls_of(warm) == [("report", {"compounds": []})]
    first = invoke(fleet, "T0/d1", [SYS, obs_msg("T0/d1", obs=H0)], EXEC_TOOLS, "dock:1")
    assert [c.id for c in first.tool_calls] == ["call_T0/d1_1_0", "call_T0/d1_1_1"]


# ---- the fixture: the executor's rules


def ex(job):
    from impeccable.transports import FixtureTransport

    return calls_of(ask(FixtureTransport("executor", lookup_of(job), SMALL), job.job_id))


@needs_flowgentic
def test_fixture_executor_docks_then_redocks_a_borderline_compound():
    """First docks at exhaustiveness 1, one call per compound; then a re-dock at 4 only for a
    compound whose S1 estimate is within 0.5 of -8.5 (strictly); then report."""
    job = job_of("dock", ["c090001", "c090002", "c090003"])
    assert ex(job) == [
        ("dock", {"compound": "c090001", "exhaustiveness": 1}),
        ("dock", {"compound": "c090002", "exhaustiveness": 1}),
        ("dock", {"compound": "c090003", "exhaustiveness": 1}),
    ]
    job.apply("dock", "c090001", {"estimate": -8.3})  # borderline
    job.apply("dock", "c090002", {"estimate": -9.0})  # 0.5 away: not borderline
    job.apply("dock", "c090003", {"estimate": -7.0})
    assert ex(job) == [("dock", {"compound": "c090001", "exhaustiveness": 4})]
    job.apply("dock", "c090001", {"estimate": -8.6})  # the re-dock cap (1) is reached
    assert ex(job) == [("report", {"compounds": ["c090001", "c090002", "c090003"]})]


@needs_flowgentic
def test_fixture_executor_refines_cg_on_the_se_its_observation_shows():
    """S3-CG refines while the SE over this job's sets, the one the observation shows, is above
    0.35: two earlier sets that agree do not stop a job whose own single set has SE 0.7."""
    s = target_with_docks()
    cid = sorted(s.docked, key=lambda c: (s.docked[c], c))[0]
    s.cg[cid] = [-9.40, -9.41]  # the target's own SE would be 0.005
    job = job_of("cg", [cid], target=s)
    assert ex(job) == [("esmacs_cg", {"compound": cid})]  # no set in this job yet
    job.apply("esmacs_cg", cid, {"estimate": -9.2})
    text = executor_observation(job)[0]
    assert "(se 0.700, sets 1 in this job, 2 before)" in text
    assert ex(job) == [("esmacs_cg", {"compound": cid})]
    job.apply("esmacs_cg", cid, {"estimate": -8.2})  # SE 0.5, but 4 sets in all: the cap
    assert ex(job) == [("report", {"compounds": [cid]})]


@needs_flowgentic
def test_fixture_executor_cg_stops_when_the_se_is_small():
    job = job_of("cg", ["c090001"])
    job.target.docked["c090001"] = -9.0
    job.apply("esmacs_cg", "c090001", {"estimate": -9.2})
    job.apply("esmacs_cg", "c090001", {"estimate": -9.3})  # SE 0.05 <= 0.35
    assert ex(job) == [("report", {"compounds": ["c090001"]})]


@needs_flowgentic
def test_fixture_executor_runs_s2_then_s3_fg():
    """S2 rounds while the last pose_shift is above 0.1 (a first round when there is none);
    then S3-FG sets while this job's SE is above 0.25; then report."""
    s = target_with_cg()
    a, b = sorted(s.cg, key=lambda c: (sum(s.cg[c]), c))[:2]
    job = job_of("fg", [a, b], target=s)
    assert ex(job) == [("ddmd_round", {"compound": a}), ("ddmd_round", {"compound": b})]
    job.apply("ddmd_round", a, {"pose_shift": 0.3})
    job.apply("ddmd_round", b, {"pose_shift": 0.05})
    assert ex(job) == [("ddmd_round", {"compound": a}), ("esmacs_fg", {"compound": b})]
    job.apply("ddmd_round", a, {"pose_shift": 0.08})
    job.apply("esmacs_fg", b, {"estimate": -10.1})  # one set: SE 0.3 > 0.25
    assert ex(job) == [("esmacs_fg", {"compound": a}), ("esmacs_fg", {"compound": b})]
    job.apply("esmacs_fg", a, {"estimate": -9.5})
    job.apply("esmacs_fg", b, {"estimate": -10.2})  # SE 0.05
    assert ex(job) == [("esmacs_fg", {"compound": a})]
    job.apply("esmacs_fg", a, {"estimate": -9.52})
    assert ex(job) == [("report", {"compounds": [a, b]})]


@needs_flowgentic
def test_fixture_executor_s2_cap_moves_on_to_s3_fg():
    s = target_with_cg()
    a = sorted(s.cg, key=lambda c: (sum(s.cg[c]), c))[0]
    s.rounds[a] = [0.5, 0.4, 0.3, 0.2]  # the S2 cap (4), pose still above 0.1
    job = job_of("fg", [a], target=s)
    assert ex(job) == [("esmacs_fg", {"compound": a})]


@needs_flowgentic
def test_fixture_executor_without_budget_reports():
    job = job_of("cg", ["c090001"])
    job.target.docked["c090001"] = -9.0
    job.target.budget_left = 0.1  # below a set's cost
    assert ex(job) == [("report", {"compounds": ["c090001"]})]


def admit(job, calls):
    """Admit a reply's calls in order, as the driver does: check (``Refused`` if refused),
    charge, commit."""
    for tool, args in calls:
        extra = {k: v for k, v in args.items() if k != "compound"}
        job.check_tool(tool, args["compound"], **extra)
        job.target.charge(job._cost(tool, **extra))
        job.commit(tool, args["compound"], extra)


@needs_flowgentic
def test_fixture_executor_keeps_a_running_cost_within_a_reply():
    """Near the budget's edge a reply holds only the calls the budget left covers, in the job's
    order, skipping one it cannot cover; admission then takes every call of it."""
    job = job_of("dock", ["c090001", "c090002", "c090003"])
    job.apply("dock", "c090002", {"estimate": -8.3})  # borderline: a re-dock (0.2) is due
    job.target.budget_left = 0.22  # a first dock is 0.05
    calls = ex(job)
    assert calls == [
        ("dock", {"compound": "c090001", "exhaustiveness": 1}),
        ("dock", {"compound": "c090003", "exhaustiveness": 1}),
    ]
    admit(job, calls)
    assert job.target.budget_left == pytest.approx(0.12)

    s = target_with_docks()
    ranked = sorted(s.docked, key=lambda c: (s.docked[c], c))[:3]
    job = job_of("cg", ranked, target=s)
    s.budget_left = 1.2  # two sets (0.5 each), not three
    calls = ex(job)
    assert calls == [("esmacs_cg", {"compound": c}) for c in ranked[:2]]
    admit(job, calls)


# ---- replay

H0 = "sha256:" + "a" * 64
H1 = "sha256:" + "b" * 64


def rec(did, tool, args, evidence=(), obs=H0, key=None):
    """A decision record as the driver writes it (``decisions.RECORD_KEYS``)."""
    parts = did.split("/")
    if len(parts) == 2:
        target, level, agent, reply, index = parts[0], "coordinator", parts[0], int(parts[1][1:]), 0
    else:
        r, i = parts[2][1:].split(".")
        target, level, agent, reply, index = (
            parts[0],
            "executor",
            "/".join(parts[:2]),
            int(r),
            int(i),
        )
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
        "obs_hash": obs,
        "key": key or f"loop/{agent}/{did}",
        "attempt": 1,
        "t_mono_ns": 0,
        "t_wall": 0.0,
        "clock_domain": "h/b",
    }


# In commit order. T0/d1's first model reply committed nothing (all its calls refused), and
# its next reply committed two of three calls: the log numbers them r1.0 and r1.1; r1.1 was
# admitted before r1.0.
DECISIONS = [
    rec("T0/d0", "screen", {}, obs=H0),
    rec("T1/d0", "screen", {}, obs=H1),
    rec("T0/d1", "send", {"agent_id": "dock", "message": "c1,c2"}, ["T0/d0/ml1"], obs=H1),
    rec("T0/d1/r1.1", "dock", {"compound": "c2", "exhaustiveness": 1}, obs=H0, key="k-2-c"),
    rec("T0/d1/r1.0", "dock", {"compound": "c1", "exhaustiveness": 1}, obs=H0, key="k-2-a"),
    rec("T0/d1/r2.0", "dock", {"compound": "c1", "exhaustiveness": 4}, ["T0/d1/r1.0/task"], H1),
    rec("T0/d1/r3.0", "report", {"compounds": ["c1", "c2"]}, ["T0/d1/r2.0/task"], H0),
]


@needs_flowgentic
def test_replay_returns_committing_replies_and_checks_hash():
    from impeccable.transports import ReplayMismatch, ReplayTransport

    t = ReplayTransport("coordinator", DECISIONS)
    reply = asyncio.run(t.complete([SYS, obs_msg("T0", obs=DECISIONS[0]["obs_hash"])]))
    assert reply.tool_calls[0].name == "screen"
    with pytest.raises(ReplayMismatch, match="obs"):
        asyncio.run(t.complete([SYS, obs_msg("T0", obs="sha256:00")]))
    # a mismatch consumes nothing: the right observation gets the next decision
    second = asyncio.run(t.complete([SYS, obs_msg("T0", ["T0/d0/ml1"], H1)]))
    assert calls_of(second) == [("send", {"agent_id": "dock", "message": "c1,c2"})]
    assert [c.id for c in second.tool_calls] == ["call_T0_1_0"]


@needs_flowgentic
def test_replay_keys_executors_by_committed_ordinals():
    """Per job (the marker's agent), the committing replies in reply order, each with only its
    committed calls in index order, under ids built from the logical ordinals. Other agents'
    records and the other level's are not this transport's."""
    from impeccable.transports import ReplayMismatch, ReplayTransport

    t = ReplayTransport("executor", DECISIONS)
    first = asyncio.run(t.complete([SYS, obs_msg("T0/d1", obs=H0)], EXEC_TOOLS))
    assert calls_of(first) == [
        ("dock", {"compound": "c1", "exhaustiveness": 1}),
        ("dock", {"compound": "c2", "exhaustiveness": 1}),
    ]
    assert [c.id for c in first.tool_calls] == ["call_T0/d1_1_0", "call_T0/d1_1_1"]
    second = asyncio.run(t.complete([SYS, obs_msg("T0/d1", ["T0/d1/r1.0/task"], H1)]))
    assert calls_of(second) == [("dock", {"compound": "c1", "exhaustiveness": 4})]
    assert [c.id for c in second.tool_calls] == ["call_T0/d1_2_0"]
    third = asyncio.run(t.complete([SYS, obs_msg("T0/d1", ["T0/d1/r2.0/task"], H0)]))
    assert calls_of(third) == [("report", {"compounds": ["c1", "c2"]})]
    with pytest.raises(ReplayMismatch, match="no record left"):
        asyncio.run(t.complete([SYS, obs_msg("T0/d1", ["T0/d1/r2.0/task"], H0)]))
    with pytest.raises(ReplayMismatch, match="no record left"):
        asyncio.run(t.complete([SYS, obs_msg("T0")]))  # a coordinator: not this level's


@needs_flowgentic
def test_replay_mismatch_on_evidence():
    from impeccable.transports import ReplayMismatch, ReplayTransport

    t = ReplayTransport("coordinator", DECISIONS)
    asyncio.run(t.complete([SYS, obs_msg("T0", obs=H0)]))
    with pytest.raises(ReplayMismatch, match="evidence") as caught:
        asyncio.run(t.complete([SYS, obs_msg("T0", ["T0/d9/ml1"], H1)]))
    assert caught.value.agent == "T0"


@needs_flowgentic
def test_replay_reads_the_latest_observation():
    """The validating transport's re-ask follows the observation: replay (and the fixture) read
    the latest message that carries a marker."""
    from impeccable.transports import ReplayTransport

    t = ReplayTransport("coordinator", DECISIONS)
    reask = {"role": "user", "content": "Your reply was not accepted: no tool call."}
    reply = asyncio.run(t.complete([SYS, obs_msg("T1", obs=H1), reask]))
    assert reply.tool_calls[0].name == "screen"


# ---- the validating transport


class Scripted:
    """A transport that answers with the replies it was given, in order, and keeps what it was
    asked."""

    model = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.asked = []

    async def complete(self, messages, tools=None, **kwargs):
        self.asked.append(list(messages))
        return self.replies.pop(0)


def reply_of(*calls, content="", usage=None, model="scripted", raw=None):
    from flowgentic.fleet import Reply, ToolCall

    tcs = tuple(ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(calls))
    return Reply(content=content, tool_calls=tcs, usage=usage, model=model, raw=raw)


def planner(level, inner, emit, actor="live"):
    from impeccable.transports import PlannerFleet

    return PlannerFleet(level, [inner], SMALL, emit, actor=actor)


def invoke(fleet, agent, messages, tools, run_id=None):
    """One model call through the fleet, as the loop makes it for the agent (Flowgentic's id
    ``run_id``, the agent's own by default); then the replicas' clients are closed."""

    async def go():
        try:
            return await fleet.ainvoke(run_id or agent, messages, tools=tools)
        finally:
            for t in fleet.transports:
                await t.aclose()

    return asyncio.run(go())


@needs_flowgentic
def test_validating_transport_asks_again_with_the_reason():
    """A reply with no tool call goes back with the reason; the attempt emits ModelCall and
    DecisionRejected; the accepted reply's ModelCall follows (the fleet's listener)."""
    inner = Scripted(reply_of(content="I think we should dock."), reply_of(("screen", {})))
    emit = Recorder()
    fleet = planner("coordinator", inner, emit)
    reply = invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    assert calls_of(reply) == [("screen", {})]
    assert len(inner.asked) == 2
    reask = inner.asked[1][-1]
    assert reask["role"] == "user" and "no tool call" in reask["content"]
    assert inner.asked[1][:-1] == [SYS, obs_msg("T0")]
    assert [n for n, _ in emit.events] == ["ModelCall", "DecisionRejected", "ModelCall"]
    first, rejected, accepted = (f for _, f in emit.events)
    assert first["attempt"] == 1 and accepted["attempt"] == 2
    assert rejected["attempt"] == 1 and "no tool call" in rejected["reason"]
    assert {f["agent"] for _, f in emit.events} == {"T0"}
    assert {f["level"] for _, f in emit.events} == {"coordinator"}


@needs_flowgentic
def test_validating_transport_fails_after_max_attempts():
    from impeccable.transports import InvalidOutput

    inner = Scripted(*(reply_of(content="text") for _ in range(5)))
    emit = Recorder()
    fleet = planner("coordinator", inner, emit)
    with pytest.raises(InvalidOutput) as caught:
        invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    assert len(inner.asked) == SMALL.max_attempts == 2
    assert caught.value.agent == "T0" and len(caught.value.reasons) == 2
    assert [n for n, _ in emit.events] == ["ModelCall", "DecisionRejected"] * 2
    assert [f["attempt"] for f in emit.named("DecisionRejected")] == [1, 2]


@needs_flowgentic
def test_validating_transport_one_call_for_the_coordinator():
    two = reply_of(("screen", {}), ("stop", {"lead": "c1"}))
    emit = Recorder()
    fleet = planner("coordinator", Scripted(two, reply_of(("screen", {}))), emit)
    assert calls_of(invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)) == [("screen", {})]
    assert "exactly one tool call" in emit.named("DecisionRejected")[0]["reason"]

    docks = reply_of(
        ("dock", {"compound": "c1", "exhaustiveness": 1}),
        ("dock", {"compound": "c2", "exhaustiveness": 1}),
    )
    emit = Recorder()
    fleet = planner("executor", Scripted(docks), emit)
    assert len(invoke(fleet, "T0/d1", [SYS, obs_msg("T0/d1")], EXEC_TOOLS).tool_calls) == 2
    assert emit.named("DecisionRejected") == []


@needs_flowgentic
@pytest.mark.parametrize(
    "bad, said",
    [
        (lambda: reply_of(("dance", {})), "unknown tool dance; the tools are screen, send, stop"),
        (
            lambda: reply_of(("send", {"agent_id": "md", "message": "c1"})),
            "the arguments of send do not fit its schema: "
            "agent_id: 'md' is not one of ['dock', 'cg', 'fg']",
        ),
        (
            lambda: reply_of(("send", {"agent_id": "dock"})),
            "the arguments of send do not fit its schema: 'message' is a required property",
        ),
        (
            lambda: reply_of(("stop", {"lead": 7})),
            "the arguments of stop do not fit its schema: lead: 7 is not of type 'string'",
        ),
        (lambda: invalid_json_reply(), "the arguments of send do not parse (not valid JSON"),
    ],
)
def test_validating_transport_refuses_unknown_tools_and_bad_arguments(bad, said):
    emit = Recorder()
    fleet = planner("coordinator", Scripted(bad(), reply_of(("screen", {}))), emit)
    assert calls_of(invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)) == [("screen", {})]
    (rejected,) = emit.named("DecisionRejected")
    assert said in rejected["reason"]


def invalid_json_reply():
    from flowgentic.fleet import InvalidToolCall, Reply

    bad = InvalidToolCall("c0", "send", '{"agent_id": "dock",', "not valid JSON: cut short")
    return Reply(invalid_tool_calls=(bad,))


# ---- the fleets' listener


@needs_flowgentic
def test_listener_emits_model_call_with_usage_and_cached_tokens():
    from flowgentic.fleet import Usage

    usage = Usage(prompt_tokens=120, completion_tokens=9, cached_tokens=96)
    first = reply_of(("screen", {}), usage=usage, model="qwen-test", raw={"provider": "DeepInfra"})
    second = reply_of(("screen", {}), usage=Usage(prompt_tokens=80, completion_tokens=7))
    emit = Recorder()
    fleet = planner("coordinator", Scripted(first, second), emit, actor="live")
    invoke(fleet, "T0", [SYS, obs_msg("T0", ["T0/d0/ml1"], H0)], COORD_TOOLS)
    invoke(fleet, "T0", [SYS, obs_msg("T0", ["T0/d1/report"], H1)], COORD_TOOLS)
    a, b = emit.named("ModelCall")
    assert a["model"] == "qwen-test" and a["provider"] == "DeepInfra" and a["actor"] == "live"
    assert (a["prompt_tokens"], a["completion_tokens"], a["cached_tokens"]) == (120, 9, 96)
    assert (b["prompt_tokens"], b["completion_tokens"], b["cached_tokens"]) == (80, 7, None)
    assert a["target"] == "T0" and a["level"] == "coordinator" and a["agent"] == "T0"
    assert a["evidence_ids"] == ["T0/d0/ml1"] and b["evidence_ids"] == ["T0/d1/report"]
    for f in (a, b):
        assert f["attempt"] == 1
        assert isinstance(f["wait_s"], float) and f["wait_s"] >= 0
        assert isinstance(f["service_s"], float) and f["service_s"] >= 0


@needs_flowgentic
def test_listener_records_each_replys_tool_call_order():
    """For the commit order: by Flowgentic's agent id and call id, the reply (its logical agent,
    observation, number) and the call's place in it."""
    docks = reply_of(
        ("dock", {"compound": "c1", "exhaustiveness": 1}),
        ("compound_info", {"compound": "c2"}),
        ("dock", {"compound": "c2", "exhaustiveness": 1}),
    )
    again = reply_of(("report", {"compounds": ["c1", "c2"]}))
    fleet = planner("executor", Scripted(docks, again), Recorder())
    invoke(fleet, "T0/d1", [SYS, obs_msg("T0/d1", ["T0/d0/x"], H0)], EXEC_TOOLS, "dock:ab12")
    rc, place = fleet.listener.reply_of("dock:ab12", "c2")
    assert place == 2
    assert rc.agent == "T0/d1" and rc.agent_id == "dock:ab12" and rc.seq == 1
    assert rc.evidence_ids == ("T0/d0/x",) and rc.obs_hash == H0 and rc.attempt == 1
    assert rc.calls == (("c0", "dock"), ("c1", "compound_info"), ("c2", "dock"))
    invoke(
        fleet, "T0/d1", [SYS, obs_msg("T0/d1", ["T0/d1/r1.0/task"], H1)], EXEC_TOOLS, "dock:ab12"
    )
    rc, place = fleet.listener.reply_of("dock:ab12", "c0")  # a call id the server used again
    assert (rc.seq, place, rc.calls) == (2, 0, (("c0", "report"),))
    assert fleet.listener.reply_of("dock:ab12", "c9") is None
    assert fleet.listener.reply_of("other", "c0") is None


@needs_flowgentic
def test_listener_never_raises():
    def broken(name, **fields):
        raise RuntimeError("telemetry is down")

    fleet = planner("coordinator", Scripted(reply_of(("screen", {}))), broken)
    assert calls_of(invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)) == [("screen", {})]
    assert fleet.listener.errors == 1
    assert fleet.listener.reply_of("T0", "c0")[1] == 0  # the order is recorded all the same


@needs_flowgentic
def test_listener_actor_from_the_calls_meta():
    """A call made with ``meta={"actor": ...}``, as a warm-up call, is recorded as that actor."""
    emit = Recorder()
    fleet = planner("coordinator", Scripted(reply_of(("screen", {}))), emit, actor="fixture")
    messages = [SYS, obs_msg("T0")]
    asyncio.run(fleet.ainvoke("T0", messages, tools=COORD_TOOLS, meta={"actor": "warmup"}))
    assert emit.named("ModelCall")[0]["actor"] == "warmup"


@needs_flowgentic
def test_listener_marks_every_warmup_attempt():
    """A warm-up is validated and asked again as any call; each of its attempts, rejected or
    accepted, is recorded as actor warmup whatever the fleet's actor."""
    emit = Recorder()
    inner = Scripted(reply_of(content="Hello."), reply_of(("screen", {})))
    fleet = planner("coordinator", inner, emit, actor="live")
    reply = invoke(fleet, "warmup", [SYS, warmup_msg("coordinator")], COORD_TOOLS)
    assert calls_of(reply) == [("screen", {})] and len(inner.asked) == 2
    assert [n for n, _ in emit.events] == ["ModelCall", "DecisionRejected", "ModelCall"]
    assert {f["actor"] for _, f in emit.events} == {"warmup"}
    assert {f["target"] for _, f in emit.events} == {""}


@needs_flowgentic
def test_listener_keeps_each_attempts_raw_reply():
    """For the run's ``model/replies.jsonl``: every attempt's reply, rejected or accepted, with
    its content, tool calls and their arguments, and usage; ``drain_replies`` hands them over
    once."""
    from flowgentic.fleet import Usage

    first = reply_of(("stop", {"lead": 7}), content="Stop now.")
    usage = Usage(prompt_tokens=80, completion_tokens=7, cached_tokens=64)
    second = reply_of(("screen", {}), usage=usage, model="qwen-test")
    fleet = planner("coordinator", Scripted(first, second), Recorder(), actor="live")
    invoke(fleet, "T0", [SYS, obs_msg("T0", ["T0/d0/ml1"], H0)], COORD_TOOLS)
    rejected, accepted = fleet.listener.drain_replies()
    assert fleet.listener.drain_replies() == []
    who = {"target": "T0", "level": "coordinator", "agent": "T0", "evidence_ids": ["T0/d0/ml1"]}
    assert rejected == {
        **who,
        "actor": "live",
        "attempt": 1,
        "accepted": False,
        "reason": "the arguments of stop do not fit its schema: lead: 7 is not of type 'string'",
        "wait_s": 0.0,
        "service_s": rejected["service_s"],
        "id": None,
        "model": "scripted",
        "provider": "",
        "finish_reason": None,
        "content": "Stop now.",
        "reasoning": None,
        "tool_calls": [{"id": "c0", "name": "stop", "args": {"lead": 7}}],
        "invalid_tool_calls": [],
        "usage": None,
        "cost": None,
    }
    assert accepted["accepted"] is True and accepted["attempt"] == 2
    assert accepted["reason"] is None and accepted["model"] == "qwen-test"
    assert accepted["tool_calls"] == [{"id": "c0", "name": "screen", "args": {}}]
    assert accepted["usage"] == {
        "prompt_tokens": 80,
        "completion_tokens": 7,
        "cached_tokens": 64,
        "reasoning_tokens": None,
    }
    assert isinstance(accepted["wait_s"], float) and isinstance(accepted["service_s"], float)
    json.dumps([rejected, accepted])  # as the driver writes them

    inner = Scripted(invalid_json_reply(), reply_of(("screen", {})))
    fleet = planner("coordinator", inner, Recorder())
    invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    bad, _ = fleet.listener.drain_replies()
    assert bad["tool_calls"] == [] and bad["invalid_tool_calls"] == [
        {
            "id": "c0",
            "name": "send",
            "arguments": '{"agent_id": "dock",',
            "error": "not valid JSON: cut short",
        }
    ]


# ---- the fleet builders


@needs_flowgentic
def test_fixture_and_replay_fleets():
    """A fleet over one fixture or replay transport, named for its level, with Recovery, and its
    listener's ModelCall in that mode."""
    from impeccable.transports import fixture_fleet, replay_fleet

    emit = Recorder()
    fleet = fixture_fleet("coordinator", lookup_of(target_after_screen()), SMALL, emit)
    reply = invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    assert reply.tool_calls[0].args["agent_id"] == "dock"
    (call,) = emit.named("ModelCall")
    assert call["actor"] == "fixture" and call["model"] == "fixture" and call["prompt_tokens"] == 0
    assert fleet.stats()["name"] == "coordinator"
    assert fleet.stats()["recovery"]["outage_s"] == SMALL.outage_s

    emit = Recorder()
    fleet = replay_fleet("executor", DECISIONS, SMALL, emit)
    reply = invoke(fleet, "T0/d1", [SYS, obs_msg("T0/d1", obs=H0)], EXEC_TOOLS, "dock:1")
    assert len(reply.tool_calls) == 2
    assert emit.named("ModelCall")[0]["actor"] == "replay"
    assert fleet.stats()["name"] == "executor"
    assert fleet.stats()["recovery"]["outage_s"] == SMALL.outage_s


class _Http(ThreadingHTTPServer):
    daemon_threads = True


class StubServer:
    """An OpenAI-compatible server on localhost that records each request and answers with one
    tool call and a usage that reports cached prompt tokens (and ``cost``, as OpenRouter does,
    when given). ``fail`` POSTs answer 503 first."""

    def __init__(self, fail=0, cost=None):
        self.bodies, self.auth, self.gets = [], [], []
        self.fail, self.cost = fail, cost
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return None

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                server.gets.append(self.path)
                self.reply(200, {"data": [{"id": "stub-model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.bodies.append(body)
                server.auth.append(self.headers.get("Authorization"))
                if server.fail > 0:
                    server.fail -= 1
                    self.reply(503, {"error": {"message": "loading"}})
                    return
                call = {"name": "screen", "arguments": "{}"}
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "chatcmpl-tool-1", "type": "function", "function": call}
                ]}  # fmt: skip
                usage = {
                    "prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55,
                    "prompt_tokens_details": {"cached_tokens": 40},
                }  # fmt: skip
                if server.cost is not None:
                    usage["cost"] = server.cost
                self.reply(200, {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "provider": "StubCloud",
                    "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
                    "usage": usage,
                })  # fmt: skip

        self.http = _Http(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.http.shutdown()
        self.http.server_close()


def _decoding(body):
    keys = ("temperature", "seed", "max_tokens", "tool_choice", "chat_template_kwargs")
    return {k: body.get(k) for k in keys}


DECODING = {
    "temperature": 0.0,
    "seed": 0,
    "max_tokens": 2048,
    "tool_choice": "required",
    "chat_template_kwargs": {"enable_thinking": False},
}


@needs_flowgentic
def test_live_fleet_sends_the_decoding_parameters():
    """Every request carries temperature 0 explicitly, seed, max_tokens, tool_choice and Qwen3's
    thinking switch; the key goes as a bearer token; cached tokens reach ModelCall."""
    from impeccable.transports import live_fleet

    emit = Recorder()
    with StubServer() as stub:
        fleet = live_fleet([stub.url], "test-key", "stub-model", SMALL, "executor", emit)
        reply = invoke(fleet, "T0/d1", [SYS, obs_msg("T0/d1")], EXEC_TOOLS + COORD_TOOLS)
    assert calls_of(reply) == [("screen", {})]
    (body,) = stub.bodies
    assert _decoding(body) == DECODING and body["model"] == "stub-model"
    assert [t["function"]["name"] for t in body["tools"]][:2] == ["dock", "esmacs_cg"]
    assert stub.auth == ["Bearer test-key"]
    (call,) = emit.named("ModelCall")
    assert call["cached_tokens"] == 40 and call["prompt_tokens"] == 50 and call["actor"] == "live"
    assert call["model"] == "stub-model"
    assert fleet.stats()["name"] == "executor"
    assert fleet.stats()["recovery"]["outage_s"] == SMALL.outage_s


@needs_flowgentic
def test_live_fleet_waits_out_an_outage():
    """A 503 is transient: Recovery checks the server (GET /models) and sends the call again."""
    from impeccable.transports import live_fleet

    with StubServer(fail=1) as stub:
        fleet = live_fleet([stub.url], "test-key", "stub-model", SMALL, "coordinator", Recorder())
        reply = invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    assert calls_of(reply) == [("screen", {})]
    assert len(stub.bodies) == 2 and stub.gets == ["/v1/models"]
    assert fleet.stats()["recovery"]["outages"] == {0: 1}


@needs_flowgentic
def test_openrouter_fleet_pins_the_provider():
    from impeccable.transports import OPENROUTER, openrouter_fleet

    emit = Recorder()
    with StubServer() as stub:
        fleet = openrouter_fleet(
            "qwen/qwen3-8b", "or-key", ["deepinfra"], SMALL, emit, base_url=stub.url
        )
        invoke(fleet, "T0", [SYS, obs_msg("T0")], COORD_TOOLS)
    (body,) = stub.bodies
    assert body["provider"] == {"order": ["deepinfra"], "allow_fallbacks": False}
    assert _decoding(body) == DECODING and body["model"] == "qwen/qwen3-8b"
    assert emit.named("ModelCall")[0]["provider"] == "StubCloud"
    assert fleet.stats()["name"] == "coordinator"
    assert fleet.stats()["recovery"]["outage_s"] == SMALL.outage_s
    assert OPENROUTER == "https://openrouter.ai/api/v1"
    default = openrouter_fleet("qwen/qwen3-8b", "or-key", ["deepinfra"], SMALL, emit)
    assert default.transports[0].inner.base_url == OPENROUTER


@needs_flowgentic
def test_live_fleet_sends_the_warmup_to_the_model():
    """A live fleet sends a warm-up to the model as any call; its ModelCall says warmup."""
    from impeccable.transports import live_fleet

    emit = Recorder()
    with StubServer() as stub:
        fleet = live_fleet([stub.url], "test-key", "stub-model", SMALL, "coordinator", emit)
        reply = invoke(fleet, "warmup", [SYS, warmup_msg("coordinator")], COORD_TOOLS)
    assert calls_of(reply) == [("screen", {})]
    (body,) = stub.bodies
    assert body["messages"][-1]["content"] == warmup_msg("coordinator")["content"]
    assert _decoding(body) == DECODING
    (call,) = emit.named("ModelCall")
    assert call["actor"] == "warmup" and call["agent"] == "warmup" and call["target"] == ""


@needs_flowgentic
def test_listener_keeps_the_providers_usage_and_cost():
    """OpenRouter's reply: the raw record keeps the usage as the provider gave it, cost
    included, and the provider that served it."""
    from impeccable.transports import openrouter_fleet

    with StubServer(cost=0.00042) as stub:
        fleet = openrouter_fleet(
            "qwen/qwen3-8b", "or-key", ["deepinfra"], SMALL, Recorder(), base_url=stub.url
        )
        invoke(fleet, "T0", [SYS, obs_msg("T0", ["T0/d0/ml1"], H0)], COORD_TOOLS)
    (record,) = fleet.listener.drain_replies()
    assert record["accepted"] is True and record["actor"] == "live"
    assert record["provider"] == "StubCloud" and record["model"] == "qwen/qwen3-8b"
    assert record["id"] == "chatcmpl-1" and record["finish_reason"] == "tool_calls"
    assert record["tool_calls"] == [{"id": "chatcmpl-tool-1", "name": "screen", "args": {}}]
    assert record["usage"] == {
        "prompt_tokens": 50,
        "completion_tokens": 5,
        "total_tokens": 55,
        "prompt_tokens_details": {"cached_tokens": 40},
        "cost": 0.00042,
    }
    assert record["cost"] == 0.00042
    assert "or-key" not in json.dumps(record)


# ---- whole runs, with the fixture planner


def load_and_validate(run_dir):
    """The run's records and the validator's verdict on them."""
    from impeccable.metrics import load_run
    from impeccable.validate import validate_run

    return load_run(run_dir), validate_run(run_dir)


def events_named(run, name):
    return [e for e in run.events if e["event_type"] == f"impeccable.{name}"]


def fixture_fleet_with(wrap):
    """A fleet maker for ``run_once``: the level's fixture transport, wrapped by ``wrap``."""

    def make(level, ctx):
        from impeccable.transports import FixtureTransport, PlannerFleet

        inner = FixtureTransport(level, ctx.lookup, ctx.cfg)
        return PlannerFleet(level, [wrap(inner, ctx)], ctx.cfg, ctx.emit, actor="fixture")

    return make


def run_with(tmp_path, *, targets, coordinator=None, executor=None, **changes):
    """A fixture run of small.yaml with ``targets`` targets and the config ``changes``, through
    ``run_once``, with these fleet makers; its exit code and directory."""
    import dataclasses

    from impeccable.run import run_once

    cfg = dataclasses.replace(SMALL, targets=targets, **changes)
    run_dir = tmp_path / "run"
    code = run_once(cfg, "fixture", run_dir, coordinator=coordinator, executor=executor)
    return code, run_dir


class TextOnlyFor:
    """Wraps a level's transport: the agent ``agent`` is answered with text and no tool call,
    every other agent by the inner transport."""

    model = "text-only"

    def __init__(self, agent, inner=None):
        self.agent, self.inner = agent, inner

    def __call__(self, inner, ctx):
        return TextOnlyFor(self.agent, inner)

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply
        from impeccable.transports import latest_marker

        if latest_marker(messages)["agent"] == self.agent:
            return Reply("Screening seems wise.", (), finish_reason="stop", model=self.model)
        return await self.inner.complete(messages, tools, **kwargs)


class FirstReply:
    """Wraps a level's transport: the first agent it is asked about (the warm-up aside) gets
    ``calls(state)`` as its first reply, and the observation that agent is asked with next is
    kept in ``after``; every other answer is the inner transport's."""

    model = "fixture"

    def __init__(self, calls):
        self.calls, self.agent, self.after = calls, None, None

    def __call__(self, inner, ctx):
        self.inner, self.lookup = inner, ctx.lookup
        return self

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, ToolCall
        from impeccable.transports import latest_marker

        agent = latest_marker(messages)["agent"]
        if agent != "warmup" and self.agent is None:
            self.agent = agent
            calls = self.calls(self.lookup(agent))
            tcs = tuple(ToolCall(f"first_{i}", n, a) for i, (n, a) in enumerate(calls))
            return Reply("", tcs, finish_reason="tool_calls", model=self.model)
        if agent == self.agent and self.after is None:
            self.after = messages[-1]["content"]
        return await self.inner.complete(messages, tools, **kwargs)


def _confirmed(values, cfg):
    from impeccable.chem import mean_se

    mean, se = mean_se(values, cfg.sigma_fg)
    return mean <= cfg.theta_lead and se <= cfg.confirm_se


@needs_flowgentic
def test_fixture_end_to_end(tmp_path):
    """One target through every stage with the fixture, through the script's ``run``: every
    action at both levels, a borderline re-dock, a refinement past one set, S2 rounds that change
    the S3-FG verdict on the lead, ``stop`` and ``report`` without a child, each model reply kept;
    the validator calls the run valid and MiniApp's telemetry is complete."""
    from impeccable.chem import fg_set
    from impeccable.config import target_seed
    from impeccable.metrics import decision_rows
    from miniapp_impeccable import main

    live = tmp_path / "live"
    argv = ["run", "--config", SMALL_PATH, "--planner", "fixture", "--targets", "1"]
    code = main([*argv, "--run-dir", str(live)])
    assert code == 0
    run, verdict = load_and_validate(live)
    rows = decision_rows(run)
    actions = {r["action"] for r in rows}
    assert actions >= {"screen", "send", "stop", "dock", "esmacs_cg", "ddmd_round", "esmacs_fg"}
    assert "report" in actions
    assert any(r["action"] == "dock" and r["args"]["exhaustiveness"] == 4 for r in rows)
    assert verdict.outcome == "valid", verdict.reasons
    report = json.loads(next((live / "telemetry").glob("*.wfminiapi.report.json")).read_text())
    assert report["telemetry_complete"] is True
    assert run.manifest["outcomes"] == {"T0": "stopped_lead"}
    assert run.manifest["mode"] == "fixture" and run.manifest["targets"] == ["T0"]

    # a refinement past one set: a compound with a second S3-CG or S3-FG set
    sets = {}
    for r in run.decisions:
        if r["tool"] in ("esmacs_cg", "esmacs_fg"):
            key = (r["tool"], r["args"]["compound"])
            sets[key] = sets.get(key, 0) + 1
    assert max(sets.values()) > 1

    # S2 changes the S3-FG verdict on the lead: its sets without the rounds would not confirm it
    (stop,) = [r for r in run.decisions if r["tool"] == "stop"]
    lead, seed = stop["args"]["lead"], target_seed(run.config, 0)
    fg = [
        res
        for res in run.results.values()
        if res.get("input", {}).get("tool") == "esmacs_fg" and res["input"]["cid"] == lead
    ]
    assert fg and all(res["input"]["rounds_done"] > 0 for res in fg)
    with_s2 = [res["output"]["value"]["estimate"] for res in fg]
    without = [fg_set(seed, lead, res["input"]["k"], 0, run.config) for res in fg]
    assert _confirmed(with_s2, run.config) and not _confirmed(without, run.config)

    # the real tool schemas accept every reply the fixture gives: nothing is rejected
    assert events_named(run, "DecisionRejected") == []

    # stop and report authorize nothing
    childless = {r["decision_id"] for r in run.decisions if r["tool"] in ("stop", "report")}
    kids = ("WorkerStarted", "TaskDone", "TaskFailed", "ExecutorStarted")
    assert not [e for n in kids for e in events_named(run, n) if e["decision_id"] in childless]

    # the model's raw replies, one per attempt
    replies = (live / "model" / "replies.jsonl").read_text().splitlines()
    assert len(replies) == len(events_named(run, "ModelCall"))
    assert {json.loads(line)["actor"] for line in replies} == {"fixture", "warmup"}


@needs_flowgentic
def test_small_targets_all_reach_a_lead(tmp_path):
    """small.yaml's seed: all four targets reach a confirmed lead with the fixture, target 0
    with a borderline re-dock."""
    from miniapp_impeccable import main

    run_dir = tmp_path / "run"
    code = main(["run", "--config", SMALL_PATH, "--planner", "fixture", "--run-dir", str(run_dir)])
    assert code == 0
    run, verdict = load_and_validate(run_dir)
    assert verdict.outcome == "valid", verdict.reasons
    assert run.manifest["outcomes"] == {f"T{t}": "stopped_lead" for t in range(4)}
    redocks = [r for r in run.decisions if r["tool"] == "dock" and r["args"]["exhaustiveness"] == 4]
    assert any(r["target"] == "T0" for r in redocks)


@needs_flowgentic
def test_bad_replies_end_one_target(tmp_path):
    """A coordinator model that answers T1 with text only: T1 ends planner_invalid_output after
    max_attempts rejected replies, with no decision; T0 is untouched."""
    coordinator = fixture_fleet_with(TextOnlyFor("T1"))
    code, run_dir = run_with(tmp_path, targets=2, coordinator=coordinator)
    run, verdict = load_and_validate(run_dir)
    assert run.manifest["outcomes"] == {"T0": "stopped_lead", "T1": "planner_invalid_output"}
    assert code == 0 and verdict.outcome == "valid", verdict.reasons
    rejected = [e for e in events_named(run, "DecisionRejected") if e["target"] == "T1"]
    assert len(rejected) == SMALL.max_attempts
    assert all(e["reason"] == "invalid reply: no tool call" for e in rejected)
    assert not [r for r in run.decisions if r["target"] == "T1"]


@needs_flowgentic
def test_executor_without_budget_reports(tmp_path):
    """A dock job whose budget runs out after six docks reports what it has;
    then nothing is allowed and the target ends budget_exhausted without another model call."""
    from impeccable.metrics import send_compounds

    code, run_dir = run_with(tmp_path, targets=1, budget=1.3)
    run, verdict = load_and_validate(run_dir)
    assert code == 0 and verdict.outcome == "valid", verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "budget_exhausted"}
    (send,) = [r for r in run.decisions if r["tool"] == "send"]
    (report,) = [r for r in run.decisions if r["tool"] == "report"]
    sent = send_compounds(send["args"])
    assert report["args"]["compounds"] == sent
    docked = [r["args"]["compound"] for r in run.decisions if r["tool"] == "dock"]
    recorded = run.results[f"{send['decision_id']}/report"]["report"]
    assert sorted(recorded) == sorted(docked) and len(docked) == 6 < len(sent)
    calls = [e for e in events_named(run, "ModelCall") if e["level"] == "coordinator"]
    assert [e["agent"] for e in calls] == ["warmup", "T0", "T0"]  # screen, send; then none


@needs_flowgentic
def test_refused_stop_and_report_reach_the_next_observation(tmp_path):
    """A refused ``stop`` (the coordinator's inline tool) and a refused ``report`` (the
    executor's) come back through Flowgentic, and the agent's next observation gives the reason
    in its last-action part; nothing is committed for them, and they take no number."""
    stop = FirstReply(lambda state: [("stop", {"lead": "c000000"})])
    report = FirstReply(lambda job: [("report", {"compounds": list(job.compounds)})])
    code, run_dir = run_with(
        tmp_path,
        targets=1,
        coordinator=fixture_fleet_with(stop),
        executor=fixture_fleet_with(report),
    )
    run, verdict = load_and_validate(run_dir)
    assert code == 0 and verdict.outcome == "valid", verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "stopped_lead"}
    assert stop.agent == "T0" and report.agent == "T0/d1"
    assert 'Refused: stop {"lead": "c000000"}: c000000 is not confirmed' in stop.after
    assert "Refused: report" in report.after and "no result yet for" in report.after
    rejected = sorted((e["level"], e["action"]) for e in events_named(run, "DecisionRejected"))
    assert rejected == [("coordinator", "stop"), ("executor", "report")]
    first = next(r for r in run.decisions if r["agent"] == "T0")
    assert (first["decision_id"], first["tool"]) == ("T0/d0", "screen")
    first = next(r for r in run.decisions if r["agent"] == "T0/d1")
    assert (first["decision_id"], first["tool"]) == ("T0/d1/r1.0", "dock")


@needs_flowgentic
def test_replay_of_a_fixture_run_repeats_it(tmp_path):
    """A replay of a two-target fixture run, with one target admitted at a time instead of two,
    makes the same decisions on the same evidence: the pair is valid, and the replay's run.json
    names the live run and shares its pair id."""
    import dataclasses

    from impeccable.run import run_once
    from impeccable.validate import validate_pair

    cfg = dataclasses.replace(SMALL, targets=2)
    live, replay = tmp_path / "live", tmp_path / "replay"
    assert run_once(cfg, "fixture", live, admit=2) == 0
    assert run_once(cfg, "replay", replay, replay_of=live, admit=1) == 0
    verdict = validate_pair(live, replay)
    assert verdict.outcome == "valid", verdict.reasons
    first, second = (json.loads((d / "run.json").read_text()) for d in (live, replay))
    assert second["replay_of"] == first["run_id"] and second["pair_id"] == first["pair_id"]
    assert second["mode"] == "replay" and second["outcomes"] == first["outcomes"]


@needs_flowgentic
def test_the_reference_server_is_up_before_the_run_starts(tmp_path, monkeypatch):
    """Every run starts its reference data's MCP server before its warm-up: a fixture run and
    its replay as a live run does, although neither planner calls ``compound_info`` (the
    fixture's rule never does; a replay gives only committed calls, and a lookup is not one).
    At ``RunStarted`` the server's process runs and the tool service's client is started, so
    no lookup pays the start-up among the targets. warmup.json records the start-up: its
    outcome; the launch, the warm-up's wait and the service up (wall clock), all before
    ``RunStarted``; the seconds from the launch and from the wait's start to the service up."""
    import dataclasses

    from impeccable import events, mcp_server
    from impeccable.run import run_once

    servers, up = [], {}
    init, emit = mcp_server.ReferenceServer.__init__, events.Emitter.emit

    def keep(self, *args, **kwargs):
        init(self, *args, **kwargs)
        servers.append(self)

    def watch(self, name, **fields):
        if name == "RunStarted":
            up[self.ctx["mode"]] = servers[-1].up
        return emit(self, name, **fields)

    monkeypatch.setattr(mcp_server.ReferenceServer, "__init__", keep)
    monkeypatch.setattr(events.Emitter, "emit", watch)
    cfg = dataclasses.replace(SMALL, targets=1)
    live, replay = tmp_path / "live", tmp_path / "replay"
    assert run_once(cfg, "fixture", live) == 0
    assert run_once(cfg, "replay", replay, replay_of=live) == 0
    assert up == {"fixture": True, "replay": True}
    for run_dir in (live, replay):
        run, _ = load_and_validate(run_dir)
        (started,) = events_named(run, "RunStarted")
        ref = json.loads((run_dir / "warmup.json").read_text())["reference"]
        assert ref["outcome"] == "ok", ref
        assert ref["t_launch"] <= ref["t_wait"] <= ref["t_end"] <= started["event_time"]
        assert ref["startup_s"] == pytest.approx(ref["t_end"] - ref["t_launch"], abs=0.1)
        assert ref["wait_s"] == pytest.approx(ref["t_end"] - ref["t_wait"], abs=0.1)
        assert 0 <= ref["wait_s"] <= ref["startup_s"]
        assert (run_dir / "mcp-server.log").exists()


@needs_flowgentic
def test_er3_window_holds_the_runtimes_start_up(tmp_path, monkeypatch):
    """ER3's window, run.json's ``t_start`` to ``ended``, starts with the run, before its
    runtime starts, as report.md says: a backend that takes ``slow`` seconds to start is inside
    it, and so is the reference server's launch. So every runtime, Dragon's pool included,
    pays its start-up inside its run's window."""
    import dataclasses
    from concurrent.futures import ThreadPoolExecutor

    from impeccable import run
    from impeccable.metrics import run_metrics
    from rhapsody.backends import ConcurrentExecutionBackend

    slow, built = 1.0, []

    async def make_backend(runtime, cfg):
        built.append(time.time())
        await asyncio.sleep(slow)
        return await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=cfg.workers))

    monkeypatch.setattr(run, "make_backend", make_backend)
    cfg = dataclasses.replace(SMALL, targets=1)
    alloc = {"cpus": 1, "gpus": 0, "gpu_name": None, "node": "n", "job_id": "1"}
    assert run.run_once(cfg, "fixture", tmp_path / "run", allocation=alloc) == 0
    loaded, verdict = load_and_validate(tmp_path / "run")
    assert verdict.outcome == "valid", verdict.reasons
    t_start = loaded.manifest["t_start"]
    assert t_start <= built[0], (t_start, built[0])
    ref = json.loads((tmp_path / "run" / "warmup.json").read_text())["reference"]
    assert t_start <= ref["t_launch"]
    assert run_metrics(loaded)["ER3_core_h"] * 3600 >= slow


@needs_flowgentic
def test_a_reference_server_that_does_not_launch_is_recorded(tmp_path, monkeypatch, caplog):
    """A reference server whose process cannot be launched does not stop the run, and is not
    launched again: the launch's error is logged and kept as the failed start, which the
    warm-up's wait records in warmup.json (no launch time) and an executor's two lookups meet
    (no reference data in its next observation). One ``Popen`` in all."""
    import subprocess
    import types

    from impeccable import mcp_server

    popens = []

    def fail(*args, **kwargs):
        popens.append(args)
        raise OSError("fake: no process")

    fake = types.SimpleNamespace(
        Popen=fail, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired
    )
    monkeypatch.setattr(mcp_server, "subprocess", fake)

    def calls(job):
        return [("compound_info", {"compound": job.compounds[0]})] * 2

    looked = FirstReply(calls)
    code, run_dir = run_with(tmp_path, targets=1, executor=fixture_fleet_with(looked))
    assert code == 0 and looked.agent == "T0/d1"
    ref = json.loads((run_dir / "warmup.json").read_text())["reference"]
    assert ref["outcome"] == "OSError: fake: no process", ref
    assert ref["t_launch"] is None and ref["startup_s"] is None
    assert "did not launch" in caplog.text
    assert "Reference data" not in looked.after
    assert len(popens) == 1, popens


# A server that opens its port after argv[2] seconds and never answers on it.
MUTE = """
import socket, sys, time
time.sleep(float(sys.argv[2]))
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[1])))
s.listen(64)
time.sleep(120)
"""


@needs_flowgentic
def test_the_reference_start_has_one_budget(tmp_path, monkeypatch):
    """The reference service's start has one budget (``STARTUP_S``, 3 s here), from the wait
    for the server's port to the tool service's pool connected to it: a server that opens its
    port after 2 s and never answers ends the start near 3 s, not 2 s later."""
    import subprocess

    from impeccable import mcp_server

    monkeypatch.setattr(mcp_server, "STARTUP_S", 3.0)

    def launch(self):
        self.port = mcp_server._free_port()
        self.proc = subprocess.Popen([sys.executable, "-c", MUTE, str(self.port), "2"])
        self.launched = (time.time(), time.monotonic())

    monkeypatch.setattr(mcp_server.ReferenceServer, "launch", launch)
    ref = mcp_server.ReferenceServer(tmp_path / "config.yaml", tmp_path / "mcp-server.log")

    async def start():
        begun = time.monotonic()
        try:
            await ref.client()
            said = "up"
        except Exception as exc:
            said = f"{type(exc).__name__}: {exc}"
        took = time.monotonic() - begun
        await ref.stop()
        return said, took

    said, took = asyncio.run(start())
    assert said != "up"
    assert 2.5 < took < 3.75, (took, said)


@needs_flowgentic
def test_a_cancelled_warmup_cancels_its_tasks(tmp_path, caplog):
    """A warm-up cancelled while its tasks run (what a stop signal does to the run's task)
    cancels them and waits for them before it raises: none is left pending, and none leaves an
    exception nobody retrieved (asyncio's "Task exception was never retrieved"), even one that
    fails as it is cancelled."""
    import gc
    import logging
    import types

    from impeccable.driver import warmup

    started, ended = asyncio.Event(), []

    async def submit(tool, agent, call_id, args):
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            ended.append(call_id)
            if tool == "fails":
                raise RuntimeError("fake: failed as it was cancelled") from None
            raise

    class Up:
        launched = None

        async def client(self):
            return None

    ctx = types.SimpleNamespace(cfg=SMALL, warmup=[], run_dir=tmp_path)
    agents = types.SimpleNamespace(
        runtime=types.SimpleNamespace(submit=submit),
        tasks={"dock": "dock", "screen": "fails"},
        fleets={},
        runners={},
    )

    async def scenario():
        warming = asyncio.ensure_future(warmup(ctx, agents, None, Up()))
        await started.wait()
        await asyncio.sleep(0)
        warming.cancel()
        with pytest.raises(asyncio.CancelledError):
            await warming
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        left = asyncio.run(scenario())
        gc.collect()
    assert left == []
    assert sorted(ended) == ["warmup-dock", "warmup-screen"]
    assert "never retrieved" not in caplog.text and "fake: failed" not in caplog.text


# A run's stand-in: it launches the reference server, says its pid and port, and waits.
PARENT = """
import sys, time
sys.path.insert(0, sys.argv[1])
from impeccable.mcp_server import ReferenceServer
ref = ReferenceServer(sys.argv[2], sys.argv[3])
ref.launch()
print(ref.proc.pid, ref.port, flush=True)
time.sleep(600)
"""


def _alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@needs_flowgentic
def test_the_reference_server_dies_with_its_run(tmp_path):
    """The reference MCP server exits when the process that launched it dies, by SIGKILL too
    (as an outer ``timeout --kill-after`` sends), so that it does not outlive its run on the
    node where the next run is measured: it checks its parent about every second."""
    import os
    import signal
    import subprocess

    log = tmp_path / "mcp-server.log"
    argv = [sys.executable, "-c", PARENT, str(EXAMPLE), config_file(tmp_path), str(log)]
    parent = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True)
    pid = None
    try:
        pid, port = map(int, parent.stdout.readline().split())
        until = time.monotonic() + 60
        while True:  # the server listens
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < until, log.read_text()
                time.sleep(0.1)
        parent.send_signal(signal.SIGKILL)
        parent.wait(10)
        killed = time.monotonic()
        while _alive(pid):
            assert time.monotonic() - killed < 5, "the server outlived its run"
            time.sleep(0.1)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        if pid is not None and _alive(pid):
            os.kill(pid, signal.SIGKILL)


@needs_flowgentic
def test_run_refuses_a_live_planner_without_its_services_and_a_used_run_dir(tmp_path, capsys):
    """``run`` refuses the live planner without the model service's endpoints and key files,
    and ``run_once`` refuses a directory that holds a run already; both with exit status 2 and
    nothing written."""
    from impeccable.run import run_once
    from miniapp_impeccable import main

    run_dir = tmp_path / "run"
    argv = ["run", "--config", SMALL_PATH, "--planner", "live", "--run-dir", str(run_dir)]
    assert main(argv) == 2
    assert not run_dir.exists()
    assert "--endpoints-file and --api-key-file" in capsys.readouterr().err
    run_dir.mkdir()
    (run_dir / "run.json").write_text("{}")
    assert run_once(SMALL, "fixture", run_dir) == 2
    assert sorted(p.name for p in run_dir.iterdir()) == ["run.json"]


# ---- failures, with the fixture planner


def test_outcome_of_maps_the_model_call_limit_alike_at_both_levels():
    """An agent whose model never ends it within ``max_model_calls`` is the planner's failure at
    either level, as a reply that stays invalid is."""
    from impeccable.commit import outcome_of

    said = "ModelCallLimitExceeded: agent T0/d1 needs more than 60 model calls"
    assert outcome_of(said, "coordinator") == "planner_invalid_output"
    assert outcome_of(said, "executor") == "planner_invalid_output"


def committed_send(tmp_path, emit):
    """A run context whose T0 has committed the ``send`` T0/d1 (a dock job), runtime key
    ``send-key``."""
    from impeccable.context import RunContext

    ctx = RunContext.create(SMALL, tmp_path, emit)
    target = ctx.targets["T0"]
    ctx.jobs["T0/d1"] = JobState("T0/d1", target, "dock", ["c000001", "c000002"])
    ctx.job_by_key["send-key"] = "T0/d1"
    return ctx, target


def send_record(outcome, text=None):
    """An ``AgentCallRecord`` for that ``send``, as the runtime's listener gets it."""
    from types import SimpleNamespace

    info = SimpleNamespace(tool="send", key="send-key", agent_id="T0", call_id="c1", kwargs={})
    reply = SimpleNamespace(status=outcome, text=text) if text is not None else None
    return SimpleNamespace(callee="dock", hops=0, info=info, outcome=outcome, reply=reply)


def test_a_cancelled_send_is_cancelled_not_an_executor_failure(tmp_path):
    """A ``send`` stopped from outside (Flowgentic's ``canceled``, with no reply) is a
    ``TaskFailed`` with ``reason="cancelled"`` for the job, and its outcome is spelled
    ``cancelled`` too, as a task's is: one word in the trace. The target's outcome is left to
    whoever ended it."""
    from impeccable.commit import EvidenceListener

    emit = Recorder()
    ctx, target = committed_send(tmp_path, emit)
    listener = EvidenceListener(ctx)
    listener(send_record("canceled"))
    assert listener.errors == 0
    (failed,) = emit.named("TaskFailed")
    assert (failed["decision_id"], failed["logical_task_id"]) == ("T0/d1", "T0/d1")
    assert failed["reason"] == "cancelled" and failed["outcome"] == "cancelled"
    assert target.outcome is None and ctx.ended_jobs == {"T0/d1"}


def screen_record(outcome):
    """A ``TaskRecord`` for T0's screen ``T0/d0`` (runtime key ``screen-key``), as the runtime's
    listener gets it."""
    from types import SimpleNamespace

    info = SimpleNamespace(tool="screen", key="screen-key", agent_id="T0", call_id="c0", kwargs={})
    return SimpleNamespace(
        info=info, outcome=outcome, uid="task.0", attempt=0, error=None, value=None
    )


@pytest.mark.parametrize("own_deadline", [True, False])
def test_only_the_runs_own_deadline_cuts_with_reason_deadline(tmp_path, own_deadline):
    """A cancelled task or ``send`` has ``reason="deadline"`` only when the run's own deadline
    ended its target; in a target a replay ended ``deadline`` where its live run ended it
    (``LIVE_ENDED``), it is ``cancelled``, as anywhere else."""
    from impeccable.commit import EvidenceListener
    from impeccable.metrics import LIVE_ENDED, OWN_DEADLINE

    emit = Recorder()
    ctx, target = committed_send(tmp_path, emit)
    target.outcome = "deadline"
    ctx.reasons["T0"] = OWN_DEADLINE if own_deadline else LIVE_ENDED.format("deadline")
    screen = {"decision_id": "T0/d0", "tool": "screen", "args": {}}
    ctx.records["screen-key"] = {**screen, "target": "T0", "level": "coordinator", "agent": "T0"}
    listener = EvidenceListener(ctx)
    listener(screen_record("cancelled"))
    listener(send_record("canceled"))
    assert listener.errors == 0
    said = "deadline" if own_deadline else "cancelled"
    failed = [(e["logical_task_id"], e["outcome"], e["reason"]) for e in emit.named("TaskFailed")]
    assert failed == [("T0/d0/ml1", "cancelled", said), ("T0/d1", "cancelled", said)]


def test_a_send_that_failed_on_the_model_call_limit_ends_the_target(tmp_path):
    """The job's run failed because its model needed too many calls: the target ends
    ``planner_invalid_output``, and the ``send``'s ``TaskFailed`` says so."""
    from impeccable.commit import EvidenceListener

    emit = Recorder()
    ctx, target = committed_send(tmp_path, emit)
    said = "ModelCallLimitExceeded: agent dock:1 needs more than 2 model calls"
    EvidenceListener(ctx)(send_record("failed", said))
    (failed,) = emit.named("TaskFailed")
    assert target.outcome == failed["reason"] == "planner_invalid_output"


def test_a_prepare_that_cannot_build_the_input_is_logged(tmp_path, caplog):
    from impeccable.context import RunContext

    ctx = RunContext.create(SMALL, tmp_path, Recorder())
    assert ctx.prepared("nobody", "dock", {"compound": "c000001", "exhaustiveness": 1}) is None
    (warning,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "nobody" in warning.getMessage() and "dock" in warning.getMessage()


def breaking_first_dock(how):
    """A task function for every task tool: the run's first dock after the warm-up's (the
    warm-up's tasks run first) fails as ``how`` says (``error``: the worker raises;
    ``invalid``: its output carries another payload hash); every other call is ``run_tool``'s.
    ``broken`` keeps the broken call's input and output."""
    from impeccable.workers import run_tool

    lock, docks, broken = threading.Lock(), [], {}

    def run(inp):
        with lock:
            docks.extend([inp] if inp["tool"] == "dock" else [])
            first = not broken and len(docks) == 2 and docks[-1] is inp
            if first:
                broken["input"] = inp
        if first and how == "error":
            raise RuntimeError("the worker's node went away")
        out = run_tool(inp)
        if first:
            out = broken["output"] = dict(out, payload_hash="sha256:" + "0" * 64)
        return out

    run.broken = broken
    return run


@needs_flowgentic
@pytest.mark.parametrize("how", ["error", "invalid"])
def test_a_failed_worker_ends_its_target_worker_failed(tmp_path, monkeypatch, how):
    """A dock whose worker raised, or returned a result that is not the evidence its decision
    asked for, is a ``TaskFailed``; the target ends ``worker_failed``, and its job's ``send``
    fails with that reason. A worker that returned has its ``WorkerStarted`` and
    ``ResultReady``, dated by the worker, before the ``TaskFailed`` (outcome ``invalid``)."""
    import impeccable.agents as agents
    from impeccable.run import PASSING

    broken = breaking_first_dock(how)
    monkeypatch.setattr(agents, "run_tool", broken)
    code, run_dir = run_with(tmp_path, targets=1)
    run, verdict = load_and_validate(run_dir)
    assert code == 0 and verdict.outcome in PASSING, verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "worker_failed"}
    (failed,) = [e for e in events_named(run, "TaskFailed") if e["action"] == "dock"]
    lid = failed["logical_task_id"]
    assert run.results.get(lid) is None
    for name in ("TaskDone", "EvidenceUsable"):
        assert not [e for e in events_named(run, name) if e["logical_task_id"] == lid]
    (send,) = [e for e in events_named(run, "TaskFailed") if e["action"] == "send"]
    assert (send["logical_task_id"], send["reason"]) == ("T0/d1", "worker_failed")
    started = [e for e in events_named(run, "WorkerStarted") if e["logical_task_id"] == lid]
    ready = [e for e in events_named(run, "ResultReady") if e["logical_task_id"] == lid]
    if how == "error":
        assert failed["outcome"] == "error" and "the worker's node went away" in failed["reason"]
        assert started == [] and ready == []
        return
    out = broken.broken["output"]
    assert failed["outcome"] == "invalid"
    assert failed["reason"] == "invalid result: its payload hash is not its value's"
    assert [e["t_mono_ns"] for e in started] == [out["started"]["t_mono_ns"]]
    assert [(e["t_mono_ns"], e["payload_hash"]) for e in ready] == [
        (out["ready"]["t_mono_ns"], out["payload_hash"])
    ]
    assert started[0]["task_id"] == ready[0]["task_id"] == failed["task_id"]


@needs_flowgentic
def test_an_executor_that_fails_ends_its_target(tmp_path):
    """An executor model that answers its job with text only fails the job's run: the target
    ends ``planner_invalid_output`` and the ``send`` is a ``TaskFailed`` for the job."""
    executor = fixture_fleet_with(TextOnlyFor("T0/d1"))
    code, run_dir = run_with(tmp_path, targets=1, executor=executor)
    run, verdict = load_and_validate(run_dir)
    assert code == 0 and verdict.outcome == "valid, metric unavailable", verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "planner_invalid_output"}
    (failed,) = events_named(run, "TaskFailed")
    assert (failed["decision_id"], failed["logical_task_id"]) == ("T0/d1", "T0/d1")
    assert failed["reason"] == "planner_invalid_output"


@needs_flowgentic
def test_the_model_call_limit_ends_the_target_planner_invalid_output(tmp_path):
    """With two model calls per agent the dock job cannot report: its run fails on the limit,
    and the target ends ``planner_invalid_output``, as it would for the coordinator."""
    from impeccable.run import PASSING

    code, run_dir = run_with(tmp_path, targets=1, max_model_calls=2)
    run, verdict = load_and_validate(run_dir)
    assert code == 0 and verdict.outcome in PASSING, verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "planner_invalid_output"}
    (failed,) = [e for e in events_named(run, "TaskFailed") if e["action"] == "send"]
    assert failed["reason"] == "planner_invalid_output"


class DockAll:
    """Wraps the executor's transport: a job's first reply docks every compound of the job at
    exhaustiveness 1, whatever the budget left, as a live model may (the fixture's rule keeps
    within it); every other answer is the inner transport's."""

    model = "fixture"

    def __init__(self):
        self.asked = set()

    def __call__(self, inner, ctx):
        self.inner, self.lookup = inner, ctx.lookup
        return self

    async def complete(self, messages, tools=None, **kwargs):
        from flowgentic.fleet import Reply, ToolCall
        from impeccable.transports import latest_marker

        agent = latest_marker(messages)["agent"]
        if agent == "warmup" or agent in self.asked:
            return await self.inner.complete(messages, tools, **kwargs)
        self.asked.add(agent)
        job = self.lookup(agent)
        calls = [("dock", {"compound": c, "exhaustiveness": 1}) for c in job.compounds]
        tcs = tuple(ToolCall(f"all_{i}", n, a) for i, (n, a) in enumerate(calls))
        return Reply("", tcs, finish_reason="tool_calls", model=self.model)


def at_the_limit(tmp_path, budget):
    """A fixture run of one target whose coordinator's first reply (a ``stop``) is refused, so
    that its last decision, the ``send`` of a dock job, is its third and last model call
    (``max_model_calls`` 3); the job's first reply docks every compound (``DockAll``). Then
    its replay, which makes one coordinator call less: a refused reply is not a decision.
    The two runs and the pair's verdict."""
    from impeccable.metrics import load_run
    from impeccable.validate import validate_pair

    stop = FirstReply(lambda state: [("stop", {"lead": "c000000"})])
    makers = {"coordinator": fixture_fleet_with(stop), "executor": fixture_fleet_with(DockAll())}
    code, live = run_with(tmp_path, targets=1, budget=budget, max_model_calls=3, **makers)
    assert code == 0
    rep = replay_run(tmp_path / "rep", live)
    runs = load_run(live), load_run(rep)
    for run, n in zip(runs, (3, 2), strict=True):
        assert len([e for e in events_named(run, "ModelCall") if e["agent"] == "T0"]) == n
        assert [r["tool"] for r in run.decisions if r["agent"] == "T0"] == ["screen", "send"]
        assert [e["logical_task_id"] for e in events_named(run, "EvidenceUsable")][-1] == (
            "T0/d1/report"
        )
    rejected = [(e["level"], e["action"]) for e in events_named(runs[0], "DecisionRejected")]
    assert rejected[0] == ("coordinator", "stop")
    return runs, validate_pair(live, rep)


@needs_flowgentic
def test_the_model_call_limit_past_the_budget_ends_it_budget_exhausted(tmp_path):
    """The coordinator's last allowed decision is its ``max_model_calls``-th model call; its dock
    job's first reply commits six docks, which spend the budget to 0, and the other fourteen
    are refused for budget; then the job reports. Nothing is allowed then: the target ends
    ``budget_exhausted`` in the live run as in its replay, which makes one coordinator call
    less, though Flowgentic checks the limit before ``trim``. The pair is valid."""
    from impeccable.validate import validate_run

    (live, rep), pair = at_the_limit(tmp_path, budget=1.3)
    rejected = events_named(live, "DecisionRejected")
    refused = [e["reason"] for e in rejected if e["level"] == "executor"]
    assert refused == ["refused: budget left 0 is below the cost 0.05"] * 14
    assert live.manifest["outcomes"] == rep.manifest["outcomes"] == {"T0": "budget_exhausted"}
    assert [e["reason"] for e in events_named(live, "TargetEnded")] == [""]
    assert validate_run(tmp_path / "run").outcome == "valid"
    assert pair.outcome == "valid", pair.reasons


@needs_flowgentic
def test_the_model_call_limit_with_actions_left_ends_it_planner_invalid_output(tmp_path):
    """The same run with the whole budget: after the coordinator's third and last model call,
    actions are still allowed, so the limit ends the target ``planner_invalid_output``; the
    replay, past T0's last record, ends it where the live run did. The pair passes."""
    from impeccable.metrics import LIVE_ENDED
    from impeccable.run import PASSING

    (live, rep), pair = at_the_limit(tmp_path, budget=SMALL.budget)
    assert live.manifest["outcomes"] == rep.manifest["outcomes"] == {"T0": "planner_invalid_output"}
    assert [e["reason"] for e in events_named(rep, "TargetEnded")] == [
        LIVE_ENDED.format("planner_invalid_output")
    ]
    assert pair.outcome in PASSING, pair.reasons


@needs_flowgentic
@pytest.mark.parametrize(
    "where", ["commit.EvidenceListener._warmup", "transports.FleetListener._keep"]
)
def test_a_listener_error_fails_the_run(tmp_path, monkeypatch, caplog, where):
    """A listener that failed once (logged, counted, never raised) leaves the run's records in
    doubt: ``run_once`` says so and exits 1."""
    import importlib

    module, owner, name = where.split(".")
    cls = getattr(importlib.import_module(f"impeccable.{module}"), owner)
    real, calls = getattr(cls, name), []

    def once(self, *args, **kwargs):
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("a listener's bug")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(cls, name, once)
    code, _ = run_with(tmp_path, targets=1)
    assert code == 1
    assert "1 listener error" in caplog.text


@needs_flowgentic
def test_a_decision_the_state_cannot_take_is_not_recorded(tmp_path, monkeypatch):
    """A call whose state change fails is refused before it is recorded: no record, no
    ``DecisionCommitted``, no number; the agent reads the refusal and goes on, and the run
    exits 1 for the error."""
    from impeccable.state import TargetState

    real, calls = TargetState.charge, []

    def charge(self, amount):
        calls.append(amount)
        if len(calls) == 3:  # the screen, a dock, then this dock
            raise ValueError("the state could not take it")
        return real(self, amount)

    monkeypatch.setattr(TargetState, "charge", charge)
    code, run_dir = run_with(tmp_path, targets=1)
    run, verdict = load_and_validate(run_dir)
    assert code == 1
    assert verdict.outcome == "valid", verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "stopped_lead"}
    committed = [e["decision_id"] for e in events_named(run, "DecisionCommitted")]
    assert committed == [r["decision_id"] for r in run.decisions]
    (rejected,) = events_named(run, "DecisionRejected")
    assert rejected["action"] == "dock" and "the state could not take it" in rejected["reason"]


@needs_flowgentic
def test_warmup_task_failures_are_logged(tmp_path, monkeypatch, caplog):
    """A warm-up task that fails is logged, one warning each, and the run goes on."""
    import impeccable.agents as agents
    from impeccable.workers import run_tool

    calls = []

    def cold(inp):
        calls.append(inp["tool"])
        if len(calls) <= len(agents.TASKS):  # the warm-up's tasks run first
            raise RuntimeError("cold node")
        return run_tool(inp)

    monkeypatch.setattr(agents, "run_tool", cold)
    code, run_dir = run_with(tmp_path, targets=1)
    assert code == 0
    warned = [r for r in caplog.records if "warm-up task" in r.getMessage()]
    assert len(warned) == len(agents.TASKS) and all("cold node" in r.getMessage() for r in warned)
    tasks = json.loads((run_dir / "warmup.json").read_text())["tasks"]
    assert [t["outcome"] for t in tasks] == ["error"] * len(agents.TASKS)


# ---- replays, pairs, admission limits, delays and deadlines, through the script

# A send in flight at the deadline: T0's docks are held HELD's seconds, and the run's deadline
# passes CUT_AT seconds after its start (run_once's, engine build and warm-up included). The
# margins: T0's dock job starts about 0.6 s after the start on a laptop, so the cut comes about
# 4.4 s after it (a start-up 8 times slower still passes); the docks end at least 8 s after the
# start, so at least 3 s after the cut, however slow the start-up. The engine's shutdown waits
# for the held threads, so such a run takes about 9 s.
HELD, CUT_AT = "dock:T0:8", 5


def _options(run_dir, admit, delay, deadline) -> list[str]:
    argv = ["--run-dir", str(run_dir)]
    for flag, value in (("--admit", admit), ("--delay", delay), ("--deadline", deadline)):
        if value is not None:
            argv += [flag, str(value)]
    return argv


def fixture_run(run_dir, *, targets, admit=None, delay=None, deadline=None, extra=()):
    """A fixture run of small.yaml with ``targets`` targets through the script's ``run``, which
    exits 0; its directory."""
    from miniapp_impeccable import main

    argv = ["run", "--config", SMALL_PATH, "--planner", "fixture", "--targets", str(targets)]
    assert main([*argv, *_options(run_dir, admit, delay, deadline), *extra]) == 0
    return run_dir


def replay_run(run_dir, live, *, admit=None, delay=None, deadline=None):
    """A replay of the run ``live`` through the script's ``run --replay``, which exits 0; its
    directory."""
    from miniapp_impeccable import main

    assert main(["run", "--replay", str(live), *_options(run_dir, admit, delay, deadline)]) == 0
    return run_dir


def target_ended(run_dir) -> list[dict]:
    from impeccable.metrics import load_run

    return events_named(load_run(run_dir), "TargetEnded")


def edited_copy(live, **changes):
    """A copy of the run ``live`` whose recorded config has ``changes`` (run.json's ``seed`` and
    ``config_hash`` follow): a live run that did not happen so."""
    import dataclasses
    import shutil

    import yaml
    from impeccable.config import config_hash
    from impeccable.manifest import read_run_json, write_run_json

    copy = live.parent / f"{live.name}.edited"
    shutil.copytree(live, copy)
    cfg = dataclasses.replace(load(copy / "config.yaml"), **changes)
    (copy / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
    manifest = read_run_json(copy / "run.json")
    manifest.update(seed=cfg.seed, config_hash=config_hash(cfg))
    write_run_json(copy / "run.json", manifest)
    return copy


def cut(run_dir, *, keep_decisions):
    """``run_dir`` as a run cut short (a preempted job) leaves it: its first ``keep_decisions``
    decisions, and run.json without ``ended``."""
    from impeccable.manifest import read_run_json, write_run_json

    path = run_dir / "decisions.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:keep_decisions]))
    manifest = read_run_json(run_dir / "run.json")
    del manifest["ended"]
    write_run_json(run_dir / "run.json", manifest)


def verdict_of(capsys, *dirs):
    """``validate DIR [REPLAY]`` through the script: its exit status and the JSON it printed."""
    from miniapp_impeccable import main

    capsys.readouterr()
    code = main(["validate", *map(str, dirs)])
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture(scope="module")
def cut_live(tmp_path_factory):
    """A live run of two targets, one admitted at a time, that its deadline cut with T0's dock
    job in flight (its docks held); shared by the tests that only read it."""
    live = tmp_path_factory.mktemp("cut") / "live"
    return fixture_run(live, targets=2, admit=1, delay=HELD, deadline=CUT_AT)


def assert_cut_ends_before_run_ended(run) -> None:
    """In a run its deadline cut with T0's docks running: ``RunEnded`` is the trace's last
    event, in the file and in time; every dock is a ``TaskFailed`` (``cancelled``, reason
    ``deadline``) before it; and nothing in the trace spells it ``canceled``."""
    (ended,) = events_named(run, "RunEnded")
    assert run.events[-1] is ended
    assert ended["t_mono_ns"] == max(e["t_mono_ns"] for e in run.events)
    docks = [f"{r['decision_id']}/task" for r in run.decisions if r["tool"] == "dock"]
    failed = {e["logical_task_id"]: e for e in events_named(run, "TaskFailed")}
    assert docks and set(docks) <= set(failed)
    for lid in docks:
        e = failed[lid]
        assert (e["outcome"], e["reason"]) == ("cancelled", "deadline"), e
        assert e["t_mono_ns"] < ended["t_mono_ns"]
    assert not [e for e in events_named(run, "TaskDone") if e["logical_task_id"] in docks]
    spelled = {e.get(k) for e in run.events for k in ("outcome", "reason")}
    assert "canceled" not in spelled and "cancelled" in spelled


@needs_flowgentic
def test_replay_pair_valid(tmp_path, capsys):
    """A live run of two targets and its replay (``run --replay``) with one target admitted at a
    time: a valid pair. The replay takes the recorded config, names the live run by its id and
    shares its pair id; ``validate`` prints its verdict as one JSON object and exits 0."""
    from impeccable.validate import validate_pair

    live = fixture_run(tmp_path / "live", targets=2, admit=2)
    rep = replay_run(tmp_path / "rep", live, admit=1)
    assert validate_pair(live, rep).outcome == "valid"
    first, second = (json.loads((d / "run.json").read_text()) for d in (live, rep))
    assert second["replay_of"] == first["run_id"] and second["pair_id"] == first["pair_id"]
    assert (second["mode"], second["admit"], first["admit"]) == ("replay", 1, 2)
    assert second["outcomes"] == first["outcomes"]
    assert verdict_of(capsys, live, rep) == (0, {"outcome": "valid", "reasons": []})
    assert verdict_of(capsys, rep) == (0, {"outcome": "valid", "reasons": []})


@needs_flowgentic
def test_delay_holds_only_its_target(tmp_path):
    """``--delay TOOL:TARGET:SECONDS`` holds that tool's tasks of one target: the delayed target
    ends last, in the live run as in its replay delayed on the other target. The delay is in the
    task's ``work``, which its hash leaves out, so the pair is valid; run.json records
    it."""
    from impeccable.metrics import load_run
    from impeccable.validate import validate_pair

    live = fixture_run(tmp_path / "live", targets=2, admit=2, delay="esmacs_cg:T0:0.5")
    rep = replay_run(tmp_path / "rep", live, admit=2, delay="esmacs_cg:T1:0.5")

    def ends(run_dir):
        return [e["target"] for e in sorted(target_ended(run_dir), key=lambda e: e["t_mono_ns"])]

    assert ends(live) == ["T1", "T0"] and ends(rep) == ["T0", "T1"]
    v = validate_pair(live, rep)
    assert v.outcome == "valid", v.reasons
    run = load_run(live)
    assert run.manifest["delay"] == {"tool": "esmacs_cg", "target": "T0", "seconds": 0.5}
    inputs = {lid: res["input"] for lid, res in run.results.items() if "input" in res}
    held = {lid for lid, inp in inputs.items() if inp["work"].get("delay_s")}
    cg = {lid for lid, inp in inputs.items() if inp["tool"] == "esmacs_cg"}
    assert held == {lid for lid in cg if lid.startswith("T0/")} and held
    assert {inputs[lid]["work"]["delay_s"] for lid in held} == {0.5}


@needs_flowgentic
def test_replay_mismatch_invalidates(tmp_path, capsys):
    """A replay of a live run whose recorded seed was changed after it ran sees other evidence:
    its target ends ``replay_mismatch`` and the pair is invalid (``validate`` exits 1)."""
    from impeccable.metrics import load_run
    from impeccable.validate import validate_pair

    live = fixture_run(tmp_path / "live", targets=1)
    rep = replay_run(tmp_path / "rep", edited_copy(live, seed=2))
    assert load_run(rep).manifest["outcomes"]["T0"] == "replay_mismatch"
    assert validate_pair(live, rep).outcome == "invalid"
    code, said = verdict_of(capsys, live, rep)
    assert (code, said["outcome"]) == (1, "invalid") and said["reasons"]


@needs_flowgentic
def test_cut_run_is_incomplete(tmp_path):
    """A run cut short (a preempted job) is incomplete. ``--skip-complete`` sets it aside under
    ``<dir>.cut-1`` and runs it afresh; a run that ended is not run again."""
    from impeccable.validate import validate_run
    from miniapp_impeccable import main

    live = fixture_run(tmp_path / "live", targets=2)
    cut(live, keep_decisions=5)
    assert validate_run(live).outcome == "incomplete"
    argv = ["run", "--config", SMALL_PATH, "--planner", "fixture", "--targets", "2"]
    argv += ["--run-dir", str(live), "--skip-complete"]
    assert main(argv) == 0
    assert (tmp_path / "live.cut-1").is_dir() and validate_run(live).outcome == "valid"
    assert main(argv) == 0
    assert not (tmp_path / "live.cut-2").exists()


@needs_flowgentic
def test_skip_complete_sets_aside_a_directory_without_run_json(tmp_path, capsys):
    """A run cut before it wrote run.json is set aside too, under the first free
    ``.cut-<n>``; without ``--skip-complete`` a directory that holds a run is refused."""
    from impeccable.validate import validate_run
    from miniapp_impeccable import main

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("half written")
    (tmp_path / "run.cut-1").mkdir()
    fixture_run(run_dir, targets=1, extra=["--skip-complete"])
    assert (tmp_path / "run.cut-2" / "config.yaml").read_text() == "half written"
    assert validate_run(run_dir).outcome == "valid"
    argv = ["run", "--config", SMALL_PATH, "--targets", "1", "--run-dir", str(run_dir)]
    capsys.readouterr()
    assert main(argv) == 2
    assert "holds a run already" in capsys.readouterr().err


@needs_flowgentic
def test_deadline_outcome(tmp_path, cut_live):
    """``--deadline`` ends the run's open targets ``deadline``, and the run ends (exit 0, run.json
    ``ended``), valid. T0's dock job is in flight at the deadline (its docks held by a delay):
    the job is a ``TaskFailed`` (``cancelled``, ``reason="deadline"``) and no report; T1, never
    admitted, makes no decision; each ``TargetEnded`` says the run's own deadline ended it. The
    replay ends each target where the live run ended it, ``deadline``, with that
    reason, and the pair passes."""
    from impeccable.metrics import LIVE_ENDED, OWN_DEADLINE, load_run
    from impeccable.run import PASSING
    from impeccable.validate import validate_pair, validate_run

    live = cut_live
    run = load_run(live)
    assert run.manifest["outcomes"] == {"T0": "deadline", "T1": "deadline"}
    assert run.manifest["ended"] is not None
    v = validate_run(live)
    assert v.outcome in PASSING, v.reasons
    sends = [e for e in events_named(run, "TaskFailed") if e["action"] == "send"]
    said = [(e["logical_task_id"], e["outcome"], e["reason"]) for e in sends]
    assert said == [("T0/d1", "cancelled", "deadline")]
    assert "T0/d1/report" not in run.results
    assert [r["decision_id"] for r in run.decisions if r["tool"] == "send"] == ["T0/d1"]
    assert not [r for r in run.decisions if r["target"] == "T1"]
    assert {e["target"]: e["reason"] for e in target_ended(live)} == {
        "T0": OWN_DEADLINE,
        "T1": OWN_DEADLINE,
    }
    rep = replay_run(tmp_path / "rep", live)
    assert load_run(rep).manifest["outcomes"] == run.manifest["outcomes"]
    said = LIVE_ENDED.format("deadline")
    assert {e["target"]: e["reason"] for e in target_ended(rep)} == {"T0": said, "T1": said}
    v = validate_pair(live, rep)
    assert v.outcome in PASSING, v.reasons


def stopped_while_docking(script, run_dir, sig) -> tuple[int, str]:
    """``script run`` (``miniapp_impeccable.py``'s command line) on small.yaml's first two
    targets, one admitted at a time, T0's docks held 3 s, in a process of its own, sent ``sig``
    once T0's first dock is committed: its exit status and its output."""
    import subprocess

    argv = [sys.executable, str(script), "run", "--config", SMALL_PATH, "--targets", "2"]
    argv += ["--admit", "1", "--delay", "dock:T0:3", "--run-dir", str(run_dir)]
    log = run_dir.with_name(f"{run_dir.name}.log")
    with log.open("w") as out:
        proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT)
        try:
            decisions, until = run_dir / "decisions.jsonl", time.monotonic() + 120
            while not (decisions.exists() and '"tool":"dock"' in decisions.read_text()):
                assert proc.poll() is None, log.read_text()
                assert time.monotonic() < until, "the run never docked"
                time.sleep(0.05)
            proc.send_signal(sig)
            code = proc.wait(timeout=120)
        finally:
            if proc.poll() is None:
                proc.kill()
    return code, log.read_text()


@needs_flowgentic
@pytest.mark.parametrize("signame", ["SIGINT", "SIGTERM"])
def test_an_interrupted_run_has_not_ended(tmp_path, signame):
    """A run stopped from outside is not finished: SIGINT (what an outer time limit may
    send) or SIGTERM while T0's docks run makes the run cancel its targets (T0 ends
    ``interrupted``; T1, waiting for admission, never starts), shut the engine and the telemetry
    down, keep what it wrote, and exit 128 + the signal's number without marking run.json
    ``ended``. AsyncFlow's engine takes SIGTERM too, so Python's default (end the process at
    once) does not apply. ``--skip-complete`` then sets the run aside and runs afresh."""
    import signal

    from impeccable.metrics import load_run
    from impeccable.run import INTERRUPTED
    from impeccable.validate import validate_run

    sig = signal.Signals[signame]

    run_dir = tmp_path / "run"
    code, said = stopped_while_docking(EXAMPLE / "miniapp_impeccable.py", run_dir, sig)
    assert code == 128 + sig, said
    run = load_run(run_dir)
    assert "ended" not in run.manifest and validate_run(run_dir).outcome == "incomplete"
    assert [r["tool"] for r in run.decisions][:2] == ["screen", "send"]
    assert [e["target"] for e in events_named(run, "TargetStarted")] == ["T0"]
    assert [e["outcome"] for e in target_ended(run_dir)] == [INTERRUPTED]
    assert {e["reason"] for e in events_named(run, "TaskFailed")} == {"cancelled"}
    assert "target T1 failed" not in said
    (ended,) = events_named(run, "RunEnded")
    assert run.events[-1] is ended
    fixture_run(run_dir, targets=2, extra=["--skip-complete"])
    assert "ended" not in json.loads((tmp_path / "run.cut-1" / "run.json").read_text())
    assert validate_run(run_dir).outcome == "valid"


# miniapp_impeccable.py's command line on a backend that installs its own handlers of the run's
# stop signals when it is built and when it is first given tasks (a RHAPSODY backend that was not
# started before starts then), as a runtime might.
GRABBING = """
import signal
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, {example!r})
import miniapp_impeccable
from impeccable import run
from rhapsody.backends import ConcurrentExecutionBackend


def taken(signum, frame):
    print(f"the backend took {{signal.Signals(signum).name}}", flush=True)


def take_the_signals():
    for signum in run.STOP_SIGNALS:
        signal.signal(signum, taken)


class Grabbing(ConcurrentExecutionBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        take_the_signals()
        self.given = False

    async def submit_tasks(self, tasks):
        if not self.given:
            self.given = True
            take_the_signals()
        return await super().submit_tasks(tasks)


async def make_backend(runtime, cfg):
    return await Grabbing(ThreadPoolExecutor(max_workers=cfg.workers))


run.make_backend = make_backend
sys.exit(miniapp_impeccable.main(sys.argv[1:]))
"""


@needs_flowgentic
def test_the_runs_stop_signals_win_over_its_backends(tmp_path):
    """Whatever handlers of the stop signals its backend installs, when built or when first
    given tasks (the warm-up's), the run's own are the ones that run: SIGTERM while T0 docks
    stops the run, which exits 128 + 15 without marking run.json ``ended``, and the backend's
    handler never runs. The run installs its handlers after the engine is created and again
    after the warm-up."""
    import signal

    from impeccable.metrics import load_run
    from impeccable.validate import validate_run

    script = tmp_path / "grabbing.py"
    script.write_text(GRABBING.format(example=str(EXAMPLE)))
    run_dir = tmp_path / "run"
    code, said = stopped_while_docking(script, run_dir, signal.SIGTERM)
    assert "the backend took" not in said, said
    assert code == 128 + signal.SIGTERM, said
    assert "ended" not in load_run(run_dir).manifest
    assert validate_run(run_dir).outcome == "incomplete"


# A Dragon pool worker running tasks as RHAPSODY's ``worker_main`` does: each call loaded as one
# pickle, the function first, then ``(token, args, kwargs, out, err, inline)``; run by
# ``run_task``; its result packed by ``pack``. RHAPSODY's worker module is loaded from its file,
# as the backend sends it to its workers by value, so nothing else of RHAPSODY is imported.
WORKER = """
import importlib.util
import io
import pickle
import sys

spec = importlib.util.spec_from_file_location("worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
with open(sys.argv[2], "rb") as f:
    calls = pickle.load(f)
results = []
for uid, fn_data, rest in calls:
    loader = pickle.Unpickler(io.BytesIO(fn_data + rest))
    try:
        fn = loader.load()
        token, args, kwargs, out, err, inline = loader.load()
    except BaseException as exc:
        results.append(worker.pack((worker.DONE, 0, uid, False, exc, "", "", ""), 4))
        continue
    ok, value, tb, out, err = worker.run_task(token, fn, args, kwargs, out, err, inline)
    results.append(worker.pack((worker.DONE, 0, uid, ok, value, tb, out, err), 4))
with open(sys.argv[3], "wb") as f:
    pickle.dump(results, f)
"""


@needs_flowgentic
def test_the_tasks_cross_a_process_boundary(tmp_path, monkeypatch):
    """With the Dragon runtime a task body runs in a pool worker, another process. A fixture
    run's first task of each tool, as its backend is given it (the function as Flowgentic and
    AsyncFlow wrap ``run_tool``, its arguments), goes through RHAPSODY's Dragon serializer
    (cloudpickle, by ``FunctionPickles.dumps_call`` as ``DragonNativeExecutionBackend``'s
    ``build_task`` calls it) to a fresh interpreter that runs it as a pool worker does. With the
    example's folder on its PYTHONPATH, each gives back the result ``run_tool`` gives here, with
    nothing on stderr, dated in the worker's process on the driver's clock domain, within the
    worker's lifetime on the driver's monotonic clock. Without that folder no task loads: the
    workers need it.

    It follows RHAPSODY 0.8.0's private modules: ``_function_pickles.FunctionPickles`` and
    ``_dragon_native_worker`` (its ``run_task``, ``pack`` and ``DONE``, and the call's 6-tuple and
    the result's 8-tuple). It skips on a RHAPSODY without them (the ``workflow`` extra allows
    0.7)."""
    import os
    import pickle
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import cloudpickle
    from impeccable import run
    from impeccable.clock import now
    from impeccable.workers import TOOLS, run_tool
    from rhapsody.backends import ConcurrentExecutionBackend

    _dragon_native_worker = pytest.importorskip("rhapsody.backends.execution._dragon_native_worker")
    pickles_module = pytest.importorskip("rhapsody.backends.execution._function_pickles")
    FunctionPickles = pickles_module.FunctionPickles

    given = {}  # tool -> (uid, function, args, kwargs) of its first task

    class Recording(ConcurrentExecutionBackend):
        async def submit_tasks(self, tasks):
            for task in tasks:
                tool = task["args"][0]["inp"]["tool"]
                call = (task["uid"], task["function"], task["args"], task["kwargs"])
                given.setdefault(tool, call)
            return await super().submit_tasks(tasks)

    async def make_backend(runtime, cfg):
        return await Recording(ThreadPoolExecutor(max_workers=cfg.workers))

    monkeypatch.setattr(run, "make_backend", make_backend)
    fixture_run(tmp_path / "live", targets=1)
    assert set(given) == set(TOOLS)

    pickles = FunctionPickles()
    calls = [
        (uid, *pickles.dumps_call(fn, (f"token.{uid}", args, kwargs, None, None, True)))
        for uid, fn, args, kwargs in given.values()
    ]
    sent = tmp_path / "calls.pickle"
    sent.write_bytes(pickle.dumps(calls))

    def in_a_worker(pythonpath: str | None) -> dict:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        if pythonpath is not None:
            env["PYTHONPATH"] = pythonpath
        back = tmp_path / "results.pickle"
        argv = [sys.executable, "-c", WORKER, _dragon_native_worker.__file__, str(sent), str(back)]
        proc = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, timeout=120)
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")
        results = {}
        for raw in pickle.loads(back.read_bytes()):
            _, _, uid, ok, value, tb, _, err = cloudpickle.loads(raw)
            results[uid] = (ok, cloudpickle.loads(value), tb, err)
        return results

    before = time.monotonic_ns()
    results = in_a_worker(str(EXAMPLE))
    after, here = time.monotonic_ns(), now()
    for uid, _, args, _ in given.values():
        ok, out, tb, err = results[uid]
        assert ok, tb
        assert err == ""
        kept = ("value", "payload_hash", "input_hash")
        expected = run_tool(**args[0])
        assert {k: out[k] for k in kept} == {k: expected[k] for k in kept}
        for stamp in (out["started"], out["ready"]):
            assert stamp["clock_domain"] == here["clock_domain"]
            assert stamp["pid"] != os.getpid()
            assert before <= stamp["t_mono_ns"] <= after

    for ok, error, _, _ in in_a_worker(None).values():
        assert not ok
        assert isinstance(error, ModuleNotFoundError) and error.name == "impeccable", error


@needs_flowgentic
def test_a_cut_run_ends_with_run_ended(cut_live):
    """The deadline cut T0's docks while they ran. The engine is shut down before ``RunEnded``,
    so ``RunEnded`` is the trace's last event, and each cut dock's ``TaskFailed`` (spelled
    ``cancelled``, as everything cancelled in the trace is) comes before it."""
    from impeccable.metrics import load_run

    assert_cut_ends_before_run_ended(load_run(cut_live))


@needs_flowgentic
@pytest.mark.parametrize("how", ["coordinator_invalid", "executor_invalid", "worker_failed"])
def test_replay_ends_a_target_where_its_live_run_ended(tmp_path, monkeypatch, how):
    """A live target that ended without a final decision (its coordinator's or its
    executor's replies stayed invalid; a worker failed) ends the same way in the replay once its
    agent has used every recorded decision, with the reason "replay: live ended here (...)",
    not as a mismatch; the pair passes."""
    import impeccable.agents as agents
    from impeccable.metrics import LIVE_ENDED, load_run
    from impeccable.run import PASSING
    from impeccable.validate import validate_pair

    makers, targets = {}, 1
    if how == "coordinator_invalid":
        makers["coordinator"], targets = fixture_fleet_with(TextOnlyFor("T1")), 2
        ended = {"T1": "planner_invalid_output"}
    elif how == "executor_invalid":
        makers["executor"] = fixture_fleet_with(TextOnlyFor("T0/d1"))
        ended = {"T0": "planner_invalid_output"}
    else:
        monkeypatch.setattr(agents, "run_tool", breaking_first_dock("error"))
        ended = {"T0": "worker_failed"}
    code, live = run_with(tmp_path, targets=targets, **makers)
    monkeypatch.undo()
    outcomes = load_run(live).manifest["outcomes"]
    assert code == 0 and {t: outcomes[t] for t in ended} == ended
    rep = replay_run(tmp_path / "rep", live)
    assert load_run(rep).manifest["outcomes"] == outcomes
    reasons = {e["target"]: e["reason"] for e in target_ended(rep)}
    assert reasons == {t: LIVE_ENDED.format(ended[t]) if t in ended else "" for t in outcomes}
    v = validate_pair(live, rep)
    assert v.outcome in PASSING, v.reasons


@needs_flowgentic
def test_a_replay_cut_by_its_own_deadline_is_incomplete(tmp_path, capsys):
    """A replay whose own ``--deadline`` fires before its targets' records ran out
    ends them ``deadline``; the replay is a valid run, but the pair is ``incomplete`` with the
    reason "replay cut by its own deadline", never valid or invalid, and what the cut replay
    did not do is not compared."""
    from impeccable.metrics import OWN_DEADLINE, load_run
    from impeccable.run import PASSING
    from impeccable.validate import (
        REPLAY_CUT,
        SAME_DECISIONS,
        SAME_OUTCOMES,
        SAME_TASKS,
        validate_pair,
        validate_run,
    )

    live = fixture_run(tmp_path / "live", targets=2, admit=1)
    rep = replay_run(tmp_path / "rep", live, delay=HELD, deadline=CUT_AT)
    assert load_run(rep).manifest["outcomes"] == {"T0": "deadline", "T1": "deadline"}
    assert_cut_ends_before_run_ended(load_run(rep))
    assert {e["reason"] for e in target_ended(rep)} == {OWN_DEADLINE}
    assert validate_run(rep).outcome in PASSING
    v = validate_pair(live, rep)
    assert v.outcome == "incomplete", v.reasons
    assert [r for r in v.reasons if r.startswith(REPLAY_CUT)] == [
        f"{REPLAY_CUT}: T0",
        f"{REPLAY_CUT}: T1",
    ]
    assert not [r for r in v.reasons if r.startswith((SAME_DECISIONS, SAME_TASKS, SAME_OUTCOMES))]
    code, said = verdict_of(capsys, live, rep)
    assert (code, said["outcome"]) == (1, "incomplete")


@needs_flowgentic
def test_run_records_its_options(tmp_path):
    """``--seed`` replaces the config's seed; ``--label``, ``--runtime``, the allocation file's
    JSON (its nulls kept) and the delay are recorded in run.json, and the delay is in the
    delayed tasks' ``work``. A deadline that does not pass changes nothing."""
    from impeccable.run import PASSING

    alloc = tmp_path / "allocation.json"
    given = {"cpus": 8, "gpus": None, "gpu_name": None, "node": "n1", "job_id": None}
    alloc.write_text(json.dumps(given))
    extra = ["--seed", "7", "--label", "b1-live", "--runtime", "concurrent"]
    extra += ["--allocation-file", str(alloc)]
    run_dir = fixture_run(
        tmp_path / "run", targets=1, delay="screen:T0:0.01", deadline=300, extra=extra
    )
    run, verdict = load_and_validate(run_dir)
    assert verdict.outcome in PASSING, verdict.reasons
    assert "deadline" not in run.manifest["outcomes"].values()
    assert [e["reason"] for e in events_named(run, "TargetEnded")] == [""]
    m = run.manifest
    assert (m["seed"], run.config.seed, m["label"], m["runtime"]) == (7, 7, "b1-live", "concurrent")
    assert m["allocation"] == given
    assert m["delay"] == {"tool": "screen", "target": "T0", "seconds": 0.01}
    screens = [res for lid, res in run.results.items() if lid.endswith("/ml1")]
    assert screens and all(res["input"]["work"]["delay_s"] == 0.01 for res in screens)


def test_run_refuses_bad_options_before_anything_runs(tmp_path, capsys):
    """``run`` refuses, with exit status 2 and the reason, before it writes anything: an
    allocation file that is missing, not JSON or without its keys; a delay that is not
    ``TOOL:TARGET:SECONDS``, names no task tool or no target of the run; no ``--config`` nor
    ``--replay``; ``--replay`` with an option the recorded run fixes; the replay of a run
    that has not ended. And the live planner's options: ``--planner live`` without the
    endpoints or key file, or with one that is missing, empty or not a list of URLs; those files
    with another planner or a replay; an OpenRouter coordinator without its model, key file or
    provider, or with another planner; its options without it. No message shows a key."""
    from miniapp_impeccable import main

    run_dir = tmp_path / "run"
    bad_json, keyless = tmp_path / "bad.json", tmp_path / "keyless.json"
    bad_json.write_text("{cpus")
    keyless.write_text(json.dumps({"cpus": 8}))
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    (unfinished / "run.json").write_text(json.dumps({"run_id": "fixture-1"}))
    live = ["run", "--config", SMALL_PATH, "--run-dir", str(run_dir)]
    replay = ["run", "--replay", str(unfinished), "--run-dir", str(run_dir)]
    endpoints, key, empty = tmp_path / "endpoints", tmp_path / "api-key", tmp_path / "empty"
    not_urls, two_keys = tmp_path / "not-urls", tmp_path / "two-keys"
    endpoints.write_text("http://127.0.0.1:9/v1\n")
    key.write_text("fake-secret-1\n")
    empty.write_text("\n")
    not_urls.write_text("127.0.0.1:9\n")
    two_keys.write_text("fake-secret-1\nfake-secret-2\n")
    files = ["--endpoints-file", str(endpoints), "--api-key-file", str(key)]
    planner = [*live, "--planner", "live"]
    router = ["--coordinator", "openrouter", "--coordinator-model", "qwen/qwen3-8b"]
    router += ["--coordinator-key-file", str(key), "--coordinator-provider", "deepinfra"]
    cases = [
        (planner, "--endpoints-file and --api-key-file"),
        ([*planner, "--endpoints-file", str(endpoints)], "--api-key-file"),
        ([*planner, "--api-key-file", str(key)], "--endpoints-file"),
        ([*planner, *files[:2], "--api-key-file", str(tmp_path / "none")], "none"),
        ([*planner, *files[:2], "--api-key-file", str(empty)], "empty"),
        ([*planner, *files[:2], "--api-key-file", str(two_keys)], "one line"),
        ([*planner, "--endpoints-file", str(empty), *files[2:]], "no endpoint"),
        ([*planner, "--endpoints-file", str(not_urls), *files[2:]], "line 1"),
        ([*live, "--planner", "fixture", *files], "--planner live"),
        ([*live, *files], "--planner live"),
        ([*replay, *files], "--endpoints-file"),
        ([*live, "--planner", "fixture", *router], "--planner live"),
        ([*planner, *files, *router[:2]], "--coordinator-model"),
        ([*planner, *files, *router[:4]], "--coordinator-key-file"),
        ([*planner, *files, *router[:6]], "--coordinator-provider"),
        ([*planner, *files, *router[:6], "--coordinator-provider", ","], "--coordinator-provider"),
        ([*planner, *files, *router[2:]], "--coordinator openrouter"),
        (
            [*planner, *files, *router[:4], "--coordinator-key-file", str(empty), *router[6:]],
            "empty",
        ),
        (
            [*planner, *files, *router[:4], "--coordinator-key-file", str(two_keys), *router[6:]],
            "one line",
        ),
        ([*replay, *router], "--coordinator"),
    ]
    cases += [
        ([*live, "--allocation-file", str(tmp_path / "none.json")], "none.json"),
        ([*live, "--allocation-file", str(bad_json)], "bad.json"),
        ([*live, "--allocation-file", str(keyless)], "gpus"),
        ([*live, "--delay", "dock:T0"], "TOOL:TARGET:SECONDS"),
        ([*live, "--delay", "docking:T0:1"], "docking"),
        ([*live, "--delay", "dock:T9:1"], "T9"),
        ([*live, "--delay", "dock:T0:-1"], "-1"),
        (["run", "--run-dir", str(run_dir)], "--config or --replay"),
        ([*replay, "--config", SMALL_PATH], "--config"),
        ([*replay, "--planner", "fixture"], "--planner"),
        ([*replay, "--seed", "3"], "--seed"),
        ([*replay, "--targets", "1"], "--targets"),
        (replay, "has not ended"),
    ]
    for argv, reason in cases:
        capsys.readouterr()
        assert main(argv) == 2, argv
        err = capsys.readouterr().err
        assert reason in err, argv
        assert "fake-secret" not in err, argv
        assert not run_dir.exists(), argv


# ---- analysis and figures


needs_matplotlib = pytest.mark.skipif(
    not _installed("matplotlib"), reason="needs matplotlib (the plot extra)"
)


def read_rows(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@needs_flowgentic
@needs_matplotlib
def test_analyze_and_plot(tmp_path):
    from miniapp_impeccable import main

    live = fixture_run(tmp_path / "live", targets=2)
    rep = replay_run(tmp_path / "rep", live)
    assert main(["analyze", str(live), str(rep), "--out", str(tmp_path / "d")]) == 0
    m = read_rows(tmp_path / "d" / "metrics.csv")
    ids = {"EDec1", "EDec2", "ED6", "EC4", "EW1", "ER3_core_h", "ER3_accel_h", "A2", "A8"}
    assert ids <= {r["metric"] for r in m}
    assert "planner backend: fixture" in (tmp_path / "d" / "report.md").read_text()
    assert main(["plot", str(tmp_path / "d")]) == 0
    assert (tmp_path / "d" / "timeline.png").exists()
    assert (tmp_path / "d" / "settings.csv").exists()


def _renamed(run_dir, run_id):
    """``run_dir``'s run as another execution: its own run and pair ids."""
    from impeccable.manifest import read_run_json, write_run_json

    manifest = read_run_json(run_dir / "run.json")
    manifest.update(run_id=run_id, pair_id=run_id)
    write_run_json(run_dir / "run.json", manifest)


@needs_flowgentic
def test_analyze_reruns_the_validator_and_leaves_out_what_fails(tmp_path):
    """Four attempted runs: a fixture run, its replay, a run cut short (incomplete) and a run
    whose recorded result was changed afterwards (invalid). analyze re-runs the validator, so a
    verdict file beside the cut run saying ``valid`` changes nothing. The two that fail are in
    runs.csv and the report's exclusions, with why, and give no decision rows nor numbers: the
    setting's EW1 counts one run although three runs share its setting."""
    import shutil

    from miniapp_impeccable import main

    live = fixture_run(tmp_path / "live", targets=1)
    rep = replay_run(tmp_path / "rep", live)
    short, bad = tmp_path / "short", tmp_path / "bad"
    shutil.copytree(live, short)
    shutil.copytree(live, bad)
    cut(short, keep_decisions=5)
    _renamed(short, "fixture-short")
    _renamed(bad, "fixture-bad")
    (tmp_path / "short.verdict.json").write_text('{"outcome": "valid", "reasons": []}')
    screen = bad / "results" / "T0" / "d0" / "ml1.json"
    res = json.loads(screen.read_text())
    res["output"]["value"]["top"][0][1] -= 1.0
    screen.write_text(json.dumps(res))

    out = tmp_path / "d"
    assert main(["analyze", *map(str, (live, rep, short, bad)), "--out", str(out)]) == 0
    runs = {Path(r["dir"]).name: r for r in read_rows(out / "runs.csv")}
    verdicts = {name: (r["validator"], r["included"]) for name, r in runs.items()}
    assert verdicts == {
        "live": ("valid", "true"),
        "rep": ("valid", "true"),
        "short": ("incomplete", "false"),
        "bad": ("invalid", "false"),
    }
    assert runs["short"]["excluded_because"].startswith("incomplete: run has not ended")
    assert "delivered evidence differs from its recorded result" in runs["bad"]["excluded_because"]
    assert runs["bad"]["ew1_s"] == ""
    ids = {runs["live"]["run_id"], runs["rep"]["run_id"]}
    assert {r["run_id"] for r in read_rows(out / "decisions.csv")} == ids
    setting = runs["live"]["setting"]
    assert runs["short"]["setting"] == runs["bad"]["setting"] == setting
    ew1 = [
        r
        for r in read_rows(out / "metrics.csv")
        if (r["scope"], r["metric"], r["setting"]) == ("setting", "EW1", setting)
    ]
    assert [r["n"] for r in ew1] == ["1"]
    (pair,) = read_rows(out / "pairs.csv")
    assert pair["validity"] == "valid" and pair["replay_run_id"] == runs["rep"]["run_id"]
    report = (out / "report.md").read_text()
    exclusions = report.split("## Exclusions")[1].split("\n## ")[0]
    assert "short" in exclusions and "bad" in exclusions and "/live" not in exclusions


@needs_flowgentic
def test_analyze_counts_a_run_given_twice_once(tmp_path):
    """The same run directory given twice: the second is a repeat, listed and left out. The
    run's warm-up is reported apart, from its own warmup.json: one task per task tool, and the
    report says that the model service's start-up is in no run's window."""
    from miniapp_impeccable import main

    live = fixture_run(tmp_path / "live", targets=1)
    out = tmp_path / "d"
    assert main(["analyze", str(live), str(live), "--out", str(out)]) == 0
    first, again = read_rows(out / "runs.csv")
    assert (first["included"], again["included"]) == ("true", "false")
    assert again["excluded_because"] == f"a repeat of run {first['run_id']}, given first as {live}"
    assert first["warmup_tasks"] == "5" and float(first["warmup_tasks_s"]) > 0
    assert first["warmup_model_calls"] == "2" and first["coverage_model_call"] == ""
    assert len({r["run_id"] for r in read_rows(out / "decisions.csv")}) == 1
    assert "The model service's start-up" in (out / "report.md").read_text()


@needs_flowgentic
def test_analyze_calls_a_deadline_cut_a_cut_not_a_failure(tmp_path, cut_live):
    """In the run its deadline cut with T0's docks running, runs.csv counts the docks as cut
    by the deadline, not as failed tasks."""
    from impeccable.metrics import load_run
    from miniapp_impeccable import main

    out = tmp_path / "d"
    assert main(["analyze", str(cut_live), "--out", str(out)]) == 0
    (row,) = read_rows(out / "runs.csv")
    docks = [r for r in load_run(cut_live).decisions if r["tool"] == "dock"]
    assert row["tasks_cut_deadline"] == str(len(docks)) and docks
    assert (row["tasks_failed"], row["tasks_invalid"], row["tasks_cancelled"]) == ("0", "0", "0")
    assert row["outcome_deadline"] == "2" and float(row["targets_per_s"]) == 0.0


def test_analyze_refuses_what_is_not_a_run_directory(tmp_path, capsys):
    from miniapp_impeccable import main

    capsys.readouterr()
    assert main(["analyze", str(tmp_path / "nowhere"), "--out", str(tmp_path / "d")]) == 2
    assert "nowhere" in capsys.readouterr().err and not (tmp_path / "d").exists()


def test_plot_refuses_a_directory_without_tables(tmp_path, capsys):
    from miniapp_impeccable import main

    capsys.readouterr()
    assert main(["plot", str(tmp_path)]) == 2
    assert "runs.csv" in capsys.readouterr().err


# ---- the live planner against a fake model server; the reference data; the probe


@pytest.fixture(scope="module")
def fixture_decisions(tmp_path_factory):
    """The decisions of a two-target fixture run of small.yaml: what the fake server answers."""
    import dataclasses

    from impeccable.decisions import DecisionLog
    from impeccable.run import run_once

    run_dir = tmp_path_factory.mktemp("fixture") / "run"
    assert run_once(dataclasses.replace(SMALL, targets=2), "fixture", run_dir) == 0
    return DecisionLog.read(run_dir / "decisions.jsonl")


@pytest.fixture
def fake_openai(tmp_path_factory, fixture_decisions):
    with FakeOpenAI(tmp_path_factory.mktemp("fleet"), fixture_decisions) as server:
        yield server


def live_argv(run_dir, server, *options, config=SMALL_PATH):
    """``run --planner live``, the files last."""
    return [
        "run",
        "--config",
        config,
        "--planner",
        "live",
        *options,
        "--run-dir",
        str(run_dir),
        "--endpoints-file",
        server.endpoints,
        "--api-key-file",
        server.key,
    ]


def config_file(tmp_path, **changes) -> str:
    """small.yaml with ``changes``, written into ``tmp_path``."""
    import dataclasses

    import yaml

    path = tmp_path / "config.yaml"
    cfg = dataclasses.replace(SMALL, **changes)
    path.write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
    return str(path)


def assert_no_key(directory, server) -> None:
    """No file under ``directory`` holds either of the fake server's keys."""
    for path in Path(directory).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            for secret in server.keys:
                assert secret.encode() not in data, path


DECIDED = ("decision_id", "tool", "args", "evidence_ids", "obs_hash")


def decided(records, target):
    return [{k: r[k] for k in DECIDED} for r in records if r["target"] == target]


@needs_flowgentic
def test_live_path_against_fake_server(tmp_path, fake_openai, fixture_decisions):
    """``run --planner live``: both levels' agents ask the endpoints' server (HTTPTransport),
    with the config's model and decoding and the key file's key, and make the fixture run's
    decisions on the same evidence. The run is valid; every ModelCall names the model the
    server reported; run.json's versions give each level's server (its model, root and vLLM
    version); no file of the run holds the key."""
    from miniapp_impeccable import main

    run_dir = tmp_path / "run"
    assert main(live_argv(run_dir, fake_openai, "--targets", "1")) == 0
    run, verdict = load_and_validate(run_dir)
    assert verdict.outcome == "valid", verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "stopped_lead"}
    calls = events_named(run, "ModelCall")
    assert calls and all(e["model"] == MODEL for e in calls)
    assert {e["actor"] for e in calls} == {"live", "warmup"}
    assert {e["provider"] for e in calls} == {"local"}
    assert decided(run.decisions, "T0") == decided(fixture_decisions, "T0")
    backend = {"coordinator": "live:local", "executor": "live:local"}
    assert run.manifest["planner_backend"] == backend
    server = {"models": [{"id": MODEL, "root": ROOT}], "vllm": VLLM}
    local = {"provider": "local", "model": SMALL.model, "servers": [server]}
    assert run.manifest["versions"]["model"] == {"coordinator": local, "executor": local}
    assert fake_openai.bodies and set(fake_openai.auth) == {"key"}
    for body in fake_openai.bodies:
        assert _decoding(body) == DECODING and body["model"] == SMALL.model
    warmup = json.loads((run_dir / "warmup.json").read_text())
    assert warmup["calls"] == {"coordinator": "ok", "executor": "ok"}
    assert warmup["reference"]["outcome"] == "ok" and (run_dir / "mcp-server.log").exists()
    assert_no_key(run_dir, fake_openai)


@needs_flowgentic
def test_analyze_links_every_live_decision_exactly(tmp_path, fake_openai):
    """In a live run, ``analyze`` finds each decision's model call by its agent, attempt and
    evidence ids, none by the time window, and the model-call coverage is complete."""
    from miniapp_impeccable import main

    run_dir, out = tmp_path / "run", tmp_path / "derived"
    assert main(live_argv(run_dir, fake_openai, "--targets", "2")) == 0
    assert main(["analyze", str(run_dir), "--out", str(out)]) == 0
    rows = read_rows(out / "decisions.csv")
    assert rows and {r["model_link"] for r in rows} == {"exact"}
    (row,) = read_rows(out / "runs.csv")
    assert float(row["coverage_model_call"]) == 1.0
    assert row["model_calls_linked_by_time"] == "0"


@needs_flowgentic
def test_service_failure_outcome(tmp_path, fake_openai):
    """A model service that fails every call of T0 (500: transient) ends T0
    ``planner_service_failed`` once small.yaml's outage (``outage_s`` 2) has passed, and T1
    goes on to its lead; the run is valid, end to end."""
    from miniapp_impeccable import main

    assert SMALL.outage_s == 2
    fake_openai.fail_always_for("T0")
    run_dir = tmp_path / "run"
    code = main(live_argv(run_dir, fake_openai, "--targets", "2"))
    run, verdict = load_and_validate(run_dir)
    assert run.manifest["outcomes"] == {"T0": "planner_service_failed", "T1": "stopped_lead"}
    assert code == 0 and verdict.outcome == "valid", verdict.reasons
    assert not [r for r in run.decisions if r["target"] == "T0"]


@needs_flowgentic
def test_openrouter_coordinator_against_fake_server(tmp_path, fake_openai, monkeypatch):
    """``--coordinator openrouter``: the coordinator's calls go to OpenRouter's base URL (the
    fake server here, by the module constant the tests patch), with the model, the provider
    pinned in order with fallbacks off, and OpenRouter's key; the executors' calls go to the
    endpoints. The coordinator's ModelCall carries the provider that served it,
    model/replies.jsonl the cost, run.json the model and the pinning, and ``analyze`` sums the
    cost."""
    import impeccable.transports as transports
    from miniapp_impeccable import main

    monkeypatch.setattr(transports, "OPENROUTER", fake_openai.url)
    router = [
        "--coordinator",
        "openrouter",
        "--coordinator-model",
        "qwen/qwen3-8b",
        "--coordinator-key-file",
        fake_openai.openrouter_key,
        "--coordinator-provider",
        "deepinfra,novita",
    ]
    run_dir, out = tmp_path / "run", tmp_path / "derived"
    assert main(live_argv(run_dir, fake_openai, "--targets", "1", *router)) == 0
    run, verdict = load_and_validate(run_dir)
    assert verdict.outcome == "valid", verdict.reasons
    backend = {"coordinator": "live:openrouter", "executor": "live:local"}
    assert run.manifest["planner_backend"] == backend
    calls = events_named(run, "ModelCall")
    coord = [e for e in calls if e["level"] == "coordinator"]
    assert coord and {(e["provider"], e["model"]) for e in coord} == {(PROVIDER, "qwen/qwen3-8b")}
    executor = {(e["provider"], e["model"]) for e in calls if e["level"] == "executor"}
    assert executor == {("local", MODEL)}
    pinned = {"order": ["deepinfra", "novita"], "allow_fallbacks": False}
    sent = list(zip(fake_openai.bodies, fake_openai.auth, strict=True))
    routed = [(b, a) for b, a in sent if "provider" in b]
    assert len(routed) == len(coord)
    assert all(b["provider"] == pinned and b["model"] == "qwen/qwen3-8b" for b, _ in routed)
    assert {a for _, a in routed} == {"openrouter_key"}
    assert {a for b, a in sent if "provider" not in b} == {"key"}
    lines = (run_dir / "model" / "replies.jsonl").read_text().splitlines()
    replies = [r for r in map(json.loads, lines) if r["level"] == "coordinator"]
    assert replies and all(r["cost"] == COST and r["provider"] == PROVIDER for r in replies)
    model = run.manifest["versions"]["model"]
    assert model["coordinator"] == {
        "provider": "openrouter",
        "model": "qwen/qwen3-8b",
        "pinned": ["deepinfra", "novita"],
        "allow_fallbacks": False,
    }
    server = {"models": [{"id": MODEL, "root": ROOT}], "vllm": VLLM}
    assert model["executor"]["servers"] == [server]
    assert main(["analyze", str(run_dir), "--out", str(out)]) == 0
    (row,) = read_rows(out / "runs.csv")
    assert float(row["openrouter_cost_usd"]) == pytest.approx(COST * len(replies))
    rows = read_rows(out / "decisions.csv")
    assert {r["level"] for r in rows} == {"coordinator", "executor"}
    assert {r["model_link"] for r in rows if r["level"] == "coordinator"} == {"exact"}
    assert {r["model_link"] for r in rows} == {"exact"}
    assert float(row["coverage_model_call"]) == 1.0
    assert row["model_calls_linked_by_time"] == "0"
    assert_no_key(run_dir, fake_openai)
    assert_no_key(out, fake_openai)


SNAPSHOT = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c"


@needs_flowgentic
@pytest.mark.parametrize(
    "path, kept",
    [
        (f"/fake/cache/hub/models--fake--Fake-Qwen-8B/snapshots/{SNAPSHOT}", SNAPSHOT),
        ("/fake/models/Fake-Qwen-8B", "Fake-Qwen-8B"),
    ],
    ids=["snapshot", "directory"],
)
def test_versions_record_no_filesystem_path(fake_openai, path, kept):
    """run.json's ``versions["model"]`` (``live.describe``) never holds a filesystem path: a
    server whose model's ``root``, or ``id``, is an absolute path is recorded by the snapshot
    hash when the path has ``snapshots/<hash>``, else by the path's last component. A root that
    is not a path (a repository id, as ``ROOT``) stays as it is."""
    from impeccable.live import LiveSetup, describe, read_endpoints, read_key

    fake_openai.models = [{"id": MODEL, "root": path}, {"id": path, "root": ROOT}]
    key = read_key(fake_openai.key, "--api-key-file")
    setup = LiveSetup(read_endpoints(fake_openai.endpoints), key)
    model = asyncio.run(describe(setup, SMALL))
    (server,) = model["executor"]["servers"]
    assert server["models"] == [{"id": MODEL, "root": kept}, {"id": kept, "root": ROOT}]
    assert "/fake" not in json.dumps(model)


@needs_flowgentic
@pytest.mark.parametrize("bound", ["its own", "the deadline"])
def test_a_hung_warmup_is_bounded(tmp_path, fake_openai, bound):
    """A model service that holds the warm-up calls. Without ``--deadline`` each warm-up call
    is cut at the warm-up's own bound, the config's ``timeout_s`` + ``outage_s``; with one, at
    the deadline. Either way the cut is logged and written to warmup.json, and the run goes on
    to its targets: past its own bound, T0 meets the service as it is (it answers) and reaches
    its lead; past the deadline, T0 ends ``deadline``."""
    from impeccable.run import PASSING
    from miniapp_impeccable import main

    fake_openai.hold("warmup", 120)
    run_dir = tmp_path / "run"
    if bound == "its own":
        config = config_file(tmp_path, timeout_s=1.0, outage_s=0.5)
        argv = live_argv(run_dir, fake_openai, "--targets", "1", config=config)
        outcome, said = "stopped_lead", "1.5 s"
    else:
        argv = live_argv(run_dir, fake_openai, "--targets", "1", "--deadline", "3")
        outcome, said = "deadline", "deadline"
    start = time.monotonic()
    code = main(argv)
    took = time.monotonic() - start
    run, verdict = load_and_validate(run_dir)
    assert run.manifest["outcomes"] == {"T0": outcome}
    assert code == 0 and verdict.outcome in PASSING, verdict.reasons
    calls = json.loads((run_dir / "warmup.json").read_text())["calls"]
    assert set(calls) == {"coordinator", "executor"}
    for level, text in calls.items():
        assert text.startswith(("timed out", "not sent")) and said in text, (level, text)
    assert took < 60, took  # the held calls would hold it 120 s


@needs_flowgentic
def test_compound_info_through_the_reference_service(tmp_path, fixture_decisions):
    """An executor's ``compound_info`` goes through Flowgentic's tool service to the reference
    MCP server, which the run started before its warm-up. On a compound of its job it
    answers ``compound_info_value`` for the target's seed, which the executor's next observation
    shows; it takes no decision and no budget (the run's decisions, budget in their hashes, are
    the fixture run's). On a compound not of the job it is refused, with a DecisionRejected,
    and the reason reaches the next observation. The run's records give both lookups, the
    refused one included (``measures.lookups``, from model/replies.jsonl)."""
    from impeccable.mcp_server import compound_info_value
    from impeccable.measures import lookups

    asked = {}

    def calls(job):
        cid = job.compounds[0]
        asked.update(cid=cid, seed=job.target.seed)
        return [("compound_info", {"compound": cid}), ("compound_info", {"compound": "c099999"})]

    looked = FirstReply(calls)
    code, run_dir = run_with(tmp_path, targets=1, executor=fixture_fleet_with(looked))
    run, verdict = load_and_validate(run_dir)
    assert code == 0 and verdict.outcome == "valid", verdict.reasons
    assert run.manifest["outcomes"] == {"T0": "stopped_lead"}
    assert looked.agent == "T0/d1"
    want = json.dumps(compound_info_value(asked["cid"], asked["seed"], SMALL), sort_keys=True)
    assert f"Reference data (compound_info):\n  {asked['cid']}: {want}" in looked.after
    assert 'Refused: compound_info {"compound": "c099999"}' in looked.after
    rejected = [(e["level"], e["action"]) for e in events_named(run, "DecisionRejected")]
    assert rejected == [("executor", "compound_info")]
    assert decided(run.decisions, "T0") == decided(fixture_decisions, "T0")
    assert (run_dir / "mcp-server.log").exists()
    assert lookups(run) == 2


def test_compound_info_never_leaks_true_dg():
    """The reference data never gives the true ΔG: no key names it, no value equals it, and the
    similar compounds' range is never centred on it closer than a quarter of its half-width.
    The same compound and seed give the same data; an id outside the library is
    refused."""
    from impeccable.chem import compound_id, true_dg
    from impeccable.mcp_server import compound_info_value

    info = compound_info_value("c000000", seed=1, cfg=SMALL)
    assert "dg" not in json.dumps(info).lower()
    assert set(info) == {"compound", "mw", "logp", "similar_range"}
    for seed in (1, 5, 77):
        for i in range(0, SMALL.library_size, 997):
            cid = compound_id(i)
            info = compound_info_value(cid, seed=seed, cfg=SMALL)
            dg = true_dg(seed, cid, SMALL)
            lo, hi = info["similar_range"]
            assert lo < hi and dg not in (info["mw"], info["logp"], lo, hi)
            assert abs((lo + hi) / 2 - dg) >= (hi - lo) / 2 / 4, (seed, cid)
            assert info == compound_info_value(cid, seed=seed, cfg=SMALL)
    for bad in ("x", "c1", compound_id(SMALL.library_size)):
        with pytest.raises(ValueError):
            compound_info_value(bad, seed=1, cfg=SMALL)


def probe_answers(cfg):
    """The fake server's answers to the probe's observations, by their obs hash: the coordinator
    stops on a confirmed lead and sends one that is not to S3-FG again; the executor refines a
    compound whose S3-CG standard error is 0.6 and reports one whose is 0.2."""
    from impeccable.probe import observations

    obs = observations(cfg)
    by_name = {
        "coordinator/lead_confirmed": lambda o: [("stop", {"lead": o["compound"]})],
        "coordinator/lead_not_confirmed": lambda o: [
            ("send", {"agent_id": "fg", "message": o["compound"]})
        ],
        "executor/cg_se_0.6": lambda o: [("esmacs_cg", {"compound": o["compound"]})],
        "executor/cg_se_0.2": lambda o: [("report", {"compounds": o["compounds"]})],
    }
    assert set(obs) == set(by_name)
    return {o["obs_hash"]: by_name[name](o) for name, o in obs.items()}, obs


@needs_flowgentic
def test_probe_records_every_reply(tmp_path, fake_openai, capsys):
    """``probe`` sends the coordinator its two observations (a lead S3-FG confirms; one whose
    S3-FG standard error is 0.3) and an executor its two (S3-CG standard error 0.6; 0.2),
    ``--repeats`` times each to each endpoint, with the config's model and decoding and the
    level's tools. It creates ``--out``, writes every raw reply to probe.json with the choice
    it makes, says per level whether the choice changed with the evidence, and exits 0 when
    every call got a reply. No key in probe.json."""
    from miniapp_impeccable import main

    answers, obs = probe_answers(SMALL)
    fake_openai.answer = lambda level, marker, body: answers.get(marker["obs"])
    out = tmp_path / "block" / "probe"
    argv = ["probe", "--config", SMALL_PATH, "--endpoints-file", fake_openai.endpoints]
    argv += ["--api-key-file", fake_openai.key, "--repeats", "2", "--out", str(out)]
    assert main(argv) == 0
    data = json.loads((out / "probe.json").read_text())
    assert data["model"] == SMALL.model and data["repeats"] == 2 and data["endpoints"] == 1
    assert data["decoding"] == DECODING
    assert len(data["calls"]) == 8 and all(c["replied"] for c in data["calls"])
    assert all(c["reply"]["model"] == MODEL and c["check"] is None for c in data["calls"])
    assert data["choices"] == {
        "coordinator/lead_confirmed": {"stop": 2},
        "coordinator/lead_not_confirmed": {"send": 2},
        "executor/cg_se_0.6": {"esmacs_cg": 2},
        "executor/cg_se_0.2": {"report": 2},
    }
    unchanged = {level: v["unchanged"] for level, v in data["levels"].items()}
    assert unchanged == {"coordinator": False, "executor": False}
    assert set(data["observations"]) == set(obs)
    tools = {
        "coordinator": ["screen", "send", "stop"],
        "executor": ["dock", "esmacs_cg", "ddmd_round", "esmacs_fg", "compound_info", "report"],
    }
    assert len(fake_openai.bodies) == 8
    for body in fake_openai.bodies:
        assert _decoding(body) == DECODING and body["model"] == SMALL.model
        assert [t["function"]["name"] for t in body["tools"]] in tools.values()
    assert_no_key(out, fake_openai)
    assert "probe.json" in capsys.readouterr().out


def dead_endpoint() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"


@needs_flowgentic
def test_probe_bounds_every_call_and_fails_without_replies(tmp_path, fake_openai):
    """A probe whose endpoints do not answer, one holding every call past the config's
    ``timeout_s``, one refusing the connection: each call is bounded, probe.json says which got
    no reply and why (the error's type and text, without the endpoint's URL, host or port: a
    call names its endpoint by its index), and the exit status is 1."""
    from urllib.parse import urlsplit

    from miniapp_impeccable import main

    fake_openai.hold("all", 120)
    endpoints, dead = tmp_path / "endpoints", dead_endpoint()
    endpoints.write_text(f"{fake_openai.url}\n{dead}\n")
    config = config_file(tmp_path, timeout_s=0.5)
    out = tmp_path / "probe"
    argv = ["probe", "--config", config, "--endpoints-file", str(endpoints)]
    argv += ["--api-key-file", fake_openai.key, "--repeats", "1", "--out", str(out)]
    start = time.monotonic()
    assert main(argv) == 1
    assert time.monotonic() - start < 30
    data = json.loads((out / "probe.json").read_text())
    assert len(data["calls"]) == 8 and data["endpoints"] == 2
    assert not any(c["replied"] for c in data["calls"])
    assert all(c["error"] for c in data["calls"])
    assert data["choices"] == {name: {} for name in data["observations"]}
    first = next(c for c in data["calls"] if c["endpoint"] == 1)
    assert not first["error"].startswith("not sent"), first
    text = (out / "probe.json").read_text()
    for url in (fake_openai.url, dead):
        assert urlsplit(url).netloc not in text, (url, first["error"])
    assert "127.0.0.1" not in text and "localhost" not in text


def test_probe_refuses_bad_options(tmp_path, capsys):
    """``probe`` refuses, with exit status 2 and the reason, before it sends anything: a missing
    or unreadable endpoints or key file, one that is not a list of URLs or not one line."""
    from miniapp_impeccable import main

    endpoints, key, empty = tmp_path / "endpoints", tmp_path / "key", tmp_path / "empty"
    endpoints.write_text("http://127.0.0.1:9/v1\n")
    key.write_text("fake-secret-3\n")
    empty.write_text("")
    probe = ["probe", "--config", SMALL_PATH, "--out", str(tmp_path / "out")]
    files = {
        "none": (tmp_path / "none", key),
        "no endpoint": (empty, key),
        "empty": (endpoints, empty),
        "line 1": (key, key),
    }
    for reason, (e, k) in files.items():
        argv = [*probe, "--endpoints-file", str(e), "--api-key-file", str(k)]
        capsys.readouterr()
        assert main(argv) == 2, argv
        err = capsys.readouterr().err
        assert reason in err and "fake-secret" not in err, argv
        assert not (tmp_path / "out").exists(), argv

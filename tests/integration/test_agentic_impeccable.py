"""The agentic-impeccable example (``examples/agentic-impeccable/``) with Flowgentic: the model
transports of its three modes (fixture, live, replay), the validating transport around each, the
fleets' listener and the fleet builders.

Flowgentic is installed separately, so this module imports nothing from it at the top: the tests
that need it are marked ``needs_flowgentic`` and import ``impeccable.transports`` inside, and CI's
plain job collects the module without Flowgentic.
"""

import asyncio
import importlib.util
import json
import sys
import threading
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

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)


def _installed(*modules: str) -> bool:
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except ModuleNotFoundError:
        return False


needs_flowgentic = pytest.mark.skipif(
    not _installed("flowgentic.fleet", "jsonschema"),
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
    "max_tokens": 512,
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

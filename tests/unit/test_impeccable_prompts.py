"""What the agents see: observations, markers, trim and the job registry (agentic-impeccable)."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.canon import digest  # noqa: E402
from impeccable.chem import ml1_batch  # noqa: E402
from impeccable.config import load, target_seed  # noqa: E402
from impeccable.prompts import (  # noqa: E402
    PROMPT_VERSION,
    SYSTEM_COORDINATOR,
    SYSTEM_EXECUTOR,
    JobRegistry,
    coordinator_observation,
    executor_observation,
    make_trim,
    parse_marker,
)
from impeccable.state import JobState, TargetEnd, TargetState  # noqa: E402

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)


# ---- builders


def target_after_screen(t=0):
    s = TargetState(t, target_seed(SMALL, t), SMALL)
    top = ml1_batch(s.seed, 0, SMALL)
    s.apply_screen(top, evidence=(f"T{t}/d0/ml1", digest({"top": [[c, e] for c, e in top]})))
    s.next_batch = 1
    return s


def two_targets():
    return target_after_screen(0), target_after_screen(1)


def full_funnel():
    """A target with compounds at every stage: 50 screened, 25 docked, 12 with S3-CG, 3 with
    S3-FG (one a confirmed lead)."""
    s = target_after_screen()
    ranked = sorted(s.screened, key=lambda c: (s.screened[c], c))
    for i, cid in enumerate(ranked[:25]):
        s.docked[cid] = -9.5 + 0.05 * i
    for i, cid in enumerate(ranked[:12]):
        s.cg[cid] = [-9.8 + 0.1 * i, -9.6 + 0.1 * i]
    s.fg[ranked[0]] = [-10.4, -10.3, -10.35]
    s.rounds[ranked[0]] = [0.5, 0.2]
    s.fg[ranked[1]] = [-9.9]
    s.fg[ranked[2]] = [-10.6]
    return s


def dock_job(job_id="T0/d3", compounds=("c000001", "c000002"), budget=None):
    s = TargetState(0, target_seed(SMALL, 0), SMALL)
    s.apply_screen([(c, -9.0) for c in compounds], evidence=("T0/d0/ml1", "sha256:s"))
    if budget is not None:
        s.budget_left = budget
    return JobState(job_id, s, "dock", list(compounds))


def marker_msg(agent):
    return {
        "role": "user",
        "content": f"Start.\n[[impeccable agent={agent} evidence= obs=sha256:0]]",
    }


def call(name, args, cid="call_1"):
    fn = {"name": name, "arguments": json.dumps(args)}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": cid, "type": "function", "function": fn}],
    }


def calls(*items):
    """One reply with several calls: items are (call id, name, args)."""
    tcs = [
        {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
        for i, n, a in items
    ]
    return {"role": "assistant", "content": None, "tool_calls": tcs}


def result(content, cid="call_1"):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def no_emit(job_id):
    pass


def section(text, title):
    """The compound ids listed under the line that starts with ``title``."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(title))
    out = []
    for line in lines[start + 1 :]:
        if not line.startswith("  c"):
            break
        out.append(line.split()[0])
    return out


def allowed_lines(text):
    lines = text.splitlines()
    start = lines.index("Allowed now:")
    out = []
    for line in lines[start + 1 :]:
        if not line.startswith("- "):
            break
        out.append(line)
    return out


# ---- observations and markers


def test_marker_round_trip():
    text, ids, h = coordinator_observation(target_after_screen(), last=None)
    assert parse_marker(text) == {"agent": "T0", "evidence": ids, "obs": h}
    assert ids == ["T0/d0/ml1"]
    assert text.splitlines()[-1].startswith("[[impeccable agent=T0 evidence=T0/d0/ml1 obs=sha256:")


def test_marker_with_no_evidence_and_with_several():
    s = TargetState(0, target_seed(SMALL, 0), SMALL)
    text, ids, h = coordinator_observation(s, last=None)
    assert ids == [] and parse_marker(text) == {"agent": "T0", "evidence": [], "obs": h}
    j = dock_job()
    j.apply("dock", "c000002", {"estimate": -8.2}, evidence=("T0/d3/r1.1/task", "sha256:b"))
    j.apply("dock", "c000001", {"estimate": -8.4}, evidence=("T0/d3/r1.0/task", "sha256:a"))
    text, ids, h = executor_observation(j)
    assert ids == ["T0/d3/r1.0/task", "T0/d3/r1.1/task"]
    assert parse_marker(text) == {"agent": "T0/d3", "evidence": ids, "obs": h}


def test_parse_marker_needs_a_marker():
    with pytest.raises(ValueError, match="marker"):
        parse_marker("no marker here")


def test_observation_has_no_other_target():
    t0, t1 = two_targets()
    text, _, _ = coordinator_observation(t0, last=None)
    assert "T1" not in text
    assert not [c for c in set(t1.screened) - set(t0.screened) if c in text]


def test_observation_is_deterministic():
    a = coordinator_observation(full_funnel(), last=None)
    b = coordinator_observation(full_funnel(), last=None)
    assert a == b
    assert executor_observation(dock_job()) == executor_observation(dock_job())


def test_lists_are_capped_and_best_first():
    s = full_funnel()
    text, _, _ = coordinator_observation(s, last=None)

    def best(pool, key, n=None):
        return sorted(pool, key=lambda c: (key(c), c))[:n]

    undocked = [c for c in s.screened if c not in s.docked]
    assert section(text, "Screened, not yet docked") == best(undocked, s.screened.get, 20)
    no_cg = [c for c in s.docked if c not in s.cg]
    assert section(text, "Docked, no S3-CG yet") == best(no_cg, s.docked.get, 10)
    no_fg = [c for c in s.cg if c not in s.fg]
    assert section(text, "S3-CG, no S3-FG yet") == best(no_fg, lambda c: sum(s.cg[c]), 5)
    fg = section(text, "S3-FG")
    assert len(fg) == 3 and fg == best(s.fg, lambda c: sum(s.fg[c]) / len(s.fg[c]))
    lead = [line.split()[0] for line in text.splitlines() if line.endswith("confirmed lead")]
    assert lead == [c for c in fg if s.lead_confirmed(c)] and len(lead) == 1


def test_obs_hash_is_agent_evidence_allowed_budget_and_ignores_last():
    s = target_after_screen()
    text, ids, h = coordinator_observation(s, last=None)
    want = {
        "agent": "T0",
        "evidence": s.evidence,
        "allowed": sorted(s.allowed()),
        "budget_left": s.budget_left,
    }
    assert h == digest(want)
    last = {
        "results": [s.last_result],
        "refused": [{"tool": "send", "args": {"agent_id": "cg"}, "reason": "c1 is not docked"}],
    }
    text2, ids2, h2 = coordinator_observation(s, last=last)
    assert (ids2, h2) == (ids, h) and text2 != text
    assert "c1 is not docked" in text2 and "T0/d0/ml1" in text2


def test_executor_observation_lists_its_calls_and_hashes_their_names():
    j = dock_job()
    j.apply("dock", "c000001", {"estimate": -8.4}, evidence=("T0/d3/r1.0/task", "sha256:a"))
    text, ids, h = executor_observation(j)
    assert allowed_lines(text) == [
        "- dock(compound, exhaustiveness): c000001 at exhaustiveness 4, "
        "c000002 at exhaustiveness 1",
        "- compound_info(compound): any compound of the job",
    ]
    want = {
        "agent": "T0/d3",
        "evidence": [["T0/d3/r1.0/task", "sha256:a"]],
        "allowed": ["compound_info", "dock"],
        "budget_left": j.target.budget_left,
    }
    assert h == digest(want)
    j.apply("dock", "c000002", {"estimate": -9.4}, evidence=("T0/d3/r1.1/task", "sha256:b"))
    text, _, _ = executor_observation(j)
    assert allowed_lines(text)[-1].startswith("- report(compounds): ")


def test_executor_without_an_affordable_call_may_only_report():
    j = dock_job(budget=0.0)
    text, _, h = executor_observation(j)
    lines = allowed_lines(text)
    assert len(lines) == 1 and lines[0].startswith("- report(compounds): ")
    want = {"agent": "T0/d3", "evidence": [], "allowed": ["report"], "budget_left": 0.0}
    assert h == digest(want)


def test_observation_shows_only_applied_results():
    j = dock_job()
    j.commit("dock", "c000001", {"exhaustiveness": 1})  # in flight: no result yet
    j.apply("dock", "c000002", {"estimate": -8.2}, evidence=("T0/d3/r1.1/task", "sha256:b"))
    text, ids, _ = executor_observation(j)
    assert "  c000001: no result yet" in text.splitlines()
    assert ids == ["T0/d3/r1.1/task"]


def test_system_prompts_are_versioned():
    assert PROMPT_VERSION == 1
    for word in ("screen(", "send(", "stop("):
        assert word in SYSTEM_COORDINATOR
    assert "report(" in SYSTEM_EXECUTOR


# ---- trim


def coordinator_trim(state):
    return make_trim(
        "coordinator",
        lookup={"T0": state}.__getitem__,
        registry=JobRegistry(),
        emit_started=no_emit,
    )


def test_trim_keeps_one_template():
    s = target_after_screen()
    trim = coordinator_trim(s)
    u1 = {"role": "user", "content": coordinator_observation(s, last=None)[0]}
    msgs = [
        u1,
        call("screen", {}, "a"),
        result('{"top": []}', "a"),
        call("screen", {}, "b"),
        result('{"top": []}', "b"),
    ]
    out = trim(msgs)
    assert [m["role"] for m in out] == ["user"]
    assert parse_marker(out[0]["content"]) == parse_marker(u1["content"])


def test_executor_registers_once():
    started = []
    reg = JobRegistry()
    j = dock_job()
    trim = make_trim(
        "executor",
        lookup={"T0/d3": j}.__getitem__,
        registry=reg,
        emit_started=started.append,
        current_agent=lambda: "dock:task-9",
    )
    trim([marker_msg("T0/d3")])
    out = trim([marker_msg("T0/d3")])
    assert reg.job_of("dock:task-9") == "T0/d3" and reg.run_of("T0/d3") == "dock:task-9"
    assert started == ["T0/d3"]
    assert parse_marker(out[0]["content"])["agent"] == "T0/d3"


def test_executor_trim_needs_an_agent_source():
    with pytest.raises(ValueError, match="current_agent"):
        make_trim(
            "executor", lookup=dict().__getitem__, registry=JobRegistry(), emit_started=no_emit
        )


def test_trim_needs_a_marker_first():
    trim = coordinator_trim(target_after_screen())
    with pytest.raises(ValueError, match="marker"):
        trim([{"role": "user", "content": "no marker"}])


REFUSALS = [
    ("send", {"agent_id": "cg", "message": "c000001"}, "send failed: failed: not sent: refused: "),
    ("screen", {}, "screen failed: Refused: "),
    ("stop", {"lead": "c000001"}, None),  # inline: Error: Refused('...')
]


def refused_text(prefix, reason):
    if prefix is None:
        return f"Error: Refused({reason!r})\n Please fix your mistakes."
    return f"{prefix}Refused: {reason}"


@pytest.mark.parametrize("name,args,prefix", REFUSALS, ids=["agent", "task", "inline"])
def test_trim_folds_a_refusal_into_the_observation(name, args, prefix):
    s = target_after_screen()
    trim = coordinator_trim(s)
    reason = "it's not allowed: c000001 is not docked"
    out = trim([marker_msg("T0"), call(name, args), result(refused_text(prefix, reason))])
    text = out[0]["content"]
    assert reason in text and f"Refused: {name} " in text
    assert parse_marker(text)["obs"] == coordinator_observation(s, last=None)[2]


def test_refusals_in_a_row_end_the_target():
    s = target_after_screen()
    trim = coordinator_trim(s)
    refused = result("send failed: failed: not sent: refused: Refused: c000001 is not docked")
    obs = trim([marker_msg("T0"), call("send", {"agent_id": "cg"}), refused])
    with pytest.raises(TargetEnd) as end:
        trim([obs[0], call("send", {"agent_id": "cg"}), refused])
    assert end.value.outcome == "planner_invalid_output"


def test_an_admitted_call_resets_the_refusal_count():
    s = target_after_screen()
    trim = coordinator_trim(s)
    refused = result("screen failed: Refused: no batches left to screen")
    obs = trim([marker_msg("T0"), call("screen", {}), refused])
    obs = trim([obs[0], call("screen", {}), result('{"top": []}')])
    obs = trim([obs[0], call("screen", {}), refused])
    assert parse_marker(obs[0]["content"])["agent"] == "T0"


def test_other_failures_are_not_refusals():
    j = dock_job()
    trim = make_trim(
        "executor",
        lookup={"T0/d3": j}.__getitem__,
        registry=JobRegistry(),
        emit_started=no_emit,
        current_agent=lambda: "dock:x",
    )
    failed = result("dock failed: RuntimeError: worker lost")
    obs = trim([marker_msg("T0/d3"), call("dock", {"compound": "c000001"}), failed])
    obs = trim([obs[0], call("dock", {"compound": "c000001"}), failed])
    assert "worker lost" not in obs[0]["content"]


def test_a_reply_with_one_admitted_call_is_not_all_refused():
    j = dock_job()
    trim = make_trim(
        "executor",
        lookup={"T0/d3": j}.__getitem__,
        registry=JobRegistry(),
        emit_started=no_emit,
        current_agent=lambda: "dock:x",
    )
    reply = calls(("a", "dock", {"compound": "c000001"}), ("b", "dock", {"compound": "c000009"}))
    refused = result("dock failed: Refused: c000009 is not in this job", "b")
    obs = trim([marker_msg("T0/d3"), reply, result('{"estimate": -8.0}', "a"), refused])
    obs = trim([obs[0], reply, result('{"estimate": -8.0}', "a"), refused])
    assert "c000009 is not in this job" in obs[0]["content"]


def test_trim_ends_a_target_with_nothing_allowed():
    s = target_after_screen()
    s.budget_left = 0.0
    with pytest.raises(TargetEnd) as end:
        coordinator_trim(s)([marker_msg("T0")])
    assert end.value.outcome == "budget_exhausted"
    s.outcome = "deadline"
    with pytest.raises(TargetEnd) as end:
        coordinator_trim(s)([marker_msg("T0")])
    assert end.value.outcome == "deadline"


def test_executor_trim_without_budget_offers_only_report():
    j = dock_job(budget=0.0)
    trim = make_trim(
        "executor",
        lookup={"T0/d3": j}.__getitem__,
        registry=JobRegistry(),
        emit_started=no_emit,
        current_agent=lambda: "dock:x",
    )
    out = trim([marker_msg("T0/d3")])
    lines = allowed_lines(out[0]["content"])
    assert len(lines) == 1 and lines[0].startswith("- report(compounds): ")


# ---- the job registry


def test_job_registry_both_ways():
    reg = JobRegistry()
    assert reg.job_of("dock:1") is None and reg.run_of("T0/d1") is None
    reg.register("dock:1", "T0/d1")
    reg.register("dock:1", "T0/d1")  # the same pair again: nothing changes
    assert reg.job_of("dock:1") == "T0/d1" and reg.run_of("T0/d1") == "dock:1"
    with pytest.raises(ValueError):
        reg.register("dock:1", "T0/d2")
    with pytest.raises(ValueError):
        reg.register("dock:2", "T0/d1")

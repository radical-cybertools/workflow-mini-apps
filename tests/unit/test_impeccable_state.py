"""The funnel's state and the rules both agent levels follow (agentic-impeccable)."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.chem import mean_se, ml1_batch  # noqa: E402
from impeccable.config import load, target_seed  # noqa: E402
from impeccable.state import JobState, Refused, TargetEnd, TargetState  # noqa: E402

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)


def fresh_target(budget=None, t=0):
    s = TargetState(t, target_seed(SMALL, t), SMALL)
    if budget is not None:
        s.budget_left = budget
    return s


def target_with_fg(fg, budget=None):
    s = fresh_target(budget)
    for cid, values in fg.items():
        s.screened[cid] = -9.0
        s.docked[cid] = -9.0
        s.cg[cid] = [-9.5]
        s.fg[cid] = list(values)
    return s


def job(stage, compounds, target=None):
    return JobState("T0/d1", target or fresh_target(), stage, compounds)


def cg_job(target, compounds):
    for cid in compounds:
        target.screened[cid] = -9.0
        target.docked[cid] = -9.0
    return JobState("T0/d2", target, "cg", compounds)


def test_coordinator_order_of_stages():
    s = fresh_target()
    assert s.allowed() == {"screen"}
    with pytest.raises(Refused, match="not screened"):
        s.check_send("dock", ["c000001"])
    s.apply_screen(ml1_batch(s.seed, 0, SMALL))
    s.next_batch = 1
    s.check_send("dock", s.best("ML1", 20))
    with pytest.raises(Refused, match="at most 20"):
        s.check_send("dock", list(s.screened)[:21])
    with pytest.raises(Refused, match="not docked"):
        s.check_send("cg", [next(iter(s.screened))])
    assert s.allowed() == {"screen", "send"}


def test_stop_needs_confirmed_lead():
    s = target_with_fg({"c000010": [-10.4, -10.2]})
    s.check_stop("c000010")
    assert "stop" in s.allowed()
    s2 = target_with_fg({"c000010": [-10.4]})
    with pytest.raises(Refused, match="not confirmed"):
        s2.check_stop("c000010")
    assert "stop" not in s2.allowed()


def test_executor_refusals():
    j = job("dock", ["c000001", "c000002"])
    with pytest.raises(Refused, match="not in this job"):
        j.check_tool("dock", "c000003", exhaustiveness=1)
    with pytest.raises(Refused, match="first result"):
        j.check_tool("dock", "c000001", exhaustiveness=4)
    with pytest.raises(Refused, match="unreported"):
        j.check_report(["c000001"])
    j.apply("dock", "c000001", {"estimate": -8.4})
    j.check_tool("dock", "c000001", exhaustiveness=4)
    j.apply("dock", "c000001", {"estimate": -8.6})
    with pytest.raises(Refused, match="cap"):
        j.check_tool("dock", "c000001", exhaustiveness=4)


def test_budget_edges():
    s = fresh_target(budget=0.6)
    j = cg_job(s, ["c000001"])
    j.check_tool("esmacs_cg", "c000001")
    s.charge(0.5)
    j.apply("esmacs_cg", "c000001", {"estimate": -9.1})
    with pytest.raises(Refused, match="budget"):
        j.check_tool("esmacs_cg", "c000001")
    assert not j.affordable()
    s.budget_left = 0.0
    assert s.allowed() == set()


def test_report_uses_results_not_text():
    j = cg_job(fresh_target(), ["c000001"])
    j.apply("esmacs_cg", "c000001", {"estimate": -9.0})
    j.apply("esmacs_cg", "c000001", {"estimate": -9.4})
    m, se = mean_se([-9.0, -9.4], 0.7)
    assert j.report()["c000001"] == {"estimate": m, "se": se, "n": 2}


def test_fg_report_carries_rounds():
    s = target_with_fg({})
    s.cg["c000001"] = [-9.5]
    s.screened["c000001"] = s.docked["c000001"] = -9.0
    j = JobState("T0/d3", s, "fg", ["c000001"])
    j.apply("ddmd_round", "c000001", {"pose_shift": 0.5})
    j.apply("ddmd_round", "c000001", {"pose_shift": 0.26})
    j.apply("esmacs_fg", "c000001", {"estimate": -10.2})
    m, se = mean_se([-10.2], SMALL.sigma_fg)
    assert j.report()["c000001"] == {"estimate": m, "se": se, "n": 1, "rounds": 2}
    j.check_report(["c000001"])
    j.finish()
    assert s.fg["c000001"] == [-10.2]
    assert s.rounds["c000001"] == [0.5, 0.26]


def test_caps_count_earlier_jobs():
    s = fresh_target()
    j = cg_job(s, ["c000001"])
    s.cg["c000001"] = [-9.0] * SMALL.max_cg_sets
    with pytest.raises(Refused, match="cap"):
        j.check_tool("esmacs_cg", "c000001")


def test_tool_must_fit_stage():
    j = job("cg", ["c000001"])
    with pytest.raises(Refused, match="not available"):
        j.check_tool("ddmd_round", "c000001")
    j.check_tool("compound_info", "c000001")


def test_send_other_caps_and_eligibility():
    s = fresh_target()
    s.apply_screen([("c000001", -9.0), ("c000002", -9.1)])
    with pytest.raises(Refused, match="duplicate"):
        s.check_send("dock", ["c000001", "c000001"])
    s.docked["c000001"] = -8.0
    with pytest.raises(Refused, match="already docked"):
        s.check_send("dock", ["c000001"])
    s.check_send("cg", ["c000001"])
    with pytest.raises(Refused, match="no S3-CG"):
        s.check_send("fg", ["c000001"])
    with pytest.raises(Refused, match="unknown stage"):
        s.check_send("xx", ["c000001"])
    s.outstanding = "T0/d0"
    with pytest.raises(Refused, match="outstanding"):
        s.check_screen()


def test_screen_exhaustion_and_charge():
    s = fresh_target()
    s.next_batch = SMALL.library_size // SMALL.ml1_batch
    with pytest.raises(Refused, match="batches"):
        s.check_screen()
    s2 = fresh_target()
    s2.charge(1.0)
    assert s2.budget_left == SMALL.budget - 1.0
    with pytest.raises(ValueError):
        s2.charge(1e6)


def test_target_end_carries_outcome():
    assert TargetEnd("budget_exhausted").outcome == "budget_exhausted"


def test_in_flight_calls_count_toward_caps():
    s = fresh_target()
    j = cg_job(s, ["c000001"])
    for _ in range(SMALL.max_cg_sets):
        j.check_tool("esmacs_cg", "c000001")
        j.commit("esmacs_cg", "c000001", {})
    with pytest.raises(Refused, match="cap"):
        j.check_tool("esmacs_cg", "c000001")
    j.apply("esmacs_cg", "c000001", {"estimate": -9.0})
    with pytest.raises(Refused, match="cap"):
        j.check_tool("esmacs_cg", "c000001")


def test_redock_waits_for_an_applied_first_result():
    j = job("dock", ["c000001"])
    j.check_tool("dock", "c000001", exhaustiveness=1)
    j.commit("dock", "c000001", {"exhaustiveness": 1})
    with pytest.raises(Refused, match="no result yet"):
        j.check_tool("dock", "c000001", exhaustiveness=4)
    j.apply("dock", "c000001", {"estimate": -8.4})
    j.check_tool("dock", "c000001", exhaustiveness=4)
    j.commit("dock", "c000001", {"exhaustiveness": 4})
    with pytest.raises(Refused, match="cap"):
        j.check_tool("dock", "c000001", exhaustiveness=4)


def test_allowed_refuses_while_a_decision_is_outstanding():
    s = fresh_target()
    s.outstanding = "T0/d0"
    with pytest.raises(RuntimeError, match="decision outstanding"):
        s.allowed()
    s.apply_screen([("c000001", -9.0)])
    assert "screen" in s.allowed()


def test_release_frees_a_failed_first_dock():
    j = job("dock", ["c000001"])
    j.commit("dock", "c000001", {"exhaustiveness": 1})
    with pytest.raises(Refused, match="still running"):
        j.check_tool("dock", "c000001", exhaustiveness=1)
    j.release("dock", "c000001")
    j.check_tool("dock", "c000001", exhaustiveness=1)
    with pytest.raises(ValueError):
        j.release("dock", "c000001")


def test_release_frees_a_cg_cap_slot():
    j = cg_job(fresh_target(), ["c000001"])
    for _ in range(SMALL.max_cg_sets):
        j.commit("esmacs_cg", "c000001", {})
    with pytest.raises(Refused, match="cap"):
        j.check_tool("esmacs_cg", "c000001")
    j.release("esmacs_cg", "c000001")
    j.check_tool("esmacs_cg", "c000001")


def test_report_waits_for_calls_in_flight():
    j = job("dock", ["c000001"])
    j.commit("dock", "c000001", {"exhaustiveness": 1})
    with pytest.raises(Refused, match="still running"):
        j.check_report(["c000001"])
    j.apply("dock", "c000001", {"estimate": -8.4})
    j.check_report(["c000001"])

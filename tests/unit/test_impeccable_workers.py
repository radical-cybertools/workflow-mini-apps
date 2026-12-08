"""The agentic-impeccable task bodies: the clock, the input hash and the tool values."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.canon import digest  # noqa: E402
from impeccable.chem import (  # noqa: E402
    cg_set,
    ddmd_round,
    dock,
    duration,
    fg_set,
    ml1_batch,
)
from impeccable.clock import now  # noqa: E402
from impeccable.config import load, target_seed  # noqa: E402
from impeccable.workers import (  # noqa: E402
    TaskInput,
    kernel_once,
    make_input,
    run_tool,
    work_for,
)

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)
PILOT = load(str(EXAMPLE / "configs" / "pilot.yaml"))


def test_run_tool_value_and_order():
    out = run_tool(make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=SMALL))
    assert out["value"]["estimate"] == cg_set(1, "c000000", 1, SMALL)
    assert out["started"]["t_mono_ns"] <= out["ready"]["t_mono_ns"]
    assert out["payload_hash"] == digest(out["value"])


def test_every_tool_matches_chem_on_the_full_config():
    seed = target_seed(SMALL, 2)
    cid = "c000007"
    top = ml1_batch(seed, 3, SMALL)
    out = run_tool(make_input(seed=seed, tool="ml1", batch=3, cfg=SMALL))
    assert out["value"]["top"] == [[c, e] for c, e in top]
    for exh in (1, 4):
        inp = make_input(seed=seed, tool="dock", cid=cid, exhaustiveness=exh, attempt=1, cfg=SMALL)
        assert run_tool(inp)["value"]["estimate"] == dock(seed, cid, exh, 1, SMALL)
    out = run_tool(make_input(seed=seed, tool="ddmd_round", cid=cid, k=2, cfg=SMALL))
    assert out["value"]["pose_shift"] == ddmd_round(seed, cid, 2, SMALL)
    inp = make_input(seed=seed, tool="esmacs_fg", cid=cid, k=3, rounds_done=2, cfg=SMALL)
    assert run_tool(inp)["value"]["estimate"] == fg_set(seed, cid, 3, 2, SMALL)


def test_input_hash_checked():
    inp = make_input(seed=1, tool="dock", cid="c000000", exhaustiveness=1, attempt=0, cfg=SMALL)
    inp["args"]["exhaustiveness"] = 4
    with pytest.raises(ValueError, match="input hash mismatch"):
        run_tool(inp)


def test_work_is_outside_the_hash():
    inp = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=SMALL)
    inp["work"] = {"kernel": "none", "size": 0, "reps": 99, "device": "cpu"}
    out = run_tool(inp)
    assert out["input_hash"] == inp["input_hash"]


def test_input_hash_follows_what_the_tool_reads():
    base = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=SMALL)
    # ml1_top is not read by a CG set; sigma_cg is
    unread = replace(SMALL, ml1_top=7)
    other = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=unread)
    assert other["input_hash"] == base["input_hash"]
    read = replace(SMALL, sigma_cg=0.9)
    other = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=read)
    assert other["input_hash"] != base["input_hash"]
    assert run_tool(other)["value"]["estimate"] == cg_set(1, "c000000", 1, read)


def test_parents_are_inside_the_hash():
    a = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=SMALL)
    assert a["parents"] == []
    parents = [["e1", "sha256:x"]]
    b = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=SMALL, parents=parents)
    assert b["input_hash"] != a["input_hash"]
    assert run_tool(b)["input_hash"] == b["input_hash"]


def test_work_for_scales_the_duration():
    work = work_for("esmacs_fg", PILOT)
    expect = round(duration("fg", PILOT) * PILOT.work_scale / PILOT.kernel_s_per_rep)
    assert work["reps"] == expect
    assert work["kernel"] == PILOT.kernel
    assert work["size"] == PILOT.kernel_size
    s1 = round(duration("s1", PILOT, exhaustiveness=4) * PILOT.work_scale / PILOT.kernel_s_per_rep)
    assert work_for("dock", PILOT, exhaustiveness=4)["reps"] == s1
    assert work_for("esmacs_fg", SMALL)["reps"] == 0
    assert work_for("esmacs_fg", replace(PILOT, work_scale=0.0))["reps"] == 0


def test_kernel_runs_reps_and_never_touches_the_value():
    cfg = replace(SMALL, kernel="matMulSimple2D", kernel_size=16, kernel_s_per_rep=0.001)
    plain = run_tool(make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=SMALL))
    inp = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=cfg)
    inp["work"]["reps"] = 3
    out = run_tool(inp)
    assert out["value"] == plain["value"]
    assert out["payload_hash"] == plain["payload_hash"]
    assert out["ready"]["t_mono_ns"] - out["started"]["t_mono_ns"] > 0
    assert kernel_once(16) > 0.0


def test_clock_domain_shape():
    d = now()
    assert d["clock_domain"].startswith(d["host"] + "/")
    assert len(d["clock_domain"]) > len(d["host"]) + 1
    assert set(d) == {"t_mono_ns", "t_wall", "clock_domain", "host", "pid"}
    assert now()["clock_domain"] == d["clock_domain"]


def test_task_input_keys_match_make_input():
    inp = make_input(seed=1, tool="esmacs_cg", cid="c000000", k=1, cfg=SMALL)
    assert set(inp) == set(TaskInput.__annotations__)

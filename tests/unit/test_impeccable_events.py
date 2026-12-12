"""Events, emitter, decision log and run manifest (agentic-impeccable)."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.config import load  # noqa: E402
from impeccable.decisions import RECORD_KEYS, DecisionLog  # noqa: E402
from impeccable.events import EVENTS, NAMES, Emitter  # noqa: E402
from impeccable.manifest import (  # noqa: E402
    RUN_JSON_FIELDS,
    mark_ended,
    read_run_json,
    write_run_json,
)

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)

CTX = {"mode": "fixture", "run_id": "r1", "pair_id": "p1", "config_hash": "h"}
AT = {"t_mono_ns": 5, "t_wall": 100.0, "clock_domain": "h/b", "host": "h", "pid": 1}


class FakeTelemetry:
    session_id = "s"

    def __init__(self):
        self.events = []
        self.emit = self.events.append


def rec(i=0, **over):
    r = {
        "decision_id": f"T0/d{i}",
        "target": "T0",
        "level": "coordinator",
        "agent": "a",
        "reply": 0,
        "index": 0,
        "tool": "send",
        "args": {},
        "evidence_ids": [],
        "obs_hash": "o",
        "key": f"k{i}",
        "attempt": 0,
        "t_mono_ns": 1,
        "t_wall": 1.0,
        "clock_domain": "h/b",
    }
    r.update(over)
    return r


def test_emitter_dates_by_boundary():
    tel = FakeTelemetry()
    Emitter(tel, CTX).emit("WorkerStarted", at=AT, task_id="task.1", target="T0", level="executor")
    ev = tel.events[0]
    assert ev.event_type == "impeccable.WorkerStarted" and ev.event_time == 100.0
    assert ev.emit_time >= ev.event_time
    assert ev.t_mono_ns == 5 and ev.schema == "impeccable/1" and ev.task_id == "task.1"
    assert ev.run_id == "r1" and ev.mode == "fixture" and ev.clock_domain == "h/b"
    assert ev.backend == "impeccable" and ev.session_id == "s"


def test_emitter_defaults_to_now_and_rejects_unknown_name():
    tel = FakeTelemetry()
    e = Emitter(tel, CTX)
    e.emit("RunStarted")
    assert tel.events[0].t_mono_ns > 0 and tel.events[0].host
    with pytest.raises(ValueError):
        e.emit("Nope")


def test_every_event_class_builds():
    assert len(NAMES) == 13
    tel = FakeTelemetry()
    e = Emitter(tel, CTX)
    for name in NAMES:
        e.emit(name, at=AT)
    assert [ev.event_type for ev in tel.events] == [f"impeccable.{n}" for n in NAMES]
    assert all(ev.schema == "impeccable/1" for ev in tel.events)
    assert set(EVENTS) == set(NAMES)


def test_model_call_carries_cached_tokens():
    tel = FakeTelemetry()
    e = Emitter(tel, CTX)
    e.emit("ModelCall", at=AT, prompt_tokens=10, cached_tokens=4)
    e.emit("ModelCall", at=AT, prompt_tokens=10)
    assert tel.events[0].cached_tokens == 4 and tel.events[1].cached_tokens is None


def test_decision_log_fsync_and_torn_line(tmp_path):
    path = tmp_path / "decisions.jsonl"
    log = DecisionLog(path)
    log.append(rec())
    assert log.seen("k0")
    with path.open("a") as f:
        f.write('{"decision_id": "T0/d1"')  # torn
    assert [r["decision_id"] for r in DecisionLog.read(path)] == ["T0/d0"]


def test_append_after_a_torn_tail_keeps_both_records(tmp_path):
    path = tmp_path / "d.jsonl"
    DecisionLog(path).append(rec(0))
    with path.open("a") as f:
        f.write('{"decision_id": "T0/d9"')  # torn
    log = DecisionLog(path)
    assert not log.seen("k9")
    log.append(rec(1))
    assert [r["decision_id"] for r in DecisionLog.read(path)] == ["T0/d0", "T0/d1"]
    again = DecisionLog(path)
    assert again.seen("k0") and again.seen("k1")


def test_unterminated_valid_last_line_is_not_a_record(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(rec(0)) + "\n" + json.dumps(rec(1)))  # no final newline
    assert [r["decision_id"] for r in DecisionLog.read(path)] == ["T0/d0"]
    log = DecisionLog(path)
    assert [r["decision_id"] for r in log.records()] == ["T0/d0"]
    assert log.seen("k0") and not log.seen("k1")
    log.append(rec(2))
    assert [r["decision_id"] for r in DecisionLog.read(path)] == ["T0/d0", "T0/d2"]


def test_decision_log_refuses_a_record_missing_a_key(tmp_path):
    log = DecisionLog(tmp_path / "d.jsonl")
    bad = rec()
    del bad["obs_hash"]
    with pytest.raises(ValueError):
        log.append(bad)
    assert log.records() == [] and set(rec()) == set(RECORD_KEYS)


def test_reopened_log_knows_its_keys(tmp_path):
    path = tmp_path / "d.jsonl"
    first = DecisionLog(path)
    first.append(rec(0))
    first.append(rec(1))
    again = DecisionLog(path)
    assert again.seen("k0") and again.seen("k1") and not again.seen("k2")
    assert len(again.records()) == 2


def test_invalid_middle_line_raises_with_line_number(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(rec(0)) + "\n{broken\n" + json.dumps(rec(1)) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        DecisionLog.read(path)


def manifest(**over):
    r = {k: None for k in RUN_JSON_FIELDS}
    r.update(run_id="r1", mode="fixture", targets=["T0"], outcomes={})
    r.update(over)
    return r


def test_run_json_round_trip(tmp_path):
    p = tmp_path / "run.json"
    write_run_json(p, manifest())
    assert read_run_json(p) == manifest()
    assert list(tmp_path.iterdir()) == [p]


def test_run_json_refuses_unknown_and_missing_keys(tmp_path):
    p = tmp_path / "run.json"
    with pytest.raises(ValueError):
        write_run_json(p, manifest(extra=1))
    short = manifest()
    del short["seed"]
    with pytest.raises(ValueError):
        write_run_json(p, short)
    assert not p.exists()


def test_run_json_ended_only_after_mark_ended(tmp_path):
    p = tmp_path / "run.json"
    write_run_json(p, manifest())
    assert "ended" not in read_run_json(p)
    mark_ended(p, {"T0": "lead"}, 200.0)
    got = read_run_json(p)
    assert got["ended"] == 200.0 and got["outcomes"] == {"T0": "lead"}

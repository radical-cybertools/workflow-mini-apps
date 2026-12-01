"""verify_checkpoint against small checkpoint fixtures."""

import json

from wfMiniAPI.telemetry.verify import verify_checkpoint

SID = "asyncflow.session.test"


def event(etype, task_id=None):
    return {
        "event_id": "x",
        "event_type": etype,
        "event_time": 0.0,
        "emit_time": 0.0,
        "session_id": SID,
        "backend": "b",
        "task_id": task_id,
        "node_id": None,
        "attributes": {},
        "trace_id": None,
        "span_id": None,
        "name": etype,
        "section": "event",
    }


def write(tmp_path, records, name=f"{SID}.1.telemetry.jsonl"):
    lines = [json.dumps(r) for r in records]
    lines.insert(1, json.dumps({"section": "metric", "name": "tasks_running"}))
    (tmp_path / name).write_text("\n".join(lines) + "\n")


def test_complete_with_task_outcomes(tmp_path):
    write(
        tmp_path,
        [
            event("wfminiapi.RunStarted"),
            event("TaskCreated", "task.000001"),
            event("TaskSubmitted", "task.000001"),
            event("TaskCompleted", "task.000001"),
            event("TaskCreated", "block.000001"),  # blocks are not tasks
            event("TaskCreated", "task.000002"),
            event("TaskSubmitted", "task.000002"),
            event("TaskFailed", "task.000002"),
            event("TaskCreated", "task.000003"),
            event("TaskSubmitted", "task.000003"),  # abandoned
            event("TaskCreated", "task.000004"),  # never submitted
            event("wfminiapi.RunEnded"),
        ],
    )
    report = verify_checkpoint(
        tmp_path, SID, emitted={"wfminiapi.RunStarted": 1, "wfminiapi.RunEnded": 1}
    )
    assert report.telemetry_complete, report.reasons
    t = report.tasks
    assert (t.created, t.completed, t.failed, t.abandoned, t.not_submitted) == (4, 1, 1, 1, 1)
    assert report.exit_hint == 0


def test_lost_event_is_incomplete(tmp_path):
    write(tmp_path, [event("wfminiapi.RunStarted")])
    report = verify_checkpoint(
        tmp_path, SID, emitted={"wfminiapi.RunStarted": 1, "wfminiapi.RunEnded": 1}
    )
    assert not report.telemetry_complete and report.exit_hint == 3
    assert any("RunEnded" in r for r in report.reasons)


def test_seen_but_not_written_is_incomplete(tmp_path):
    write(tmp_path, [event("TaskCreated", "task.000001")])
    report = verify_checkpoint(tmp_path, SID, seen={"TaskCreated": 2})
    assert not report.telemetry_complete


def test_needs_exactly_one_checkpoint(tmp_path):
    assert not verify_checkpoint(tmp_path, SID).telemetry_complete
    write(tmp_path, [], name=f"{SID}.1.telemetry.jsonl")
    write(tmp_path, [], name=f"{SID}.2.telemetry.jsonl")
    report = verify_checkpoint(tmp_path, SID)
    assert not report.telemetry_complete and "found 2" in report.reasons[0]


def test_ended_by_is_reported(tmp_path):
    write(tmp_path, [event("wfminiapi.RunStarted")])
    report = verify_checkpoint(tmp_path, SID, ended_by="engine_shutdown")
    assert report.to_dict()["ended_by"] == "engine_shutdown"
    assert verify_checkpoint(tmp_path / "missing", SID, ended_by="cancelled").ended_by == (
        "cancelled"
    )


def test_notes_are_reported_and_do_not_make_telemetry_incomplete(tmp_path):
    write(tmp_path, [event("wfminiapi.RunStarted")])
    report = verify_checkpoint(tmp_path, SID, notes=("RunEnded not in the checkpoint",))
    assert report.telemetry_complete and report.reasons == ()
    assert report.to_dict()["notes"] == ("RunEnded not in the checkpoint",)
    missing = verify_checkpoint(tmp_path / "missing", SID, notes=("n",))
    assert missing.notes == ("n",) and not missing.telemetry_complete


# --- python -m wfMiniAPI.verify: the run directory a mini-app prints, and its exit codes -------


def a_run(checkpoint_dir, session, part=""):
    """A run's checkpoint and manifest, as a MiniApp with parts or checks writes them."""
    from wfMiniAPI.telemetry.run import write_manifest

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    started = {**event("wfminiapi.RunStarted"), "session_id": session}
    (checkpoint_dir / f"{session}.1.telemetry.jsonl").write_text(json.dumps(started) + "\n")
    write_manifest(
        checkpoint_dir / f"{session}.wfminiapi.manifest.json",
        {"run_id": session, "session_id": session, "part": part, "parameters": {"who": session}},
    )


def verify(*argv):
    from wfMiniAPI.verify import main

    return main([str(a) for a in argv])


def test_verify_finds_the_run_below_the_run_directory(tmp_path, capsys):
    a_run(tmp_path / "run" / "launcher", "asyncflow.session.a")
    a_run(tmp_path / "run" / "populations" / "p000", "asyncflow.session.p0", part="p000")
    assert verify(tmp_path / "run") == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["parameters"] == {"who": "asyncflow.session.a"}
    assert "launcher" in err  # says which run it verifies
    assert verify(tmp_path / "run" / "launcher") == 0  # the checkpoint directory, as before


def test_verify_without_a_run_has_its_own_exit_code(tmp_path, capsys):
    from wfMiniAPI.verify import NO_RUN

    assert NO_RUN not in (0, 1, 2, 3, 4)
    (tmp_path / "run" / "app").mkdir(parents=True)
    assert verify(tmp_path / "run") == NO_RUN
    out, err = capsys.readouterr()
    assert out == "" and "no run's" in err and "manifest" in err
    assert verify(tmp_path / "missing") == NO_RUN


def test_verify_names_the_runs_below_and_takes_the_session(tmp_path, capsys):
    from wfMiniAPI.verify import NO_RUN

    a_run(tmp_path / "runs" / "one" / "launcher", "asyncflow.session.a")
    a_run(tmp_path / "runs" / "two" / "launcher", "asyncflow.session.b")
    assert verify(tmp_path / "runs") == NO_RUN
    err = capsys.readouterr().err
    for said in ("one/launcher", "two/launcher", "asyncflow.session.a", "--session"):
        assert said in err, err
    assert verify(tmp_path / "runs", "--session", "asyncflow.session.b") == 0
    assert json.loads(capsys.readouterr().out)["parameters"] == {"who": "asyncflow.session.b"}
    assert verify(tmp_path / "runs", "--session", "asyncflow.session.x") == NO_RUN
    assert "asyncflow.session.x" in capsys.readouterr().err


def test_two_runs_in_one_directory_need_the_session(tmp_path, capsys):
    from wfMiniAPI.verify import NO_RUN

    a_run(tmp_path / "launcher", "asyncflow.session.a")
    a_run(tmp_path / "launcher", "asyncflow.session.b")
    assert verify(tmp_path / "launcher") == NO_RUN
    err = capsys.readouterr().err
    assert "asyncflow.session.a" in err and "asyncflow.session.b" in err
    assert "--session" in err and "directories" not in err  # one directory: only the session helps


def test_verify_looks_only_a_few_levels_below(tmp_path, capsys):
    from wfMiniAPI.telemetry.run import SEARCH_DEPTH
    from wfMiniAPI.verify import NO_RUN

    a_run((tmp_path / "near").joinpath(*["d"] * SEARCH_DEPTH), "asyncflow.session.a")
    assert verify(tmp_path / "near") == 0
    a_run((tmp_path / "far").joinpath(*["d"] * (SEARCH_DEPTH + 1)), "asyncflow.session.b")
    assert verify(tmp_path / "far") == NO_RUN


def test_a_found_run_whose_checkpoint_is_gone_is_incomplete_not_missing(tmp_path, capsys):
    a_run(tmp_path / "run" / "launcher", "asyncflow.session.a")
    for f in (tmp_path / "run" / "launcher").glob("*.telemetry.jsonl"):
        f.unlink()
    assert verify(tmp_path / "run") == 3
    report = json.loads(capsys.readouterr().out)
    assert report["session_id"] == "asyncflow.session.a"
    assert not report["telemetry_complete"] and report["exit_hint"] == 3

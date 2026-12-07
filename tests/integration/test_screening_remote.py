"""The agentic screening's check of the model calls on the remote side (``screening/calls.py``).

With AUTONMI's remote-side agents (``PopulationConfig.remote``), an engine makes the model calls,
and the screening's listener on the fleet hears none of them: the check reads AUTONMI's remote-side
row fields instead. The tests of ``calls`` need no framework; those of the agent definition need
AUTONMI; the end-to-end runs need AUTONMI's remote side, which no release has yet (they skip
without it).
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-screening"
HERE = Path(__file__).resolve().parent


def _installed(*modules: str) -> bool:
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except ModuleNotFoundError:
        return False


needs_framework = pytest.mark.skipif(
    not _installed("autonmi.campaign", "flowgentic.telemetry"),
    reason="needs the AUTONMI framework (installed separately)",
)


@pytest.fixture
def screening(monkeypatch):
    """The example's package, on the path."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening import calls
    from screening.benchmark import Benchmark

    return calls, Benchmark


def remote_row(bench, i: int, sims: int = 2, **fields) -> dict:
    """A row as AUTONMI gives a remote-side agent's that followed the workflow: the screening's
    fields (None for what only the fleet's listener counts, as it heard nothing), AUTONMI's, and
    its remote-side fields (one turn, the script's calls, full usage)."""
    cid = f"mat-{i:06d}"
    row = {
        "agent_id": cid,
        "cid": cid,
        "sims": [(500.0, 0.01, f"res/{cid}/call-{k}") for k in range(sims)],
        "sim_seconds": [[0.01, 0.0101]] * sims,
        "simulations": sims,
        "analyses": sims,
        "store_misses": 0,
        "wrong_keys": [],
        "wrong_key_calls": None,
        "report": None,
        "finished": True,
        "status": "done",
        "model_calls": bench.model_calls_per_agent(sims),
        "model_wait_s": None,
        "model_service_s": None,
        "turns": 1,
        "turns_failed": 0,
        "prompt_tokens": 900,
        "output_tokens": 120,
        "cached_prompt_tokens": 64,
        "usage_partial": 0,
        "session_ended": False,
        "pipeline": "qwen",
    }
    row.update(fields)
    return row


def local_row(bench, i: int, sims: int = 2, **fields) -> dict:
    """A row as AUTONMI 0.1.1 gives a local-side agent's: no remote-side fields."""
    fields = {"wrong_key_calls": 0, **fields}
    row = remote_row(bench, i, sims, model_wait_s=0.1, model_service_s=0.5, **fields)
    for f in ("turns", "turns_failed", "prompt_tokens", "output_tokens", "cached_prompt_tokens"):
        del row[f]
    for f in ("usage_partial", "session_ended", "pipeline"):
        del row[f]
    return row


# --- the check, without the framework ----------------------------------------------------------


def test_a_remote_side_run_passes_on_autonmi_s_fields(screening):
    calls, Benchmark = screening
    bench = Benchmark(agents=4)
    rows = [remote_row(bench, i, sims=2 + i % 2) for i in range(4)]
    rows[3]["pipeline"] = "other"
    ok, detail = calls.model_calls(bench, rows)
    assert ok, detail
    assert detail["side"] == "remote"
    assert detail["model_calls"] == detail["scripted_least"] == detail["scripted_most"]
    assert "scripted" not in detail  # on the remote side the script gives a range, not one number
    assert detail["model_calls"] == sum(bench.model_calls_per_agent(len(r["sims"])) for r in rows)
    assert detail["turns"] == 4 and detail["turns_failed"] == detail["usage_partial"] == 0
    assert detail["prompt_tokens"] == 3600 and detail["output_tokens"] == 480
    assert detail["cached_prompt_tokens"] == 256 and detail["sessions_ended"] == 0
    assert detail["pipelines"] == {"other": 1, "qwen": 3}
    assert detail["thinking_tokens"] is None  # the engine reports none
    assert detail["missing"] == detail["not_whole_numbers"] == {} and detail["examples"] == {}


def test_the_side_is_the_rows_and_a_local_run_s_check_is_as_before(screening):
    """Rows without AUTONMI's remote-side fields are a local run's: the check and its detail are
    the ones the screening had before it had a remote side."""
    calls, Benchmark = screening
    bench = Benchmark(agents=3)
    rows = [local_row(bench, i) for i in range(3)]
    rows[0].update(nudges=1, model_calls=rows[0]["model_calls"] + 1)
    rows[1].update(
        wrong_keys=["k1", "k2"], wrong_key_calls=1, model_calls=rows[1]["model_calls"] + 1
    )
    assert not calls.remote_rows(rows)
    ok, detail = calls.model_calls(bench, rows)
    scripted = sum(bench.model_calls_per_agent(2) for _ in rows) + 2
    assert ok and detail == {
        "model_calls": scripted,
        "scripted": scripted,
        "nudges": 1,
        "wrong_key_calls": 1,
    }
    rows[2]["model_calls"] += 1
    assert not calls.model_calls(bench, rows)[0]


@pytest.mark.parametrize(
    "field",
    [
        "model_calls",
        "turns",
        "turns_failed",
        "prompt_tokens",
        "output_tokens",
        "cached_prompt_tokens",
        "usage_partial",
        "session_ended",
        "pipeline",
    ],
)
def test_a_row_without_one_of_autonmi_s_fields_fails_and_names_it(screening, field):
    calls, Benchmark = screening
    bench = Benchmark(agents=3)
    rows = [remote_row(bench, i) for i in range(3)]
    del rows[1][field]
    ok, detail = calls.model_calls(bench, rows)
    assert not ok
    assert detail["side"] == "remote" and detail["missing"] == {field: 1}
    assert detail["not_whole_numbers"] == {}
    assert detail["examples"] == {"fields missing": ["mat-000001"]}


@pytest.mark.parametrize("field", ["model_calls", "turns_failed", "usage_partial", "output_tokens"])
@pytest.mark.parametrize("value", [None, -1, 1.5, True, "3"])
def test_a_count_that_is_not_a_whole_number_fails_under_a_reason_of_its_own(
    screening, field, value
):
    """A count that is there but is not a whole number, 0 or more, is not missing: the detail
    names it apart. An agent whose `model_calls` is not one is not compared with its script."""
    calls, Benchmark = screening
    bench = Benchmark(agents=2)
    rows = [remote_row(bench, i) for i in range(2)]
    rows[0][field] = value
    ok, detail = calls.model_calls(bench, rows)
    assert not ok
    assert detail["missing"] == {} and detail["not_whole_numbers"] == {field: 1}
    assert detail["examples"] == {"fields not whole numbers": ["mat-000000"]}
    assert detail["agents_off_script"] == 0


def test_missing_fields_and_counts_not_whole_numbers_are_named_apart(screening):
    """One row lacks a field, another has a count that is not a whole number, a third both: each
    reason counts its own fields and names its own agents."""
    calls, Benchmark = screening
    bench = Benchmark(agents=4)
    rows = [remote_row(bench, i) for i in range(4)]
    del rows[0]["pipeline"]
    rows[1]["turns"] = 0.5
    del rows[2]["session_ended"]
    rows[2]["prompt_tokens"] = None
    ok, detail = calls.model_calls(bench, rows)
    assert not ok
    assert detail["missing"] == {"pipeline": 1, "session_ended": 1}
    assert detail["not_whole_numbers"] == {"prompt_tokens": 1, "turns": 1}
    assert detail["examples"] == {
        "fields missing": ["mat-000000", "mat-000002"],
        "fields not whole numbers": ["mat-000001", "mat-000002"],
    }


def test_usage_missing_or_partial_fails_even_when_the_calls_match(screening):
    """A turn whose usage the engine did not report, or reported in part, leaves its calls
    uncounted: the check cannot pass, whatever the sum."""
    calls, Benchmark = screening
    bench = Benchmark(agents=3)
    rows = [remote_row(bench, i) for i in range(3)]
    rows[2]["usage_partial"] = 1
    ok, detail = calls.model_calls(bench, rows)
    assert not ok
    assert detail["model_calls"] == detail["scripted_least"]  # the sum alone would pass
    assert detail["usage_partial"] == 1
    assert detail["examples"] == {"usage missing or partial": ["mat-000002"]}


def test_a_failed_turn_fails_the_check(screening):
    calls, Benchmark = screening
    bench = Benchmark(agents=3)
    rows = [remote_row(bench, i) for i in range(3)]
    rows[0].update(turns=0, turns_failed=1, status="failed", finished=False)
    ok, detail = calls.model_calls(bench, rows)
    assert not ok
    assert detail["turns_failed"] == 1 and detail["turns"] == 2
    assert detail["examples"] == {"a turn failed": ["mat-000000"]}


def test_wrong_keys_allow_one_call_per_agent_up_to_one_per_key(screening):
    """Nothing on the remote side says which reply carried which wrong key: an agent with k wrong
    keys made between 1 and k replies more than the script's."""
    calls, Benchmark = screening
    bench = Benchmark(agents=3)
    rows = [remote_row(bench, i) for i in range(3)]
    script = sum(r["model_calls"] for r in rows)
    rows[0]["wrong_keys"] = ["a", "b"]
    rows[1].update(wrong_keys=["c"], model_calls=rows[1]["model_calls"] + 1)
    got = {}
    for extra in range(5):
        rows[0]["model_calls"] = bench.model_calls_per_agent(2) + extra
        ok, detail = calls.model_calls(bench, rows)
        got[extra] = ok
    assert got == {0: False, 1: True, 2: True, 3: False, 4: False}  # rows[1] adds one call
    assert detail["scripted_least"] == script + 2 and detail["scripted_most"] == script + 3
    assert detail["wrong_keys"] == 3 and detail["agents_with_wrong_keys"] == 2


def test_one_agent_s_wrong_keys_do_not_hide_another_s_calls_off_the_script(screening):
    """The range is each agent's: the campaign's totals can lie in the campaign's range while an
    agent's calls are off its script."""
    calls, Benchmark = screening
    bench = Benchmark(agents=4)
    script = bench.model_calls_per_agent(2)
    cases = {
        "3 wrong keys in one reply, 2 calls too many": [
            {"wrong_keys": ["a", "b", "c"], "model_calls": script + 1},
            {"model_calls": script + 2},
        ],
        "2 wrong keys in two replies, 1 call too few": [
            {"wrong_keys": ["a", "b"], "model_calls": script + 2},
            {"model_calls": script - 1},
        ],
    }
    for case, changes in cases.items():
        rows = [remote_row(bench, i) for i in range(4)]
        for row, change in zip(rows, changes):
            row.update(change)
        ok, detail = calls.model_calls(bench, rows)
        assert detail["scripted_least"] <= detail["model_calls"] <= detail["scripted_most"], case
        assert not ok, case
        assert detail["agents_off_script"] == 1, case
        assert detail["examples"] == {"calls off the script": ["mat-000001"]}, case


def test_an_agent_that_never_started_is_named(screening):
    """AUTONMI's row of an agent whose start failed: no turn, no calls."""
    calls, Benchmark = screening
    bench = Benchmark(agents=2)
    rows = [remote_row(bench, i) for i in range(2)]
    rows[1].update(
        sims=[], simulations=0, analyses=0, model_calls=0, turns=0, prompt_tokens=0,
        output_tokens=0, cached_prompt_tokens=0, pipeline=None, status="failed", finished=False,
    )  # fmt: skip
    ok, detail = calls.model_calls(bench, rows)
    assert not ok and detail["examples"] == {"calls off the script": ["mat-000001"]}


def test_remote_rows_read_as_a_local_run_s_do_not_raise(screening):
    """A remote-side row has None for `wrong_key_calls`: told the local side, the check counts it
    as no wrong key."""
    calls, Benchmark = screening
    bench = Benchmark(agents=2)
    rows = [remote_row(bench, i) for i in range(2)]
    assert rows[0]["wrong_key_calls"] is None
    ok, detail = calls.model_calls(bench, rows, side="local")
    assert ok and detail["wrong_key_calls"] == 0


def test_a_nudge_is_one_call_more_on_the_remote_side(screening):
    """A nudge is a second turn, with its own model calls in the engine's usage."""
    calls, Benchmark = screening
    bench = Benchmark(agents=2)
    rows = [remote_row(bench, i) for i in range(2)]
    rows[1].update(nudges=1, turns=2, model_calls=rows[1]["model_calls"] + 1)
    ok, detail = calls.model_calls(bench, rows)
    assert ok, detail
    assert detail["nudges"] == 1 and detail["turns"] == 3


def test_calls_off_the_script_fail_on_the_remote_side(screening):
    calls, Benchmark = screening
    bench = Benchmark(agents=2)
    for change in (+1, -1):
        rows = [remote_row(bench, i) for i in range(2)]
        rows[0]["model_calls"] += change
        ok, detail = calls.model_calls(bench, rows)
        assert not ok and detail["model_calls"] == detail["scripted_least"] + change
        assert detail["examples"] == {"calls off the script": ["mat-000000"]}


def test_an_ended_session_is_counted(screening):
    calls, Benchmark = screening
    bench = Benchmark(agents=2)
    rows = [remote_row(bench, i) for i in range(2)]
    rows[1]["session_ended"] = True
    assert calls.model_calls(bench, rows)[1]["sessions_ended"] == 1


def test_the_side_can_be_set_and_is_one_of_two(screening):
    calls, Benchmark = screening
    bench = Benchmark(agents=2)
    rows = [remote_row(bench, i) for i in range(2)]
    ok, detail = calls.model_calls(bench, rows, side="local")
    assert ok and "side" not in detail  # AUTONMI's model_calls, read as a local run's
    ok, detail = calls.model_calls(bench, [local_row(bench, i) for i in range(2)], side="remote")
    assert not ok and detail["missing"]["turns"] == 2
    with pytest.raises(ValueError, match="side"):
        calls.model_calls(bench, rows, side="dragon")


def test_the_remote_fields_are_autonmi_s(screening):
    """The screening keeps its own copy of AUTONMI's remote-side fields, as the release it pins
    has none: where AUTONMI has them, they are the same."""
    calls, _ = screening
    agent = pytest.importorskip("autonmi.agent", reason="needs the AUTONMI framework")
    if not hasattr(agent, "REMOTE_ROW_FIELDS"):
        pytest.skip("this AUTONMI has no remote side (0.1.1 has none)")
    assert calls.REMOTE_FIELDS == tuple(agent.REMOTE_ROW_FIELDS)


def test_the_check_imports_no_framework():
    """`calls` runs where the framework is not installed: it imports none of its packages."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import screening.calls; "
        "bad = [m for m in sys.modules "
        "if m.split('.')[0] in ('autonmi', 'flowgentic', 'rhapsody')]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-c", code, str(EXAMPLE)], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# --- the agent definition, with the framework --------------------------------------------------


@needs_framework
def test_the_definition_reads_the_side_from_the_rows_unless_told(screening):
    calls, Benchmark = screening
    from autonmi.store import forget_store, open_store
    from screening.agent import Screening

    bench = Benchmark(agents=2)
    rows = [remote_row(bench, i) for i in range(2)]
    spec = "memory:remote-side"
    store = open_store(spec)
    try:
        by_rows = {c.name: c for c in Screening(bench).verify([dict(r) for r in rows], store)}
        told = Screening(bench, remote=False).verify([dict(r) for r in rows], store)
        told = {c.name: c for c in told}
        forced = Screening(bench, remote=True).verify(
            [local_row(bench, i) for i in range(2)], store
        )
        forced = {c.name: c for c in forced}
    finally:
        forget_store(spec)
    assert by_rows["model_calls_as_scripted"].ok
    assert by_rows["model_calls_as_scripted"].detail["side"] == "remote"
    assert told["model_calls_as_scripted"].ok
    assert "side" not in told["model_calls_as_scripted"].detail
    assert not forced["model_calls_as_scripted"].ok  # told remote, but no remote-side fields
    assert forced["model_calls_as_scripted"].detail["missing"]["usage_partial"] == 2


@needs_framework
def test_a_thinking_budget_fails_on_the_remote_side_only(screening):
    """The budget rides on the model call's arguments (`model_kwargs`), which no engine gets: a
    remote-side run that asks for one fails a check that says so; a local run has no such check."""
    calls, Benchmark = screening
    from autonmi.store import forget_store, open_store
    from screening.agent import Screening

    spec = "memory:thinking"
    store = open_store(spec)
    try:
        bench = Benchmark(agents=2, think_budget=256)
        remote = {c.name: c for c in Screening(bench).verify([remote_row(bench, 0)], store)}
        local = {c.name: c for c in Screening(bench).verify([local_row(bench, 0)], store)}
        plain = Benchmark(agents=2)
        without = {c.name: c for c in Screening(plain).verify([remote_row(plain, 0)], store)}
    finally:
        forget_store(spec)
    check = remote["thinking_budget_reaches_the_model"]
    assert not check.ok and check.detail["think_budget"] == 256
    assert "thinking_budget_reaches_the_model" not in local
    assert "thinking_budget_reaches_the_model" not in without


@needs_framework
def test_a_row_has_none_for_what_only_the_listener_counts_when_it_heard_nothing(
    screening, tmp_path
):
    """An agent that called tools while the fleet's listener heard none of its replies ran on the
    remote side: its row has None for the counts only the listener makes. On the local side the
    listener hears every reply before its tool calls run, so a row there is as before."""
    calls, Benchmark = screening
    from autonmi.agent import PopulationContext
    from screening.agent import Record, Screening

    bench = Benchmark(agents=5, sim_cost_sigma=0.5)
    heard = Record("mat-000000", asked=2, analyses=2, replies=6, wrong_keys=["x"])
    heard.wrong_key_replies.add(3)
    unheard = Record("mat-000001", asked=2, analyses=2, wrong_keys=["y", "z"], report={"s": 1})
    idle = Record("mat-000002")  # no reply and no tool call: nothing to tell the sides apart
    keys_only = Record("mat-000003", wrong_keys=["w"])  # only a wrong key, then nothing
    report_only = Record("mat-000004", report={"s": 1})  # reported without simulating
    every = (heard, unheard, idle, keys_only, report_only)
    pop = PopulationContext(0, [r.cid for r in every], None, "", tmp_path, bench)
    pop.state["records"] = {r.cid: r for r in every}
    rows = {r["agent_id"]: r for r in Screening(bench).rows(pop)}
    assert rows["mat-000003"]["wrong_key_calls"] is None
    assert rows["mat-000004"]["wrong_key_calls"] is None
    assert rows["mat-000000"]["wrong_key_calls"] == 1
    assert rows["mat-000000"]["thinking_tokens"] == 0 and rows["mat-000000"]["think_calls"] == []
    assert rows["mat-000001"]["wrong_key_calls"] is None
    assert rows["mat-000001"]["thinking_tokens"] is None
    assert rows["mat-000001"]["think_calls"] is None
    assert rows["mat-000002"]["wrong_key_calls"] == 0 and rows["mat-000002"]["thinking_tokens"] == 0


# --- end to end, on AUTONMI's remote side ------------------------------------------------------


def _remote_side() -> bool:
    if not _installed(
        "autonmi.remote",
        "rhapsody.backends.agents",
        "rhapsody.testing.echo_agent",
        "flowgentic.remote",
    ):
        return False
    import flowgentic.remote

    return hasattr(flowgentic.remote, "ToolBridge")


needs_remote_side = pytest.mark.skipif(
    not _installed("autonmi.campaign", "flowgentic.telemetry") or not _remote_side(),
    reason="needs AUTONMI's remote-side agents, RHAPSODY's agent contract and Flowgentic's tool "
    "bridge, which no release has yet (AUTONMI's requirements-remote.txt installs them)",
)


RUN_TIMEOUT_S = 120
"""How long `run_remote`'s campaign may run, clean-up included; each takes a few seconds."""

STOP_TIMEOUT_S = 60
"""How long the campaign's clean-up may take once `RUN_TIMEOUT_S` has cancelled it."""


def run_remote(
    monkeypatch,
    tmp_path,
    engine: str,
    timeout_s: float = RUN_TIMEOUT_S,
    stop_timeout_s: float = STOP_TIMEOUT_S,
    **knobs,
):
    """The screening as a campaign in this process, its populations remote-side on `engine`, a
    factory in `screening_engine`. Returns the campaign, checked, and the engine module.

    A campaign that hangs fails its test instead of hanging the run. After `timeout_s` it is
    cancelled, its clean-up runs, and the test fails. The campaign runs on an event loop in a
    thread of its own, so that a clean-up that hangs too, as on RHAPSODY's echo engine with a turn
    that never ends, fails the test `stop_timeout_s` later: its thread is then left behind. Off
    the main thread AsyncFlow installs no signal handlers (it logs a warning), which these tests
    do not use; an interrupt of the test run skips the campaign's clean-up."""
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.syspath_prepend(str(EXAMPLE))
    monkeypatch.syspath_prepend(str(HERE))
    import screening_engine
    from autonmi import Campaign, CampaignConfig
    from autonmi.population import PopulationConfig
    from autonmi.remote import RemoteAgents
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import ConcurrentExecutionBackend
    from screening.agent import Screening
    from screening.benchmark import Benchmark

    bench = Benchmark(**{"agents": 6, "sim_median_s": 0.01, "sim_burn": False, **knobs})
    monkeypatch.setattr(screening_engine, "BENCH", bench)
    screening_engine.ENGINES.clear()

    async def main():
        backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(2))
        flow = await WorkflowEngine.create(backend=backend, work_dir=str(tmp_path))
        remote = RemoteAgents(engine=f"screening_engine:{engine}")
        config = CampaignConfig(
            run_dir=str(tmp_path / "run"),
            populations=2,
            mcp_servers=1,
            toolservices=1,
            telemetry=None,  # this process may already have OpenTelemetry
            cancel_grace_s=10,
            population=PopulationConfig(workers=2, stagger_interval_s=0.0, remote=remote),
        )
        campaign = Campaign(flow, Screening(bench), config)
        try:
            await campaign.start_services()
            try:
                await campaign.run()
                campaign.check()
            finally:
                await campaign.stop_services()
                await campaign.close()
        finally:
            await flow.shutdown()
        return campaign

    took = f"the campaign on {engine} took more than {timeout_s} s"

    async def within_time():
        limit = asyncio.timeout(timeout_s)
        campaign = None
        try:
            async with limit:
                campaign = await main()
        except TimeoutError:
            if not limit.expired():  # a TimeoutError of the campaign's own
                raise
        if limit.expired():  # also where the campaign ended without raising its cancellation
            pytest.fail(took)
        return campaign

    out = {}

    def run():
        try:
            out["campaign"] = asyncio.run(within_time())
        except BaseException as exc:  # noqa: BLE001 - raised again in the test's thread
            out["error"] = exc

    thread = threading.Thread(target=run, name=f"campaign on {engine}", daemon=True)
    thread.start()
    thread.join(timeout_s + stop_timeout_s)
    if thread.is_alive():
        pytest.fail(f"{took}, and its clean-up more than {stop_timeout_s} s")
    if "error" in out:
        raise out["error"]
    return out["campaign"], screening_engine


@needs_remote_side
@pytest.mark.parametrize(
    "engine, says",
    [
        ("stoppable_hanging_engine", "stoppable_hanging_engine took more than 5 s$"),
        ("hanging_engine", "hanging_engine took more than 5 s, and its clean-up more than 3 s$"),
    ],
    ids=["clean-up-ends", "clean-up-hangs"],
)
def test_a_campaign_that_hangs_fails_its_test_when_its_time_is_up(
    monkeypatch, tmp_path, engine, says
):
    """`run_remote`'s time limits, on an engine whose turns never end, well within AUTONMI's own
    turn timeout: the test fails when the campaign's time is up and its clean-up has ended, or,
    where the clean-up hangs too, when its time is up. The campaign's 5 s leave its turns time to
    start, as the echo engine's shutdown hangs only on a running turn."""
    import time

    start = time.monotonic()
    with pytest.raises(pytest.fail.Exception, match=says):
        run_remote(monkeypatch, tmp_path, engine, timeout_s=5, stop_timeout_s=3, lookup_calls=0)
    assert time.monotonic() - start < 30
    import screening_engine

    (made,) = screening_engine.ENGINES
    assert made.started  # the turns had started, and never ended


@needs_remote_side
@pytest.mark.parametrize("lookups", [0, 1], ids=["no-lookups", "mcp-lookups"])
def test_the_screening_passes_its_checks_on_the_remote_side(monkeypatch, tmp_path, lookups):
    """Agents that follow the workflow, on an engine that calls their tools over the tool bridge:
    every check passes, and the check of the calls reads AUTONMI's remote-side fields."""
    campaign, engines = run_remote(monkeypatch, tmp_path, "screening_engine", lookup_calls=lookups)
    checks = {c.name: c for c in campaign.checks}
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items() if not c.ok}
    detail = checks["model_calls_as_scripted"].detail
    assert detail["side"] == "remote" and detail["model_calls"] == detail["scripted_least"] > 0
    assert detail["usage_partial"] == detail["turns_failed"] == 0 and detail["turns"] == 6
    assert "thinking_budget_reaches_the_model" not in checks
    (engine,) = engines.ENGINES
    rows = campaign.rows()
    for r in rows:
        assert r["status"] == "done" and r["finished"] and r["turns"] == 1
        assert r["model_calls"] == len(engine.steps[r["agent_id"]])  # one call per step
        assert r["wrong_key_calls"] is None  # the listener heard none of its replies
    assert detail["model_calls"] == sum(len(s) for s in engine.steps.values())


@needs_remote_side
def test_partial_usage_fails_the_check_of_the_calls_on_the_remote_side(monkeypatch, tmp_path):
    """An engine that reports one agent's usage as partial: its calls cannot be counted, and the
    check of the calls fails, as AUTONMI's own check of the usage does."""
    campaign, _ = run_remote(monkeypatch, tmp_path, "partial_engine", lookup_calls=0)
    checks = {c.name: c for c in campaign.checks}
    calls = checks["model_calls_as_scripted"]
    assert not calls.ok and calls.detail["usage_partial"] == 1
    assert calls.detail["examples"] == {"usage missing or partial": ["mat-000001"]}
    assert calls.detail["model_calls"] == calls.detail["scripted_least"]  # the sum alone would pass
    assert not checks["remote_usage_complete"].ok
    assert checks["every_agent_finishes_and_verifies"].ok


@needs_remote_side
@pytest.mark.parametrize("apart", [False, True], ids=["one-reply", "two-replies"])
def test_wrong_keys_stay_within_the_check_s_range_however_replies_carry_them(
    monkeypatch, tmp_path, apart
):
    """Every third agent passes `analyze` two wrong keys: in one reply, one model call more than
    the script's; in two replies, two more. The listener, which could tell them apart, hears
    nothing on the remote side, and both lie within the one to two the check allows."""
    engine = "miscopy_apart_engine" if apart else "miscopy_engine"
    campaign, engines = run_remote(monkeypatch, tmp_path, engine, lookup_calls=0)
    checks = {c.name: c for c in campaign.checks}
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items() if not c.ok}
    detail = checks["model_calls_as_scripted"].detail
    assert detail["agents_with_wrong_keys"] == 2 and detail["wrong_keys"] == 4
    assert detail["scripted_most"] == detail["scripted_least"] + 2
    assert detail["model_calls"] == detail["scripted_least"] + (2 if apart else 0)
    (made,) = engines.ENGINES
    assert max(made.steps["mat-000000"]) == (1 if apart else 2)  # tool calls in one reply
    rows = {r["agent_id"]: r for r in campaign.rows()}
    assert (
        len(rows["mat-000000"]["wrong_keys"]) == 2 and rows["mat-000000"]["wrong_key_calls"] is None
    )


@needs_remote_side
def test_a_nudge_is_a_second_turn_and_one_call_more_on_the_remote_side(monkeypatch, tmp_path):
    """Agents that end their turn without a report: the screening nudges each once, AUTONMI runs
    the nudge as a second turn, and every check passes."""
    campaign, engines = run_remote(monkeypatch, tmp_path, "forgetful_engine", lookup_calls=0)
    checks = {c.name: c for c in campaign.checks}
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items() if not c.ok}
    rows = {r["agent_id"]: r for r in campaign.rows()}
    nudged = {a for a, r in rows.items() if r.get("nudges")}
    assert nudged == {"mat-000000", "mat-000003"}
    bench = engines.bench()
    for a, r in rows.items():
        script = bench.model_calls_per_agent(len(r["sims"]))
        assert r["turns"] == (2 if a in nudged else 1)
        assert r["model_calls"] == script + (1 if a in nudged else 0)
    assert checks["model_calls_as_scripted"].detail["nudges"] == 2


@needs_remote_side
@pytest.mark.parametrize("engine", ["screening_engine", "forgetful_engine"])
def test_with_the_receipt_each_answer_quotes_its_report_s_in_the_calls_of_the_script(
    monkeypatch, tmp_path, engine
):
    """With `report_receipt`, an engine's agents answer with the receipt their `report` returned,
    as the prompt asks, and the calls are the script's: `report`, then the answer. An agent nudged
    to report quotes the receipt in the turn the nudge starts."""
    campaign, engines = run_remote(
        monkeypatch, tmp_path, engine, lookup_calls=0, report_receipt=True
    )
    checks = {c.name: c for c in campaign.checks}
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items() if not c.ok}
    from screening import physics
    from screening.prompts import LAST_STEP_RECEIPT, REPORT_DOC_RECEIPT, REPORT_TOOL_RECEIPT

    bench = engines.bench()
    (made,) = engines.ENGINES
    assert len(made.roles) == len(made.tools) == bench.agents
    for role in made.roles.values():  # the prompt that reaches the engine asks for the receipt
        assert REPORT_TOOL_RECEIPT in role and role.endswith(LAST_STEP_RECEIPT)
    assert all(t["report"] == REPORT_DOC_RECEIPT for t in made.tools.values())
    for r in campaign.rows():
        v = r["report"]
        quoted = physics.receipt(
            r["agent_id"], v["temperature"], v["doping"], v["score_reported"], bench
        )
        assert made.answers[r["agent_id"]][-1] == quoted
        assert len(made.answers[r["agent_id"]]) == r["turns"] == (2 if r.get("nudges") else 1)
        assert r["model_calls"] == bench.model_calls_per_agent(len(r["sims"])) + r.get("nudges", 0)


# --- the script's --remote ---------------------------------------------------------------------

SCRIPT = EXAMPLE / "miniapp_screening.py"


def script():
    """The example's script as a module, for its command line."""
    spec = importlib.util.spec_from_file_location("miniapp_screening", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DRAGON = {
    "engine": "dragon",
    "pipelines": [
        {
            "name": "qwen",
            "model": {"model_name": "Qwen/Qwen3-8B", "max_tokens": 2048},
            "hardware": {"num_gpus": 1},
        }
    ],
    "pipeline": "qwen",
    "batch": {"num_nodes": 1},
    "turn_timeout_s": 600,
}
"""The README's example of `--remote`'s file."""


@needs_framework
def test_without_remote_the_script_is_as_before(tmp_path):
    module = script()
    cfg = module.parse([])
    assert cfg.remote is None and cfg.remote_agents is None
    assert module.definition(cfg, module.benchmark(cfg)).remote is None  # the side is the rows'


@needs_framework
@pytest.mark.skipif(_installed("autonmi.remote"), reason="this AUTONMI has remote-side agents")
def test_remote_says_it_needs_an_autonmi_with_remote_side_agents(tmp_path, capsys):
    path = tmp_path / "remote.json"
    path.write_text(json.dumps(DRAGON))
    with pytest.raises(SystemExit) as exit:
        script().parse(["--remote", str(path)])
    assert exit.value.code == 2
    assert "needs AUTONMI's remote-side agents (autonmi.remote)" in capsys.readouterr().err


ENGINE = {"engine": "screening_engine:screening_engine"}
"""A file of `--remote` whose engine loads here: the tests' engine (`screening_engine.py`)."""


def _dragon_agents() -> bool:
    return _installed("dragon.ai.agent.batch", "dragon.ai.inference")


@needs_remote_side
def test_remote_builds_autonmi_s_settings_from_a_json_file(tmp_path, monkeypatch):
    from autonmi.remote import Pipeline, RemoteAgents

    monkeypatch.syspath_prepend(str(HERE))
    path = tmp_path / "remote.json"
    path.write_text(json.dumps(DRAGON))
    remote = script().remote_agents(str(path))  # Dragon's engine loads only where Dragon is
    assert isinstance(remote, RemoteAgents) and remote.engine == "dragon"
    assert remote.pipelines == (
        Pipeline("qwen", {"model_name": "Qwen/Qwen3-8B", "max_tokens": 2048}, {"num_gpus": 1}),
    )
    assert remote.pipeline == "qwen" and remote.batch == {"num_nodes": 1}
    assert remote.turn_timeout_s == 600
    path.write_text(json.dumps({**ENGINE, "pipeline": ["a", "b"], "turn_timeout_s": 60}))
    module = script()
    cfg = module.parse(["--remote", str(path), "--populations", "2"])
    assert cfg.remote_agents.pipeline == ("a", "b") and cfg.remote_agents.turn_timeout_s == 60
    # the script reads the remote side whatever the rows carry
    assert module.definition(cfg, module.benchmark(cfg)).remote is True


@needs_remote_side
def test_remote_without_the_receipt_warns_and_with_it_does_not(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(HERE))
    path = tmp_path / "remote.json"
    path.write_text(json.dumps(ENGINE))
    module = script()
    assert module.benchmark(module.parse(["--remote", str(path)])).report_receipt is False
    assert "--remote without --report-receipt" in capsys.readouterr().err
    cfg = module.parse(["--remote", str(path), "--report-receipt"])
    assert module.benchmark(cfg).report_receipt is True
    assert "warning" not in capsys.readouterr().err
    module.parse(["--report-receipt"])  # the local side runs the same prompt, without a warning
    assert "warning" not in capsys.readouterr().err


@needs_remote_side
@pytest.mark.parametrize(
    "args, says",
    [
        (["--runtime", "dragon"], "--remote runs with --runtime local"),
        (["--model", "openai"], "the engine makes the model calls"),
        (["--think-budget", "256"], "a thinking budget does not reach the engine"),
        (["--remote-file-is", "not-json"], "Expecting value"),
        (["--remote-file-is", "[1]"], "a JSON object of RemoteAgents' fields, not list"),
        (["--remote-file-is", '{"engin": "dragon"}'], "unexpected keyword argument 'engin'"),
        (["--remote-file-is", '{"engine": "dragon"}'], "pipelines"),  # AUTONMI's own refusal
        (["--remote-file-is", "missing"], "No such file"),
        (["--remote-file-is", '{"engine": "nosuch_module:make"}'], "No module named 'nosuch_"),
        (["--remote-file-is", '{"engine": "screening_engine:nothing"}'], "has no attribute"),
        (
            ["--remote-file-is", json.dumps({**ENGINE, "pipeline": ["a", "b", "c"]}), "2"],
            "pipeline names 3 pipelines for 2 populations",
        ),
        pytest.param(
            [],
            "remote-side agents on Dragon need",
            marks=pytest.mark.skipif(_dragon_agents(), reason="Dragon's agents are here"),
        ),
    ],
    ids=[
        "dragon-runtime",
        "a-model",
        "thinking",
        "not-json",
        "not-object",
        "typo",
        "no-pipe",
        "gone",
        "no-module",
        "no-factory",
        "pipelines-not-populations",
        "no-dragon",
    ],
)
def test_remote_refuses_what_cannot_run_remote_side(tmp_path, monkeypatch, capsys, args, says):
    """Each refusal comes as the script parses its flags, before anything starts."""
    monkeypatch.syspath_prepend(str(HERE))
    path = tmp_path / "remote.json"
    path.write_text(json.dumps(DRAGON))
    if args and args[0] == "--remote-file-is":
        if args[1] == "missing":
            path = tmp_path / "missing.json"
        else:
            path.write_text(args[1])
        args = ["--populations", args[2]] if len(args) > 2 else []
    with pytest.raises(SystemExit) as exit:
        script().parse(["--remote", str(path), *args])
    assert exit.value.code == 2
    assert says in capsys.readouterr().err


@needs_remote_side
def test_the_script_runs_the_screening_remote_side_and_passes_its_checks(tmp_path):
    """The script with `--remote`, as a user runs it, in a process of its own: its agents on the
    engine that plays the stub over the tool bridge; every check passes, the calls' on the remote
    side, and the run registers no check of the fleet's calls."""
    import dataclasses
    import os
    import subprocess

    remote = tmp_path / "remote.json"
    remote.write_text(json.dumps(ENGINE))
    run_dir = tmp_path / "run"
    args = [
        "--agents", "12", "--populations", "2", "--workers", "4", "--sim-median", "0.01",
        "--no-burn", "--stagger-interval", "0.01", "--run-dir", str(run_dir), "--report-receipt",
    ]  # fmt: skip
    module = script()
    knobs = dataclasses.asdict(module.benchmark(module.parse(args)))  # the engine plays the same
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")])),
        "SCREENING_ENGINE_BENCH": json.dumps(knobs),
    }
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--remote", str(remote)],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=tmp_path,
        env=env,
    )  # fmt: skip
    summary = run_dir / "summary.json"
    assert summary.exists(), proc.stdout[-2000:] + proc.stderr[-2000:]
    summary = json.loads(summary.read_text())
    checks = {c["name"]: c for c in summary["checks"]}
    assert proc.returncode == 0, {n: c["detail"] for n, c in checks.items() if not c["ok"]}
    assert all(c["ok"] for c in checks.values())
    assert "--remote without --report-receipt" not in proc.stderr
    detail = checks["model_calls_as_scripted"]["detail"]
    assert detail["side"] == "remote" and detail["model_calls"] == detail["scripted_least"] > 0
    assert detail["turns"] == 12 and detail["usage_partial"] == 0
    assert {"remote_agents_stopped", "remote_usage_complete"} <= set(checks)
    assert "fleet_calls_match_the_rows" not in checks
    config = json.loads((run_dir / "campaign.json").read_text())["config"]
    assert config["runtime"] == "local"
    assert config["population"]["remote"]["engine"] == "screening_engine:screening_engine"

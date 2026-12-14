"""Application-logic parity for the experimental native adapter (no GPU/runtime)."""

import asyncio
import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("dragon.ai.agent.tools")
from autonmi.store import open_store
from screening import physics
from screening.benchmark import Benchmark
from screening.sim import run_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/agentic-screening-native"))
native = importlib.import_module("screening_native.tools")
variant = importlib.import_module("screening_native")


def test_native_store_uses_a_thread_local_ddict_client(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    dictionary = {}
    attachments = []

    def attach(descriptor):
        attachments.append(descriptor)
        return dictionary

    monkeypatch.setattr(native.DDict, "attach", attach)
    store = native.NativeStore("descriptor")
    store.put("report/a", {"ok": True})
    assert store.get("report/a") == {"ok": True}
    assert store.get("missing", "default") == "default"
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(store.get, "report/a").result() == {"ok": True}
    assert attachments == ["descriptor", "descriptor"]
    assert "screening-store/report/a" in dictionary


def test_native_rows_import_records_and_reports_from_a_distinct_store(monkeypatch):
    shared = open_store("memory:native-shared-regression")
    campaign = open_store("memory:native-campaign-regression")
    directory = {"native_store_spec": "dragon-native:shared-test"}
    monkeypatch.setattr(native.DDict, "attach", lambda descriptor: directory)
    monkeypatch.setattr(native, "native_store", lambda spec: shared)
    definition = variant.NativeScreening(
        Benchmark(agents=1), services=variant.NativeServices("descriptor")
    )
    pop = SimpleNamespace(
        agent_ids=["mat-000000"],
        state={},
        store=campaign,
        store_spec="memory:native-campaign-regression",
        index=0,
    )
    tool_agent = definition.build(pop)
    rec = native.Record("mat-000000")
    rec.sims = [(900.0, 0.1, "res/test")]
    rec.report = {"material": rec.cid, "temperature": 900.0, "doping": 0.1, "score": 1.0}
    shared.put("native/record/mat-000000", native.record_value(rec))
    assert campaign.get("report/mat-000000", None) is None
    assert tool_agent.nudge("mat-000000") is None
    rows = definition.rows(pop)
    assert rows[0]["finished"] and rows[0]["simulations"] == 1
    assert campaign.get("report/mat-000000") == rec.report
    assert definition.directory["config"]["store_spec"] == "dragon-native:shared-test"
    directory["native_store_spec"] = "memory:unsafe"
    with pytest.raises(ValueError, match="shared dragon-native"):
        definition.build(pop)


@pytest.mark.asyncio
async def test_native_lookup_simulate_analyze_report_preserves_records():
    bench = Benchmark(agents=1, sim_median_s=0.001, sim_burn=False, report_receipt=True)
    store = open_store("memory:native-test")
    loop = asyncio.get_running_loop()
    r = native.Resources.__new__(native.Resources)
    r.bench, r.store, r.store_spec = bench, store, "memory:native-test"
    r.io = ThreadPoolExecutor(4)
    r.agents, r.locks = {}, {}
    future = None

    class Router:
        async def open(self):
            nonlocal future
            future = loop.create_future()

            async def get():
                return await future

            return "key", SimpleNamespace(get=get), None

        def close(self, key):
            pass

    class Queue:
        def put(self, request):
            kwargs, _ = request
            result = run_simulation(**kwargs)
            loop.call_soon_threadsafe(future.set_result, result)

    r.replies, r.queue = Router(), Queue()
    native._resources["test"] = r
    token = native.current_agent.set(
        SimpleNamespace(agent_id="mat-000000", tool_context={"directory": "test"})
    )
    try:
        ref = await native.invoke("lookup_reference", {"material": "mat-000000"})
        c = physics.candidate(0, bench)
        assert ref == physics.lookup(c, bench)
        sim = await native.invoke("simulate", {"temperature": 900.0, "doping": 0.1})
        analysis = json.loads(await native.invoke("analyze", {"result_key": sim["result_key"]}))
        report = json.loads(
            await native.invoke(
                "report",
                {
                    "temperature": analysis["temperature"],
                    "doping": analysis["doping"],
                    "score": analysis["score"],
                },
            )
        )
        assert report["saved"] == "report/mat-000000" and report["receipt"]
        value = store.get("native/record/mat-000000")
        assert len(value["sims"]) == 1 and len(value["sim_seconds"]) == 1
        assert value["analyses"] == 1 and value["report"] is not None
        assert (
            native.restore_record(value).sims
            == r.agents["mat-000000"][0].state["records"]["mat-000000"].sims
        )
        with pytest.raises(RuntimeError, match="budget spent"):
            r.agents["mat-000000"][0].state["records"]["mat-000000"].sims *= bench.max_sims
            await native.invoke("simulate", {"temperature": 900.0, "doping": 0.1})
    finally:
        native.current_agent.reset(token)
        native._resources.pop("test")
        r.io.shutdown()

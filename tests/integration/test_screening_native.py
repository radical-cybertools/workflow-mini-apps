"""Application-logic parity for the experimental native adapter (no GPU/runtime)."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("dragon.ai.agent.tools")
from autonmi.store import open_store
from screening import native, physics
from screening.benchmark import Benchmark
from screening.sim import run_simulation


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

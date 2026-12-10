"""Experimental Dragon-native screening tools, reusing application tool logic.

Simulations use node-local process pools, not AsyncFlow task admission. Task
records from that engine are therefore absent; native records are kept separately.
No external MCP lookup is performed: its deterministic latency/data are emulated.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from types import SimpleNamespace

from autonmi.store import open_store
from dragon.ai.agent.batch import current_agent
from dragon.ai.agent.tools import ToolRegistry
from dragon.ai.inference.llm_proxy import SharedReplyRouter
from dragon.data.ddict import DDict
from dragon.native.machine import current
from flowgentic.tools import TaskTool

from . import physics
from .agent import Record, Screening, _native_agent_id
from .benchmark import Benchmark
from .prompts import NUDGE
from .sim import run_simulation

registry = ToolRegistry()
_resources = {}
_stores = {}


class NativeStore:
    """Minimal screening store over DDict, with a client per calling thread."""

    def __init__(self, descriptor):
        self.descriptor = descriptor
        self.local = threading.local()

    def dictionary(self):
        if not hasattr(self.local, "client"):
            self.local.client = DDict.attach(self.descriptor)
        return self.local.client

    def get(self, key, default=None):
        try:
            return self.dictionary()["screening-store/" + key]
        except KeyError:
            return default

    def put(self, key, value):
        self.dictionary()["screening-store/" + key] = value

    def get_tensor(self, key):
        return self.dictionary()["screening-store/" + key]

    def put_tensor(self, key, value):
        self.put(key, value)


def native_store(spec):
    if not spec.startswith("dragon-native:"):
        return open_store(spec)
    if spec not in _stores:
        _stores[spec] = NativeStore(spec.split(":", 1)[1])
    return _stores[spec]


def record_value(record):
    value = asdict(record)
    value["wrong_key_replies"] = list(value["wrong_key_replies"])
    return value


def restore_record(value):
    value = dict(value)
    value["wrong_key_replies"] = set(value["wrong_key_replies"])
    return Record(**value)


class NativeScreening(Screening):
    """Use native records while retaining the original rows and verification."""

    directory = None

    def services(self, run_dir, servers=1):
        return [], []

    def build(self, pop):
        if self.knobs.think_budget or self.knobs.plan_calls:
            raise ValueError("Native pilot supports neither thinking-gain nor notebook tools")
        shared_spec = self.directory["native_store_spec"]
        if shared_spec.startswith("memory:"):
            raise ValueError("Native screening requires a shared store, not process-local memory")
        self.directory["config"] = {"store_spec": shared_spec, "bench": asdict(self.knobs)}
        shared_store = native_store(shared_spec)
        agent = super().build(pop)

        def nudge(cid):
            value = shared_store.get(f"native/record/{cid}", None)
            if value is not None and value["report"] is not None:
                return None
            return NUDGE

        return replace(agent, tools=[], on_task=None, on_call=None, model_kwargs=None, nudge=nudge)

    def rows(self, pop):
        shared_store = native_store(self.directory["native_store_spec"])
        for cid in pop.agent_ids:
            value = shared_store.get(f"native/record/{cid}", None)
            if value is not None:
                pop.state["records"][cid] = restore_record(value)
                if value["report"] is not None:
                    pop.store.put(f"report/{cid}", value["report"])
        return super().rows(pop)


class Resources:
    def __init__(self, descriptor):
        self.directory = DDict.attach(descriptor)
        cfg = self.directory["config"]
        self.bench = Benchmark.from_dict(cfg["bench"])
        self.store_spec = cfg["store_spec"]
        self.store = native_store(self.store_spec)
        self.queue = self.directory[f"queue/{current().hostname}"]
        self.replies = SharedReplyRouter(capacity=8192)
        self.io = ThreadPoolExecutor(max_workers=32, thread_name_prefix="screening-native-io")
        self.agents = {}
        self.locks = {}

    def agent(self, cid):
        if cid not in self.agents:
            pop = SimpleNamespace(
                agent_ids=[cid], state={}, store=self.store, store_spec=self.store_spec, index=0
            )
            definition = Screening(self.bench)
            tools = definition.build(pop)
            self.agents[cid] = (pop, tools)
        return self.agents[cid]

    async def blocking(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.io, fn, *args)


async def invoke(name, args):
    agent = current_agent.get()
    descriptor = agent.tool_context["directory"]
    if descriptor not in _resources:
        # Once per process. Subsequent tool/store I/O uses the bounded executor.
        _resources[descriptor] = Resources(descriptor)
    resources = _resources[descriptor]
    cid = agent.agent_id
    lock = resources.locks.setdefault(cid, asyncio.Lock())
    async with lock:
        pop, tools = resources.agent(cid)
        token = _native_agent_id.set(cid)
        try:
            rec = pop.state["records"][cid]
            if name == "lookup_reference":
                rec.lookups += 1
                await asyncio.sleep(
                    physics.mcp_latency_ms(cid, rec.lookups, resources.bench) / 1000
                )
                if args["material"] != cid:
                    result = {"error": f"unknown material {args['material']!r}"}
                else:
                    result = physics.lookup(
                        physics.candidate(physics.index_of(cid), resources.bench), resources.bench
                    )
            elif name == "simulate":
                if len(rec.sims) >= resources.bench.max_sims:
                    raise RuntimeError(
                        f"simulation budget spent: at most {resources.bench.max_sims} "
                        "simulations per material"
                    )
                tool = next(t for t in tools.tools if isinstance(t, TaskTool))
                kwargs = tool.prepare(cid, uuid.uuid4().hex, args)
                key, replies, handle = await resources.replies.open()
                try:
                    await resources.blocking(resources.queue.put, (kwargs, handle))
                    value = await replies.get()
                finally:
                    resources.replies.close(key)
                if "error" in value:
                    raise RuntimeError(value["error"])
                tools.on_task(
                    SimpleNamespace(
                        ok=True, value=value, info=SimpleNamespace(agent_id=cid, kwargs=kwargs)
                    )
                )
                result = tool.output(value)
            else:
                fn = next(t for t in tools.tools if getattr(t, "__name__", "") == name)

                def execute():
                    inner = _native_agent_id.set(cid)
                    try:
                        return asyncio.run(fn(**args))
                    finally:
                        _native_agent_id.reset(inner)

                result = await resources.blocking(execute)
            await resources.blocking(resources.store.put, f"native/record/{cid}", record_value(rec))
            return result
        finally:
            _native_agent_id.reset(token)


@registry.tool
async def app__lookup_reference(material: str) -> dict:
    """Look up reference data for a material: synthesis conditions and figure of merit."""
    return await invoke("lookup_reference", {"material": material})


@registry.tool
async def app__simulate(temperature: float, doping: float) -> dict:
    """Simulate synthesis at temperature (K) and dopant fraction; return result_key."""
    return await invoke("simulate", {"temperature": temperature, "doping": doping})


@registry.tool
async def app__analyze(result_key: str) -> str:
    """Analyze a simulation result and return convergence and next synthesis conditions."""
    return await invoke("analyze", {"result_key": result_key})


@registry.tool
async def app__report(temperature: float, doping: float, score: float) -> str:
    """Save the best synthesis conditions and score; return saved key and receipt."""
    return await invoke("report", {"temperature": temperature, "doping": doping, "score": score})


def simulation_worker(queue):
    """Serve simulation requests until STOP, returning errors rather than losing replies."""
    from . import sim

    sim.open_store = native_store
    while True:
        request = queue.get()
        if request == "STOP":
            return
        kwargs, reply = request
        try:
            value = run_simulation(**kwargs)
        except Exception as exc:
            value = {"error": f"{type(exc).__name__}: {exc}"}
        reply.put(value)

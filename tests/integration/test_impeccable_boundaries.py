"""The Flowgentic boundaries the agentic-impeccable design rests on (its "Risks" list), proved on
Flowgentic itself with scripted models, so that a Flowgentic change that breaks one fails here
first:

- an agent call's record reaches the runtime's listener before the caller reads the reply;
- the runtime's task order admits an agent call, with the call's ``agent_id`` and ``message``,
  from a structured argument schema;
- two hosts, each with its own runner, share one runtime in one process;
- an inline tool that raises ``Interrupt`` in a called run comes back to the caller as
  ``input_required``, with the interrupt's value as the reply's text;
- ``trim`` gets a reply with parallel tool calls and their results, and what it returns is all
  the model sees next; the task tools of one reply are all prepared before any is admitted, and
  admitted in the reply's order.

Flowgentic is installed separately: this module imports nothing from it at the top, and its
tests skip without it.
"""

import asyncio
import importlib.util
from concurrent.futures import ThreadPoolExecutor

import pytest


def _installed(*modules: str) -> bool:
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except ModuleNotFoundError:
        return False


needs_flowgentic = pytest.mark.skipif(
    not _installed("flowgentic.loop", "radical.asyncflow", "rhapsody"),
    reason="needs Flowgentic (installed separately)",
)


def double(x: int) -> int:
    """Twice x."""
    return 2 * x


async def _scenario(checkpoint: str) -> dict:
    """A coordinator that sends one call to an executor, which runs two task calls in one reply,
    then reports with an inline tool that raises ``Interrupt``. Returns what each hook saw."""
    from typing import Literal

    from flowgentic.fleet import Reply, ToolCall
    from flowgentic.host import Agent, AgentHost, current_agent
    from flowgentic.loop import Interrupt, LoopRunner
    from flowgentic.tools import InProcessAgents, ToolRuntime, agent_tool, task_tool
    from pydantic import BaseModel
    from radical.asyncflow import WorkflowEngine
    from rhapsody.backends import ConcurrentExecutionBackend

    seen: dict = {"log": [], "admitted": [], "records": [], "sent": [], "trims": []}
    log = seen["log"]

    class SendArgs(BaseModel):
        agent_id: Literal["dock", "cg", "fg"]
        message: str

    class Order:
        async def admit(self, info):
            log.append(("admit", info.tool, info.call_id))
            seen["admitted"].append(info)

        def done(self, info):
            log.append(("done", info.tool, info.call_id))

    def prepare(agent_id, call_id, args):
        log.append(("prepare", "double", call_id))
        return dict(args)

    class Model:
        def __init__(self, script):
            self.script, self.n = script, 0

        async def complete(self, messages, tools=None, **kwargs):
            seen["sent"].append((self.script.__name__, [dict(m) for m in messages]))
            self.n += 1
            return self.script(self.n)

    def coordinator(n):
        if n == 1:
            call = ToolCall("c1", "send", {"agent_id": "dock", "message": "c000001,c000002"})
            return Reply("", (call,), finish_reason="tool_calls")
        return Reply("done", (), finish_reason="stop")

    def executor(n):
        if n == 1:
            calls = (ToolCall("e1", "double", {"x": 1}), ToolCall("e2", "double", {"x": 2}))
            return Reply("", calls, finish_reason="tool_calls")
        call = ToolCall("e3", "report", {"compounds": ["c000001", "c000002"]})
        return Reply("", (call,), finish_reason="tool_calls")

    async def report(compounds: list[str]):
        """Report the job."""
        log.append(("report", current_agent()))
        raise Interrupt("T0/d1")

    def coordinator_trim(messages):
        seen["trims"].append(("coordinator", [dict(m) for m in messages]))
        log.append(("coordinator trim", len(messages)))
        if any(m["role"] == "tool" for m in messages):
            return [{"role": "user", "content": "rebuilt"}]
        return messages

    def executor_trim(messages):
        seen["trims"].append(("executor", [dict(m) for m in messages]))
        return [{"role": "user", "content": f"observation {len(messages)}"}]

    def listener(record):
        log.append(("record", type(record).__name__, record.info.call_id))
        seen["records"].append(record)

    backend = await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=2))
    flow = await WorkflowEngine.create(backend=backend)
    telemetry = await flow.start_telemetry(checkpoint_path=checkpoint)
    try:
        exec_host = AgentHost(None, groups={"called": 2}, count_suspended=False)
        agents = InProcessAgents(exec_host, group="called", input=lambda call: f"job {call.key}")
        runtime = ToolRuntime(engine=flow, telemetry=telemetry, order=Order(), agents=agents)
        runtime.add_listener(listener)
        send = agent_tool(name="send", args_schema=SendArgs)
        coord = LoopRunner(Model(coordinator), [send], runtime=runtime, trim=coordinator_trim)
        tools = [task_tool(double, name="double", prepare=prepare), report]
        exec_host.runner = LoopRunner(Model(executor), tools, runtime=runtime, trim=executor_trim)
        coord_host = AgentHost(coord, max_live_agents=1)
        async with flow.workflow_scope("boundaries"), exec_host, coord_host:
            seen["result"], _ = await coord_host.submit(Agent(id="T0", input="observe T0"))
        seen["coordinator_schemas"] = coord.tool_schemas
    finally:
        await flow.shutdown()
        await telemetry.stop()
    return seen


def scenario(tmp_path) -> dict:
    return asyncio.run(_scenario(str(tmp_path / "telemetry")))


@needs_flowgentic
def test_agent_call_record_reaches_the_listener_before_the_caller_reads_it(tmp_path):
    seen = scenario(tmp_path)
    assert seen["result"].status == "done", seen["result"].error
    log = seen["log"]
    record = log.index(("record", "AgentCallRecord", "c1"))
    told = [i for i, e in enumerate(log) if e[0] == "coordinator trim" and e[1] > 1]
    assert told and record < told[0]


@needs_flowgentic
def test_admission_sees_an_agent_call_with_its_agent_id_and_message(tmp_path):
    seen = scenario(tmp_path)
    send = next(i for i in seen["admitted"] if i.tool == "send")
    assert send.agent_id == "T0" and send.call_id == "c1"
    assert send.kwargs == {"agent_id": "dock", "message": "c000001,c000002"}
    schema = seen["coordinator_schemas"][0]["function"]["parameters"]
    assert schema["properties"]["agent_id"]["enum"] == ["dock", "cg", "fg"]
    record = next(r for r in seen["records"] if r.info.tool == "send")
    assert record.info.key == send.key  # the record joins its admission by the call's key


@needs_flowgentic
def test_two_hosts_with_two_runners_share_one_runtime(tmp_path):
    seen = scenario(tmp_path)
    assert seen["result"].status == "done"
    names = [s for s, _ in seen["sent"]]
    assert names == ["coordinator", "executor", "executor", "coordinator"]
    assert {r.info.tool for r in seen["records"]} == {"double", "send"}


@needs_flowgentic
def test_interrupt_in_a_called_run_comes_back_as_input_required(tmp_path):
    seen = scenario(tmp_path)
    record = next(r for r in seen["records"] if r.info.tool == "send")
    assert record.outcome == "input_required"
    assert record.reply.status == "input_required" and record.reply.text == "T0/d1"
    reporter = next(e[1] for e in seen["log"] if e[0] == "report")
    assert reporter.startswith("dock:")  # the called run's id: the callee and the task
    _, after = next(t for t in seen["trims"] if t[0] == "coordinator" and len(t[1]) > 1)
    assert after[-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "send: the agent asks for input: T0/d1",
    }


@needs_flowgentic
def test_trim_gets_parallel_calls_and_their_results(tmp_path):
    seen = scenario(tmp_path)
    executor_trims = [m for who, m in seen["trims"] if who == "executor"]
    assert [m["role"] for m in executor_trims[1]] == ["user", "assistant", "tool", "tool"]
    assert [c["id"] for c in executor_trims[1][1]["tool_calls"]] == ["e1", "e2"]
    assert [m["content"] for m in executor_trims[1][2:]] == ["2", "4"]
    second = [m for who, m in seen["sent"] if who == "executor"][1]
    assert [m["role"] for m in second] == ["user"]  # what trim returned, and only that
    steps = [e for e in seen["log"] if e[0] in ("prepare", "admit") and e[1] == "double"]
    assert steps == [
        ("prepare", "double", "e1"),
        ("prepare", "double", "e2"),
        ("admit", "double", "e1"),
        ("admit", "double", "e2"),
    ]

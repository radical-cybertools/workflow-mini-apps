"""Engines for the screening's end-to-end run on the remote side (``test_screening_remote.py``).

An engine is an agent backend of RHAPSODY's, which AUTONMI's remote-side populations
(``PopulationConfig.remote``) send their agents' turns to; ``RemoteAgents.engine`` names a
factory below as ``"screening_engine:<factory>"``. ``ScreeningEngine`` is RHAPSODY's echo engine
whose agents play the screening's stub model (``screening.stub.ScreeningStub``) and call the
screening's tools over MCP, on the tool bridge AUTONMI serves them on, as Dragon's agents do. Each
step of a turn is one model call in the turn's usage. It needs RHAPSODY's agent contract and its
echo engine, which no RHAPSODY release has yet.

The factories take no arguments: the test sets ``BENCH``, the run's benchmark, before the campaign
starts, or, for a run in a process of its own, ``SCREENING_ENGINE_BENCH`` in the environment, the
benchmark's knobs as a JSON object (``Benchmark(**knobs)``); it reads the engines made from
``ENGINES``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os

from rhapsody.backends.agents import TurnResult
from rhapsody.testing.echo_agent import EchoAgentBackend
from screening import physics
from screening.benchmark import Benchmark
from screening.prompts import NUDGE
from screening.stub import ScreeningStub, tool_results

BENCH = None
"""The run's `screening.benchmark.Benchmark`, set by the test."""


def bench() -> Benchmark:
    """The run's benchmark: `BENCH`, or else the knobs in `SCREENING_ENGINE_BENCH`."""
    if BENCH is not None:
        return BENCH
    knobs = json.loads(os.environ["SCREENING_ENGINE_BENCH"])
    return Benchmark(**{k: tuple(v) if isinstance(v, list) else v for k, v in knobs.items()})


ENGINES: list = []
"""Every engine the factories below made, in order."""


class ScreeningEngine(EchoAgentBackend):
    """An engine whose agents play the screening's stub, calling its tools over MCP.

    Each turn runs the stub's steps on the agent's first MCP server, the tool bridge, over
    streamable HTTP with the server's token: ask the stub for the next tool call, make it, and add
    the call and its result to the conversation, until the stub answers, at most
    `max_tool_call_iterations` steps. `partial` names agents whose usage the engine reports as
    partial. `miscopy` names agents that pass `analyze` two wrong keys the first time they analyze,
    in one reply, or with `apart` in two replies one after the other, then the key they are given
    back. `forget` names agents that end their first turn without calling `report`, so that the
    screening nudges them, and report in the turn the nudge starts. An agent's final answer is the
    stub's (`ScreeningStub.answer`): with `report_receipt`, the receipt of its last report, and
    otherwise, or before any report, the word DONE. The engine keeps each agent's role (the system
    prompt AUTONMI sends) and the descriptions of the tools the tool bridge lists to it.
    """

    def __init__(
        self,
        partial: tuple[str, ...] = (),
        miscopy: tuple[str, ...] = (),
        apart: bool = False,
        forget: tuple[str, ...] = (),
    ) -> None:
        super().__init__("agents")
        self.apart = apart
        self.stub = ScreeningStub(bench())
        self.servers: dict[str, list] = {}
        self.partial = set(partial)
        self.miscopy = set(miscopy)
        self.forget = set(forget)
        self.steps: dict[str, list[int]] = {}  # agent -> each reply's tool calls, in order
        self.answers: dict[str, list[str]] = {}  # agent -> each turn's final answer, in order
        self.roles: dict[str, str] = {}  # agent -> its role, the system prompt AUTONMI sends
        self.tools: dict[str, dict[str, str]] = {}  # agent -> tool name -> its description

    async def start_agents(self, specs):
        specs = list(specs)
        self.roles.update({s.agent_id: s.role for s in specs})  # called once per batch
        servers = {s.agent_id: list(s.mcp_servers) for s in specs}
        bare = [dataclasses.replace(s, mcp_servers=[]) for s in specs]
        failures = await super().start_agents(bare)
        self.servers.update({a: got for a, got in servers.items() if a not in failures and got})
        return failures

    async def _turn(self, agent, task):
        agent_id = agent.spec.agent_id
        if agent_id not in self.servers:
            return await super()._turn(agent, task)
        self.started.add((agent_id, task["prompt"]))
        try:
            new, steps = await self._steps(agent, task["prompt"], self.servers[agent_id][0])
        except asyncio.CancelledError:
            self._fail(task, "agent stopped")
        except Exception as exc:  # noqa: BLE001 - the turn fails with it
            self._fail(task, f"the turn failed: {type(exc).__name__}: {exc}")
        else:
            agent.history.extend(new)
            usage = {
                "prompt_tokens": 8 * len(agent.history),
                "output_tokens": 8 * steps,
                "cached_prompt_tokens": 0,
                "model_calls": steps,
                "partial": agent_id in self.partial,
            }
            answer = new[-1]["content"]
            task["return_value"] = TurnResult(agent_id, agent.turns, answer, None, new, 0.0, usage)
            task["response"], task["usage"] = answer, usage
            agent.turns += 1
            self._callback_func(task, "DONE")
        finally:
            agent.running = None
            self._run_next(agent)

    def _calls(self, agent_id: str, messages: list[dict]) -> list[tuple[str, dict]]:
        """The next reply's tool calls: the stub's one, or a miscopying agent's."""
        results = tool_results(messages)
        name, data = results[-1] if results else (None, {})
        if name == "analyze" and "result_keys_returned_by_simulate" in data:
            key = data["result_keys_returned_by_simulate"][-1]
            wrong = sum(
                1 for n, d in results if n == "analyze" and "result_keys_returned_by_simulate" in d
            )
            if self.apart and wrong < 2:  # the second wrong key, in a reply of its own
                return [("analyze", {"result_key": f"{key}-again"})]
            return [("analyze", {"result_key": key})]
        call = self.stub.next_call(messages)
        if call is None:
            return []
        nudged = any(m.get("role") == "user" and m.get("content") == NUDGE for m in messages)
        if call[0] == "report" and agent_id in self.forget and not nudged:
            return []  # the turn ends without a report: the screening nudges the agent
        analyzed = any(n == "analyze" for n, _ in results)
        if call[0] == "analyze" and agent_id in self.miscopy and not analyzed:
            key = call[1]["result_key"]
            if self.apart:
                return [("analyze", {"result_key": f"{key}-miscopied"})]
            return [
                ("analyze", {"result_key": f"{key}-miscopied"}),
                ("analyze", {"result_key": f"{key}-again"}),
            ]
        return [call]

    async def _steps(self, agent, prompt: str, server) -> tuple[list[dict], int]:
        import httpx2
        from mcp import Client
        from mcp.client.streamable_http import streamable_http_client

        agent_id = agent.spec.agent_id
        new: list[dict] = [{"role": "user", "content": prompt}]
        headers = {"Authorization": f"Bearer {server.token}"} if server.token else {}
        timeout = httpx2.Timeout(30.0, read=300.0)
        async with (
            httpx2.AsyncClient(headers=headers, timeout=timeout) as http,
            Client(streamable_http_client(server.url, http_client=http)) as client,
        ):
            if agent_id not in self.tools:  # what the tool bridge tells the model of each tool
                listed = await client.list_tools()
                self.tools[agent_id] = {t.name: t.description or "" for t in listed.tools}
            for step in range(1, agent.spec.max_tool_call_iterations + 1):
                calls = self._calls(agent_id, agent.history + new)
                self.steps.setdefault(agent_id, []).append(len(calls))
                if not calls:
                    answer = self.stub.answer(agent.history + new)
                    self.answers.setdefault(agent_id, []).append(answer)
                    new.append({"role": "assistant", "content": answer})
                    return new, step
                n = len(agent.history) + len(new)
                ids = [f"call-{n}-{k}" for k in range(len(calls))]
                new.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": i, "function": {"name": name, "arguments": json.dumps(args)}}
                            for i, (name, args) in zip(ids, calls, strict=True)
                        ],
                    }
                )
                for i, (name, args) in zip(ids, calls, strict=True):
                    result = await client.call_tool(name, args)
                    text = result.content[0].text if result.content else ""
                    if result.is_error:
                        raise RuntimeError(f"{name}: {text}")
                    new.append({"role": "tool", "tool_call_id": i, "content": text})
        raise RuntimeError(f"no answer within {agent.spec.max_tool_call_iterations} model calls")


def screening_engine() -> ScreeningEngine:
    engine = ScreeningEngine()
    ENGINES.append(engine)
    return engine


def partial_engine() -> ScreeningEngine:
    """Reports the usage of `mat-000001`'s turns as partial."""
    engine = ScreeningEngine(partial=("mat-000001",))
    ENGINES.append(engine)
    return engine


def miscopy_engine() -> ScreeningEngine:
    """Every third agent passes `analyze` two wrong keys in one reply, once."""
    agents = [physics.cid_of(i) for i in range(bench().agents) if i % 3 == 0]
    engine = ScreeningEngine(miscopy=tuple(agents))
    ENGINES.append(engine)
    return engine


def miscopy_apart_engine() -> ScreeningEngine:
    """Every third agent passes `analyze` two wrong keys, in two replies one after the other."""
    agents = [physics.cid_of(i) for i in range(bench().agents) if i % 3 == 0]
    engine = ScreeningEngine(miscopy=tuple(agents), apart=True)
    ENGINES.append(engine)
    return engine


def forgetful_engine() -> ScreeningEngine:
    """Every third agent ends its first turn without its report, and reports when nudged."""
    agents = [physics.cid_of(i) for i in range(bench().agents) if i % 3 == 0]
    engine = ScreeningEngine(forget=tuple(agents))
    ENGINES.append(engine)
    return engine


class HangingEngine(ScreeningEngine):
    """An engine whose agents' turns never end: each waits until it is cancelled. RHAPSODY's echo
    engine waits for its running turns as it shuts down, so a campaign on it hangs in its clean-up
    too, unless `stoppable`: then its shutdown cancels the turns first."""

    def __init__(self, stoppable: bool = False) -> None:
        super().__init__()
        self.stoppable = stoppable

    async def _steps(self, agent, prompt: str, server) -> tuple[list[dict], int]:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def shutdown(self) -> None:
        if self.stoppable:
            await self.stop_agents(timeout=0)  # cancels the running turns
        await super().shutdown()


def hanging_engine() -> ScreeningEngine:
    """No agent's turn ends, and the engine's shutdown waits for them."""
    engine = HangingEngine()
    ENGINES.append(engine)
    return engine


def stoppable_hanging_engine() -> ScreeningEngine:
    """No agent's turn ends, but the engine's shutdown cancels them."""
    engine = HangingEngine(stoppable=True)
    ENGINES.append(engine)
    return engine

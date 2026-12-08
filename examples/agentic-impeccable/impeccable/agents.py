"""The run's two agent levels on Flowgentic: their tools, runners and hosts, on one runtime.

A target's coordinator (the coordinator ``LoopRunner`` on the coordinator host, with the
coordinator fleet) has three tools:

- ``screen()``: a task tool, ML1 on the target's next batch;
- ``send(agent_id, message)``: an agent tool. ``agent_id`` is the stage (``dock``, ``cg`` or
  ``fg``) and ``message`` the compound ids, comma-separated. ``InProcessAgents`` runs the job as
  a called run on the executor host; its first message is the job's observation (``job_input``);
- ``stop(lead)``: inline; it commits, ends the target ``stopped_lead`` and interrupts.

An executor (the executor ``LoopRunner`` on the executor host's group ``called``, with the
executor fleet; one run per job) has ``dock``, ``esmacs_cg``, ``ddmd_round`` and ``esmacs_fg``
(task tools), ``compound_info`` (an MCP tool: reference data from the run's MCP server,
``mcp_server.py``, through Flowgentic's tool service; not a decision, so neither committed nor
charged) and ``report`` (inline: it commits, records the job's report under
``results/<job>/report.json``, emits the report's ``ResultReady``, then raises
``Interrupt(<job id>)``, which the caller reads as ``input_required``, a job's normal end).

A task tool runs ``workers.run_tool`` on the mini-app's engine. Its ``prepare`` builds the task's
input from the state (``RunContext.prepared``); the runtime's order (``commit.CommitOrder``)
commits the call, and its listener (``commit.EvidenceListener``) applies the result. The model
reads a task's value. The inline tools are objects with Flowgentic's inline-tool attributes
(``name``, ``description``, ``args_schema``, ``takes_call_id``): an async ``__call__`` that gets
the tool call's id, so it commits the same call the fleet listener recorded. The runtime's tool
service (``ReferenceCheck``) checks each ``compound_info`` call as the inline tools check theirs
before it sends it on."""

from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import unquote

from flowgentic.host import AgentHost, current_agent
from flowgentic.loop import Interrupt, LoopRunner
from flowgentic.tools import InProcessAgents, ToolRuntime, agent_tool, mcp_tool, task_tool
from pydantic import BaseModel, Field

from .canon import digest
from .commit import TASK_TOOLS, CommitOrder, EvidenceListener
from .context import RunContext
from .prompts import (
    LEVELS,
    SYSTEM_COORDINATOR,
    SYSTEM_EXECUTOR,
    executor_observation,
    make_trim,
)
from .state import Refused
from .workers import run_tool

SYSTEMS = {"coordinator": SYSTEM_COORDINATOR, "executor": SYSTEM_EXECUTOR}
_COMPOUND = "a compound id of the job, such as c000123"


class NoArgs(BaseModel):
    pass


class SendArgs(BaseModel):
    agent_id: Literal["dock", "cg", "fg"] = Field(
        description="the stage: dock (S1), cg (S3-CG) or fg (S2 then S3-FG)"
    )
    message: str = Field(description="the compound ids, separated by commas")


class StopArgs(BaseModel):
    lead: str = Field(description="a confirmed lead's compound id")


class DockArgs(BaseModel):
    compound: str = Field(description=_COMPOUND)
    exhaustiveness: Literal[1, 4] = Field(description="1 for a first dock, 4 to re-dock")


class CompoundArgs(BaseModel):
    compound: str = Field(description=_COMPOUND)


class ReportArgs(BaseModel):
    compounds: list[str] = Field(description="every compound id of the job")


TASKS = {
    "screen": (NoArgs, "ML1 on the next batch of the library: its best compounds by ML1 estimate."),
    "dock": (DockArgs, "S1 docking of one compound: exhaustiveness 1 first, 4 to re-dock."),
    "esmacs_cg": (CompoundArgs, "One S3-CG replica set on one compound."),
    "ddmd_round": (CompoundArgs, "One S2 (DeepDriveMD) pose refinement round on one compound."),
    "esmacs_fg": (CompoundArgs, "One S3-FG replica set on one compound."),
}


def _value(out: dict) -> Any:
    """What the model reads of a task's result: the value, not the worker's stamps."""
    return out["value"]


def _task_tool(ctx: RunContext, name: str):
    schema, description = TASKS[name]

    def prepare(agent_id: str, call_id: str, args: dict) -> dict:
        return {"inp": ctx.prepared(agent_id, name, args)}

    return task_tool(
        run_tool,
        name=name,
        description=description,
        args_schema=schema,
        prepare=prepare,
        output=_value,
    )


class _Inline:
    """An inline tool that commits through the run's order."""

    takes_call_id = True

    def __init__(self, ctx: RunContext, order: CommitOrder):
        self.ctx, self.order = ctx, order


class Stop(_Inline):
    name = "stop"
    description = "End the target with a confirmed lead."
    args_schema = StopArgs

    async def __call__(self, lead: str, _call_id: str):
        agent_id = current_agent()
        self.order.commit(agent_id, _call_id, "stop", {"lead": lead})
        self.ctx.who(agent_id)[1].outcome = "stopped_lead"
        raise Interrupt(lead)


class Report(_Inline):
    name = "report"
    description = (
        "Report the job, alone in its reply, with every compound of the job; it ends the job. "
        "The report's numbers come from the recorded results."
    )
    args_schema = ReportArgs

    async def __call__(self, compounds: list[str], _call_id: str):
        rec = self.order.commit(current_agent(), _call_id, "report", {"compounds": compounds})
        job = self.ctx.jobs[rec["agent"]]
        report, lid = job.report(), f"{job.job_id}/report"
        self.ctx.reports[job.job_id] = report
        self.ctx.write_result(lid, {"report": report})
        self.ctx.emit(
            "ResultReady",
            target=rec["target"],
            level="executor",
            agent=job.job_id,
            decision_id=rec["decision_id"],
            logical_task_id=lid,
            action="report",
            stage=job.stage,
            payload_hash=digest(report),
        )
        raise Interrupt(job.job_id)


COMPOUND_INFO = mcp_tool(
    "compound_info",
    description=(
        "Reference data on one compound of the job: its molecular weight (mw), logP (logp) and "
        "the binding free energies, in kcal/mol, of similar known compounds (similar_range). "
        "It costs no budget."
    ),
    args_schema=CompoundArgs,
    idempotent=True,
)


class ReferenceCheck:
    """The runtime's tool service (``ToolRuntime(service=...)``), in front of the run's
    reference service (``mcp_server.ReferenceServer``): it checks a ``compound_info`` call as
    ``stop`` and ``report`` check theirs (an executor's, on a compound of its job; else refused,
    with a ``DecisionRejected``, and nothing is sent), then sends it to the service's client
    with the target's workload seed, which the model does not give. The call's key
    (``agent/scope/call``, Flowgentic's) names the agent and the call."""

    def __init__(self, ctx: RunContext, order: CommitOrder, reference):
        self.ctx, self.order, self.reference = ctx, order, reference

    async def call(self, uid: str, tool: str, args: dict, *, idempotent: bool = False) -> Any:
        parts = uid.split("/")
        agent_id, call_id = unquote(parts[0]), unquote(parts[-1])
        level, target, job = self.ctx.who(agent_id)
        try:
            if job is None:
                raise Refused(f"{tool} is an executor's tool")
            job.check_tool(tool, args.get("compound"))
        except Refused as exc:
            found = self.ctx.listeners[level].reply_of(agent_id, call_id)
            agent = job.job_id if job is not None else agent_id
            rc = found[0] if found else None
            self.order.rejected(level, agent, tool, str(exc), rc, call_id)
            raise
        client = await self.reference.client()
        sent = {**args, "seed": target.seed}
        return await client.call(uid, tool, sent, idempotent=idempotent)


@dataclass
class Agents:
    """One run's agents: the two hosts, the runtime with its order and listener, the fleets and
    runners by level, and the task tools by name (for the warm-up)."""

    coord_host: AgentHost
    exec_host: AgentHost
    runtime: ToolRuntime
    order: CommitOrder
    listener: EvidenceListener
    fleets: dict[str, Any]
    runners: dict[str, LoopRunner]
    tasks: dict[str, Any]


def _tools(ctx: RunContext | None, order: CommitOrder | None) -> tuple[dict, dict[str, list]]:
    """The task tools by name, and each level's tools in the order its model is shown them."""
    tasks = {name: _task_tool(ctx, name) for name in TASKS}
    send = agent_tool(
        name="send",
        description="Send compounds to an executor, which runs one stage on them and reports.",
        args_schema=SendArgs,
    )
    return tasks, {
        "coordinator": [tasks["screen"], send, Stop(ctx, order)],
        "executor": [*(tasks[name] for name in TASK_TOOLS), COMPOUND_INFO, Report(ctx, order)],
    }


class _NoModel:
    async def complete(self, messages, tools=None, **kwargs):
        raise RuntimeError("these runners only give their tools' schemas")


def tool_schemas() -> dict[str, list[dict]]:
    """Each level's tools as a run's runners send them to the model (for the probe)."""
    host = AgentHost(None, groups={"called": 1})
    runtime = ToolRuntime(agents=InProcessAgents(host, group="called"))
    _, tools = _tools(None, None)
    return {
        level: LoopRunner(_NoModel(), tools[level], runtime=runtime).tool_schemas
        for level in LEVELS
    }


def build(ctx: RunContext, fleets: dict[str, Any], flow, telemetry, reference) -> Agents:
    """The agents of one run on ``flow`` (an AsyncFlow engine) and its ``telemetry``, with the
    two levels' fleets (``PlannerFleet``s) and the run's reference data
    (``mcp_server.ReferenceServer``); it sets ``ctx.listeners`` to the fleets' listeners. The
    hosts are not started."""
    cfg = ctx.cfg
    ctx.listeners = {level: fleet.listener for level, fleet in fleets.items()}
    order = CommitOrder(ctx)

    def job_input(call) -> str:
        """A job's first message: its observation, which names it in its marker."""
        return executor_observation(ctx.jobs[ctx.job_by_key[call.key]])[0]

    def started(job_id: str) -> None:
        job = ctx.jobs[job_id]
        ctx.emit(
            "ExecutorStarted",
            target=f"T{job.target.t}",
            level="executor",
            agent=job_id,
            decision_id=job_id,
            action="send",
            stage=job.stage,
            compounds=list(job.compounds),
        )

    # Both hosts are started (``async with``), and a started host starts each agent as it comes
    # under Flowgentic's default stagger ("by_mode") too; ``stagger=None`` says so whatever the
    # mode, so no wave of targets or jobs is held back.
    exec_host = AgentHost(
        None, groups={"called": cfg.executor_slots}, count_suspended=False, stagger=None
    )
    transport = InProcessAgents(exec_host, group="called", input=job_input)
    runtime = ToolRuntime(
        engine=flow,
        telemetry=telemetry,
        order=order,
        agents=transport,
        service=ReferenceCheck(ctx, order, reference),
    )
    listener = EvidenceListener(ctx)
    runtime.add_listener(listener)
    tasks, tools = _tools(ctx, order)
    trims = {
        "coordinator": make_trim("coordinator", ctx.lookup, ctx.registry, started),
        "executor": make_trim(
            "executor", ctx.lookup, ctx.registry, started, current_agent=current_agent
        ),
    }
    runners = {
        level: LoopRunner(
            fleets[level],
            tools[level],
            runtime=runtime,
            system_prompt=SYSTEMS[level],
            trim=trims[level],
            max_model_calls=cfg.max_model_calls,
        )
        for level in LEVELS
    }
    exec_host.runner = runners["executor"]
    coord_host = AgentHost(runners["coordinator"], max_live_agents=cfg.admit, stagger=None)
    return Agents(coord_host, exec_host, runtime, order, listener, fleets, runners, tasks)

"""The model side of the three modes: the transports behind each level's Flowgentic ``Fleet``.

The agents, tools, ``trim`` and hooks are the same in every mode; only the transports differ:

- **fixture** (``FixtureTransport``): the design's rules, from the agent's state, deterministic.
- **live** (``HTTPTransport``): a vLLM server per endpoint (``live_fleet``), or OpenRouter for
  the coordinator (``openrouter_fleet``), with the decoding of ``decoding(cfg)``.
- **replay** (``ReplayTransport``): the decisions a live run committed, agent by agent, after
  checking the new run's observation against the recorded one; past an agent's last record, the
  end the live run gave its target (``LiveEnded``).

A transport reads the agent from the marker of the latest observation in the request
(``latest_marker``): ``trim`` makes that observation the history's first message (the loop puts
its system prompt before it), and a re-ask's message comes after it.

``PlannerFleet`` builds a level's fleet over any of them: each replica wrapped in
``ValidatingTransport``, ``Recovery(check, outage_s=cfg.outage_s)`` (a fixture or replay replica
is never down; a live one serves again once ``GET {base_url}/models`` answers 200), and
``FleetListener`` on Flowgentic's listener hook (``Fleet.add_listener``, which gets each call's
``CallRecord`` and ``Reply``).

**Validity.** ``ValidatingTransport`` checks every reply: a tool call at least, known tools,
arguments that fit the tool's JSON schema, exactly one call for a coordinator. An invalid reply
is asked again of the inner transport, with the request and one more user message giving the
reason; after ``cfg.max_attempts`` invalid replies it raises ``InvalidOutput``, which fails the
agent (the driver ends its target ``planner_invalid_output``). It never picks an action itself.

**Events.** Each attempt is a ``ModelCall``: a rejected one emitted at once by the validating
transport, with a ``DecisionRejected`` (``reason`` starts ``invalid reply:``); the accepted one by
the listener, with the call's ``wait_s`` for admission (the fleet admits a call once, before
its first attempt, so a rejected attempt's ``wait_s`` is 0) and its own ``service_s``. Tokens
are the attempt's ``usage``; ``cached_tokens`` its ``prompt_tokens_details.cached_tokens``, None
when the server did not say. ``model`` is the reply's; ``provider`` OpenRouter's
``raw["provider"]`` when there, else the fleet's (``local``, ``openrouter``, or empty). The
listener also keeps each attempt's raw reply (content, tool calls with their arguments, usage as
the provider gave it, with its ``cost`` when it gave one) for the run's ``model/replies.jsonl``
(``FleetListener.drain_replies``).

**Warm-up.** A request whose latest observation is ``warmup_observation(level)`` (the marker's
agent is the reserved ``WARMUP``) is a warm-up call. The fixture and replay answer it with the
level's fixed call (``WARMUP_CALLS``) without a lookup, a reply number or a record; a live
transport sends it to the model as any call. It is validated as any call; the listener records
its attempts as actor ``warmup`` with no target, and keeps no reply order for it.

**Logical ordinals** (pre-flight F6). An executor's reply number ``r`` counts only replies that
committed a call, and ``index`` only committed calls in the reply; a coordinator's decision ``j``
counts its committed decisions. Replay keys by them: each agent's committing replies in order,
each with only its committed calls. Tool-call ids are ``call_<agent>_<reply>_<index>``: the
recorded ordinals in replay; in the fixture, the reply's number per agent (from 0 for a
coordinator, 1 for an executor) and the call's place in it, which are the ordinals since every
fixture reply commits. The listener records each accepted reply's call order (``reply_of``) for
the driver's commitment to number from."""

import asyncio
import copy
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import jsonschema
from flowgentic.fleet import CallRecord, Fleet, HTTPTransport, Recovery, Reply, ToolCall

from .prompts import LEVELS, WARMUP, WARMUP_CALLS, parse_marker, reask
from .state import JobState, TargetEnd, TargetState, _fits

log = logging.getLogger(__name__)

OPENROUTER = "https://openrouter.ai/api/v1"
_NOTES = 1024  # accepted replies waiting for the fleet's listener, at most
# The key of ``Reply.raw`` in which a transport says why it answered without a tool call (the
# fixture's "no rule applies"); the validating transport gives it as the rejection's reason.
_NO_CALL = "impeccable_no_call"


class InvalidOutput(Exception):
    """No valid reply in ``max_attempts``: the agent fails, its target ends
    ``planner_invalid_output``. ``reasons``: one per attempt.

    The count is per sending of the call: when a later attempt meets a transient server error,
    the fleet's ``Recovery`` sends the whole call again and the count starts again at 1, so a
    decision can see more than ``max_attempts`` invalid replies. That takes an outage in the
    middle of a re-ask, and ``outage_s`` bounds how long the resends go on."""

    def __init__(self, level: str, agent: str, reasons: list[str]):
        said = " | ".join(reasons)
        super().__init__(f"{level} {agent}: no valid reply in {len(reasons)} attempts: {said}")
        self.level, self.agent, self.reasons = level, agent, list(reasons)


class ReplayMismatch(Exception):
    """The replay's observation differs from the live run's, or the live run committed no more
    for the agent: its target ends ``replay_mismatch``."""

    def __init__(self, agent: str, what: str):
        super().__init__(f"{agent}: {what}")
        self.agent, self.what = agent, what


# The live outcomes a target can end with after its agents' last committed decision (ruling R1)
LIVE_ENDS = (
    "planner_invalid_output",
    "planner_service_failed",
    "executor_failed",
    "worker_failed",
    "deadline",
)


class LiveEnded(TargetEnd):
    """The replay used every recorded decision of an agent whose live run ended the target with
    ``outcome``, one of ``LIVE_ENDS``, without a final decision: the replay ends it there with
    the same outcome (ruling R1). Its message is the outcome, as ``TargetEnd``'s is."""

    def __init__(self, agent: str, outcome: str):
        super().__init__(outcome)
        self.agent = agent


def latest_marker(messages: Sequence[Any]) -> dict:
    """The marker of the latest observation: the last user message that carries one, as
    ``parse_marker`` reads it. ValueError without one."""
    for m in reversed(messages):
        content = m.get("content") if isinstance(m, dict) and m.get("role") == "user" else None
        if isinstance(content, str):
            try:
                return parse_marker(content)
            except ValueError:
                continue
    raise ValueError("no observation with an impeccable marker in the request")


def _marker_or_none(messages: Sequence[Any]) -> dict | None:
    try:
        return latest_marker(messages)
    except ValueError:
        return None


def _reply(
    agent: str, n: int, calls: list[tuple[str, dict]], model: str, content="", raw=None
) -> Reply:
    tcs = tuple(
        ToolCall(f"call_{agent}_{n}_{i}", name, args) for i, (name, args) in enumerate(calls)
    )
    finish = "tool_calls" if tcs else "stop"
    reply_id = f"{model}_{agent}_{n}"
    return Reply(content, tcs, finish_reason=finish, id=reply_id, model=model, raw=raw)


def _warmup_reply(level: str, model: str) -> Reply:
    """The answer to a warm-up call: the level's fixed call, nothing looked up or counted."""
    tool, args = WARMUP_CALLS[level]
    return _reply(WARMUP, 0, [(tool, copy.deepcopy(args))], model)


# ---- the fixture


def coordinator_rule(state: TargetState, cfg) -> tuple[str, dict] | None:
    """The fixture coordinator's action, the first of these the state allows: a confirmed lead
    -> ``stop`` (the best); S3-CG means <= ``fx_fg_threshold`` not yet in fg -> ``send`` fg, the
    best ``send_fg``; docked estimates <= ``fx_cg_threshold`` not yet in cg -> ``send`` cg, the
    best ``send_cg``; screened, undocked -> ``send`` dock, the best ``send_dock`` by ML1; else
    ``screen``. None when none of them is allowed."""
    allowed = state.allowed()
    stages = state.send_stages() if "send" in allowed else []
    if "stop" in allowed:
        leads = [c for c in state.best("FG", len(state.fg)) if state.lead_confirmed(c)]
        return "stop", {"lead": leads[0]}
    picks = {
        "fg": [
            c
            for c in state.best("CG", len(state.cg))
            if c not in state.fg and state._estimate("CG", c) <= cfg.fx_fg_threshold
        ][: cfg.send_fg],
        "cg": [
            c
            for c in state.best("S1", len(state.docked))
            if c not in state.cg and state.docked[c] <= cfg.fx_cg_threshold
        ][: cfg.send_cg],
        "dock": [c for c in state.best("ML1", len(state.screened)) if c not in state.docked][
            : cfg.send_dock
        ],
    }
    for stage in ("fg", "cg", "dock"):
        if stage in stages and picks[stage]:
            return "send", {"agent_id": stage, "message": ",".join(picks[stage])}
    if "screen" in allowed:
        return "screen", {}
    return None


def executor_rule(job: JobState, cfg) -> list[tuple[str, dict]]:
    """The fixture executor's calls, one per compound that needs one and is allowed one, in the
    job's order, as far as the target's budget left covers them; else ``report`` with every
    compound. It reads what the executor's observation shows (``JobState.report`` over this
    job's sets, the pose shifts of ``JobState.raw`` after the target's): a first dock at
    exhaustiveness 1, a re-dock at 4 when the S1 estimate is within ``fx_redock_halfwidth`` of
    ``fx_redock_center``; S3-CG while its SE is above ``cg_refine_se``; S2 while the last pose
    shift is above ``pose_refine`` (or there is none), then S3-FG while its SE is above
    ``fg_refine_se``.

    Admission charges a reply's calls in order, so the rule keeps a running cost: a call that
    the budget left after the earlier ones does not cover stays out (a later, cheaper one may
    still go), and admission takes every call of the reply."""
    report, out = job.report(), []
    left = job.target.budget_left
    for cid in job.compounds:
        call = _executor_call(job, cid, report.get(cid), cfg)
        if call is None:
            continue
        tool, args = call
        cost = job._cost(tool, **{k: v for k, v in args.items() if k != "compound"})
        if _fits(cost, left):
            out.append(call)
            left -= cost
    return out or [("report", {"compounds": list(job.compounds)})]


def _executor_call(job: JobState, cid: str, entry: dict | None, cfg) -> tuple[str, dict] | None:
    """The call the fixture's rule gives ``cid`` (``entry``: its line of the job's report), if
    the job allows one."""
    allowed = dict(job.allowed_calls(cid))
    if job.stage == "dock":
        borderline = entry is not None and (
            abs(entry["estimate"] - cfg.fx_redock_center) < cfg.fx_redock_halfwidth
        )
        if "dock" in allowed and (entry is None or borderline):
            return "dock", {"compound": cid, **allowed["dock"]}
    elif job.stage == "cg":
        if "esmacs_cg" in allowed and (entry is None or entry["se"] > cfg.cg_refine_se):
            return "esmacs_cg", {"compound": cid}
    else:
        shifts = job.target.rounds.get(cid, []) + job.raw(cid)["rounds"]
        if "ddmd_round" in allowed and (not shifts or shifts[-1] > cfg.pose_refine):
            return "ddmd_round", {"compound": cid}
        if "esmacs_fg" in allowed and (entry is None or entry["se"] > cfg.fg_refine_se):
            return "esmacs_fg", {"compound": cid}
    return None


class FixtureTransport:
    """The fixture planner of one level: the rule's tool calls for the agent of the latest
    observation, whose state ``lookup(agent)`` gives, after ``latency_s``. A warm-up call gets
    the level's fixed call. A coordinator state the rule has no action for gets a reply without
    a tool call, which the validating transport refuses with the fixture's reason ("fixture: no
    rule applies: ..."): no fallback action."""

    model = "fixture"

    def __init__(self, level: str, lookup: Callable[[str], Any], cfg, latency_s: float = 0.0):
        if level not in LEVELS:
            raise ValueError(f"unknown level {level!r}; use one of {list(LEVELS)}")
        self.level, self.lookup, self.cfg, self.latency_s = level, lookup, cfg, latency_s
        self._next: dict[str, int] = {}  # the agent's next reply number

    async def complete(self, messages: Sequence[Any], tools=None, **kwargs) -> Reply:
        agent = latest_marker(messages)["agent"]
        if self.latency_s > 0:
            await asyncio.sleep(self.latency_s)
        if agent == WARMUP:
            return _warmup_reply(self.level, self.model)
        state = self.lookup(agent)
        if self.level == "executor":
            calls = executor_rule(state, self.cfg)
        else:
            action = coordinator_rule(state, self.cfg)
            if action is None:  # a reply without a call: it takes no reply number
                said = f"fixture: no rule applies: {_no_rule(agent, state)}"
                return _reply(agent, -1, [], self.model, content=said, raw={_NO_CALL: said})
            calls = [action]
        n = self._next.get(agent, 0 if self.level == "coordinator" else 1)
        self._next[agent] = n + 1
        return _reply(agent, n, calls, self.model)


def _no_rule(agent: str, state: TargetState) -> str:
    """Why ``coordinator_rule`` has no action for the target's state."""
    allowed = state.allowed()
    stages = state.send_stages() if "send" in allowed else []
    to = f" (to {', '.join(stages)})" if stages else ""
    said = ", ".join(sorted(allowed)) or "nothing"
    return f"{agent} allows {said}{to}, and no compound passes the fixture's thresholds"


# ---- replay


class ReplayTransport:
    """The decisions a live run committed at one level (``DecisionLog.read``), returned agent by
    agent: for the agent of the latest observation (a target, or the job an executor runs), its
    next committing reply, with only its committed calls in index order. Before it returns one,
    the observation's evidence ids and ``obs`` hash must equal the record's ``evidence_ids`` and
    ``obs_hash`` (the hash covers the evidence payloads); else it raises ``ReplayMismatch`` and
    consumes nothing. With no reply left, it raises ``LiveEnded`` when the live run ended the
    agent's target with one of ``LIVE_ENDS`` (``outcomes``, the live run.json's), else
    ``ReplayMismatch``. A warm-up call gets the level's fixed call and reads no record."""

    model = "replay"

    def __init__(self, level: str, decisions: list[dict], outcomes: dict | None = None):
        if level not in LEVELS:
            raise ValueError(f"unknown level {level!r}; use one of {list(LEVELS)}")
        self.level, self.outcomes = level, dict(outcomes or {})
        replies: dict[str, dict[int, list[dict]]] = {}
        for rec in decisions:
            if rec["level"] == level:
                replies.setdefault(rec["agent"], {}).setdefault(rec["reply"], []).append(rec)
        self._left: dict[str, list[list[dict]]] = {}
        for agent, by_reply in replies.items():
            for r, recs in by_reply.items():
                recs.sort(key=lambda x: x["index"])
                if len({x["index"] for x in recs}) != len(recs):
                    raise ValueError(f"{agent} reply {r}: two records with one index")
            self._left[agent] = [by_reply[r] for r in sorted(by_reply)]

    async def complete(self, messages: Sequence[Any], tools=None, **kwargs) -> Reply:
        marker = latest_marker(messages)
        agent = marker["agent"]
        if agent == WARMUP:
            return _warmup_reply(self.level, self.model)
        left = self._left.get(agent)
        if not left:
            ended = self.outcomes.get(agent.split("/")[0])
            if ended in LIVE_ENDS:
                raise LiveEnded(agent, ended)
            raise ReplayMismatch(
                agent,
                f"no record left: the live run committed no more {self.level} decisions for it",
            )
        recs, r = left[0], left[0][0]["reply"]
        diffs, ids, obs = [], marker["evidence"], marker["obs"]
        if {tuple(x["evidence_ids"]) for x in recs} != {tuple(ids)}:
            diffs.append(f"evidence differs: recorded {recs[0]['evidence_ids']}, observed {ids}")
        if {x["obs_hash"] for x in recs} != {obs}:
            diffs.append(f"obs differs: recorded {recs[0]['obs_hash']}, observed {obs}")
        if diffs:
            raise ReplayMismatch(agent, f"reply {r}: " + "; ".join(diffs))
        left.pop(0)
        tcs = tuple(
            ToolCall(f"call_{agent}_{r}_{x['index']}", x["tool"], copy.deepcopy(x["args"]))
            for x in recs
        )
        return Reply(
            "", tcs, finish_reason="tool_calls", id=f"replay_{agent}_{r}", model=self.model
        )


# ---- the fleets' listener


@dataclass(frozen=True)
class ReplyCalls:
    """An accepted reply, as the driver's commitment needs it: Flowgentic's ``agent_id`` (a
    coordinator's id, an executor's run id); the logical ``agent``, ``evidence_ids`` and
    ``obs_hash`` of the observation it answered (empty without a marker); ``seq``, the agent's
    accepted replies so far, this one included, committing or not; the ``attempt`` accepted;
    ``calls``, its ``(call id, tool)`` in the reply's order."""

    agent_id: str
    agent: str
    evidence_ids: tuple[str, ...]
    obs_hash: str
    seq: int
    attempt: int
    calls: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Note:
    attempt: int
    service_s: float
    marker: dict | None


class FleetListener:
    """A level's model calls: ``ModelCall`` and ``DecisionRejected`` events through ``emit``
    (``Emitter.emit``), each attempt's raw reply (``drain_replies``), and each agent's latest
    accepted reply (``reply_of``). ``actor`` names the mode (``fixture``, ``live``,
    ``replay``); a warm-up call's attempts are actor ``warmup``, and a call's
    ``meta={"actor": ...}`` (through ``Fleet.ainvoke``) names the accepted attempt's actor. It
    never raises: a failure is logged and counted in ``errors``, since a raising fleet listener
    fails the call."""

    def __init__(self, level: str, emit: Callable[..., Any], *, actor: str, provider: str = ""):
        self.level, self.emit, self.actor, self.provider = level, emit, actor, provider
        self.errors = 0
        self._notes: dict[int, tuple[Reply, _Note]] = {}  # by id(reply), until the fleet's call
        self._latest: dict[str, ReplyCalls] = {}
        self._seq: dict[str, int] = {}
        self._replies: list[dict] = []

    def drain_replies(self) -> list[dict]:
        """The raw replies kept since the last drain, in the order they arrived, for the run's
        ``model/replies.jsonl``; the listener lets them go. One per attempt: who and the
        attempt (``target``, ``level``, ``agent``, ``evidence_ids``, ``actor``, ``attempt``,
        ``accepted``, ``reason`` when rejected, ``wait_s``, ``service_s``), then the reply
        (``id``, ``model``, ``provider``, ``finish_reason``, ``content``, ``reasoning``,
        ``tool_calls`` with their ``args``, ``invalid_tool_calls`` with their raw
        ``arguments``, ``usage`` as the provider gave it, else Flowgentic's ``Usage``, and its
        ``cost`` when the provider gave one, else None)."""
        out, self._replies = self._replies, []
        return out

    def reply_of(self, agent_id: str, call_id: str) -> tuple[ReplyCalls, int] | None:
        """The agent's latest accepted reply and the place of ``call_id`` in it, or None."""
        rc = self._latest.get(agent_id)
        places = [i for i, (cid, _) in enumerate(rc.calls) if cid == call_id] if rc else []
        return (rc, places[0]) if places else None

    def forget(self, agent_id: str) -> None:
        """The agent ended: drop its replies."""
        self._latest.pop(agent_id, None)
        self._seq.pop(agent_id, None)

    def _guard(self, fn: Callable[..., Any], *args, **kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except Exception:
            self.errors += 1
            log.exception("the %s fleet's listener failed", self.level)

    def _who(self, marker: dict | None) -> dict:
        agent = (marker or {}).get("agent", "")
        evidence = list((marker or {}).get("evidence", []))
        return {
            "target": "" if agent == WARMUP else agent.split("/")[0],
            "level": self.level,
            "agent": agent,
            "evidence_ids": evidence,
        }

    def _actor(self, marker: dict | None, meta: Any = None) -> str:
        if (marker or {}).get("agent") == WARMUP:
            return "warmup"
        if isinstance(meta, dict) and isinstance(meta.get("actor"), str):
            return meta["actor"]
        return self.actor

    def _provider(self, reply: Reply) -> str:
        raw = reply.raw if isinstance(reply.raw, dict) else {}
        return raw["provider"] if isinstance(raw.get("provider"), str) else self.provider

    def _model_call(self, reply: Reply, marker, actor: str, **fields) -> None:
        usage = reply.usage
        self.emit(
            "ModelCall",
            **self._who(marker),
            actor=actor,
            model=reply.model or "",
            provider=self._provider(reply),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            cached_tokens=usage.cached_tokens if usage else None,
            **fields,
        )

    def _keep(self, reply: Reply, marker, actor: str, *, accepted: bool, reason, **fields) -> None:
        raw = reply.raw if isinstance(reply.raw, dict) else {}
        usage = raw.get("usage")
        if isinstance(usage, dict):
            usage = copy.deepcopy(usage)
        else:
            usage = asdict(reply.usage) if reply.usage is not None else None
        self._replies.append(
            {
                **self._who(marker),
                "actor": actor,
                **fields,
                "accepted": accepted,
                "reason": reason,
                "id": reply.id,
                "model": reply.model or "",
                "provider": self._provider(reply),
                "finish_reason": reply.finish_reason,
                "content": reply.content,
                "reasoning": reply.reasoning,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "args": copy.deepcopy(c.args)}
                    for c in reply.tool_calls
                ],
                "invalid_tool_calls": [
                    {"id": c.id, "name": c.name, "arguments": c.arguments, "error": c.error}
                    for c in reply.invalid_tool_calls
                ],
                "usage": usage,
                "cost": usage.get("cost") if isinstance(usage, dict) else None,
            }
        )

    # the validating transport's side

    def accepted(self, reply: Reply, *, attempt: int, service_s: float, marker) -> None:
        """Keep an accepted attempt's note until the fleet's listener call for it."""
        if len(self._notes) >= _NOTES:
            self._notes.pop(next(iter(self._notes)))
        self._notes[id(reply)] = (reply, _Note(attempt, service_s, marker))

    def rejected(self, reply: Reply, *, attempt: int, service_s: float, marker, reason: str):
        """A rejected attempt: its ``ModelCall`` and ``DecisionRejected``, now, and its raw
        reply."""
        actor = self._actor(marker)
        fields = {"attempt": attempt, "wait_s": 0.0, "service_s": float(service_s)}
        self._guard(self._model_call, reply, marker, actor, **fields)
        self._guard(self._keep, reply, marker, actor, accepted=False, reason=reason, **fields)
        names = ",".join(c.name for c in (*reply.tool_calls, *reply.invalid_tool_calls))
        who = self._who(marker)
        reason = f"invalid reply: {reason}"
        rejected = {"actor": actor, "attempt": attempt, "action": names, "reason": reason}
        self._guard(self.emit, "DecisionRejected", **who, **rejected)

    # the fleet's side

    def __call__(self, record: CallRecord, reply: Reply) -> None:
        _, note = self._notes.pop(id(reply), (None, _Note(1, record.service_s, None)))
        if (note.marker or {}).get("agent") != WARMUP:  # a warm-up commits nothing
            self._guard(self._order, record, reply, note)
        actor = self._actor(note.marker, record.meta)
        fields = {
            "attempt": note.attempt,
            "wait_s": float(record.wait_s),
            "service_s": float(note.service_s),
        }
        self._guard(self._model_call, reply, note.marker, actor, **fields)
        self._guard(self._keep, reply, note.marker, actor, accepted=True, reason=None, **fields)

    def _order(self, record: CallRecord, reply: Reply, note: _Note) -> None:
        marker = note.marker or {}
        seq = self._seq[record.agent_id] = self._seq.get(record.agent_id, 0) + 1
        self._latest[record.agent_id] = ReplyCalls(
            agent_id=record.agent_id,
            agent=marker.get("agent", ""),
            evidence_ids=tuple(marker.get("evidence", ())),
            obs_hash=marker.get("obs", ""),
            seq=seq,
            attempt=note.attempt,
            calls=tuple((c.id, c.name) for c in reply.tool_calls),
        )


# ---- validity


def _schemas(tools) -> dict[str, dict]:
    """Each tool's name and parameters' JSON schema, from the OpenAI tool schemas sent."""
    out = {}
    for t in tools or ():
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            out[fn["name"]] = fn.get("parameters") or {"type": "object"}
    return out


class ValidatingTransport:
    """Wraps a level's transport and checks each reply (see the module's docstring): an
    invalid one is asked again, with the reason, at most ``cfg.max_attempts`` times in all,
    then ``InvalidOutput``. ``listener``: the level's ``FleetListener``, which emits a rejected
    attempt's events and takes the accepted one's note. Errors of the inner transport pass as
    they are (the fleet's ``Recovery`` waits out a transient one)."""

    def __init__(self, inner, level: str, cfg, listener: FleetListener):
        if level not in LEVELS:
            raise ValueError(f"unknown level {level!r}; use one of {list(LEVELS)}")
        self.inner, self.level, self.cfg, self.listener = inner, level, cfg, listener
        self._validators: dict[str, Any] = {}

    @property
    def model(self) -> str | None:
        return getattr(self.inner, "model", None)

    @property
    def base_url(self) -> str | None:
        return getattr(self.inner, "base_url", None)

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if callable(close):
            await close()

    async def complete(self, messages: Sequence[Any], tools=None, **kwargs) -> Reply:
        marker = _marker_or_none(messages)
        sent, reasons = list(messages), []
        for attempt in range(1, self.cfg.max_attempts + 1):
            t0 = time.monotonic()
            reply = await self.inner.complete(sent, tools, **kwargs)
            service_s = time.monotonic() - t0
            reason = self.check(reply, tools)
            if reason is None:
                self.listener.accepted(reply, attempt=attempt, service_s=service_s, marker=marker)
                return reply
            reasons.append(reason)
            self.listener.rejected(
                reply, attempt=attempt, service_s=service_s, marker=marker, reason=reason
            )
            sent = [*messages, {"role": "user", "content": reask(self.level, reason)}]
        raise InvalidOutput(self.level, (marker or {}).get("agent", ""), reasons)

    def check(self, reply: Reply, tools) -> str | None:
        """Why ``reply`` is not valid for ``tools`` (the OpenAI tool schemas sent), or None."""
        n = len(reply.tool_calls) + len(reply.invalid_tool_calls)
        if n == 0:
            why = reply.raw.get(_NO_CALL) if isinstance(reply.raw, dict) else None
            return why if isinstance(why, str) else "no tool call"
        out = []
        if self.level == "coordinator" and n > 1:
            out.append(f"{n} tool calls; the coordinator answers with exactly one tool call")
        schemas = _schemas(tools)
        for c in reply.invalid_tool_calls:
            out.append(f"the arguments of {c.name or '?'} do not parse ({c.error})")
        for c in reply.tool_calls:
            if c.name not in schemas:
                out.append(f"unknown tool {c.name or '?'}; the tools are {', '.join(schemas)}")
                continue
            error = self._args_error(schemas[c.name], c.args)
            if error is not None:
                out.append(f"the arguments of {c.name} do not fit its schema: {error}")
        return "; ".join(out) or None

    def _args_error(self, schema: dict, args: dict) -> str | None:
        key = json.dumps(schema, sort_keys=True)
        validator = self._validators.get(key)
        if validator is None:
            kind = jsonschema.validators.validator_for(schema, jsonschema.Draft202012Validator)
            validator = self._validators[key] = kind(schema)
        error = jsonschema.exceptions.best_match(validator.iter_errors(args))
        if error is None:
            return None
        where = "/".join(str(p) for p in error.path)
        return f"{where}: {error.message}" if where else error.message


# ---- the fleets


class PlannerFleet(Fleet):
    """A level's fleet (named for the level): each of ``transports`` wrapped in a
    ``ValidatingTransport``, ``Recovery`` with ``cfg.outage_s``, and its ``FleetListener``, as
    ``listener``. ``probe(transport)`` says whether a replica's server serves again; without one
    a replica is never down (fixture, replay)."""

    def __init__(
        self,
        level: str,
        transports: Sequence[Any],
        cfg,
        emit: Callable[..., Any],
        *,
        actor: str,
        provider: str = "",
        probe: Callable[[Any], Awaitable[bool]] | None = None,
    ):
        if level not in LEVELS:
            raise ValueError(f"unknown level {level!r}; use one of {list(LEVELS)}")
        self.level = level
        self.listener = FleetListener(level, emit, actor=actor, provider=provider)
        replicas = [ValidatingTransport(t, level, cfg, self.listener) for t in transports]

        async def check(i: int):
            if probe is None or await probe(replicas[i].inner):
                return replicas[i]
            return None

        recovery = Recovery(check, outage_s=cfg.outage_s)
        super().__init__(replicas, recovery=recovery, name=level)
        self.add_listener(self.listener)


def decoding(cfg) -> dict:
    """What every live request carries: temperature (sent even at 0: Qwen3's generation config
    defaults to 0.6), seed, ``max_tokens``, ``tool_choice`` and Qwen3's thinking switch."""
    return {
        "temperature": cfg.temperature,
        "seed": cfg.planner_seed,
        "max_tokens": cfg.max_tokens,
        "tool_choice": cfg.tool_choice,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.thinking}},
    }


def _models_probe(api_key: str, timeout: float) -> Callable[[Any], Awaitable[bool]]:
    """A replica's server serves when ``GET {base_url}/models`` answers 200."""

    async def probe(transport) -> bool:
        auth = {"Authorization": f"Bearer {api_key}"}
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{transport.base_url}/models", headers=auth)
        return response.status_code == 200

    return probe


def fixture_fleet(level: str, lookup, cfg, emit, *, latency_s: float = 0.0) -> PlannerFleet:
    transport = FixtureTransport(level, lookup, cfg, latency_s)
    return PlannerFleet(level, [transport], cfg, emit, actor="fixture")


def replay_fleet(
    level: str, decisions: list[dict], cfg, emit, *, outcomes: dict | None = None
) -> PlannerFleet:
    """The replay of a live run's ``decisions`` at ``level``; ``outcomes``, the live run's, let
    a target end where the live run ended it (``ReplayTransport``)."""
    transport = ReplayTransport(level, decisions, outcomes)
    return PlannerFleet(level, [transport], cfg, emit, actor="replay")


def live_fleet(
    endpoints: list[str], api_key: str, model: str, cfg, level: str, emit
) -> PlannerFleet:
    """One ``HTTPTransport`` per endpoint (an OpenAI-compatible base URL, ``.../v1``)."""
    transports = [
        HTTPTransport(model, base_url=url, api_key=api_key, timeout=cfg.timeout_s, **decoding(cfg))
        for url in endpoints
    ]
    probe = _models_probe(api_key, cfg.timeout_s)
    return PlannerFleet(level, transports, cfg, emit, actor="live", provider="local", probe=probe)


def openrouter_fleet(
    model: str, key: str, provider: list[str], cfg, emit, *, base_url: str = OPENROUTER
) -> PlannerFleet:
    """The coordinator on OpenRouter: ``provider`` pinned in order, fallbacks off, the same
    decoding as ``live_fleet``.

    OpenRouter's ``GET /models`` answers 200 whether or not the pinned provider serves, so the
    probe always says it serves: after a transient error ``Recovery`` amounts to sending the
    call again every ``poll_s`` (Flowgentic's default, 5 s) until ``cfg.outage_s`` has
    passed."""
    pinned = {"order": list(provider), "allow_fallbacks": False}
    transport = HTTPTransport(
        model,
        base_url=base_url,
        api_key=key,
        timeout=cfg.timeout_s,
        provider=pinned,
        **decoding(cfg),
    )
    probe = _models_probe(key, cfg.timeout_s)
    return PlannerFleet(
        "coordinator", [transport], cfg, emit, actor="live", provider="openrouter", probe=probe
    )

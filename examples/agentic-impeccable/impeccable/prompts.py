"""What the agents see: the two system prompts, one observation per decision, the marker that
ties an observation to the decision it leads to, and the ``trim`` that rebuilds the observation
before each model call.

An observation is rendered from the funnel's state only (``TargetState`` for a coordinator,
``JobState`` for an executor): nothing from another target, nothing not applied yet. Lists are
sorted best first (lowest estimate, then compound id) and capped. Its last line is the marker::

    [[impeccable agent=<agent id> evidence=<evidence ids, comma-separated> obs=<obs_hash>]]

``agent`` is the target (``T0``) for a coordinator and the job (``T0/d3``) for an executor;
``evidence`` the ids of the state's evidence, which the next decision cites (empty before the
first result); ``obs_hash`` the digest of the agent, the evidence ``[[id, payload_hash], ...]``,
the sorted allowed actions and the budget left. ``last``, the last action's results and
refusals, and an executor's reference data (its ``compound_info`` results) are shown but stay
out of the hash. The same state gives the same text and hash.

Two more texts reach the model: the re-ask after an invalid reply (``reask``), and a warm-up
call's observation (``warmup_observation``), whose marker names the reserved agent ``WARMUP``.

A prompt or a template that changes bumps ``PROMPT_VERSION``."""

import ast
import json
import re
from collections.abc import Callable

from . import chem
from .canon import digest
from .state import STAGE_TOOLS, JobState, Refused, TargetEnd, TargetState

PROMPT_VERSION = 1
LEVELS = ("coordinator", "executor")
CAPS = {"ML1": 20, "S1": 10, "CG": 5}  # list lengths in a coordinator's observation; S3-FG: all

Trim = Callable[[list[dict]], list[dict]]

SYSTEM_COORDINATOR = """\
You coordinate a drug-discovery funnel for one protein target. A lower (more negative) binding \
free energy estimate, in kcal/mol, means stronger binding. The stages, cheapest and least \
accurate first: ML1 screening (an ML model scores a batch of the library and keeps its best \
compounds), S1 docking, S3-CG (coarse binding free energy sets), then S2 pose refinement and \
S3-FG (fine binding free energy sets).

Each turn you get an observation: the goal, the budget left, the compounds at each stage with \
their estimates, the result of your last action and the actions allowed now. Answer with \
exactly one tool call:
- screen(): ML1 on the next batch of the library.
- send(agent_id, message): an executor runs one stage on some compounds and reports back. \
agent_id is the stage: dock (S1), cg (S3-CG) or fg (S2 then S3-FG); message is the compound \
ids, separated by commas.
- stop(lead): end the target with a confirmed lead.
Use only the actions the observation allows and the compounds it lists. A refused call comes \
back with the reason."""

SYSTEM_EXECUTOR = """\
You run one job of a drug-discovery funnel: one stage for a few compounds of one protein \
target. A lower (more negative) binding free energy estimate, in kcal/mol, means stronger \
binding. Each turn you get an observation: the job's compounds with their results so far, the \
rule for when a compound needs another call, the budget left and the calls allowed now.

Per compound, refine or report. In one reply, call at most one simulation tool per compound; \
the calls of a reply run in parallel, and their results come in the next observation. \
compound_info(compound) returns reference data on a compound and costs no budget. When no \
compound needs another call, call report(compounds) with every compound of the job, alone in \
its reply. A refused call comes back with the reason."""

REASK = (
    "Your reply was not accepted: {reason}. Answer again with {what}, as the observation allows."
)
_WHAT = {"coordinator": "exactly one tool call", "executor": "tool calls only"}

# The reserved agent of a warm-up call (no target, no job), and the call each level answers it
# with: the fixture and replay answer with it and change nothing; a live model is asked for it.
WARMUP = "warmup"
WARMUP_CALLS = {"coordinator": ("screen", {}), "executor": ("report", {"compounds": []})}

_MARKER = re.compile(
    r"\[\[impeccable agent=(?P<agent>\S+) evidence=(?P<evidence>\S*) obs=(?P<obs>\S+)\]\]"
)
# How Flowgentic shows the model a call its admission refused (``state.Refused``): a task tool
# ("<tool> failed: Refused: <reason>"), an agent tool ("<tool> failed: failed: not sent:
# refused: Refused: <reason>"), an inline tool ("Error: Refused('<reason>')\n Please fix ...").
_REFUSED = re.compile(
    r"[\w.-]+ failed: (?:failed: not sent: refused: )?Refused: (?P<reason>.*)"
    r"|Error: Refused\((?P<arg>.*)\)\n Please fix your mistakes\.",
    re.S,
)
_STAGE = {"dock": "S1 docking", "cg": "S3-CG", "fg": "S2 pose refinement and S3-FG"}


# ---- markers


def _marker(agent: str, evidence: list[list[str]], allowed: list[str], budget_left: float):
    ids = [eid for eid, _ in evidence]
    obs = digest(
        {
            "agent": agent,
            "evidence": [[eid, h] for eid, h in evidence],
            "allowed": sorted(allowed),
            "budget_left": budget_left,
        }
    )
    return f"[[impeccable agent={agent} evidence={','.join(ids)} obs={obs}]]", ids, obs


def parse_marker(text: str) -> dict:
    """The last marker in ``text``: ``{"agent", "evidence": [ids], "obs"}``."""
    found = list(_MARKER.finditer(text))
    if not found:
        raise ValueError("no impeccable marker in the text")
    m = found[-1]
    evidence = m["evidence"].split(",") if m["evidence"] else []
    return {"agent": m["agent"], "evidence": evidence, "obs": m["obs"]}


# ---- rendering


def _e(x: float) -> str:
    return f"{x:.3f}"


def _section(title: str, rows: list[tuple[float, str, str]], cap: int | None) -> list[str]:
    """A titled list, best first; ``rows`` are (estimate, compound, line)."""
    if not rows:
        return [f"{title}: none"]
    rows = sorted(rows, key=lambda r: (r[0], r[1]))
    shown = rows if cap is None else rows[:cap]
    say = "all shown" if len(shown) == len(rows) else f"the best {len(shown)} shown"
    return [f"{title}: {len(rows)}, {say}", *(f"  {cid}  {line}" for _, cid, line in shown)]


def _value(value: dict) -> str:
    return ", ".join(
        f"{k} {_e(v) if isinstance(v, float) else v}" for k, v in sorted(value.items())
    )


def _coordinator_result(r: dict) -> str:
    where = f" ({r['id']})" if r.get("id") else ""
    if r["action"] == "screen":
        top = sorted(r["top"], key=lambda p: (p[1], p[0]))
        best = f"; the best, {top[0][0]}, ML1 {_e(top[0][1])}" if top else ""
        return f"screen{where}: {len(top)} compounds screened{best}"
    parts = []
    for cid, entry in r["report"].items():
        rounds = f" S2 rounds {entry['rounds']}" if "rounds" in entry else ""
        parts.append(f"{cid} {_e(entry['estimate'])} se {_e(entry['se'])} n {entry['n']}{rounds}")
    return f"send to {r['stage']}{where}: " + ("; ".join(parts) or "no compound has a result")


def _executor_result(r: dict) -> str:
    return f"{r['tool']} {r['compound']}: {_value(r['value'])} ({r['id']})"


def _last(last: dict | None, render: Callable[[dict], str]) -> list[str]:
    lines = [f"Last result: {render(r)}" for r in (last or {}).get("results") or []]
    for r in (last or {}).get("refused") or []:
        args = r["args"] if isinstance(r["args"], str) else json.dumps(r["args"], sort_keys=True)
        lines.append(f"Refused: {r['tool']} {args}: {r['reason']}")
    return lines or ["Last action: none yet."]


# ---- the coordinator


def coordinator_observation(
    state: TargetState, last: dict | None = None
) -> tuple[str, list[str], str]:
    """The coordinator's observation of its target: ``(text, evidence_ids, obs_hash)``. Each
    compound is listed at the furthest stage it reached, with that stage's estimate. ``last``:
    ``{"results": [TargetState.last_result], "refused": [{"tool", "args", "reason"}]}``, or
    None."""
    cfg, agent = state.cfg, f"T{state.t}"
    allowed = sorted(state.allowed())
    batches = -(-cfg.library_size // cfg.ml1_batch)

    ml1 = [(state.screened[c], c, _e(state.screened[c])) for c in state.screened]
    s1, s3cg, s3fg = [], [], []
    for c, est in state.docked.items():
        # docked by hand, without a record (tests): one dock at exhaustiveness 1
        se = cfg.sigma_s1_exh1 if state.dock_exh.get(c, 1) == 1 else cfg.sigma_s1_exh4
        s1.append((est, c, f"{_e(est)}  se {_e(se)}  docks {state.docks.get(c, 1)}"))
    for c, sets in state.cg.items():
        mean, se = chem.mean_se(sets, cfg.sigma_cg)
        s3cg.append((mean, c, f"{_e(mean)}  se {_e(se)}  sets {len(sets)}"))
    for c, sets in state.fg.items():
        mean, se = chem.mean_se(sets, cfg.sigma_fg)
        line = (
            f"{_e(mean)}  se {_e(se)}  sets {len(sets)}  S2 rounds {len(state.rounds.get(c, []))}"
        )
        s3fg.append((mean, c, line + ("  confirmed lead" if state.lead_confirmed(c) else "")))
    lines = [
        f"Target {agent}. Goal: confirm a lead, a compound whose S3-FG mean is at most "
        f"{_e(cfg.theta_lead)} kcal/mol with a standard error at most {_e(cfg.confirm_se)}, "
        "then stop(lead) with it.",
        f"Budget left: {state.budget_left:.2f} of {cfg.budget:.2f}. "
        f"Batches screened: {state.next_batch} of {batches}.",
        f"Costs: screen {cfg.cost_ml1:g} a batch; dock {cfg.cost_s1_exh1:g} a compound "
        f"({cfg.cost_s1_exh4:g} to re-dock); S3-CG {cfg.cost_cg:g} a set; S2 {cfg.cost_s2:g} "
        f"a round; S3-FG {cfg.cost_fg:g} a set.",
        "",
        *_section(
            f"Screened, not yet docked (ML1 estimate, se {_e(cfg.ml1_sigma)})",
            [r for r in ml1 if r[1] not in state.docked],
            CAPS["ML1"],
        ),
        *_section(
            "Docked, no S3-CG yet (S1 estimate, se, docks)",
            [r for r in s1 if r[1] not in state.cg],
            CAPS["S1"],
        ),
        *_section(
            "S3-CG, no S3-FG yet (mean, se, sets)",
            [r for r in s3cg if r[1] not in state.fg],
            CAPS["CG"],
        ),
        *_section("S3-FG (mean, se, sets, S2 rounds)", s3fg, None),
        "",
        *_last(last, _coordinator_result),
        "",
        *_coordinator_allowed(state, allowed, batches),
    ]
    marker, ids, obs = _marker(agent, state.evidence, allowed, state.budget_left)
    lines += [f"Latest evidence: {', '.join(ids) or 'none'}.", marker]
    return "\n".join(lines), ids, obs


def _coordinator_allowed(state: TargetState, allowed: list[str], batches: int) -> list[str]:
    if not allowed:
        return ["Allowed now: nothing."]
    cfg, out = state.cfg, ["Allowed now:"]
    if "screen" in allowed:
        out.append(f"- screen(): ML1 on batch {state.next_batch + 1} of {batches}.")
    if "send" in allowed:
        what = {
            "dock": f"dock (S1; up to {cfg.send_dock} screened compounds not yet docked)",
            "cg": f"cg (S3-CG; up to {cfg.send_cg} docked compounds)",
            "fg": f"fg (S2 then S3-FG; up to {cfg.send_fg} compounds with an S3-CG estimate)",
        }
        stages = ", ".join(what[s] for s in state.send_stages())
        out.append(
            f"- send(agent_id, message): agent_id {stages}; message: the compound ids, "
            "separated by commas."
        )
    if "stop" in allowed:
        leads = [c for c in state.fg if state.lead_confirmed(c)]
        leads.sort(key=lambda c: (chem.mean_se(state.fg[c], cfg.sigma_fg)[0], c))
        out.append(f"- stop(lead): a confirmed lead: {', '.join(leads)}.")
    return out


# ---- the executor


def _executor_allowed(job: JobState) -> tuple[list[str], dict[str, list[tuple[str, dict]]]]:
    """The names of the actions allowed now, and each compound's allowed simulation calls. A
    job with no allowed call may only report."""
    calls = {cid: job.allowed_calls(cid) for cid in job.compounds}
    if not any(calls.values()):
        return ["report"], {}
    names = {"compound_info"} | {tool for cs in calls.values() for tool, _ in cs}
    try:
        job.check_report(job.compounds)
    except Refused:
        pass
    else:
        names.add("report")
    return sorted(names), calls


def _compound(job: JobState, cid: str, report: dict) -> str:
    tgt, raw = job.target, job.raw(cid)
    entry = report.get(cid)
    if job.stage == "dock":
        if entry is None:
            return "no result yet"
        return f"S1 {_e(entry['estimate'])} (se {_e(entry['se'])}, docks {entry['n']})"
    name, before = ("S3-CG", tgt.cg) if job.stage == "cg" else ("S3-FG", tgt.fg)
    earlier = len(before.get(cid, []))
    if entry is None:
        text = f"no {name} set in this job ({earlier} before)"
    else:
        text = (
            f"{name} {_e(entry['estimate'])} (se {_e(entry['se'])}, sets {entry['n']} "
            f"in this job, {earlier} before)"
        )
    if job.stage == "fg":
        shifts = tgt.rounds.get(cid, []) + raw["rounds"]
        last = f", last pose_shift {_e(shifts[-1])}" if shifts else ""
        text += (
            f"; S2 rounds {len(raw['rounds'])} in this job, "
            f"{len(tgt.rounds.get(cid, []))} before{last}"
        )
    return text


def executor_observation(
    job: JobState, last: dict | None = None, reference: dict[str, str] | None = None
) -> tuple[str, list[str], str]:
    """An executor's observation of its job: ``(text, evidence_ids, obs_hash)``. ``last``:
    ``{"results": JobState.last_results, "refused": [{"tool", "args", "reason"}]}``, or
    None. ``reference``: the job's latest ``compound_info`` result per compound, as text; like
    ``last`` it is shown but stays out of the hash."""
    cfg, tgt = job.cfg, job.target
    allowed, calls = _executor_allowed(job)
    costs = {
        "dock": f"dock {cfg.cost_s1_exh1:g} at exhaustiveness 1, {cfg.cost_s1_exh4:g} at 4",
        "cg": f"esmacs_cg {cfg.cost_cg:g} a set",
        "fg": f"ddmd_round {cfg.cost_s2:g} a round, esmacs_fg {cfg.cost_fg:g} a set",
    }[job.stage]
    rule = {
        "dock": "the first dock of a compound runs at exhaustiveness 1; re-dock once, at "
        f"exhaustiveness 4, a compound whose S1 estimate is within "
        f"{cfg.fx_redock_halfwidth:g} of {cfg.fx_redock_center:g}.",
        "cg": "run another S3-CG set on a compound while its standard error is above "
        f"{cfg.cg_refine_se:g}.",
        "fg": "run S2 rounds on a compound while its last pose_shift is above "
        f"{cfg.pose_refine:g}, and S3-FG sets while its S3-FG standard error is above "
        f"{cfg.fg_refine_se:g}.",
    }[job.stage]
    report = job.report()
    n = len(job.compounds)
    lines = [
        f"Job {job.job_id}: {_STAGE[job.stage]} for {n} compound{'s' if n != 1 else ''}: "
        f"{', '.join(job.compounds)}.",
        f"Budget left (the target's): {tgt.budget_left:.2f}. Costs: {costs}.",
        f"Rule: {rule}",
        "",
        "Results so far:",
        *(f"  {cid}: {_compound(job, cid, report)}" for cid in job.compounds),
    ]
    if reference:
        lines += [
            "",
            "Reference data (compound_info):",
            *(f"  {cid}: {reference[cid]}" for cid in sorted(reference)),
        ]
    lines += [
        "",
        *_last(last, _executor_result),
        "",
        "Allowed now:",
    ]
    if allowed == ["report"]:
        lines.append(
            "- report(compounds): every compound of the job (no other call is allowed or "
            "affordable)"
        )
    else:
        for tool in STAGE_TOOLS[job.stage]:
            on = [(cid, args) for cid in job.compounds for t, args in calls[cid] if t == tool]
            if not on:
                continue
            if tool == "dock":
                said = ", ".join(f"{c} at exhaustiveness {a['exhaustiveness']}" for c, a in on)
                lines.append(f"- dock(compound, exhaustiveness): {said}")
            else:
                lines.append(f"- {tool}(compound): {', '.join(c for c, _ in on)}")
        lines.append("- compound_info(compound): any compound of the job")
        if "report" in allowed:
            lines.append("- report(compounds): every compound of the job")
    marker, ids, obs = _marker(job.job_id, job.evidence, allowed, tgt.budget_left)
    lines += [f"Latest evidence: {', '.join(ids) or 'none'}.", marker]
    return "\n".join(lines), ids, obs


# ---- the re-ask and the warm-up


def _level(level: str) -> str:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; use one of {list(LEVELS)}")
    return level


def reask(level: str, reason: str) -> str:
    """The user message that asks a level's model again after an invalid reply: why it was not
    accepted, and what to answer with."""
    return REASK.format(reason=reason, what=_WHAT[_level(level)])


def warmup_observation(level: str) -> str:
    """A warm-up call's observation for ``level``: no target or job, the one call to answer
    with (``WARMUP_CALLS[level]``), then the marker of the reserved agent ``WARMUP``, with no
    evidence."""
    tool, args = WARMUP_CALLS[_level(level)]
    call = f"{tool}({', '.join(f'{k}={json.dumps(v)}' for k, v in args.items())})"
    marker = _marker(WARMUP, [], [tool], 0.0)[0]
    text = (
        "Warm-up call: there is no target or job yet, and nothing will run. "
        f"Answer with exactly one tool call: {call}."
    )
    return f"{text}\n{marker}"


# ---- trim and the job registry


class JobRegistry:
    """Flowgentic's run id of each executor agent and the job it runs, both ways."""

    def __init__(self):
        self._job: dict[str, str] = {}
        self._run: dict[str, str] = {}

    def register(self, run_id: str, job_id: str) -> None:
        """Pair a run with a job; the same pair again changes nothing, another raises."""
        if self._job.get(run_id, job_id) != job_id or self._run.get(job_id, run_id) != run_id:
            raise ValueError(f"run {run_id!r} or job {job_id!r} is registered with another")
        self._job[run_id] = job_id
        self._run[job_id] = run_id

    def job_of(self, run_id: str) -> str | None:
        return self._job.get(run_id)

    def run_of(self, job_id: str) -> str | None:
        return self._run.get(job_id)


def _refusal(content: object) -> str | None:
    """The reason of a refused call, read from the tool message Flowgentic wrote for it."""
    m = _REFUSED.fullmatch(content) if isinstance(content, str) else None
    if m is None:
        return None
    if m["reason"] is not None:
        return m["reason"]
    try:
        reason = ast.literal_eval(m["arg"])
    except (ValueError, SyntaxError):
        return m["arg"]
    return reason if isinstance(reason, str) else str(reason)


def _replies(tail: list[dict]) -> list[list[tuple[str, object, str | None, object]]]:
    """Each reply in ``tail`` (an assistant message with tool calls and the tool messages after
    it): per result, the call's tool, its arguments, the refusal's reason (None if not
    refused) and the result's content."""
    out: list[list[tuple[str, object, str | None, object]]] = []
    fns: dict = {}
    for m in tail:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            fns = {c.get("id"): c.get("function") or {} for c in m["tool_calls"]}
            out.append([])
        elif m.get("role") == "tool" and out:
            fn = fns.get(m.get("tool_call_id"), {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = fn.get("arguments")
            content = m.get("content")
            out[-1].append((fn.get("name", "?"), args, _refusal(content), content))
    return out


def _looked_up(tool: str, args: object, content: object) -> tuple[str, str] | None:
    """A ``compound_info`` call that returned: ``(compound, its result as text)``, the JSON
    with sorted keys when it is JSON. A refused or failed call gives None."""
    cid = args.get("compound") if isinstance(args, dict) else None
    if tool != "compound_info" or not isinstance(cid, str) or not isinstance(content, str):
        return None
    if content.startswith((f"{tool} failed: ", "Error: ")):  # Flowgentic's failures
        return None
    try:
        return cid, json.dumps(json.loads(content), sort_keys=True)
    except ValueError:
        return cid, content.strip()


def make_trim(
    level: str,
    lookup: Callable[[str], TargetState | JobState],
    registry: JobRegistry,
    emit_started: Callable[[str], None],
    current_agent: Callable[[], str | None] | None = None,
) -> Trim:
    """The ``trim`` of one level's ``LoopRunner``: it replaces the history with one user
    message, the agent's observation rebuilt from its state (``lookup(agent id)``), with the
    reasons of the calls the dropped tail shows refused and the state's last applied results
    as ``last``. The agent id is read from the marker of the history's first message. An
    executor's observation also keeps, per job, the latest ``compound_info`` result per
    compound that a dropped tail held (``reference``).

    An executor's first trim pairs ``current_agent()`` (Flowgentic's run id) with its job in
    ``registry`` and calls ``emit_started(job id)``, once per job. Before a model call it
    raises ``TargetEnd``: the target's ``outcome`` if one is set; else
    ``planner_invalid_output`` once the agent's replies were all refused ``max_attempts`` times
    in a row (a reply with a call not refused resets the count); else, for a coordinator,
    ``budget_exhausted`` when nothing is allowed. An executor with no allowed call gets an
    observation that allows only ``report``."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; use one of {list(LEVELS)}")
    if level == "executor" and current_agent is None:
        raise ValueError("an executor's trim needs current_agent, the run id source")
    in_a_row: dict[str, int] = {}
    reference: dict[str, dict[str, str]] = {}  # job id -> compound -> compound_info result

    def trim(messages: list[dict]) -> list[dict]:
        if not messages:
            raise ValueError("trim got an empty history")
        first = messages[0].get("content")
        agent = parse_marker(first if isinstance(first, str) else "")["agent"]
        state = lookup(agent)
        if level == "executor" and registry.run_of(agent) is None:
            run_id = current_agent()
            if run_id is None:
                raise RuntimeError(f"no agent is running job {agent}")
            registry.register(run_id, agent)
            emit_started(agent)
        refused = []
        known = reference.setdefault(agent, {}) if level == "executor" else {}
        for reply in _replies(messages[1:]):
            for tool, args, why, content in reply:
                if why is not None:
                    refused.append({"tool": tool, "args": args, "reason": why})
                elif level == "executor" and (found := _looked_up(tool, args, content)):
                    known[found[0]] = found[1]
            if reply and all(why is not None for _, _, why, _ in reply):
                in_a_row[agent] = in_a_row.get(agent, 0) + 1
            else:
                in_a_row[agent] = 0
        target = state if level == "coordinator" else state.target
        if target.outcome is not None:
            raise TargetEnd(target.outcome)
        if in_a_row.get(agent, 0) >= state.cfg.max_attempts:
            raise TargetEnd("planner_invalid_output")
        if level == "coordinator":
            if not state.allowed():
                raise TargetEnd("budget_exhausted")
            results = [] if state.last_result is None else [state.last_result]
            text = coordinator_observation(state, {"results": results, "refused": refused})[0]
        else:
            last = {"results": list(state.last_results), "refused": refused}
            text = executor_observation(state, last, reference=known)[0]
        return [{"role": "user", "content": text}]

    return trim

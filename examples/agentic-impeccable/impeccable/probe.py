"""The probe: the spec's controlled check of the live models, and the block's warm-up of them.

    probe --config C --endpoints-file F --api-key-file K [--repeats 5] [--out DIR]

It sends each level's model two observations of one decision that differ only in the evidence
(``observations``), each ``--repeats`` times to each endpoint, with the config's model and
decoding and the level's system prompt and tools, as a run sends them:

- the coordinator, after a screen, a dock job, an S3-CG job and an S2 then S3-FG job of target
  T0: its best compound's two S3-FG sets put it ``LEAD_MARGIN`` below ``theta_lead`` with a
  standard error of 0.1 (a confirmed lead: ``stop`` is allowed) or 0.3 (not confirmed);
- an executor, in an S3-CG job of T0 on its best docked compound after two S3-CG sets: their
  standard error is 0.6 (above ``cg_refine_se``: the rule refines) or 0.2 (below it).

Every call is bounded (the config's ``timeout_s``). Endpoints are probed at once, each one's
calls in turn; after an endpoint fails a call, its remaining calls are not sent (recorded as
such), so a hung server holds the probe one timeout, not one per call. ``DIR/probe.json``
(``DIR`` is created) keeps the observations as sent, every call with its raw reply (the
completion as the server sent it), whether the run's check would accept it, and the choice it
makes (its tools' names); per observation, how often each choice came; per level, whether the
choice was unchanged across the two evidence sets: an unchanged choice is reported as observed.
No key and no endpoint URL in it: a call names its endpoint by its index (the endpoints file's
order), and an error is its type and text with every URL, and the endpoint's host and port,
taken out (``_unlocated``). The exit status: 0 when every call got a reply, 1 otherwise."""

import asyncio
import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from . import chem
from .canon import digest
from .config import Config, config_hash, target_seed
from .prompts import (
    LEVELS,
    SYSTEM_COORDINATOR,
    SYSTEM_EXECUTOR,
    coordinator_observation,
    executor_observation,
)
from .state import JobState, TargetState

SCHEMA = "impeccable-probe/1"
LEAD_MARGIN = 0.5  # kcal/mol below theta_lead: the probe's lead's S3-FG mean
FG_SE = {"lead_confirmed": 0.1, "lead_not_confirmed": 0.3}  # the S3-FG standard errors
CG_SE = {"cg_se_0.6": 0.6, "cg_se_0.2": 0.2}  # the executor's S3-CG standard errors


def _pair(mean: float, se: float) -> list[float]:
    """Two sets whose mean is ``mean`` and standard error ``se`` (``chem.mean_se``)."""
    return [round(mean - se, 6), round(mean + se, 6)]


def _report(stage: str, values: dict[str, list[float]], cfg: Config) -> dict:
    sigma = {"cg": cfg.sigma_cg, "fg": cfg.sigma_fg}[stage]
    out = {}
    for cid, vals in values.items():
        mean, se = chem.mean_se(vals, sigma)
        out[cid] = {"estimate": mean, "se": se, "n": len(vals)}
    return out


def _screened_and_docked(cfg: Config) -> tuple[TargetState, list[str]]:
    """Target T0 after its screen (d0) and one dock job of the ``send_dock`` best (d1); and
    the docked compounds, best first."""
    s = TargetState(0, target_seed(cfg, 0), cfg)
    top = chem.ml1_batch(s.seed, 0, cfg)
    s.charge(cfg.cost_ml1)
    s.apply_screen(top, evidence=("T0/d0/ml1", digest({"top": [[c, e] for c, e in top]})))
    s.next_batch = 1
    sent = s.best("ML1", cfg.send_dock)
    report = {}
    for cid in sent:
        s.charge(cfg.cost_s1_exh1)
        estimate = chem.dock(s.seed, cid, 1, 0, cfg)
        report[cid] = {"estimate": estimate, "se": cfg.sigma_s1_exh1, "n": 1}
    s.apply_job(report, "dock", evidence=("T0/d1/report", digest(report)))
    s.decisions = 2
    return s, s.best("S1", len(sent))


def _coordinator(cfg: Config, se: float) -> tuple[TargetState, str]:
    """T0 after an S3-CG job (d2) on the ``send_cg`` best docked and an S2 then S3-FG job (d3)
    on the best of them: its two S3-FG sets have standard error ``se``."""
    s, docked = _screened_and_docked(cfg)
    cg = {cid: [chem.cg_set(s.seed, cid, k, cfg) for k in (0, 1)] for cid in docked[: cfg.send_cg]}
    s.charge(cfg.cost_cg * 2 * len(cg))
    report = _report("cg", cg, cfg)
    raw = {cid: {"values": vals} for cid, vals in cg.items()}
    s.apply_job(report, "cg", raw, evidence=("T0/d2/report", digest(report)))
    lead = s.best("CG", 1)[0]
    fg = {lead: _pair(cfg.theta_lead - LEAD_MARGIN, se)}
    s.charge((cfg.cost_s2 + cfg.cost_fg) * 2)
    report = _report("fg", fg, cfg)
    report[lead]["rounds"] = 2
    raw = {lead: {"values": fg[lead], "rounds": [0.5, 0.25]}}
    s.apply_job(report, "fg", raw, evidence=("T0/d3/report", digest(report)))
    s.decisions = 4
    return s, lead


def _executor(cfg: Config, se: float) -> tuple[JobState, str]:
    """An S3-CG job of T0 (d2) on its best docked compound, after two S3-CG sets, one call
    each, in two replies: their standard error is ``se``."""
    s, docked = _screened_and_docked(cfg)
    cid = docked[0]
    job = JobState("T0/d2", s, "cg", [cid])
    mean = chem.cg_set(s.seed, cid, 0, cfg)
    for reply, value in enumerate(_pair(mean, se), 1):
        s.charge(cfg.cost_cg)
        result = {"estimate": value}
        job.apply("esmacs_cg", cid, result, evidence=(f"T0/d2/r{reply}.0/task", digest(result)))
    return job, cid


def observations(cfg: Config) -> dict[str, dict]:
    """The probe's four observations by name (``<level>/<case>``): the level, the compound the
    choice is about, the job's compounds, the user message, its evidence ids and hash, and the
    messages sent (the level's system prompt, then the observation)."""
    systems = {"coordinator": SYSTEM_COORDINATOR, "executor": SYSTEM_EXECUTOR}
    out = {}
    for case, se in FG_SE.items():
        state, lead = _coordinator(cfg, se)
        last = {"results": [state.last_result], "refused": []}
        text, ids, obs = coordinator_observation(state, last)
        out[f"coordinator/{case}"] = {"level": "coordinator", "compound": lead, "compounds": [lead]}
        out[f"coordinator/{case}"].update(text=text, evidence_ids=ids, obs_hash=obs)
    for case, se in CG_SE.items():
        job, cid = _executor(cfg, se)
        last = {"results": list(job.last_results), "refused": []}
        text, ids, obs = executor_observation(job, last)
        out[f"executor/{case}"] = {"level": "executor", "compound": cid, "compounds": [cid]}
        out[f"executor/{case}"].update(text=text, evidence_ids=ids, obs_hash=obs)
    for o in out.values():
        o["messages"] = [
            {"role": "system", "content": systems[o["level"]]},
            {"role": "user", "content": o["text"]},
        ]
    return out


_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\"<>]+", re.IGNORECASE)


def _unlocated(text: str, url: str) -> str:
    """``text`` (an error's) without any URL, and without ``url``'s host and port: probe.json
    names an endpoint by its index, not by where it is."""
    text = _URL.sub("<endpoint>", text)
    parts = urlsplit(url)
    for where in filter(None, (parts.netloc, parts.hostname)):
        text = text.replace(where, "<endpoint>")
    return text


def _choice(reply) -> str:
    names = sorted({c.name or "?" for c in (*reply.tool_calls, *reply.invalid_tool_calls)})
    return "+".join(names) or "no call"


async def _endpoint(i, url, key, cfg, plan, tools, checks) -> list[dict]:
    """The calls of ``plan`` (``[(name, observation, repeat)]``) to endpoint ``i``, in turn."""
    from flowgentic.fleet import HTTPTransport

    from .transports import decoding

    transport = HTTPTransport(
        cfg.model, base_url=url, api_key=key, timeout=cfg.timeout_s, **decoding(cfg)
    )
    calls, failed = [], None
    try:
        for name, o, repeat in plan:
            call = {"observation": name, "level": o["level"], "endpoint": i, "repeat": repeat}
            call.update(replied=False, error=None, service_s=None, choice=None, check=None)
            call["reply"] = None
            calls.append(call)
            if failed is not None:
                call["error"] = f"not sent: this endpoint failed {failed}"
                continue
            t0 = time.monotonic()
            try:
                sent = transport.complete(o["messages"], tools[o["level"]])
                reply = await asyncio.wait_for(sent, cfg.timeout_s)
            except TimeoutError:
                call["error"] = f"timed out: no reply within timeout_s ({cfg.timeout_s:g} s)"
            except Exception as exc:  # recorded: the probe goes on with the other endpoints
                call["error"] = _unlocated(f"{type(exc).__name__}: {exc}", url)[:500]
            else:
                call.update(replied=True, choice=_choice(reply), reply=reply.raw)
                call["check"] = checks[o["level"]].check(reply, tools[o["level"]])
            call["service_s"] = time.monotonic() - t0
            if not call["replied"]:
                failed = f"its {name} call (repeat {repeat})"
    finally:
        await transport.aclose()
    return calls


def _summary(obs: dict, calls: list[dict]) -> tuple[dict, dict]:
    choices = {name: Counter() for name in obs}
    for c in calls:
        if c["replied"]:
            choices[c["observation"]][c["choice"]] += 1
    levels = {}
    for level in LEVELS:
        a, b = [name for name in obs if obs[name]["level"] == level]
        known = choices[a] and choices[b]
        unchanged = set(choices[a]) == set(choices[b]) if known else None
        levels[level] = {"observations": [a, b], "unchanged": unchanged}
    return {name: dict(c) for name, c in choices.items()}, levels


async def probe(cfg: Config, endpoints, key: str, repeats: int) -> dict:
    """probe.json's content: every observation ``repeats`` times to each of ``endpoints``."""
    from .agents import tool_schemas
    from .transports import ValidatingTransport, decoding

    obs = observations(cfg)
    tools = tool_schemas()
    checks = {level: ValidatingTransport(None, level, cfg, None) for level in LEVELS}
    plan = [(name, o, r) for r in range(repeats) for name, o in obs.items()]
    sent = decoding(cfg)
    body = {**{k: v for k, v in sent.items() if k != "extra_body"}, **sent["extra_body"]}
    t_start = time.time()
    per = await asyncio.gather(
        *(_endpoint(i, url, key, cfg, plan, tools, checks) for i, url in enumerate(endpoints))
    )
    calls = [c for calls in per for c in calls]
    choices, levels = _summary(obs, calls)
    return {
        "schema": SCHEMA,
        "config_hash": config_hash(cfg),
        "model": cfg.model,
        "decoding": body,
        "repeats": repeats,
        "endpoints": len(endpoints),
        "t_start": t_start,
        "t_end": time.time(),
        "observations": {
            name: {k: v for k, v in o.items() if k != "text"} for name, o in obs.items()
        },
        "tools": {level: [t["function"]["name"] for t in tools[level]] for level in LEVELS},
        "calls": calls,
        "choices": choices,
        "levels": levels,
    }


def run_probe(cfg: Config, endpoints, key: str, repeats: int, out_dir) -> int:
    """Probe, write ``out_dir/probe.json`` (creating ``out_dir``) and print a summary; 0 when
    every call got a reply, else 1."""
    result = asyncio.run(probe(cfg, endpoints, key, repeats))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "probe.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    calls = result["calls"]
    replied = sum(c["replied"] for c in calls)
    said = ", ".join(f"{lv} unchanged {v['unchanged']}" for lv, v in result["levels"].items())
    print(f"[impeccable] probe: {replied} of {len(calls)} calls replied; {said}; {path}")
    return 0 if replied == len(calls) else 1

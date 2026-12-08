"""``report.md``: the run report, written from ``analyze``'s entries and tables.

Every attempted run and its verdict, the exclusions and why, the pairs and their spread,
coverage, the distributions by level, action and setting with the planner backend of each,
how ER3's window is taken, which numbers await live runs, and that none is a scientific
result."""

import math
from collections import Counter
from typing import TYPE_CHECKING

from .measures import (
    BRANCHES,
    COVERED,
    LEVELS,
    backend,
    coverage,
    openings,
    summary,
    union_h,
    window,
)
from .metrics import OPENING
from .validate import PASSING

if TYPE_CHECKING:
    from .analyze import Entry

NOT_SCIENCE = "No number in this report is a scientific result."


def by_setting(entries: list["Entry"]) -> dict[str, list["Entry"]]:
    out: dict[str, list[Entry]] = {}
    for e in entries:
        out.setdefault(e.setting, []).append(e)
    return out


def fmt(x) -> str:
    """A number for people: three significant figures, no exponent; an integer as it is, and a
    whole number from 1 up as an integer (a count's median of 3.0 is 3)."""
    if x is None:
        return "–"
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    if x.is_integer() and abs(x) >= 1:
        return str(int(x))
    if x == 0:
        return "0"
    digits = max(0, 2 - math.floor(math.log10(abs(x))))
    return f"{x:.{digits}f}"


def _table(head: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def _outcomes(manifest: dict) -> str:
    counts = Counter((manifest.get("outcomes") or {}).values())
    return ", ".join(f"{o} {n}" for o, n in sorted(counts.items())) or "none recorded"


def _what_is_verified(included: list["Entry"]) -> list[str]:
    names = sorted({backend(e.manifest, lv) for e in included for lv in LEVELS})
    live = [b for b in names if b.startswith("live")]
    lines = [
        f"{NOT_SCIENCE} The evidence is synthetic: seeded estimates shaped like IMPECCABLE's "
        "funnel, not docking or free-energy calculations, and a confirmed lead is a property of "
        "the seed. The numbers measure the runtime: how long the mini-app's steps took on the "
        "machine that ran them, under the planner backend named with each number.",
        "",
        "**Verified runtime behaviour.** Every number in the tables and distributions comes from "
        "runs the validator passed (a replay, with its pair): intervals between recorded "
        "events, elapsed times, counts and resource time. With planner backend fixture or "
        "replay no model is asked, so a decision's latency (EDec1) is the mini-app's own path "
        "from evidence to commitment, not a model's time to decide.",
        "",
    ]
    if live:
        lines.append(
            f"**From live runs.** Planner backends {', '.join(live)}: their decisions carry the "
            "model's wait and service time and tokens (decisions.csv), and a level on "
            "OpenRouter its tokens and cost (runs.csv)."
        )
    else:
        lines.append(
            "**Awaiting live runs.** No run here asked a model: a model's decision latency, its "
            "wait and service time, tokens, and OpenRouter's tokens and cost need live runs. "
            "Their columns are there, empty, with the reason."
        )
    return lines


def _runs_section(entries: list["Entry"], runs: list[dict]) -> list[str]:
    lines = [
        "## Runs",
        "",
        "Every attempted run, in the order given; the validator was run again on each. Its "
        "reference lookups: the `compound_info` calls of its accepted model replies "
        "(model/replies.jsonl; – where it cannot be read).",
        "",
    ]
    for e, row in zip(entries, runs, strict=True):
        m = e.manifest
        n = len(m.get("targets") or [])
        state = "Included." if e.included else "Excluded (see Exclusions)."
        lines.append(
            f"- `{e.setting}` ({e.path}): run {e.run_id}, mode {m.get('mode')}, {n} "
            f"target{'s' if n != 1 else ''}, admit {m.get('admit')}, runtime "
            f"{m.get('runtime')}; planner backend: {backend(m)}; outcomes: {_outcomes(m)}; "
            f"validator: {e.verdict.outcome}; reference lookups {fmt(row['lookups'])}. {state}"
        )
    return lines


def _exclusions_section(entries: list["Entry"]) -> list[str]:
    out = [f"- `{e.setting}` ({e.path}): {e.excluded_because}" for e in entries if not e.included]
    alone = [
        f"- `{e.setting}` ({e.path}): a replay of run {e.manifest.get('replay_of')}, which was "
        "not given: its pair was not checked; the run itself is included."
        for e in entries
        if e.manifest.get("mode") == "replay" and e.live is None and e.included
    ]
    lines = ["## Exclusions", ""]
    lines += out or ["None: every run passed the validator, and every replay with its live run."]
    if alone:
        lines += ["", "Replays without their live run:", "", *alone]
    return lines


def _pairs_section(pairs: list[dict]) -> list[str]:
    lines = [
        "## Pairs",
        "",
        "Each replay with its live run, matched by ids; live minus replay. A replay makes no "
        "reference lookups (`compound_info`), as a lookup is no committed decision: live minus "
        "replay holds the live run's lookups (listed with each run above), their round trips to "
        "the reference MCP server and the model turns they add.",
    ]
    if not pairs:
        return [*lines, "", "No replay was given with its live run."]
    lines.append("")
    for p in pairs:
        head = f"- `{p['live_setting']}` / `{p['replay_setting']}` (admit {p['live_admit']} / "
        head += f"{p['replay_admit']}): {p['validity']}"
        if p["validity"] not in PASSING:
            lines.append(f"{head}; not compared ({p['reasons'][:300]}).")
        else:
            lines.append(
                f"{head}; EW1 {fmt(p['ew1_live_s'])} s live, {fmt(p['ew1_replay_s'])} s replay: "
                f"{fmt(p['ew1_delta_s'])} s; EW1_run {fmt(p['ew1_run_delta_s'])} s; ER3 "
                f"{fmt(p['er3_core_delta_h'])} core-hours."
            )
    groups: dict[tuple, list[dict]] = {}
    for p in pairs:
        if p["validity"] in PASSING:
            groups.setdefault((p["live_setting"], p["replay_setting"]), []).append(p)
    lines += ["", "Spread across the pairs that passed (seconds, live minus replay):", ""]
    rows = []
    for (live, rep), ps in groups.items():
        row = [f"`{live}` / `{rep}`", len(ps)]
        for key in ("ew1_delta_s", "ew1_run_delta_s"):
            s = summary([p[key] for p in ps if p[key] is not None])
            row += [fmt(s["median"]), f"{fmt(s['min'])} to {fmt(s['max'])}"]
        rows.append(row)
    head = ["live / replay", "pairs", "EW1 median", "EW1 range", "EW1_run median", "range"]
    return lines + _table(head, rows)


def _coverage_section(included: list["Entry"], runs: list[dict]) -> list[str]:
    lines = [
        "## Coverage",
        "",
        "Of the decisions each interval applies to, how many have it (decisions.csv's "
        "`unavailable` says why the rest do not):",
        "",
    ]
    rows, timed, opened = [], 0, []
    for setting, members in by_setting(included).items():
        mine = [r for e in members for r in e.rows]
        cov = coverage(mine)
        have, of = cov["model_call"]
        model = f"{have} of {of}" if of else "–"
        rows.append([f"`{setting}`", *(f"{cov[m][0]} of {cov[m][1]}" for m in COVERED), model])
        timed += sum(r["model_link"] == "time window" for r in mine)
        opened.append(f"`{setting}`: " + ", ".join(f"{lv} {n}" for lv, n in openings(mine).items()))
    lines += _table(["setting", *COVERED, "model call"], rows)
    lines += [
        "",
        "`model call`: of the decisions of a live level, those whose model call was found, by "
        "the agent, the attempt and the evidence ids (– where no level was live). "
        + (
            f"{timed} of them by time alone, their calls carrying no evidence ids "
            "(decisions.csv's `model_link`)."
            if timed
            else "None by time alone."
        ),
        "",
        "An opening decision, a target's first or one of an executor's first reply, has no "
        "EDec1: it has no evidence to wait for. Each is counted above as without it "
        f"(decisions.csv's `unavailable`: \"{OPENING}\") and is left out of EDec1's "
        f"distribution. Opening decisions by level: {'; '.join(opened) or 'none'}.",
    ]
    branches = Counter()
    for r in runs:
        if r["included"]:
            branches.update({b: r[b] for b in BRANCHES})
    seen = [f"{b.removeprefix('branch_')} {branches[b]}" for b in BRANCHES if branches[b]]
    never = [b.removeprefix("branch_") for b in BRANCHES if not branches[b]]
    lines += ["", f"Branches taken, over the included runs: {', '.join(seen) or 'none'}."]
    if never:
        lines.append(f"Never taken: {', '.join(never)}.")
    return lines


def _spread(r: dict) -> list[str]:
    return [fmt(r["median"]), fmt(r["p95"]), f"{fmt(r['min'])} to {fmt(r['max'])}"]


def _distributions_section(included: list["Entry"], metrics: list[dict]) -> list[str]:
    lines = [
        "## Distributions",
        "",
        "Per setting, pooled over its included runs: n values, median, p95 and range. Decision "
        "metrics by level and action (`all`: the level's decisions), in seconds; then the runs' "
        "metrics. Units as in metrics.csv.",
    ]
    for setting, members in by_setting(included).items():
        names = "; ".join(sorted({backend(e.manifest) for e in members}))
        k = len(members)
        lines += ["", f"### `{setting}`: {k} run{'s' if k != 1 else ''}; planner backend: {names}"]
        mine = [r for r in metrics if r["scope"] == "setting" and r["setting"] == setting]
        rows = [
            [r["level"], r["action"], r["metric"], r["n"], *_spread(r)] for r in mine if r["level"]
        ]
        lines += ["", *_table(["level", "action", "metric", "n", "median", "p95", "range"], rows)]
        rows = [
            [r["metric"] + (f" {r['action']}" if r["action"] else ""), r["unit"], r["n"]]
            + _spread(r)
            for r in mine
            if not r["level"]
        ]
        lines += ["", *_table(["metric", "unit", "n", "median", "p95", "range"], rows)]
    return lines


def _er3_section(entries: list["Entry"], runs: list[dict]) -> list[str]:
    lines = [
        "## Allocated resource time (ER3)",
        "",
        "A run's window is run.json's `t_start` to `ended`, wall clock: from the run's start, "
        "before it launches its reference MCP server and starts its runtime and engine, to its "
        "end; its `--deadline` counts from the same instant. So the window holds the runtime's "
        "start-up (a Dragon run's worker pool included) and the run's own warm-up (below), "
        "which starts with the wait for the run's reference MCP server, the same in every "
        "mode; not the time between runs. ER3 is the allocation's CPUs (core-hours) and GPUs "
        "(accelerator-hours) times that window. Runs that share a reservation (the same job on "
        "the same node) are counted once: where their windows overlap, each is charged its "
        "share, 1/k of the capacity while k runs are in it, so the runs of one reservation add "
        "up to its capacity times the union of their windows (runs.csv's `er3_share`). Only a "
        "run with `ended` has a window: a run stopped from outside (or cut by a preemption) has "
        "none, and its time is charged to no run. Every attempted run with a window counts "
        "towards the shares, an excluded run's too, as it held the reservation all the same; a "
        "run given twice counts once.",
        "",
        "The model service's start-up (a server loading its model) is in no run's window: "
        "the service is started before the runs that use it, and whoever starts it records "
        "that start-up and its resource time; analyze does not read it.",
        "",
    ]
    groups: dict[tuple, list[Entry]] = {}
    for e in entries:
        if e.repeat_of is not None:
            continue
        alloc = e.manifest.get("allocation") or {}
        key = (alloc.get("job_id"), alloc.get("node")) if alloc.get("job_id") else (None, id(e))
        groups.setdefault(key, []).append(e)
    for (job, node), members in groups.items():
        names = ", ".join(f"`{e.setting}`" for e in members)
        alloc = members[0].manifest.get("allocation") or {}
        if job is None:
            why = "no allocation in run.json" if not alloc else "no job id: counted alone"
            lines.append(f"- {names}: {why}.")
            continue
        hours = union_h([w for e in members if (w := window(e.manifest)) is not None])
        cpus, gpus = alloc.get("cpus"), alloc.get("gpus")
        core = fmt(cpus * hours) if cpus is not None else "unknown"
        accel = fmt(gpus * hours) if gpus is not None else "unknown"
        k = len(members)
        lines.append(
            f"- job {job} on {node}: {cpus} CPUs, {gpus} GPUs; {k} run{'s' if k != 1 else ''} "
            f"({names}); their windows cover {fmt(hours)} h: {core} core-hours, {accel} "
            "accelerator-hours."
        )
    lines += [
        "",
        "Each included run's warm-up, inside its window and before its `RunStarted`: first the "
        "wait for the run's reference MCP server, the same in every mode (warmup.json's "
        "`reference`; seconds; the run launched the server as it started, in its window), "
        "then one task per task tool (warmup.json; seconds from the first submission to the "
        "last end, wall clock) and one model call per fleet (the trace; seconds of wait and "
        "service). This is the run's own warm-up, not the model service's start-up.",
        "",
    ]
    head = [
        "run",
        "reference s",
        "warm-up tasks",
        "tasks s",
        "warm-up model calls",
        "model calls s",
    ]
    keys = (
        "warmup_reference_s",
        "warmup_tasks",
        "warmup_tasks_s",
        "warmup_model_calls",
        "warmup_model_s",
    )
    rows = [[f"`{r['setting']}`", *(fmt(r[k]) for k in keys)] for r in runs if r["included"]]
    return lines + _table(head, rows)


def _notes(runs: list[dict]) -> list[str]:
    warm = sum(r["warmup_model_calls"] or 0 for r in runs if r["included"])
    return [
        "## Notes",
        "",
        "- An interval is taken between two events' `t_mono_ns` on one clock domain (host and "
        "boot); across domains it is unavailable. EC4 is a wall-clock interval, given only "
        "when the worker ran on the driver's host.",
        "- EDec2 of a `send` ends at its executor's start; its job's first task start is "
        "`EDec2_first_task`. An executor's wait for its previous reply's slowest task is "
        "`barrier_wait`, one value per reply, on the reply's first decision.",
        "- EW1 runs from the first task's start to the last task's end: its result "
        "(`ResultReady`), or the `TaskFailed` of a task that started and gave none (cut or "
        "failed). The trace records no start for a task cut, cancelled or failed while running "
        "(it has no `WorkerStarted`), so such a task does not end EW1: in a run cut by its own "
        "deadline, EW1 ends at the last task that returned a result or had started and failed, "
        "and can be shorter than the time the workers were busy.",
        "- runs.csv counts the tasks that gave no result by how they ended: `tasks_failed` (the "
        "worker raised or was lost), `tasks_invalid`, `tasks_cancelled`, `tasks_cut_deadline` "
        "(the run's own deadline).",
        f"- Warm-up model calls are not decisions and are left out of the decision tables: "
        f"{warm} in the included runs (runs.csv's `warmup_model_calls`).",
        "- A2 and A8 are given for the targets that reached an accepted `stop`.",
    ]


def render(entries: list["Entry"], runs: list[dict], pairs: list[dict], metrics: list[dict]):
    """The report's text from the entries and ``analyze``'s runs, pairs and metrics tables."""
    included = [e for e in entries if e.included]
    k = len(entries)
    lines = [f"# agentic-impeccable: {k} attempted run{'s' if k != 1 else ''}", ""]
    lines += _what_is_verified(included)
    for section in (
        _runs_section(entries, runs),
        _exclusions_section(entries),
        _pairs_section(pairs),
        _coverage_section(included, runs),
        _distributions_section(included, metrics),
        _er3_section(entries, runs),
        _notes(runs),
    ):
        lines += ["", *section]
    return "\n".join(lines) + "\n"

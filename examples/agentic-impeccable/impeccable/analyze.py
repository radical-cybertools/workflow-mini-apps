"""From raw run directories to the paper's tables and the run report (``analyze RUN... --out
DERIVED``); the numbers themselves are defined in ``measures.py``, the report's text is
written by ``report.py``.

**Which runs count.** Every run given is an attempted run. ``load`` reads each and runs the
validator on it again (a verdict file beside a run is never read), and on each replay with its
live run when that run is given too (matched by ids: the replay's ``replay_of`` is the live
run's ``run_id``). A run is *included* when its verdict passes (``valid`` or ``valid, metric
unavailable``) and, for a replay whose live run is given, when the pair's verdict passes too: a
replay that did not repeat its live run measured other work. Only included runs give rows to
``decisions.csv`` and numbers to ``metrics.csv`` and the report's distributions; every run is in
``runs.csv`` and the report, an excluded one with why. Runs are grouped by their ``label``
(run.json): the *setting*; a run without one gets ``<mode>-<n>t-a<admit>``.

**The files** (``write``), units in column names (``_s`` seconds, ``_h`` hours), else in
``metrics.csv``'s ``unit`` column. An empty cell is a number that is not there; the row's
``unavailable`` says why, where it applies:

- ``runs.csv`` (``RUN_COLUMNS``), every attempted run: who it is, its verdict, whether it is
  included and why not; for an included run: elapsed times, targets per second, tasks and
  compounds per stage, branch counts, outcomes, allocated resource time and its share,
  coverage (the part of the decisions an interval applies to that has it), OpenRouter's
  tokens and cost, its warm-up (the wait for its reference MCP server, tasks, model calls);
  for every run, its reference lookups (``lookups``: none in a replay).
- ``decisions.csv`` (``DECISION_COLUMNS``): one row per committed decision of the included runs,
  both levels (``measures.decisions``).
- ``pairs.csv`` (``PAIR_COLUMNS``): each replay whose live run was given: the pair's verdict and,
  when it passes, live minus replay in elapsed time and resource time.
- ``metrics.csv`` (``METRIC_COLUMNS``): the paper's metric IDs and the application's measures,
  per included run (``scope`` run) and per setting (``scope`` setting, pooled over its included
  runs): ``n``, median, p95 and range of the values. Decision metrics by level and action
  (``all`` pools a level); run metrics with no level; A2, A8 and ``A8_tasks`` over targets;
  ``compounds_per_s`` with the stage as its action.
- ``report.md``: every attempted run and its verdict, exclusions, pairs and their spread,
  coverage, distributions by level, action and setting, the planner backend of each number,
  how ER3's window is taken, which numbers await live runs, and that none is a scientific
  result."""

import csv
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from .measures import (
    COUNTED,
    COVERED,
    DECISION_METRICS,
    INTERVALS,
    LEVELS,
    MODEL_COLUMNS,
    RUN_METRICS,
    STAGE_TOOLS,
    TARGET_METRICS,
    TIMES,
    UNIT,
    backend,
    decisions,
    lookups,
    run_numbers,
    shares,
    summary,
)
from .metrics import Run, load_run
from .report import by_setting, render
from .validate import PASSING, TERMINAL_OUTCOMES, Verdict, check_pair, check_run

DECISION_COLUMNS = [
    *("setting", "run_id", "mode", "planner_backend", "target", "level", "agent"),
    *("decision_id", "action", "stage", "attempts"),
    *INTERVALS,
    *MODEL_COLUMNS,
    *TIMES,
    "unavailable",
]
RUN_COLUMNS = [
    *("setting", "run_id", "dir", "mode", "pair_id", "replay_of"),
    *("planner_backend_coordinator", "planner_backend_executor", "runtime", "targets", "admit"),
    *("seed", "validator", "included", "excluded_because"),
    *("wall_s", "ew1_s", "ew1_run_s", "targets_per_s"),
    *COUNTED,
    *(f"outcome_{o}" for o in TERMINAL_OUTCOMES),
    *("er3_core_h", "er3_accel_h", "er3_share"),
    *(f"coverage_{m.lower()}" for m in COVERED),
    *("coverage_model_call", "model_calls_linked_by_time", "lookups"),
    *("openrouter_prompt_tokens", "openrouter_completion_tokens", "openrouter_cost_usd"),
    *("warmup_reference_s", "warmup_tasks", "warmup_tasks_s"),
    *("warmup_model_calls", "warmup_model_s"),
    "unavailable",
]
PAIR_COLUMNS = [
    *("pair_id", "live_run_id", "replay_run_id", "live_setting", "replay_setting"),
    *("live_admit", "replay_admit", "validity", "reasons"),
    *("ew1_live_s", "ew1_replay_s", "ew1_delta_s"),
    *("ew1_run_live_s", "ew1_run_replay_s", "ew1_run_delta_s"),
    *("targets_per_s_live", "targets_per_s_replay"),
    *("er3_core_delta_h", "er3_accel_delta_h"),
]
METRIC_COLUMNS = [
    *("scope", "setting", "run_id", "planner_backend", "level", "action", "metric", "unit"),
    *("n", "median", "p95", "min", "max", "unavailable"),
]


def _reasons(verdict: Verdict, most: int = 3) -> str:
    shown = "; ".join(verdict.reasons[:most])
    more = len(verdict.reasons) - most
    return f"{shown}; and {more} more" if more > 0 else shown


@dataclass(eq=False)
class Entry:
    """An attempted run: where it is, its records, its verdict; for a replay whose live run
    was given, that run and the pair's verdict; for a run given again, the first it repeats."""

    path: Path
    run: Run
    verdict: Verdict
    pair: Verdict | None = None
    live: "Entry | None" = None
    repeat_of: "Entry | None" = None

    @property
    def manifest(self) -> dict:
        return self.run.manifest or {}

    @property
    def run_id(self) -> str:
        return self.manifest.get("run_id") or str(self.path)

    @property
    def setting(self) -> str:
        m = self.manifest
        if m.get("label"):
            return m["label"]
        if not m:
            return self.path.name
        return f"{m.get('mode')}-{len(m.get('targets') or [])}t-a{m.get('admit')}"

    @property
    def excluded_because(self) -> str:
        if self.repeat_of is not None:
            return f"a repeat of run {self.run_id}, given first as {self.repeat_of.path}"
        if self.verdict.outcome not in PASSING:
            return f"{self.verdict.outcome}: {_reasons(self.verdict)}"
        if self.pair is not None and self.pair.outcome not in PASSING:
            why = f"{self.pair.outcome}: {_reasons(self.pair)}"
            return f"its pair with {self.live.setting} is {why}"
        return ""

    @property
    def included(self) -> bool:
        return not self.excluded_because

    @cached_property
    def rows(self) -> list[dict]:
        """``decisions.csv``'s rows of this run."""
        return [{"setting": self.setting, "run_id": self.run_id, **r} for r in decisions(self.run)]


def load(run_dirs) -> list[Entry]:
    """Each run directory read and validated again, then ``relate``d."""
    entries = []
    for d in run_dirs:
        run = load_run(d)
        entries.append(Entry(Path(d), run, check_run(run)))
    return relate(entries)


def relate(entries: list[Entry]) -> list[Entry]:
    """By ids, never directory names: a run whose ``run_id`` came before (the same directory
    given twice, or a copy) is a repeat of the first, and left out; each replay is paired with
    its live run (its ``replay_of``), when that run is given, and the pair validated."""
    first: dict[str, Entry] = {}
    for e in entries:
        if e.manifest.get("run_id") in first:
            e.repeat_of = first[e.run_id]
        elif e.manifest.get("run_id"):
            first[e.run_id] = e
    for e in entries:
        live = first.get(e.manifest.get("replay_of"))
        if e.manifest.get("mode") == "replay" and e.repeat_of is None and live is not None:
            if live.manifest.get("mode") != "replay":
                e.live, e.pair = live, check_pair(live.run, e.run)
    return entries


def _numbers(entries: list[Entry]) -> dict[int, dict]:
    """Each included run's ``run_numbers``, by ``id(entry)``; reservation shares over every
    run given but repeats (an excluded run held the reservation all the same)."""
    held = [e for e in entries if e.repeat_of is None]
    share = shares([e.run.manifest for e in held])
    return {
        id(e): run_numbers(e.run, e.rows, s) for e, s in zip(held, share, strict=True) if e.included
    }


# ---- the tables


def decision_table(entries: list[Entry]) -> list[dict]:
    return [row for e in entries if e.included for row in e.rows]


def run_table(entries: list[Entry]) -> list[dict]:
    nums = _numbers(entries)
    rows = []
    for e in entries:
        m = e.manifest
        row = dict.fromkeys(RUN_COLUMNS)
        row.update(
            setting=e.setting,
            run_id=e.run_id,
            dir=str(e.path),
            mode=m.get("mode"),
            pair_id=m.get("pair_id"),
            replay_of=m.get("replay_of"),
            planner_backend_coordinator=backend(m, "coordinator"),
            planner_backend_executor=backend(m, "executor"),
            runtime=m.get("runtime"),
            targets=len(m.get("targets") or []),
            admit=m.get("admit"),
            seed=m.get("seed"),
            validator=e.verdict.outcome,
            included=e.included,
            excluded_because=e.excluded_because,
            lookups=lookups(e.run),
        )
        n = nums.get(id(e))
        if n is not None:
            row.update(
                wall_s=n["wall_s"],
                ew1_s=n["EW1"],
                ew1_run_s=n["EW1_run"],
                targets_per_s=n["targets_per_s"],
                er3_core_h=n["ER3_core_h"],
                er3_accel_h=n["ER3_accel_h"],
                er3_share=n["er3_share"],
                model_calls_linked_by_time=n["model_calls_linked_by_time"],
                **n["openrouter"],
                **n["warmup"],
            )
            row.update({k: n["counts"][k] for k in COUNTED})
            row.update({f"outcome_{o}": n["outcomes"][o] for o in TERMINAL_OUTCOMES})
            for metric, (have, of) in n["coverage"].items():
                row[f"coverage_{metric.lower()}"] = have / of if of else None
            row["unavailable"] = "; ".join(f"{k}: {v}" for k, v in n["why"].items())
        rows.append(row)
    return rows


def _row(scope, setting, run_id, names, level, action, metric, values, unavailable=""):
    return {
        "scope": scope,
        "setting": setting,
        "run_id": run_id,
        "planner_backend": names,
        "level": level,
        "action": action,
        "metric": metric,
        "unit": UNIT[metric],
        **summary(values),
        "unavailable": unavailable,
    }


def _decision_metrics(scope: str, setting: str, run_id: str, rows: list[dict]) -> list[dict]:
    """Each decision metric by level and action (``all``: the level's decisions), over the
    decisions it applies to; ``unavailable`` counts those without it."""
    out = []
    for level in LEVELS:
        mine = [r for r in rows if r["level"] == level]
        names = "+".join(sorted({r["planner_backend"] for r in mine}))
        for action in ("all", *dict.fromkeys(r["action"] for r in mine)):
            chosen = mine if action == "all" else [r for r in mine if r["action"] == action]
            for metric, col, applies in DECISION_METRICS:
                app = [r for r in chosen if applies(r)]
                if not app:
                    continue
                values = [r[col] for r in app if r[col] is not None]
                missing = len(app) - len(values)
                note = f"{missing} of {len(app)} unavailable" if missing else ""
                out.append(_row(scope, setting, run_id, names, level, action, metric, values, note))
    return out


def _run_metrics(scope: str, setting: str, run_id: str, members: list[tuple]) -> list[dict]:
    """The run metrics over the runs ``members`` (``(entry, numbers)``), and A2, A8 and
    ``A8_tasks`` over their targets."""
    names = "+".join(sorted({backend(e.manifest) for e, _ in members}))
    out = []

    def add(metric, values, why, action=""):
        out.append(_row(scope, setting, run_id, names, "", action, metric, values, why))

    for metric in RUN_METRICS:
        values = [n[metric] for _, n in members if n[metric] is not None]
        why = [n["why"].get(metric, "unavailable") for _, n in members if n[metric] is None]
        add(metric, values, "; ".join(dict.fromkeys(why)))
    for stage in STAGE_TOOLS:
        per_run = [n["compounds_per_s"][stage] for _, n in members]
        why = [n["why"].get("compounds_per_s", "") for _, n in members if not n["EW1"]]
        add("compounds_per_s", [v for v in per_run if v is not None], "; ".join(why), stage)
    for metric in TARGET_METRICS:
        per_target = [v for _, n in members for v in n[metric].values()]
        values = [v for v in per_target if v is not None]
        missing = len(per_target) - len(values)
        why = [f"{missing} of {len(per_target)} targets have no accepted stop"] if missing else []
        why += [v for _, n in members for k, v in n["why"].items() if k.startswith("A2 ")]
        add(metric, values, "; ".join(why))
    return out


def metric_table(entries: list[Entry]) -> list[dict]:
    nums = _numbers(entries)
    included = [e for e in entries if e.included]
    out = []
    for e in included:
        out += _decision_metrics("run", e.setting, e.run_id, e.rows)
        out += _run_metrics("run", e.setting, e.run_id, [(e, nums[id(e)])])
    for setting, members in by_setting(included).items():
        rows = [r for e in members for r in e.rows]
        out += _decision_metrics("setting", setting, "", rows)
        out += _run_metrics("setting", setting, "", [(e, nums[id(e)]) for e in members])
    return out


def _minus(a, b):
    return a - b if a is not None and b is not None else None


def pair_table(entries: list[Entry]) -> list[dict]:
    nums = _numbers(entries)
    rows = []
    for e in entries:
        if e.live is None:
            continue
        row = dict.fromkeys(PAIR_COLUMNS)
        row.update(
            pair_id=e.manifest.get("pair_id"),
            live_run_id=e.live.run_id,
            replay_run_id=e.run_id,
            live_setting=e.live.setting,
            replay_setting=e.setting,
            live_admit=e.live.manifest.get("admit"),
            replay_admit=e.manifest.get("admit"),
            validity=e.pair.outcome,
            reasons="; ".join(e.pair.reasons),
        )
        live, rep = nums.get(id(e.live)), nums.get(id(e))
        if e.pair.outcome in PASSING and live is not None and rep is not None:
            row.update(
                ew1_live_s=live["EW1"],
                ew1_replay_s=rep["EW1"],
                ew1_delta_s=_minus(live["EW1"], rep["EW1"]),
                ew1_run_live_s=live["EW1_run"],
                ew1_run_replay_s=rep["EW1_run"],
                ew1_run_delta_s=_minus(live["EW1_run"], rep["EW1_run"]),
                targets_per_s_live=live["targets_per_s"],
                targets_per_s_replay=rep["targets_per_s"],
                er3_core_delta_h=_minus(live["ER3_core_h"], rep["ER3_core_h"]),
                er3_accel_delta_h=_minus(live["ER3_accel_h"], rep["ER3_accel_h"]),
            )
        rows.append(row)
    return rows


def report(entries: list[Entry]) -> str:
    """``report.md``'s text (``report.render`` over these tables)."""
    return render(entries, run_table(entries), pair_table(entries), metric_table(entries))


# ---- writing


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for row in rows:
            w.writerow([_cell(row.get(c)) for c in columns])


def write(entries: list[Entry], out) -> Path:
    """The four tables and the report, in ``out`` (made if missing)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs, pairs, metrics = run_table(entries), pair_table(entries), metric_table(entries)
    _write_csv(out / "runs.csv", RUN_COLUMNS, runs)
    _write_csv(out / "decisions.csv", DECISION_COLUMNS, decision_table(entries))
    _write_csv(out / "pairs.csv", PAIR_COLUMNS, pairs)
    _write_csv(out / "metrics.csv", METRIC_COLUMNS, metrics)
    text = render(entries, runs, pairs, metrics)
    (out / "report.md").write_text(text, encoding="utf-8")
    return out


def analyze(run_dirs, out) -> list[Entry]:
    """``load`` then ``write``: what ``analyze RUN... --out DERIVED`` does."""
    entries = load(run_dirs)
    write(entries, out)
    return entries

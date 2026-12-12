"""The paper's two figures from ``analyze``'s tables, each beside a CSV of exactly the values
it draws: ``timeline.png`` with ``timeline.csv``, ``settings.png`` with ``settings.csv``.

- Timeline: one live run above its replay, a band per target and run. In each band the
  coordinator's decisions on top (a mark at each commitment: screen, send, stop), then a lane
  per stage (ML1, S1, S3-CG, S2, S3-FG) with the task bars (``WorkerStarted`` to
  ``ResultReady``), each executor job's span behind them (``ExecutorStarted`` to its report
  usable at the coordinator) and the report's commitment. Hairlines link each decision's
  latest evidence to its commitment (EDec1) and the commitment to what it started (EDec2).
  x: seconds since the run's ``RunStarted``.
- Settings: decision (EDec1) and realization (EDec2) latency by level and action, a row per
  setting (dot: median; tick: p95; line: min to max; log scale), then elapsed time (EW1)
  and targets per second for each live and replay pair that passed the validator.

Only included runs are drawn: ``decisions.csv`` has no others. matplotlib (the ``plot``
extra) is imported when a figure is drawn, so the values can be had without it.
"""

import csv
import logging
from pathlib import Path

from .validate import PASSING

log = logging.getLogger(__name__)

TABLES = ("decisions.csv", "runs.csv", "pairs.csv", "metrics.csv")
LANES = ("coordinator", "ML1", "S1", "S3-CG", "S2", "S3-FG")
TASK_LANE = {
    "screen": "ML1",
    "dock": "S1",
    "esmacs_cg": "S3-CG",
    "ddmd_round": "S2",
    "esmacs_fg": "S3-FG",
}
JOB_LANES = {"dock": ("S1",), "cg": ("S3-CG",), "fg": ("S2", "S3-FG")}  # a job's stages
JOB_FROM = {lanes[0]: lanes for lanes in JOB_LANES.values()}  # a job's stages by its first
TIMELINE_COLUMNS = [
    *("role", "run_id", "setting", "target", "level", "agent", "decision_id", "action"),
    *("lane", "child_lane", "evidence_s", "commit_s", "start_s", "end_s"),
]
SETTINGS_COLUMNS = ["panel", "row", "series", "unit", "n", "median", "p95", "min", "max", "value"]
LATENCY = {"EDec1": "decision latency", "EDec2": "realization latency"}
PAIR_PANELS = (
    ("elapsed EW1 per pair", "s", "ew1_{}_s"),
    ("targets per second per pair", "targets/s", "targets_per_s_{}"),
)
ACTIONS = {
    "coordinator": ("screen", "send", "stop"),
    "executor": ("dock", "esmacs_cg", "ddmd_round", "esmacs_fg", "report"),
}

# The dataviz reference palette: categorical slots in their fixed order (blue, orange, aqua,
# yellow, magenta, violet), the stages in funnel order; two steps of the blue ramp for live
# and replay; text and rules in the neutral inks.
INK, SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
LANE_COLOR = {
    "ML1": "#257de0",
    "S1": "#f47230",
    "S3-CG": "#00b894",
    "S2": "#f2a600",
    "S3-FG": "#ee7fac",
}
ACTION_COLOR = {
    "screen": LANE_COLOR["ML1"],
    "send": "#6a4ce2",
    "stop": INK,
    **{action: LANE_COLOR[lane] for action, lane in TASK_LANE.items() if action != "screen"},
    "report": INK,
}
ACTION_MARK = {"screen": "o", "send": "^", "stop": "D", "report": "s"}
ROLE_COLOR = {"live": "#1757ac", "replay": "#84b9f3"}


# ---- the tables


def _num(text):
    return None if text in ("", None) else float(text)


def read_tables(derived) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """``analyze``'s decisions, runs, pairs and metrics tables, as rows of strings."""
    d = Path(derived)
    missing = [name for name in TABLES if not (d / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{d}: no {', '.join(missing)}; run analyze first")
    tables = []
    for name in TABLES:
        with open(d / name, newline="") as f:
            tables.append(list(csv.DictReader(f)))
    return tuple(tables)


def pick(runs: list[dict], live=None, replay=None) -> tuple[str, str | None]:
    """The run ids the timeline draws. ``live`` and ``replay`` name a run by setting or run
    id. By default: the included live run with the most targets, then the highest admission
    limit; and its replay at the same limit, else its first replay (None if it has none)."""
    kept = [r for r in runs if r["included"] == "true"]

    def find(name):
        for r in kept:
            if name in (r["setting"], r["run_id"]):
                return r
        raise ValueError(f"no included run {name} in runs.csv")

    if live is not None:
        chosen = find(live)
        if chosen["mode"] == "replay":
            raise ValueError(f"{live} is a replay: name its live run")
    elif replay is not None:
        chosen = find(find(replay)["replay_of"])
    else:
        lives = [r for r in kept if r["mode"] != "replay"]
        if not lives:
            raise ValueError("no included live run in runs.csv")
        chosen = max(lives, key=lambda r: (int(r["targets"] or 0), int(r["admit"] or 0)))
    replays = [r for r in kept if r["mode"] == "replay" and r["replay_of"] == chosen["run_id"]]
    if replay is not None:
        theirs = find(replay)
        if theirs not in replays:
            raise ValueError(f"{replay} is not a replay of {chosen['setting']}")
    else:
        same = [r for r in replays if r["admit"] == chosen["admit"]]
        theirs = (same or replays or [None])[0]
    return chosen["run_id"], theirs["run_id"] if theirs else None


def _natural(target: str):
    digits = target.lstrip("T")
    return (0, int(digits), "") if digits.isdigit() else (1, 0, target)


def _timeline_row(role: str, d: dict) -> dict:
    action, stage = d["action"], d["stage"]
    if d["level"] == "coordinator":
        lane = "coordinator"
        child = {"screen": "ML1", "send": JOB_LANES.get(stage, ("",))[0]}.get(action, "")
    elif action == "report":
        lane, child = JOB_LANES.get(stage, ("",))[-1], ""
    else:
        lane = child = TASK_LANE.get(action, "")
    end = d["t_usable_s"] if action == "send" else d["t_ready_s"] if child else ""
    return {
        "role": role,
        **{k: d[k] for k in ("run_id", "setting", "target", "level", "agent")},
        **{k: d[k] for k in ("decision_id", "action")},
        "lane": lane,
        "child_lane": child,
        "evidence_s": _num(d["t_evidence_s"]),
        "commit_s": _num(d["t_commit_s"]),
        "start_s": _num(d["t_start_s"]),
        "end_s": _num(end),
    }


def timeline_rows(decisions, runs, pairs=(), metrics=(), *, live=None, replay=None):
    """One row per decision of the picked runs, target by target, live before its replay:
    the lane it is drawn in, the lane of what it started, and its evidence, commitment,
    start and end in seconds since its run's start (end: a task's result ready; a send's
    report usable at the coordinator). A decision with no lane (an action the figure does not
    know, or a report of an unknown stage) is left out, and a warning says how many."""
    roles = dict(zip(pick(runs, live, replay), ("live", "replay"), strict=True))
    mine = [d for d in decisions if d["run_id"] in roles]
    out, left_out = [], []
    for target in sorted({d["target"] for d in mine}, key=_natural):
        for role in ("live", "replay"):
            for d in mine:
                if d["target"] != target or roles[d["run_id"]] != role:
                    continue
                row = _timeline_row(role, d)
                drawn = row["action"] in ACTION_MARK or row["action"] in TASK_LANE
                if drawn and row["lane"] in LANES:
                    out.append(row)
                else:
                    known = f"{row['action']} of stage '{d['stage']}'"
                    left_out.append(known if drawn else row["action"])
    if left_out:
        k, what = len(left_out), ", ".join(sorted(set(left_out)))
        log.warning(
            "%d decision%s with no lane left out of the timeline (%s)", k, "s" * (k != 1), what
        )
    return out


def settings_rows(decisions, runs, pairs, metrics) -> list[dict]:
    """EDec1 and EDec2 by level, setting and action (metrics.csv's setting scope); EW1 and
    targets per second of each passing pair, live and replay."""
    out = []
    for metric in LATENCY:
        for level, actions in ACTIONS.items():
            for m in metrics:
                if (m["scope"], m["metric"], m["level"]) != ("setting", metric, level):
                    continue
                if m["action"] not in actions or m["n"] in ("", "0"):
                    continue
                out.append(
                    {
                        "panel": f"{metric} {level}",
                        "row": m["setting"],
                        "series": m["action"],
                        "unit": m["unit"],
                        "n": int(m["n"]),
                        **{k: _num(m[k]) for k in ("median", "p95", "min", "max")},
                        "value": None,
                    }
                )
    for panel, unit, column in PAIR_PANELS:
        for p in pairs:
            if p["validity"] not in PASSING:
                continue
            for role in ("live", "replay"):
                out.append(
                    {
                        "panel": panel,
                        "row": f"{p['live_setting']} / {p['replay_setting']}",
                        "series": role,
                        "unit": unit,
                        **dict.fromkeys(("n", "median", "p95", "min", "max")),
                        "value": _num(p[column.format(role)]),
                    }
                )
    return out


def _write(path: Path, columns, rows) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r[k] is None else r[k] for k in columns})
    return path


# ---- the figures


def _pyplot():
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError("matplotlib is missing: install the plot extra (.[plot])") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


STYLE = {
    "font.size": 8,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": SECONDARY,
    "axes.titlecolor": INK,
    "xtick.color": SECONDARY,
    "ytick.color": SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.facecolor": SURFACE,
}


def _bands(rows):
    """y of each (target, role, lane), lanes top down, a gap above each band for its name."""
    y, lanes, heads = 0.9, {}, []
    for r in rows:
        band = (r["target"], r["role"], r["setting"])
        if any(h[0] == band for h in heads):
            continue
        heads.append((band, y - 0.75))
        for lane in LANES:
            lanes[band[:2], lane] = y
            y += 1
        y += 0.9
    return lanes, heads, y


def _draw_timeline(plt, rows, path: Path) -> Path:
    from matplotlib.collections import LineCollection
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    lane_y, heads, bottom = _bands(rows)
    fig, ax = plt.subplots(figsize=(11, 1.6 + 0.15 * bottom), layout="constrained")
    bars, washes, links = {}, {}, []
    for r in rows:
        band = (r["target"], r["role"])
        y, child = lane_y[band, r["lane"]], r["child_lane"]
        start, end, commit = r["start_s"], r["end_s"], r["commit_s"]
        if r["evidence_s"] is not None and commit is not None:
            links.append([(r["evidence_s"], y), (commit, y)])
        if child and commit is not None and start is not None:
            links.append([(commit, y), (start, lane_y[band, child])])
        if start is None or end is None:
            continue
        if r["action"] == "send":
            for lane in JOB_FROM.get(child, ()):
                washes.setdefault((band, lane), []).append((start, end - start))
        elif child:
            bars.setdefault((band, child), []).append((start, end - start))
    for (band, lane), spans in washes.items():
        y = lane_y[band, lane]
        ax.broken_barh(spans, (y - 0.45, 0.9), color=LANE_COLOR[lane], alpha=0.14, lw=0)
    for (band, lane), spans in bars.items():
        y = lane_y[band, lane]
        ax.broken_barh(spans, (y - 0.3, 0.6), color=LANE_COLOR[lane], alpha=0.6, lw=0, zorder=2)
    ax.add_collection(LineCollection(links, colors=SECONDARY, linewidths=0.5, zorder=3))
    commits = {}
    for r in rows:
        if r["commit_s"] is not None:
            mark = r["action"] if r["action"] in ACTION_MARK else "task"
            y = lane_y[(r["target"], r["role"]), r["lane"]]
            commits.setdefault(mark, []).append((r["commit_s"], y))
    for mark, pts in commits.items():
        xs, ys = zip(*pts, strict=True)
        if mark == "task":  # an executor's task decisions: small ticks
            ax.plot(xs, ys, "|", color=SECONDARY, ms=4, mew=0.6, zorder=4)
            continue
        size = 3.5 if mark == "report" else 5
        style = dict(color=ACTION_COLOR[mark], ms=size, mec=SURFACE, mew=0.6, zorder=5)
        ax.plot(xs, ys, ACTION_MARK[mark], **style)
    ends = [v for r in rows for v in (r["end_s"], r["commit_s"]) if v is not None]
    ax.set_xlim(0, max(ends, default=1) * 1.01)
    ax.set_ylim(bottom, 0)
    ax.set_yticks([y for y in lane_y.values()], [lane for _, lane in lane_y], fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    for (target, role, setting), y in heads:
        ax.axhline(y - 0.15, color=AXIS if role == "live" else GRID, lw=0.6)
        ax.text(
            0.002,
            y + 0.1,
            f"{target} {role}: {setting}",
            transform=ax.get_yaxis_transform(),
            fontsize=7.5,
            fontweight="bold",
            va="center",
            color=INK,
        )
    ax.set_xlabel("seconds since the run's start (RunStarted)")
    live = next((s for (_, role, s), _ in heads if role == "live"), "")
    replay = next((s for (_, role, s), _ in heads if role == "replay"), None)
    title = f"Per-target timeline: {live}" + (f" above its replay {replay}" if replay else "")
    ax.set_title(title, loc="left", fontsize=10)
    handles = [Patch(color=LANE_COLOR[lane], alpha=0.6) for lane in LANE_COLOR]
    labels = [f"{lane} task" for lane in LANE_COLOR]
    # the washes are drawn in their lanes' colours: the legend shows them so, side by side
    job_lanes = [lane for lanes in JOB_LANES.values() for lane in lanes]
    handles.append(tuple(Patch(color=LANE_COLOR[lane], alpha=0.14) for lane in job_lanes))
    labels.append("executor job, start to report usable, in its stages' lanes")
    for a in ("screen", "send", "stop", "report"):
        handles.append(
            Line2D([], [], ls="", marker=ACTION_MARK[a], color=ACTION_COLOR[a], mec=SURFACE)
        )
        labels.append(a)
    handles += [
        Line2D([], [], ls="", marker="|", color=SECONDARY),
        Line2D([], [], color=SECONDARY, lw=0.5),
    ]
    labels += ["task decision", "evidence to commitment to start"]
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=6,
        fontsize=7,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _panel_rows(rows, panel):
    mine = [r for r in rows if r["panel"] == panel]
    return mine, list(dict.fromkeys(r["row"] for r in mine))


def _frame(ax, title, names, n_series):
    """A panel's title, its legend on a line of its own under it, and a row per name."""
    ax.set_title(title, loc="left", fontsize=9, pad=16)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=n_series,
        fontsize=7,
        borderaxespad=0.2,
        handletextpad=0.2,
        columnspacing=1.0,
    )


def _empty(ax, title, text):
    ax.set_title(title, loc="left", fontsize=9)
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)


def _draw_latency(ax, rows, panel):
    mine, names = _panel_rows(rows, panel)
    metric, level = panel.split()
    title = f"{metric}, {LATENCY[metric]}: {level}"
    if not mine:
        return _empty(ax, title, "no values")
    series = [a for a in ACTIONS[level] if any(r["series"] == a for r in mine)]
    step = 0.6 / max(len(series) - 1, 1)
    for i, action in enumerate(series):
        off = -0.3 + i * step if len(series) > 1 else 0.0
        pts = [(names.index(r["row"]) + off, r) for r in mine if r["series"] == action]
        color = ACTION_COLOR[action]
        for y, r in pts:
            ax.plot([r["min"], r["max"]], [y, y], color=color, lw=1.2, solid_capstyle="round")
        ys = [y for y, _ in pts]
        ax.plot([r["p95"] for _, r in pts], ys, "|", color=color, ms=7, mew=1.2)
        medians = [r["median"] for _, r in pts]
        ax.plot(medians, ys, "o", color=color, ms=5, mec=SURFACE, mew=0.6, label=action)
    ax.set_xscale("log")
    ax.set_xlabel("seconds (log scale)")
    _frame(ax, title, names, len(series))


def _draw_pairs(ax, rows, panel, unit):
    """Live as a ring and replay as a dot, so a pair that agrees still shows both."""
    mine, names = _panel_rows(rows, panel)
    title = panel.replace(" per pair", ": live and replay")
    if not mine:
        return _empty(ax, title, "no valid pair")
    value = {(r["row"], r["series"]): r["value"] for r in mine}
    for y, name in enumerate(names):
        xs = [value.get((name, s)) for s in ("live", "replay")]
        if None not in xs:
            ax.plot(xs, [y, y], color=AXIS, lw=2, zorder=1)
    style = {
        "live": dict(ms=10, mfc="none", mec=ROLE_COLOR["live"], mew=1.8),
        "replay": dict(ms=5.5, color=ROLE_COLOR["replay"], mec=ROLE_COLOR["live"], mew=0.6),
    }
    for role in ("live", "replay"):
        pts = [(value[n, role], y) for y, n in enumerate(names) if value.get((n, role)) is not None]
        if pts:
            xs, ys = zip(*pts, strict=True)
            ax.plot(xs, ys, "o", ls="", label=role, zorder=2, **style[role])
    ax.set_xlim(left=0)
    ax.set_xlabel(unit)
    _frame(ax, title, names, 2)


def _draw_settings(plt, rows, path: Path) -> Path:
    n_settings = len({r["row"] for r in rows if r["value"] is None}) or 1
    n_pairs = len({r["row"] for r in rows if r["value"] is not None}) or 1
    heights = [0.8 + 0.3 * n_settings] * 2 + [0.8 + 0.3 * n_pairs]
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(11, 1.0 + sum(heights)),
        layout="constrained",
        gridspec_kw={"height_ratios": heights},
    )
    for i, metric in enumerate(LATENCY):
        for j, level in enumerate(ACTIONS):
            _draw_latency(axes[i][j], rows, f"{metric} {level}")
    for j, (panel, unit, _) in enumerate(PAIR_PANELS):
        _draw_pairs(axes[2][j], rows, panel, unit)
    fig.suptitle(
        "Across settings. Latency: dot median, tick p95, line min to max, by action",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot(derived, live=None, replay=None) -> list[Path]:
    """Both figures and their values into ``derived``; ``live`` and ``replay`` name the
    timeline's runs (see ``pick``). Returns the files written."""
    d = Path(derived)
    tables = read_tables(d)
    timeline = timeline_rows(*tables, live=live, replay=replay)
    settings = settings_rows(*tables)
    plt = _pyplot()
    with plt.rc_context(STYLE):
        return [
            _write(d / "settings.csv", SETTINGS_COLUMNS, settings),
            _draw_settings(plt, settings, d / "settings.png"),
            _write(d / "timeline.csv", TIMELINE_COLUMNS, timeline),
            _draw_timeline(plt, timeline, d / "timeline.png"),
        ]

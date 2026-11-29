"""What a fault did to a run of the ladder: whether each population kept working while one of the run's
processes was paused (jobs/fault.sh, AUTONMI_FAULT).

    python fault_report.py RUN [--max-gap S] [--at AT+FOR] [--json OUT]

It reads the pause from RUN/fault.log, every population's spans from RUN/otel/p*/spans.jsonl (run
with --span-ratio 1, so that every agent's spans are there), the agents' rows from
RUN/app/agents-p*.jsonl and the run's verdict from RUN/summary.json. A population whose event loop
is blocked starts no span: its longest gap between two span starts, from the pause's start to 30 s
after its end, says how long it stood still. It prints, for each population: its node, its span
starts per second before, during and after the pause, that longest gap, and its agents that ended
during the pause; then the agents in flight at the pause, how long they took against the others,
and how many failed. It passes (exit 0) when the run's summary is ok, no agent failed and every
population's longest gap is under --max-gap seconds (10 by default); it fails (exit 1) otherwise,
and exits 2 when the run has no pause to report. With --at AT+FOR it reports the same window of a run
without a fault, AT seconds after Dragon's start (RUN/timeline) for FOR seconds: a baseline.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path


def pause(run: Path) -> dict | None:
    """The pause in RUN/fault.log: its kind, node, process, start and end (epoch seconds)."""
    try:
        lines = (run / "fault.log").read_text().splitlines()
    except OSError:
        return None
    out: dict = {}
    for line in lines:
        t, node, *words = line.split()
        if words[:1] == ["SIGSTOP"]:
            out.update(node=node, pid=words[1], kind=words[2].strip("()"), start=float(t))
            out["what"] = line.split(": ", 1)[-1]
        elif words[:1] == ["SIGCONT"] and "start" in out:
            out["end"] = float(t)
    return out if "end" in out else None


def window(run: Path, at: str) -> dict | None:
    """A window AT+FOR seconds after Dragon's start in RUN/timeline, as a pause would be."""
    try:
        start = next(
            float(line.split()[1])
            for line in (run / "timeline").read_text().splitlines()
            if line.startswith("dragon_start ")
        )
        a, f = (float(x) for x in at.split("+"))
    except (OSError, StopIteration, ValueError):
        return None
    return {
        "node": "-",
        "pid": "-",
        "kind": "none",
        "what": f"no fault: the window {at} s",
        "start": start + a,
        "end": start + a + f,
    }


def epoch(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def spans(run: Path) -> dict[str, dict]:
    """Each population's span starts, sorted, and its node."""
    out: dict[str, dict] = {}
    for f in sorted((run / "otel").glob("p*/spans.jsonl")):
        starts, node = [], "?"
        for line in f.open():
            try:
                s = json.loads(line)
                starts.append(epoch(s["start_time"]))
            except (ValueError, KeyError):
                continue
            node = s.get("resource", {}).get("attributes", {}).get("service.instance.id", node)
        out[f.parent.name] = {"starts": sorted(starts), "node": node.split("/")[0]}
    return out


def rows(run: Path) -> list[dict]:
    out = []
    for f in sorted((run / "app").glob("agents-p*.jsonl")):
        for line in f.open():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def longest_gap(starts: list[float], lo: float, hi: float) -> float:
    """The longest time in [lo, hi] without a span start."""
    inside = [t for t in starts if lo <= t <= hi]
    edges = [lo, *inside, hi]
    return max(b - a for a, b in zip(edges, edges[1:]))


def rate(starts: list[float], lo: float, hi: float) -> float:
    return sum(lo <= t < hi for t in starts) / max(hi - lo, 1e-9)


def report(run: Path, max_gap: float, at: str | None = None) -> tuple[dict, int]:
    p = window(run, at) if at else pause(run)
    if p is None:
        return {"run": str(run), "error": "no SIGSTOP and SIGCONT in fault.log"}, 2
    t0, t1 = p["start"], p["end"]
    lo, hi = t0, t1 + 30
    pops = {}
    agents = rows(run)
    for name, s in spans(run).items():
        st = s["starts"]
        mine = [r for r in agents if f"p{int(r.get('population', -1)):03d}" == name]
        pops[name] = {
            "node": s["node"],
            "spans_per_s_before": round(rate(st, t0 - 60, t0), 1),
            "spans_per_s_during": round(rate(st, t0, t1), 1),
            "spans_per_s_after": round(rate(st, t1, t1 + 60), 1),
            "longest_gap_s": round(longest_gap(st, lo, hi), 2),
            "agents_ended_during": sum(t0 <= (r.get("t_end") or 0) < t1 for r in mine),
        }
    in_flight = [
        r for r in agents if (r.get("t_start") or 0) < t0 and (r.get("t_end") or 1e18) > t0
    ]
    others = [r for r in agents if r not in in_flight and r.get("t_end")]

    def took(rs):
        d = [r["t_end"] - r["t_start"] for r in rs if r.get("t_end") and r.get("t_start")]
        return round(statistics.median(d), 1) if d else None

    failed = [r["agent_id"] for r in agents if r.get("status") != "done"]
    try:
        ok = bool(json.loads((run / "summary.json").read_text())["ok"])
    except (OSError, ValueError, KeyError):
        ok = False
    worst = max((v["longest_gap_s"] for v in pops.values()), default=float("inf"))
    passed = ok and not failed and worst < max_gap
    out = {
        "run": str(run),
        "pause": {**p, "seconds": round(t1 - t0, 1)},
        "populations": pops,
        "agents": len(agents),
        "in_flight_at_pause": len(in_flight),
        "median_s_in_flight": took(in_flight),
        "median_s_others": took(others),
        "failed": len(failed),
        "failed_first": failed[:10],
        "summary_ok": ok,
        "max_gap_s": max_gap,
        "passed": passed,
    }
    return out, 0 if passed else 1


def show(r: dict) -> None:
    if "error" in r:
        print(f"{r['run']}: {r['error']}")
        return
    p = r["pause"]
    print(
        f"{r['run']}: {p['kind']} {p['pid']} on {p['node']} paused {p['seconds']} s ({p['what']})"
    )
    print(
        f"{'population':<11}{'node':<10}{'spans/s before':>15}{'during':>8}{'after':>8}{'longest gap s':>15}{'ended during':>14}"
    )
    for name, v in r["populations"].items():
        print(
            f"{name:<11}{v['node']:<10}{v['spans_per_s_before']:>15}{v['spans_per_s_during']:>8}"
            f"{v['spans_per_s_after']:>8}{v['longest_gap_s']:>15}{v['agents_ended_during']:>14}"
        )
    print(
        f"agents: {r['agents']}, {r['in_flight_at_pause']} in flight at the pause (median "
        f"{r['median_s_in_flight']} s against {r['median_s_others']} s for the others), {r['failed']} failed"
        + (f" ({', '.join(r['failed_first'])}...)" if r["failed"] else "")
    )
    verdict = "PASS" if r["passed"] else "FAIL"
    print(
        f"{verdict}: summary ok {r['summary_ok']}, longest gap under {r['max_gap_s']} s in every population"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument(
        "--max-gap", type=float, default=10.0, help="seconds a population may stand still"
    )
    ap.add_argument("--at", help="AT+FOR: a window after Dragon's start, for a run without a fault")
    ap.add_argument("--json", type=Path, help="also write the report here")
    a = ap.parse_args(argv)
    r, code = report(a.run, a.max_gap, a.at)
    show(r)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())

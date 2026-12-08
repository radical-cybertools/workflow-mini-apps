"""Synthetic IMPECCABLE as a workflow mini-app: per protein target, a coordinator agent steers a
drug-discovery funnel (ML1 screening, S1 docking, S3-CG, S2 then S3-FG) and sends each stage's
compounds to an executor agent, which refines them with simulation tasks on the mini-app's
engine and reports. Every action is committed and traced before it runs.

    python examples/agentic-impeccable/miniapp_impeccable.py run \\
        --config examples/agentic-impeccable/configs/small.yaml --planner fixture --targets 1 \\
        --run-dir runs/impeccable-fixture

`run` has workflow-mini-apps' shape: it builds the engine and its telemetry, attaches
`wfMiniAPI.api.MiniApp`, runs the targets inside it, then shuts the engine down, stops the
telemetry and verifies the run, with the mini-app's validator (`impeccable/validate.py`) as
MiniApp's check. Its run directory is described in `impeccable/run.py`.

Exit status: 0 when the validator passes and the telemetry is complete; else MiniApp's exit hint
(3: telemetry incomplete, 4: a check failed); 1 when the run itself failed, or a listener or
the commitment failed (logged); 2 for a command it refuses.

The fixture planner (`--planner fixture`) answers both levels with the design's rules, on a
laptop, with no model. The live planner is not wired into this command yet.

`--otel DIR` (off by default) writes Flowgentic's OpenTelemetry spans and metrics into DIR and
also sends them over the network: OTLP/HTTP to the collector OpenTelemetry's environment
variables name (`OTEL_EXPORTER_OTLP_ENDPOINT`), else `http://localhost:4318`. Without a
collector the exports are dropped, and the run's end can wait about twice the export timeout.
"""

import argparse
import dataclasses
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from impeccable.config import load  # noqa: E402 - after the application's path


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not at least 1")
    return value


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the config's targets once")
    r.add_argument("--config", required=True, help="the run's config (YAML)")
    r.add_argument(
        "--planner",
        choices=["fixture", "live"],
        default="fixture",
        help="who answers the agents: the fixture's rules, or models (default: fixture)",
    )
    r.add_argument(
        "--targets", type=_positive, help="run this many targets (default: the config's)"
    )
    r.add_argument(
        "--admit", type=_positive, help="targets admitted at once (default: the config's)"
    )
    r.add_argument(
        "--run-dir", help="where the run writes (default: runs/impeccable-<planner>-<time>)"
    )
    r.add_argument("--label", help="the name analysis groups the run by (run.json's label)")
    r.add_argument(
        "--otel",
        metavar="DIR",
        help="also write Flowgentic's OpenTelemetry spans and metrics into DIR, and export them "
        "over the network (OTLP/HTTP to the OTEL_EXPORTER_OTLP_* collector, else "
        "localhost:4318; without one the run's end can wait about 2 x the export timeout); "
        "needs flowgentic[otlp]; off by default",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    args = parse(argv)
    if args.command == "run":
        return run(args)
    raise AssertionError(f"unknown command {args.command}")


def run(args: argparse.Namespace) -> int:
    from impeccable.run import run_once

    if args.planner == "live":
        print("the live planner is not wired into run yet: use --planner fixture", file=sys.stderr)
        return 2
    cfg = load(args.config)
    if args.targets is not None:
        cfg = dataclasses.replace(cfg, targets=args.targets)
    when = time.strftime("%Y%m%dT%H%M%S")
    run_dir = Path(args.run_dir or f"runs/impeccable-{args.planner}-{when}")
    return run_once(cfg, args.planner, run_dir, admit=args.admit, label=args.label, otel=args.otel)


if __name__ == "__main__":
    sys.exit(main())

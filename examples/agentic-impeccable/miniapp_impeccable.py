"""Synthetic IMPECCABLE as a workflow mini-app: per protein target, a coordinator agent steers a
drug-discovery funnel (ML1 screening, S1 docking, S3-CG, S2 then S3-FG) and sends each stage's
compounds to an executor agent, which refines them with simulation tasks on the mini-app's
engine and reports. Every action is committed and traced before it runs.

    python examples/agentic-impeccable/miniapp_impeccable.py run \\
        --config examples/agentic-impeccable/configs/small.yaml --planner fixture --targets 1 \\
        --run-dir runs/impeccable-fixture
    python examples/agentic-impeccable/miniapp_impeccable.py run \\
        --replay runs/impeccable-fixture --admit 1 --run-dir runs/impeccable-replay
    python examples/agentic-impeccable/miniapp_impeccable.py validate \\
        runs/impeccable-fixture runs/impeccable-replay
    python examples/agentic-impeccable/miniapp_impeccable.py analyze \\
        runs/impeccable-fixture runs/impeccable-replay --out runs/derived
    python examples/agentic-impeccable/miniapp_impeccable.py plot runs/derived
    python examples/agentic-impeccable/miniapp_impeccable.py run \\
        --config examples/agentic-impeccable/configs/pilot.yaml --planner live \\
        --run-dir runs/impeccable-live --endpoints-file ENDPOINTS --api-key-file KEY
    python examples/agentic-impeccable/miniapp_impeccable.py probe \\
        --config examples/agentic-impeccable/configs/pilot.yaml \\
        --endpoints-file ENDPOINTS --api-key-file KEY --repeats 2 --out runs/probe

`run` has workflow-mini-apps' shape: it builds the engine and its telemetry, attaches
`wfMiniAPI.api.MiniApp`, runs the targets inside it, then shuts the engine down, stops the
telemetry and verifies the run, with the mini-app's validator (`impeccable/validate.py`) as
MiniApp's check. Its run directory is described in `impeccable/run.py`.

`run --replay RUN_DIR` runs an ended run again with its recorded config and seed, its agents
answered with the decisions it committed; `--admit` may differ. The replay names the run it
replays, and `validate RUN_DIR REPLAY_DIR` judges the pair; `validate RUN_DIR` alone judges one
run. Either prints the verdict as one JSON object, `{"outcome": ..., "reasons": [...]}`.

`analyze RUN... --out DERIVED` validates each run again (and each replay with its run, when
both are given) and writes the tables and the report into DERIVED: `decisions.csv`,
`runs.csv`, `pairs.csv`, `metrics.csv` and `report.md` (`impeccable/analyze.py`). Only the runs
and pairs that pass enter the numbers; the report says why the others are out. `plot DERIVED`
draws the timeline and the comparison across settings from those tables, each figure beside
the values it draws (`impeccable/plot.py`; needs matplotlib, the `plot` extra). `--live` and
`--replay` name the timeline's runs.

`--deadline SECONDS` ends the targets still open after SECONDS (counted from the start)
`deadline`, and the run ends. `--skip-complete` leaves a run directory whose run ended as it
is, and sets an unfinished one aside (`<dir>.cut-<n>`) before running afresh.
`--allocation-file`, `--label` and `--runtime` are recorded in `run.json` for the analysis.
`--delay TOOL:TARGET:SECONDS`, for testing, holds that tool's tasks of one target.

`--runtime` says where the tasks run: `concurrent` (the default), threads of the run's
process; `dragon`, RHAPSODY's `DragonNativeExecutionBackend`, with the config's `workers` worker
processes per node. A Dragon run is launched under `dragon` (`dragon python
miniapp_impeccable.py run ... --runtime dragon`). The workers import `impeccable` to run the
task bodies, so the script puts this folder first on `PYTHONPATH`, which they inherit; the
launcher need not set it.

Exit status of `run`: 0 when the validator passes and the telemetry is complete (or the run
had ended already, with `--skip-complete`); else MiniApp's exit hint (3: telemetry incomplete,
4: a check failed); 1 when the run itself failed, or a listener or the commitment failed
(logged); 2 for a command it refuses, before anything runs. Of `validate`: 0 for `valid` and
`valid, metric unavailable`, 1 otherwise. Of `analyze` and `plot`: 0 when they wrote their
files, whatever the runs' verdicts; 2 when they refuse (a RUN that is not a directory; no
tables, no matplotlib, or no such run to draw). Of `probe`: 0 when every call got a reply, 1
otherwise, 2 when it refuses.

The fixture planner (`--planner fixture`) answers both levels with the design's rules, on a
laptop, with no model. The live planner (`--planner live`) asks models over the OpenAI API:
vLLM servers, one base URL per line of `--endpoints-file`, with the key in `--api-key-file`,
both required; with `--coordinator openrouter`, the coordinator asks OpenRouter instead
(`--coordinator-model`, `--coordinator-key-file`, `--coordinator-provider`, all required: the
providers, comma-separated, are pinned in order, with no fallback). These options are refused
with any other planner and with `--replay`. The keys are read from their files and written
nowhere (`impeccable/live.py`). `probe` sends the models the spec's controlled check (two
observations per level that differ in the evidence) and records every reply in
`DIR/probe.json` (`impeccable/probe.py`).

`--otel DIR` (off by default) writes Flowgentic's OpenTelemetry spans and metrics into DIR and
also sends them over the network: OTLP/HTTP to the collector OpenTelemetry's environment
variables name (`OTEL_EXPORTER_OTLP_ENDPOINT`), else `http://localhost:4318`. Without a
collector the exports are dropped, and the run's end can wait about twice the export timeout.
"""

import argparse
import dataclasses
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# The processes the run starts import the package too: under Dragon, the workers that run the
# task bodies, which inherit this environment. An entry already there stays after this folder.
_kept = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(HERE)]
os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE), *_kept])

from impeccable.config import Config, load  # noqa: E402 - after the application's path
from impeccable.metrics import TASK_ACTIONS  # noqa: E402

# --allocation-file's keys, each null or of this type
ALLOCATION = {"cpus": int, "gpus": int, "gpu_name": str, "node": str, "job_id": str}
# the options a replay takes from the run it replays, which it refuses (F19)
FIXED_BY_REPLAY = ("config", "planner", "seed", "targets")


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not at least 1")
    return value


def _seconds(text: str) -> float:
    value = float(text)
    if not (value > 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError(f"{text} is not a number of seconds above 0")
    return value


def _model_options(p: argparse.ArgumentParser, required: bool = False) -> None:
    p.add_argument(
        "--endpoints-file",
        required=required,
        metavar="FILE",
        help="the model servers: one OpenAI-compatible base URL per line (http://HOST:PORT/v1)"
        + ("" if required else "; with --planner live"),
    )
    p.add_argument(
        "--api-key-file",
        required=required,
        metavar="FILE",
        help="a file with one line, the servers' key"
        + ("" if required else "; with --planner live"),
    )


def parse(argv=None) -> argparse.Namespace:
    from impeccable.run import RUNTIMES

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the config's targets once, or replay a run")
    r.add_argument("--config", help="the run's config (YAML); a replay takes its run's")
    r.add_argument(
        "--planner",
        choices=["fixture", "live"],
        help="who answers the agents: the fixture's rules, or models (default: fixture)",
    )
    r.add_argument(
        "--targets", type=_positive, help="run this many targets (default: the config's)"
    )
    r.add_argument("--seed", type=int, help="the run's seed (default: the config's)")
    r.add_argument(
        "--replay",
        metavar="RUN_DIR",
        help="replay the ended run RUN_DIR: its config, seed and committed decisions",
    )
    r.add_argument(
        "--admit", type=_positive, help="targets admitted at once (default: the config's)"
    )
    r.add_argument(
        "--run-dir",
        help="where the run writes (default: runs/impeccable-<planner or replay>-<time>)",
    )
    r.add_argument("--label", help="the name analysis groups the run by (run.json's label)")
    r.add_argument(
        "--allocation-file",
        metavar="FILE",
        help="a JSON object {cpus, gpus, gpu_name, node, job_id}, null where unknown: "
        "run.json's allocation",
    )
    r.add_argument(
        "--skip-complete",
        action="store_true",
        help="leave a run directory whose run ended as it is (exit 0); set an unfinished one "
        "aside as <dir>.cut-<n> and run afresh",
    )
    r.add_argument(
        "--deadline",
        type=_seconds,
        metavar="SECONDS",
        help="after SECONDS from the start, end the open targets 'deadline' and the run",
    )
    r.add_argument(
        "--runtime",
        choices=RUNTIMES,
        default="concurrent",
        help="where the tasks run: concurrent, threads of this process (the default), or "
        "dragon, the config's workers per node under `dragon` (run.json's runtime)",
    )
    r.add_argument(
        "--delay",
        metavar="TOOL:TARGET:SECONDS",
        help="for testing: TOOL's tasks of TARGET (e.g. esmacs_cg:T0:0.5) sleep SECONDS each; "
        "recorded in run.json, outside the tasks' hashes",
    )
    r.add_argument(
        "--otel",
        metavar="DIR",
        help="also write Flowgentic's OpenTelemetry spans and metrics into DIR, and export them "
        "over the network (OTLP/HTTP to the OTEL_EXPORTER_OTLP_* collector, else "
        "localhost:4318; without one the run's end can wait about 2 x the export timeout); "
        "needs flowgentic[otlp]; off by default",
    )
    _model_options(r)
    r.add_argument(
        "--coordinator",
        choices=["local", "openrouter"],
        help="with --planner live: the coordinator's models, the endpoints' (default: local) "
        "or OpenRouter's",
    )
    r.add_argument("--coordinator-model", metavar="MODEL", help="OpenRouter's model id")
    r.add_argument(
        "--coordinator-key-file", metavar="FILE", help="a file with one line, OpenRouter's key"
    )
    r.add_argument(
        "--coordinator-provider",
        metavar="P1,P2",
        help="OpenRouter's providers, comma-separated, pinned in order with no fallback",
    )
    pr = sub.add_parser("probe", help="the models' controlled check: every reply to DIR/probe.json")
    pr.add_argument("--config", required=True, help="the config: the model and its decoding")
    _model_options(pr, required=True)
    pr.add_argument(
        "--repeats", type=_positive, default=5, help="calls per observation and endpoint (5)"
    )
    pr.add_argument(
        "--out",
        default=".",
        metavar="DIR",
        help="where probe.json goes, created if need be (default: the current directory)",
    )
    v = sub.add_parser(
        "validate", help="judge a run, or a live run and its replay: the verdict as JSON"
    )
    v.add_argument("run", help="the run directory, or the live run of a pair")
    v.add_argument("replay", nargs="?", help="the replay of RUN")
    a = sub.add_parser(
        "analyze", help="tables and the run report from run directories (validated again)"
    )
    a.add_argument("runs", nargs="+", metavar="RUN", help="a run directory: every one attempted")
    a.add_argument(
        "--out",
        required=True,
        metavar="DERIVED",
        help="where runs.csv, decisions.csv, pairs.csv, metrics.csv and report.md go",
    )
    pl = sub.add_parser("plot", help="the timeline and settings figures from analyze's tables")
    pl.add_argument("derived", metavar="DERIVED", help="analyze's output directory")
    pl.add_argument(
        "--live",
        metavar="RUN",
        help="the timeline's live run, by run id or setting (default: the included live run "
        "with the most targets, then the highest admission limit)",
    )
    pl.add_argument(
        "--replay",
        metavar="RUN",
        help="the replay drawn below it (default: its replay at the same admission limit)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    args = parse(argv)
    if args.command == "run":
        return run(args)
    if args.command == "validate":
        return validate(args)
    if args.command == "analyze":
        return analyze(args)
    if args.command == "plot":
        return plot(args)
    if args.command == "probe":
        return probe(args)
    raise AssertionError(f"unknown command {args.command}")


def read_allocation(path) -> dict:
    """``--allocation-file``: a JSON object with exactly ``ALLOCATION``'s keys, each null or of
    its type (a count at least 0); ValueError otherwise, or when the file cannot be read."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"--allocation-file {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise ValueError(f"--allocation-file {path}: not JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) != set(ALLOCATION):
        has = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"--allocation-file {path}: needs the keys {sorted(ALLOCATION)}: {has}")
    for key, kind in ALLOCATION.items():
        value = data[key]
        if value is None:
            continue
        if not isinstance(value, kind) or isinstance(value, bool) or (kind is int and value < 0):
            want = "a count at least 0" if kind is int else "a string"
            raise ValueError(f"--allocation-file {path}: {key} is {value!r}, not null or {want}")
    return {key: data[key] for key in ALLOCATION}


def parse_delay(text: str, cfg: Config) -> dict:
    """``--delay TOOL:TARGET:SECONDS``: a task tool, one of the run's targets, and seconds at
    least 0, as run.json records it (``{"tool", "target", "seconds"}``); ValueError otherwise."""
    parts = text.split(":")
    if len(parts) != 3:
        raise ValueError(f"--delay {text}: give it as TOOL:TARGET:SECONDS")
    tool, target, seconds = parts
    if tool not in TASK_ACTIONS:
        raise ValueError(f"--delay {text}: {tool} is not a task tool ({', '.join(TASK_ACTIONS)})")
    targets = [f"T{t}" for t in range(cfg.targets)]
    if target not in targets:
        raise ValueError(f"--delay {text}: {target} is not a target of the run ({targets})")
    try:
        held = float(seconds)
    except ValueError:
        held = math.nan
    if not (held >= 0 and math.isfinite(held)):
        raise ValueError(f"--delay {text}: {seconds} is not a number of seconds, at least 0")
    return {"tool": tool, "target": target, "seconds": held}


def _mode_and_config(args: argparse.Namespace) -> tuple[str, Config]:
    """The run's mode and config: a replay's is its recorded run's, which fixes the options
    ``FIXED_BY_REPLAY`` (F19); else the config file's, with ``--targets`` and ``--seed``."""
    from impeccable.run import recorded_config

    if args.replay is not None:
        given = [f"--{name}" for name in FIXED_BY_REPLAY if getattr(args, name) is not None]
        if given:
            raise ValueError(
                f"--replay takes the config, planner, seed and targets of the run it replays: "
                f"drop {' '.join(given)}"
            )
        return "replay", recorded_config(args.replay)
    if args.config is None:
        raise ValueError("run needs --config or --replay")
    planner = args.planner or "fixture"
    changes = {"targets": args.targets, "seed": args.seed}
    return planner, dataclasses.replace(
        load(args.config), **{k: v for k, v in changes.items() if v is not None}
    )


def _given(args: argparse.Namespace, names) -> list[str]:
    return [f"--{n.replace('_', '-')}" for n in names if getattr(args, n) is not None]


def _live_setup(args: argparse.Namespace):
    """The live planner's model services (``live.LiveSetup``) from the options and their files,
    or None for another planner or a replay; ValueError for options ``run`` refuses (the
    script's docstring) or a file it cannot use. No message shows a key."""
    from impeccable.live import LiveSetup, read_endpoints, read_key

    services = _given(args, ("endpoints_file", "api_key_file", "coordinator"))
    router = _given(args, ("coordinator_model", "coordinator_key_file", "coordinator_provider"))
    if args.replay is not None:
        if services or router:
            raise ValueError(f"a replay asks no model: drop {' '.join(services + router)}")
        return None
    if (args.planner or "fixture") != "live":
        if services or router:
            raise ValueError(f"{', '.join(services + router)}: only with --planner live")
        return None
    if args.endpoints_file is None or args.api_key_file is None:
        missing = [f for f in ("--endpoints-file", "--api-key-file") if f not in services]
        raise ValueError(
            f"--planner live needs --endpoints-file and --api-key-file: give {' '.join(missing)}"
        )
    endpoints = read_endpoints(args.endpoints_file)
    key = read_key(args.api_key_file, "--api-key-file")
    if args.coordinator != "openrouter":
        if router:
            raise ValueError(f"{', '.join(router)}: only with --coordinator openrouter")
        return LiveSetup(endpoints, key)
    needed = ("--coordinator-model", "--coordinator-key-file", "--coordinator-provider")
    missing = [f for f in needed if f not in router]
    if missing:
        raise ValueError(f"--coordinator openrouter needs {', '.join(missing)}")
    providers = tuple(p.strip() for p in args.coordinator_provider.split(",") if p.strip())
    if not providers:
        raise ValueError(f"--coordinator-provider {args.coordinator_provider!r}: no provider")
    return LiveSetup(
        endpoints,
        key,
        coordinator="openrouter",
        openrouter_model=args.coordinator_model,
        openrouter_key=read_key(args.coordinator_key_file, "--coordinator-key-file"),
        openrouter_provider=providers,
    )


def run(args: argparse.Namespace) -> int:
    """The run's exit code (``run_once``'s); 128 + the signal's number when a signal stopped it
    (130 for SIGINT): its run.json is not marked ended, so ``--skip-complete`` reruns it."""
    from impeccable.run import Interrupted, run_once, skip_complete

    try:
        setup = _live_setup(args)
        mode, cfg = _mode_and_config(args)
        allocation = read_allocation(args.allocation_file) if args.allocation_file else None
        delay = parse_delay(args.delay, cfg) if args.delay else None
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"run: {exc}", file=sys.stderr)
        return 2
    when = time.strftime("%Y%m%dT%H%M%S")
    run_dir = Path(args.run_dir or f"runs/impeccable-{mode}-{when}")
    if args.skip_complete and skip_complete(run_dir):
        print(f"[impeccable] {run_dir}: the run ended already; left as it is", flush=True)
        return 0
    live = {}
    if setup is not None:
        from impeccable.live import describe, makers

        live = {**makers(setup), "describe_models": lambda: describe(setup, cfg)}
    try:
        return run_once(
            cfg,
            mode,
            run_dir,
            replay_of=args.replay,
            admit=args.admit,
            label=args.label,
            otel=args.otel,
            allocation=allocation,
            delay=delay,
            deadline=args.deadline,
            runtime=args.runtime,
            **live,
        )
    except Interrupted as exc:
        print(f"[impeccable] {run_dir}: {exc}; it has not ended", file=sys.stderr, flush=True)
        return exc.exit_code


def probe(args: argparse.Namespace) -> int:
    """The probe's exit code: 0 when every call got a reply, 1 otherwise; 2, before anything
    is sent or created, for a config or a file it cannot use."""
    from impeccable.live import read_endpoints, read_key

    try:
        cfg = load(args.config)
        endpoints = read_endpoints(args.endpoints_file)
        key = read_key(args.api_key_file, "--api-key-file")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"probe: {exc}", file=sys.stderr)
        return 2
    from impeccable.probe import run_probe

    return run_probe(cfg, endpoints, key, args.repeats, args.out)


def validate(args: argparse.Namespace) -> int:
    """Print the verdict on a run, or on a live run and its replay, as one JSON object; 0 when
    it passes."""
    from impeccable.run import PASSING
    from impeccable.validate import validate_pair, validate_run

    if args.replay is None:
        verdict = validate_run(args.run)
    else:
        verdict = validate_pair(args.run, args.replay)
    print(json.dumps({"outcome": verdict.outcome, "reasons": verdict.reasons}), flush=True)
    return 0 if verdict.outcome in PASSING else 1


def analyze(args: argparse.Namespace) -> int:
    """Write the tables and the report; 0 once written, whatever the runs' verdicts (the report
    names them); 2 when a RUN is not a directory or DERIVED is a file."""
    from impeccable.analyze import analyze as analyze_runs

    missing = [r for r in args.runs if not Path(r).is_dir()]
    if missing:
        print(f"analyze: not a run directory: {', '.join(missing)}", file=sys.stderr)
        return 2
    if Path(args.out).exists() and not Path(args.out).is_dir():
        print(f"analyze: --out {args.out} is a file", file=sys.stderr)
        return 2
    entries = analyze_runs(args.runs, args.out)
    kept = sum(e.included for e in entries)
    print(f"[impeccable] {args.out}: {len(entries)} runs, {kept} included", flush=True)
    return 0


def plot(args: argparse.Namespace) -> int:
    """Draw the two figures beside the CSVs of their values; 2 when DERIVED lacks analyze's
    tables, matplotlib is missing, or the runs named are not there."""
    from impeccable import plot as figures

    try:
        written = figures.plot(args.derived, live=args.live, replay=args.replay)
    except (OSError, ValueError, ImportError) as exc:
        print(f"plot: {exc}", file=sys.stderr)
        return 2
    print(f"[impeccable] {args.derived}: {', '.join(p.name for p in written)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

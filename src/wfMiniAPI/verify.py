"""Verify a run again, offline, from its files.

    python -m wfMiniAPI.verify <run dir, or its engine's checkpoint dir> [--session <id>]

Reads the run's manifest, written by the run's ``MiniApp.verify()`` beside its checkpoint,
and verifies the run again: the run engine's checkpoint, every part's report, each
component's verifier and each check named by import path (those that are not keep the
verdict recorded in the run). The directory can be the run engine's checkpoint directory or
one above it, such as the run directory a mini-app prints: when it holds no manifest, verify
looks up to three levels below it. When it finds several runs, it names them; pass one of
their directories, or ``--session``.

Prints the report as JSON. The exit status:

- 0: the telemetry is complete and every check passes;
- 3: the telemetry is incomplete (the report's ``reasons`` say why);
- 4: the telemetry is complete, but a check failed;
- 5: no run to verify: no manifest in the directory or below it, none for the session asked,
  several runs and no session, or a directory it cannot read. It prints why on stderr, and
  no report;
- 2: the arguments are wrong.

0, 3 and 4 are the report's ``exit_hint``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .telemetry.run import NoRunFound, find_run, jsonable, verify_run

NO_RUN = 5  # the exit status when there is no run to verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m wfMiniAPI.verify",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "directory", help="the run directory, or the checkpoint directory of the run's engine"
    )
    parser.add_argument(
        "--session", help="the run engine's session id, when there are several runs"
    )
    args = parser.parse_args(argv)
    try:
        where, manifest = find_run(args.directory, session=args.session)
    except NoRunFound as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return NO_RUN
    if where.resolve() != Path(args.directory).resolve():
        print(f"{parser.prog}: verifying the run in {where}", file=sys.stderr)
    report = verify_run(where, session=manifest["session_id"])
    print(json.dumps(jsonable(report.to_dict()), indent=1))
    return report.exit_hint


if __name__ == "__main__":
    sys.exit(main())

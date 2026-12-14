"""Run native screening against an externally deployed Dragon service directory.

This entrypoint does not deploy simulation workers, inference, or environments.
Other screening options are forwarded to the shared screening launcher.
"""

import argparse
import importlib
import json
import sys
from functools import partial
from pathlib import Path

SHARED = Path(__file__).resolve().parents[1] / "agentic-screening"
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))
shared = importlib.import_module("miniapp_screening")
variant = importlib.import_module("screening_native")
NativeScreening, NativeServices = variant.NativeScreening, variant.NativeServices


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--native-services",
        type=Path,
        required=True,
        help="JSON object with directory: serialized Dragon directory descriptor",
    )
    p.add_argument(
        "--remote",
        type=Path,
        required=True,
        help="AUTONMI remote config using screening_native.tools:registry",
    )
    ns, rest = p.parse_known_args(argv)
    try:
        services = NativeServices(**json.loads(ns.native_services.read_text()))
        remote = json.loads(ns.remote.read_text())
    except (OSError, ValueError, TypeError) as exc:
        p.error(str(exc))
    if not isinstance(remote, dict):
        p.error("Remote configuration must be a JSON object")
    if remote.get("engine") not in ("dragon", "dragon-batch"):
        p.error("Native screening requires a Dragon agent backend")
    if remote.get("native_tools") != "screening_native.tools:registry":
        p.error("Set remote.native_tools to screening_native.tools:registry")
    context = remote.get("native_tool_context", {})
    if not isinstance(context, dict) or context.get("directory") != services.directory:
        p.error("Remote tool context and native-services must name the same directory")
    return shared.main(
        [*rest, "--remote", str(ns.remote)],
        definition_factory=partial(NativeScreening, services=services),
    )


if __name__ == "__main__":
    raise SystemExit(main())

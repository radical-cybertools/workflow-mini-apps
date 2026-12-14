"""Run native screening inside one existing allocation-wide Dragon runtime.

By default own shared storage and node-local simulation pools. Alternatively,
consume --native-services and --remote from an external service supervisor.
Environment preparation and launching Dragon remain the batch script's job.
"""

import argparse
import importlib
import json
import sys
import time
from functools import partial
from pathlib import Path

SHARED = Path(__file__).resolve().parents[1] / "agentic-screening"
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))
shared = importlib.import_module("miniapp_screening")
variant = importlib.import_module("screening_native")
NativeScreening, NativeServices = variant.NativeScreening, variant.NativeServices


def remote_config(
    services,
    nodes,
    model,
    *,
    engine="dragon-batch",
    gpus=8,
    populations_per_node=4,
    agents_per_node=512,
):
    """Describe agents/inference in the same runtime as the managed simulation services."""
    return {
        "engine": engine,
        "native_tools": "screening_native.tools:registry",
        "native_tool_context": {"directory": services.directory},
        "node_local_inference": True,
        "pipelines": [
            {
                "name": f"model-{i}",
                "model": {
                    "model_name": str(model),
                    "max_tokens": 4096,
                    "max_model_len": 32768,
                    "gpu_memory_utilization": 0.9,
                },
                "hardware": {"num_nodes": 1, "num_gpus": gpus, "node_offset": i},
                "chat_template_kwargs": {"reasoning_strength": "low"},
            }
            for i in range(nodes)
        ],
        "pipeline": [f"model-{i}" for i in range(nodes) for _ in range(populations_per_node)],
        "batch": {
            "num_nodes": nodes,
            "workers_per_node": 8,
            "io_bound_slots_per_node": agents_per_node + 64,
        },
        "turn_timeout_s": 900,
    }


def invoke_shared(rest, remote_file, services):
    return shared.main(
        [*rest, "--remote", str(remote_file)],
        definition_factory=partial(NativeScreening, services=services),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--native-services", type=Path, help="External mode: JSON directory descriptor")
    p.add_argument("--remote", type=Path, help="External mode: native AUTONMI remote configuration")
    p.add_argument(
        "--model", type=Path, help="Managed mode: Muse Glimmer snapshot visible on every node"
    )
    p.add_argument("--engine", choices=["dragon-batch", "dragon"], default="dragon-batch")
    p.add_argument("--agents-per-node", type=int, default=512)
    p.add_argument("--sim-workers-per-node", type=int, default=96)
    p.add_argument("--populations-per-node", type=int, default=4)
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--run-dir", type=Path)
    ns, rest = p.parse_known_args(argv)
    if ns.native_services is not None:
        if ns.remote is None or ns.model is not None:
            p.error("External services require --remote and cannot combine with --model")
        try:
            services = NativeServices(**json.loads(ns.native_services.read_text()))
            remote = json.loads(ns.remote.read_text())
        except (OSError, ValueError, TypeError) as exc:
            p.error(str(exc))
        if not isinstance(remote, dict) or remote.get("engine") not in ("dragon", "dragon-batch"):
            p.error("Native screening requires a Dragon agent backend")
        if remote.get("native_tools") != "screening_native.tools:registry":
            p.error("Set remote.native_tools to screening_native.tools:registry")
        context = remote.get("native_tool_context", {})
        if not isinstance(context, dict) or context.get("directory") != services.directory:
            p.error("Remote tool context and native-services must name the same directory")
        if ns.run_dir is not None:
            rest += ["--run-dir", str(ns.run_dir)]
        return invoke_shared(rest, ns.remote, services)
    if ns.remote is not None or ns.model is None:
        p.error("Managed mode requires --model; --remote requires --native-services")
    if (
        min(ns.agents_per_node, ns.sim_workers_per_node, ns.populations_per_node, ns.gpus_per_node)
        < 1
    ):
        p.error("Agent, worker, population and GPU counts must be positive")
    if ns.sim_workers_per_node % ns.populations_per_node:
        p.error("Simulation workers/node must divide evenly across populations/node")
    for value in rest:
        if value.split("=", 1)[0] in ("--agents", "--populations", "--workers", "--runtime"):
            p.error(f"{value} is controlled in managed mode; use the per-node options")
    # Reject invalid shared workload flags before allocating service processes.
    checked = shared.parse(rest)
    if checked.think_budget or checked.plan_calls:
        p.error("Native screening does not support thinking-gain or notebook tools")
    out = ns.run_dir or Path("runs") / time.strftime("native-screening-%Y%m%dT%H%M%S")
    if out.exists() and any(out.iterdir()):
        p.error("Managed mode requires a new or empty run directory")
    from screening_native.services import managed_services

    with managed_services(ns.agents_per_node, ns.sim_workers_per_node) as (services, hosts):
        out.mkdir(parents=True, exist_ok=True)
        remote = remote_config(
            services,
            len(hosts),
            ns.model,
            engine=ns.engine,
            gpus=ns.gpus_per_node,
            populations_per_node=ns.populations_per_node,
            agents_per_node=ns.agents_per_node,
        )
        remote_file = out / "native-remote.json"
        remote_file.write_text(json.dumps(remote, indent=2) + "\n")
        remote_file.chmod(0o600)
        service_file = out / "native-services.json"
        service_file.write_text(json.dumps({"directory": services.directory}) + "\n")
        service_file.chmod(0o600)
        args = [
            *rest,
            "--agents",
            str(ns.agents_per_node * len(hosts)),
            "--populations",
            str(ns.populations_per_node * len(hosts)),
            "--workers",
            str(ns.sim_workers_per_node // ns.populations_per_node),
            "--run-dir",
            str(out),
        ]
        return invoke_shared(args, remote_file, services)


if __name__ == "__main__":
    raise SystemExit(main())

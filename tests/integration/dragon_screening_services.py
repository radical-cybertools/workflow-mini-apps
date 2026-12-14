"""Run inside Dragon to check managed simulation services across real allocation nodes.

Usage: python -m dragon python dragon_screening_services.py REPORT.json
Needs both screening example directories on PYTHONPATH. No model or GPU is used.
"""

import json
import os
import sys
import traceback
from pathlib import Path


def run():
    from dragon.data.ddict import DDict
    from dragon.native.queue import Queue
    from screening.benchmark import Benchmark
    from screening_native.services import managed_services
    from screening_native.tools import native_store

    results = []
    with managed_services(agents_per_node=1, workers_per_node=1) as (services, hosts):
        directory = DDict.attach(services.directory)
        store_spec = directory["native_store_spec"]
        store = native_store(store_spec)
        try:
            for i, host in enumerate(hosts):
                reply = Queue()
                try:
                    key = f"smoke/{i}"
                    kwargs = {
                        "store_spec": store_spec,
                        "key": key,
                        "index": 0,
                        "temperature": 900.0,
                        "doping": 0.1,
                        "bench": Benchmark(agents=1, sim_median_s=0.001, sim_burn=False),
                    }
                    directory["queue/" + host].put((kwargs, reply))
                    result = reply.get(timeout=60)
                    assert "error" not in result, result
                    assert result["host"].split(".")[0] == host.split(".")[0], result
                    assert len(store.get_tensor(key)) > 2
                    results.append({"host": host, "key": key, "tensor_read": True})
                finally:
                    reply.destroy()
        finally:
            directory.detach()
    return {"hosts": hosts, "simulations": results, "services_closed": True}


if __name__ == "__main__":
    try:
        report, code = run(), 0
    except BaseException:  # noqa: BLE001 -- retain native runtime failures in the report
        report, code = {"error": traceback.format_exc()}, 1
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

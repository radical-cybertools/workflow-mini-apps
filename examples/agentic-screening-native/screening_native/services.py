"""Compose application storage with AUTONMI-owned native simulation services."""

import math
from contextlib import ExitStack, contextmanager

from autonmi.native_tasks import native_task_hosts, native_task_pools

from .application import NativeServices


def _dictionary_factory():
    from dragon.data.ddict import DDict

    return DDict


@contextmanager
def managed_services(agents_per_node, workers_per_node=96):
    """Own screening storage; let AUTONMI/RHAPSODY own simulation queues and workers.

    Call inside an existing Dragon runtime. Queue/pool cleanup completes before the
    application's dictionary is destroyed, including when workflow startup fails.
    """
    if agents_per_node < 1 or workers_per_node < 1:
        raise ValueError("Agent and worker counts must be positive")
    hosts = native_task_hosts()
    if not hosts:
        raise ValueError("The Dragon runtime has no nodes")
    size = len(hosts) * max(1, math.ceil(agents_per_node / 8192)) * 1024**3
    with ExitStack() as stack:
        directory = _dictionary_factory()(1, len(hosts), size)
        stack.callback(directory.destroy)
        directory["native_store_spec"] = "dragon-native:" + directory.serialize()
        pools = stack.enter_context(
            native_task_pools("screening_native.tools:run_native_simulation", workers_per_node)
        )
        if tuple(pools.hosts) != tuple(hosts):
            raise ValueError("Native task pool hosts changed during startup")
        for host, queue in pools.queues.items():
            directory["queue/" + host] = queue
        yield NativeServices(directory=directory.serialize()), list(hosts)

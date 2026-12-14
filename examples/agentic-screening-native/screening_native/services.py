"""Own application services inside an existing Dragon runtime; never launch a runtime."""

import math
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

from .application import NativeServices


def _dragon():
    from dragon.data.ddict import DDict
    from dragon.infrastructure.policy import Policy
    from dragon.native.machine import Node, System
    from dragon.native.process import ProcessTemplate
    from dragon.native.process_group import ProcessGroup
    from dragon.native.queue import Queue

    from .tools import simulation_worker

    return SimpleNamespace(
        DDict=DDict,
        Policy=Policy,
        Node=Node,
        System=System,
        ProcessTemplate=ProcessTemplate,
        ProcessGroup=ProcessGroup,
        Queue=Queue,
        worker=simulation_worker,
    )


@contextmanager
def managed_services(agents_per_node, workers_per_node=96, *, _backend=None):
    """Create shared storage and host-local simulation pools, then release them in reverse order.

    Call only inside an existing Dragon runtime. One ProcessGroup spans the nodes,
    with workers_per_node processes placed on each. On workflow failure, close
    the pool forcibly; on success, first allow a bounded graceful shutdown.
    Environment staging, Slurm and inference deployment are not handled here.
    """
    if agents_per_node < 1 or workers_per_node < 1:
        raise ValueError("Agent and worker counts must be positive")
    d = _backend or _dragon()
    hosts = [d.Node(uid).hostname for uid in d.System().nodes]
    if not hosts:
        raise ValueError("The Dragon runtime has no nodes")
    size = len(hosts) * max(1, math.ceil(agents_per_node / 8192)) * 1024**3
    with ExitStack() as stack:
        directory = d.DDict(1, len(hosts), size)
        stack.callback(directory.destroy)
        directory["native_store_spec"] = "dragon-native:" + directory.serialize()
        queues = []
        for host in hosts:
            policy = d.Policy(placement=d.Policy.Placement.HOST_NAME, host_name=host)
            queue = d.Queue(policy=policy)
            stack.callback(queue.destroy)
            queues.append((queue, policy))
            directory["queue/" + host] = queue
        pool = d.ProcessGroup()
        successful = False
        started = False

        def shutdown():
            try:
                if successful and started:
                    for queue, _ in queues:
                        for _ in range(workers_per_node):
                            queue.put("STOP", timeout=5)
                    try:
                        pool.join(timeout=30)
                    except TimeoutError:
                        pool.stop(patience=5)
            finally:
                pool.close(patience=5)

        stack.callback(shutdown)
        for queue, policy in queues:
            pool.add_process(
                nproc=workers_per_node,
                template=d.ProcessTemplate(target=d.worker, args=(queue,), policy=policy),
            )
        pool.init()
        pool.start()
        started = True
        yield NativeServices(directory=directory.serialize()), hosts
        successful = True

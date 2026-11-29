"""The simulation, as a function RHAPSODY's pool workers run.

    run_simulation(store_spec, key, index, temperature, doping, bench)

It spins a CPU (or sleeps, with `bench.sim_burn` off) for the duration drawn from the candidate and
the parameters, or runs wfMiniAPI's compute kernel `bench.sim_kernel` for that duration. Then it
writes the result tensor to the store under `key` with `put_tensor`, and returns only the key with
its timestamps. Each worker opens its store once (`open_store`): a client
per task would attach to the dictionary each time, and every attach leaks Dragon channels.

A worker waits at most `PUT_WAIT_S` for its put, which runs on a thread of the worker's own: a put
that waits longer, as for a store manager on a slow node, ends there, and the result carries the
tensor itself (`"tensor"`), which the agent's `analyze` takes instead of reading the store. So a
slow manager holds the puts for its keys, not the population's workers.

The duration is the simulation's cost, not a deadline: it runs at least that long, and a kernel
call that ends after it overruns it. The result gives both: `seconds`, asked, and
`seconds_taken`. A run that failed on an overrun would depend on the machine's speed; its checks
report the overruns instead (`Screening.verify`).
"""

from __future__ import annotations

import concurrent.futures
import logging
import socket
import threading
import time

from autonmi.store import open_store

from . import physics
from .benchmark import Benchmark

PUT_WAIT_S = 1.0
"""How long a worker waits for its result's put before it hands the result over in the task's value."""

log = logging.getLogger(__name__)
_writer: concurrent.futures.ThreadPoolExecutor | None = None
_writer_lock = threading.Lock()


def _writes() -> concurrent.futures.ThreadPoolExecutor:
    """This worker's thread for its puts, one at a time, made on the first put."""
    global _writer
    with _writer_lock:
        if _writer is None:
            _writer = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="screening-put")
        return _writer


def _failed(key: str, fut: concurrent.futures.Future) -> None:
    if not fut.cancelled() and fut.exception() is not None:
        log.warning("the late put of %r failed: %r", key, fut.exception())


def put_result(store, key: str, tensor, wait_s: float = PUT_WAIT_S) -> bool:
    """Put `tensor` under `key` on the worker's put thread; whether it is in within `wait_s`. A put
    still going on then ends on that thread, and the caller hands the tensor over itself."""
    fut = _writes().submit(store.put_tensor, key, tensor)
    try:
        fut.result(timeout=wait_s)
    except concurrent.futures.TimeoutError:
        fut.add_done_callback(lambda f: _failed(key, f))
        return False
    return True


def _spin(seconds: float) -> int:
    """Keep one CPU busy for `seconds` of wall time."""
    deadline = time.perf_counter() + seconds
    x = 0
    while time.perf_counter() < deadline:
        for _ in range(2000):
            x += 1
    return x


def _kernel(seconds: float, bench: Benchmark) -> int:
    """Run wfMiniAPI's compute kernel `bench.sim_kernel` (size `bench.sim_kernel_size`, on
    `bench.sim_kernel_device`) until `seconds` of wall time have passed, at least once; return
    the calls."""
    from wfMiniAPI.kernels import run_kernel  # here: off by default, and it loads the backends

    deadline = time.perf_counter() + seconds
    calls = 0
    while calls == 0 or time.perf_counter() < deadline:
        run_kernel(bench.sim_kernel, device=bench.sim_kernel_device, size=bench.sim_kernel_size)
        calls += 1
    return calls


def run_simulation(
    store_spec: str, key: str, index: int, temperature: float, doping: float, bench: Benchmark
) -> dict:
    t_start = time.time()
    c = physics.candidate(index, bench)
    seconds = physics.sim_seconds(c, temperature, doping, bench)
    t = time.perf_counter()
    if bench.sim_kernel:
        kernel_calls = _kernel(seconds, bench)
    elif bench.sim_burn:
        _spin(seconds)
    elif seconds > 0:
        time.sleep(seconds)
    taken = time.perf_counter() - t
    t_compute_end = time.time()
    import numpy as np

    tensor = np.asarray(
        physics.spectrum(c, temperature, doping, bench.sim_out_elems), dtype=np.float64
    )
    store = open_store(store_spec)
    t = time.perf_counter()
    stored = put_result(store, key, tensor)
    put_s = time.perf_counter() - t
    out = {
        "key": key,
        "seconds": seconds,
        "seconds_taken": taken,
        "host": socket.gethostname(),
        "t_start": t_start,
        "t_compute_end": t_compute_end,
        "t_end": time.time(),
        "put_s": put_s,
    }
    if not stored:
        out["tensor"] = tensor.tolist()  # the put goes on: the agent takes the result from here
    if bench.sim_kernel:
        out["kernel_calls"] = kernel_calls
    return out

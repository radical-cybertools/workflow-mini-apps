"""The simulation, as a function RHAPSODY's pool workers run.

    run_simulation(store_spec, key, index, temperature, doping, bench)

It spins a CPU (or sleeps, with `bench.sim_burn` off) for the duration drawn from the candidate and
the parameters, or runs wfMiniAPI's compute kernel `bench.sim_kernel` for that duration. Then it
writes the result tensor to the store under `key` with `put_tensor`, and returns only the key with
its timestamps. Each worker opens its store once (`open_store`): a client
per task would attach to the dictionary each time, and every attach leaks Dragon channels.

A worker waits at most `PUT_WAIT_S` for its put, when the store has async calls (Flowgentic's
`RadexStore`, whose calls wait only for the manager of their key): a put that waits longer, as for
a manager on a slow node, goes on on the worker's own thread, the result says `"pending": true`,
and the agent's `analyze` waits for the key instead of the worker. Without async calls, the worker
waits for its put.

The duration is the simulation's cost, not a deadline: it runs at least that long, and a kernel
call that ends after it overruns it. The result gives both: `seconds`, asked, and
`seconds_taken`. A run that failed on an overrun would depend on the machine's speed; its checks
report the overruns instead (`Screening.verify`).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import socket
import threading
import time

from autonmi.store import open_store

from . import physics
from .benchmark import Benchmark

PUT_WAIT_S = 2.0
"""How long a worker waits for its result's put before it hands the wait to the agent."""

log = logging.getLogger(__name__)
_puts: asyncio.AbstractEventLoop | None = None
_puts_lock = threading.Lock()


def _put_loop() -> asyncio.AbstractEventLoop:
    """This worker's event loop for its puts, on a thread of its own, made on the first put."""
    global _puts
    with _puts_lock:
        if _puts is None:
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="screening-puts", daemon=True).start()
            _puts = loop
        return _puts


def _failed(key: str, fut: concurrent.futures.Future) -> None:
    if not fut.cancelled() and fut.exception() is not None:
        log.warning(
            "the result's put of %r failed after the worker went on: %r", key, fut.exception()
        )


def put_result(store, key: str, tensor, wait_s: float = PUT_WAIT_S) -> bool:
    """Put `tensor` under `key`; whether it is in. With the store's async calls, wait at most
    `wait_s`: a put still going on then ends on the worker's thread."""
    aput = getattr(store, "aput_tensor", None)
    if aput is None:
        store.put_tensor(key, tensor)
        return True
    fut = asyncio.run_coroutine_threadsafe(aput(key, tensor), _put_loop())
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
        out["pending"] = True  # still going in: the agent's analyze waits for it
    if bench.sim_kernel:
        out["kernel_calls"] = kernel_calls
    return out

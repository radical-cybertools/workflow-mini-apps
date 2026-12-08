"""The reference-data MCP server: one tool, ``compound_info``, over Streamable HTTP, and how a
run reaches it through Flowgentic's tool service.

    python -m impeccable.mcp_server --config RUN_DIR/config.yaml --port 21234 [--parent PID]

``compound_info(compound, seed)`` answers ``compound_info_value``: seeded properties of a
compound of the target whose workload seed is ``seed``, after ``cfg.mcp_latency_ms``, as a
database or a web API would take. The properties never give the compound's true binding free
energy: ``mw`` (Da) and ``logp`` are drawn apart from it, and ``similar_range`` (kcal/mol), the
binding free energies of similar known compounds, is a prior whose centre lies off the true value
by at least a third of its half-width. Every draw is SplitMix64 on (seed, compound, a code of
its own, 0), as ``chem``'s are, so the same question gets the same answer on every machine.

A run's ``ReferenceServer`` starts one server process on a free port of 127.0.0.1, with this
package's directory first on its ``PYTHONPATH`` and its output in the run's ``mcp-server.log``;
runs Flowgentic's tool service (``flowgentic.tools.service.serve``) over it with a
``SupervisedMcpPool``, in the run's own process and event loop, on ``queue.Queue``s; and gives
the agents' runtime a started ``ToolServiceClient``. Every run, whatever its planner, launches
the process as it starts, and waits for the service before its warm-up (``driver.warmup``), so
that no lookup pays its start-up (about a second) after ``RunStarted``. The start has one
budget, ``STARTUP_S``, from the wait for the port to the service's pool connected; a launch or
start that fails is the start's error, which every later call meets: nothing is launched
twice. The model calls the tool with ``compound`` alone; the run's check
(``agents.ReferenceCheck``) adds the target's seed. Stateless HTTP with JSON responses, as the
screening mini-app's reference server.

The server exits when the process that launched it dies (``--parent``, checked every
``PARENT_CHECK_S``), however it died: a run killed by SIGKILL leaves no server behind on the
node. It stays in the run's process group, which a ``timeout`` around the run signals."""

import argparse
import asyncio
import contextlib
import logging
import math
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import chem
from .config import load
from .rng import mix, normal12

log = logging.getLogger(__name__)

# Codes of the reference draws, apart from chem.Stage's (1-5) and its true value's (0)
_MW, _LOGP, _PRIOR = 101, 102, 103
MW_MEAN, MW_SPREAD, MW_RANGE = 380.0, 60.0, (150.0, 650.0)  # Da
LOGP_MEAN, LOGP_SPREAD, LOGP_RANGE = 2.5, 1.0, (-1.0, 6.0)
HALF_WIDTH = 1.5  # kcal/mol: similar_range's half-width
PRIOR_SIGMA = 0.5  # kcal/mol: how far beyond its least offset the range's centre lies, typically
STARTUP_S = 60.0  # one budget: the server to listen and the tool service to connect to it
CALL_TIMEOUT_S = 30.0  # the tool service's limit on one call; its client waits 30 s more
STOP_S = 5.0  # how long the stop waits for the tool service, then for the server process
PARENT_CHECK_S = 1.0  # how often the server checks that its parent lives


def _draw(seed: int, cid: str, code: int) -> float:
    return normal12(mix(seed, chem.compound_index(cid), code, 0))


def _clip(x: float, bounds: tuple[float, float]) -> float:
    return min(max(x, bounds[0]), bounds[1])


def compound_info_value(cid: str, seed: int, cfg) -> dict:
    """The reference data on compound ``cid`` of the target with workload seed ``seed``:
    ``{"compound", "mw", "logp", "similar_range": [low, high]}``, rounded (0.1 Da, 0.01,
    0.01 kcal/mol). ``similar_range`` is centred on the true binding free energy plus an offset
    of at least ``HALF_WIDTH / 3``, its sign and the rest drawn (``PRIOR_SIGMA``): it usually
    holds the true value, never centres on it, and gives none of the funnel's estimates.
    ValueError for an id that is not a compound of the library."""
    try:
        index = chem.compound_index(cid)
    except (TypeError, ValueError, IndexError):
        raise ValueError(f"{cid!r} is not a compound id; ids look like c000123") from None
    if chem.compound_id(index) != cid or not 0 <= index < cfg.library_size:
        raise ValueError(f"{cid!r} is not a compound of the library")
    z = _draw(seed, cid, _PRIOR)
    offset = math.copysign(HALF_WIDTH / 3 + PRIOR_SIGMA * abs(z), z)
    centre = chem.true_dg(seed, cid, cfg) + offset
    return {
        "compound": cid,
        "mw": round(_clip(MW_MEAN + MW_SPREAD * _draw(seed, cid, _MW), MW_RANGE), 1),
        "logp": round(_clip(LOGP_MEAN + LOGP_SPREAD * _draw(seed, cid, _LOGP), LOGP_RANGE), 2),
        "similar_range": [round(centre - HALF_WIDTH, 2), round(centre + HALF_WIDTH, 2)],
    }


def make_server(cfg):
    """The MCP server of ``cfg``'s reference data (the ``mcp`` package, from Flowgentic's
    ``agents`` extra)."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("impeccable-reference-data", log_level="WARNING")

    @server.tool()
    async def compound_info(compound: str, seed: int) -> dict:
        """Reference data on one compound: molecular weight, logP, and the binding free energies
        of similar known compounds."""
        await asyncio.sleep(cfg.mcp_latency_ms / 1000)
        return compound_info_value(compound, seed, cfg)

    return server


# ---- a run's reference service


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env() -> dict:
    """This process's environment, with this package's directory first on ``PYTHONPATH``."""
    here = str(Path(__file__).resolve().parents[1])
    path = os.pathsep.join(filter(None, [here, os.environ.get("PYTHONPATH")]))
    return {**os.environ, "PYTHONPATH": path}


class ReferenceServer:
    """One run's reference data (``config_path``: the run's config; the server's output goes
    to ``log_path``). ``launch`` starts the server's process; ``client`` waits until it listens,
    runs the tool service over it and returns the started ``ToolServiceClient``, ``up`` from
    then on; ``stop`` ends all three and never raises."""

    def __init__(self, config_path, log_path):
        self.config_path, self.log_path = Path(config_path), Path(log_path)
        self.port: int | None = None
        self.proc: subprocess.Popen | None = None
        self.launched: tuple[float, float] | None = None  # the launch: wall and monotonic time
        self._launch_error: Exception | None = None
        self._client = None
        self._starting: asyncio.Future | None = None
        self._requests: queue.Queue = queue.Queue()
        self._replies: list[queue.Queue] = [queue.Queue()]
        self._serve: asyncio.Task | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def up(self) -> bool:
        """The server's process runs and the tool service's client is started."""
        return self._client is not None and self.proc is not None and self.proc.poll() is None

    def launch(self) -> None:
        """Start the server's process on a free port, once, and note when (``launched``); it
        comes up while the run goes on, and exits if this process dies (``--parent``). A launch
        that failed is not tried again: each later one raises its error."""
        if self.proc is not None:
            return
        if self._launch_error is not None:
            raise self._launch_error
        try:
            self.port = _free_port()
            argv = [sys.executable, "-m", f"{__package__}.mcp_server"]
            argv += ["--config", str(self.config_path), "--port", str(self.port)]
            argv += ["--parent", str(os.getpid())]
            launched = (time.time(), time.monotonic())
            with open(self.log_path, "w") as out:
                self.proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=_env())
        except Exception as exc:
            self._launch_error = exc
            raise
        self.launched = launched

    async def client(self):
        """The started tool service client. The first call starts it (``_start``: the launch,
        if need be, then the service, within ``STARTUP_S``); every call shares that start, its
        client or its error, a failed launch's included. A caller cancelled while it waits
        leaves the start going."""
        if self._starting is None:
            self._starting = asyncio.ensure_future(self._start(STARTUP_S))
        return await asyncio.shield(self._starting)

    async def _start(self, timeout: float):
        """The started tool service client, once the server (launched here if need be) listens
        and the service's pool is connected to it, all within ``timeout`` seconds, one budget;
        the launch's error, RuntimeError, or the pool's ``McpUnavailable``, if not."""
        from flowgentic.tools.mcp import SupervisedMcpPool
        from flowgentic.tools.service import ToolServiceClient, serve

        until = time.monotonic() + timeout
        self.launch()
        await self._listening(until, timeout)
        pool = SupervisedMcpPool(self.url, clients=2, per_client=16, call_timeout=CALL_TIMEOUT_S)
        ready = asyncio.get_running_loop().create_future()

        def on_ready(_state) -> None:
            if not ready.done():
                ready.set_result(None)

        self._serve = asyncio.create_task(
            serve(
                self._requests,
                self._replies,
                pool,
                call_timeout=CALL_TIMEOUT_S,
                connect_timeout=max(0.0, until - time.monotonic()),  # what is left of it
                on_ready=on_ready,
            )
        )
        await asyncio.wait({ready, self._serve}, return_when=asyncio.FIRST_COMPLETED)
        if not ready.done():
            self._serve.result()  # its error
            raise RuntimeError("the tool service ended before it served")
        self._client = ToolServiceClient(
            self._requests, self._replies[0], index=0, call_timeout=CALL_TIMEOUT_S
        )
        self._client.start()
        return self._client

    async def _listening(self, until: float, timeout: float) -> None:
        """Wait until the server listens, by ``until`` (``time.monotonic()``); ``timeout``: the
        start's budget, for the message."""
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"the reference MCP server exited with {self.proc.returncode}; "
                    f"see {self.log_path}"
                )
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", self.port)
            except OSError:
                if time.monotonic() > until:
                    raise RuntimeError(
                        f"the reference MCP server did not listen within {timeout:g} s; "
                        f"see {self.log_path}"
                    ) from None
                await asyncio.sleep(0.05)
                continue
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
            return

    async def stop(self) -> None:
        """Stop a start still going, the tool service (a ``None`` on its requests), its client
        and the server process; whatever fails is left to the next step, and nothing
        raises."""
        try:
            if self._starting is not None:
                if not self._starting.done():
                    self._starting.cancel()
                    await asyncio.wait({self._starting})
                if not self._starting.cancelled():
                    self._starting.exception()  # retrieved: the callers had it
            if self._serve is not None and not self._serve.done():
                self._requests.put(None)
                done, _ = await asyncio.wait({self._serve}, timeout=STOP_S)
                if not done:
                    self._serve.cancel()
                    await asyncio.wait({self._serve})
            if self._serve is not None and not self._serve.cancelled():
                self._serve.exception()  # retrieved: an error of the service is not news here
            if self._client is not None:
                self._client.stop()
        except Exception as exc:  # the run's records are written: the stop goes on
            log.warning("the reference tool service did not stop cleanly: %r", exc)
        finally:
            if self.proc is not None:
                await asyncio.to_thread(self._end_process)

    def _end_process(self) -> None:
        if self.proc.poll() is not None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(STOP_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def _exit_with_parent(parent: int) -> None:
    """Exit this process (``os._exit``) once its parent is no longer ``parent``: that process
    died, however, and this one was handed to another. Checked every ``PARENT_CHECK_S``, on a
    daemon thread."""

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(PARENT_CHECK_S)
        print(f"the process that launched this server ({parent}) is gone: exiting", flush=True)
        os._exit(0)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", required=True, help="the run's config (YAML)")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument(
        "--parent", type=int, help="exit when this process is gone (default: the parent now)"
    )
    a = p.parse_args(argv)
    _exit_with_parent(a.parent if a.parent is not None else os.getppid())
    import uvicorn

    server = make_server(load(a.config))
    app = server.streamable_http_app(stateless_http=True, json_response=True, host=a.host)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", timeout_keep_alive=600)


if __name__ == "__main__":
    main()

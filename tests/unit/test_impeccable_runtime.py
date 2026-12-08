"""The agentic-impeccable runtimes: the backend each one builds (``run.make_backend``), and that
Dragon is needed only to build the Dragon backend, not to import the run or parse its options."""

import asyncio
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.config import load  # noqa: E402

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
SMALL = load(SMALL_PATH)


class FakeDragon:
    """Stands for RHAPSODY's ``DragonNativeExecutionBackend``: built, then awaited to start."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __await__(self):
        async def started():
            return self

        return started().__await__()


def test_the_dragon_runtime_builds_rhapsodys_native_dragon_backend(monkeypatch):
    """``dragon`` builds ``DragonNativeExecutionBackend`` with the config's workers per node,
    looked up in ``rhapsody.backends`` when the backend is made, not when the run is imported."""
    import rhapsody.backends
    from impeccable import run

    assert run.RUNTIMES == ("concurrent", "dragon")
    assert not hasattr(run, "DragonNativeExecutionBackend")
    monkeypatch.setattr(rhapsody.backends, "DragonNativeExecutionBackend", FakeDragon)
    backend = asyncio.run(run.make_backend("dragon", SMALL))
    assert isinstance(backend, FakeDragon)
    assert backend.kwargs == {"workers_per_node": SMALL.workers}


def test_the_concurrent_runtime_builds_a_pool_of_the_configs_workers():
    from impeccable import run
    from rhapsody.backends import ConcurrentExecutionBackend

    async def built():
        backend = await run.make_backend("concurrent", SMALL)
        try:
            return type(backend), backend.executor._max_workers
        finally:
            await backend.shutdown()

    assert asyncio.run(built()) == (ConcurrentExecutionBackend, SMALL.workers)


def test_dragon_is_not_needed_to_import_the_run_or_to_choose_it(tmp_path):
    """In a fresh interpreter where Dragon cannot be imported, the script and the run import,
    ``run --runtime dragon`` parses, and only building the backend fails, with RHAPSODY's error."""
    code = f"""
import asyncio
import sys

sys.modules["dragon"] = None  # an import of Dragon fails
sys.path.insert(0, {str(EXAMPLE)!r})
import miniapp_impeccable
from impeccable import run
from impeccable.config import load

args = miniapp_impeccable.parse(["run", "--config", {SMALL_PATH!r}, "--runtime", "dragon"])
print(args.runtime)
try:
    asyncio.run(run.make_backend("dragon", load({SMALL_PATH!r})))
except RuntimeError as exc:
    print("not built:", exc)
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=tmp_path
    )
    assert out.returncode == 0, out.stderr
    runtime, built = out.stdout.splitlines()
    assert runtime == "dragon"
    assert built.startswith("not built:") and "dragon" in built


def test_run_json_records_dragons_version(monkeypatch):
    """run.json's versions name Dragon's release (``dragonhpc``), None where it is not installed,
    as for the other packages: a Dragon run records the Dragon it ran on."""
    import importlib.metadata as md

    from impeccable import run

    real = md.version

    def version(dist):
        if dist == "dragonhpc":
            return "0.15.0"
        return real(dist)

    monkeypatch.setattr(md, "version", version)
    assert run._versions()["dragon"] == "0.15.0"

    def missing(dist):
        if dist == "dragonhpc":
            raise md.PackageNotFoundError(dist)
        return real(dist)

    monkeypatch.setattr(md, "version", missing)
    assert run._versions()["dragon"] is None

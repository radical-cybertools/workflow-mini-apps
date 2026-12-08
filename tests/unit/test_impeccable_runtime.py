"""The agentic-impeccable runtimes: the backend each one builds (``run.make_backend``), and that
Dragon is needed only to build the Dragon backend, not to import the run or parse its options."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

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
    monkeypatch.setattr(
        rhapsody.backends, "DragonNativeExecutionBackend", FakeDragon, raising=False
    )
    backend = asyncio.run(run.make_backend("dragon", SMALL))
    assert isinstance(backend, FakeDragon)
    assert backend.kwargs == {"workers_per_node": SMALL.workers}


def test_the_concurrent_runtime_builds_a_pool_of_the_configs_workers():
    """The pool's size is read where RHAPSODY 0.8's ``ConcurrentExecutionBackend`` keeps its
    executor (``executor``), a ``ThreadPoolExecutor`` (``_max_workers``); the test skips on a
    RHAPSODY that keeps it elsewhere."""
    from impeccable import run
    from rhapsody.backends import ConcurrentExecutionBackend

    async def built():
        backend = await run.make_backend("concurrent", SMALL)
        try:
            executor = getattr(backend, "executor", None)
            return type(backend), getattr(executor, "_max_workers", None)
        finally:
            await backend.shutdown()

    kind, workers = asyncio.run(built())
    assert kind is ConcurrentExecutionBackend
    if workers is None:
        pytest.skip("this RHAPSODY keeps its pool elsewhere than RHAPSODY 0.8's `executor`")
    assert workers == SMALL.workers


@pytest.mark.parametrize("before", [None, "elsewhere"])
def test_the_script_puts_its_folder_on_its_childrens_pythonpath(tmp_path, before):
    """A Dragon worker is a fresh interpreter that inherits the run's environment, and imports
    ``impeccable`` to run a task body. Loading the script puts the example's folder first on
    ``PYTHONPATH`` (an entry already there stays after it), so such a process, started anywhere,
    imports the package without the launcher setting anything."""
    existing = str(tmp_path / before) if before else None
    code = f"""
import os
import runpy
import subprocess
import sys

runpy.run_path({str(EXAMPLE / "miniapp_impeccable.py")!r}, run_name="loaded")
print(os.environ["PYTHONPATH"])
child = [sys.executable, "-c", "import impeccable; print(impeccable.__file__)"]
out = subprocess.run(child, env=os.environ, capture_output=True, text=True, timeout=60)
print(out.stdout.strip() or out.stderr.strip().splitlines()[-1])
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if existing:
        env["PYTHONPATH"] = existing
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    pythonpath, imported = out.stdout.splitlines()
    assert pythonpath.split(os.pathsep) == [str(EXAMPLE), *([existing] if existing else [])]
    assert Path(imported) == EXAMPLE / "impeccable" / "__init__.py", imported


def test_dragon_is_not_needed_to_import_the_run_or_to_choose_it(tmp_path):
    """In a fresh interpreter where Dragon cannot be imported, the script and the run import,
    ``run --runtime dragon`` parses, and only building the backend fails, with RHAPSODY's error:
    a ``RuntimeError`` naming Dragon in RHAPSODY 0.8; an ``ImportError`` of the class in a
    RHAPSODY without it."""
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
except (RuntimeError, ImportError) as exc:
    print("not built:", exc)
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=tmp_path
    )
    assert out.returncode == 0, out.stderr
    runtime, built = out.stdout.splitlines()
    assert runtime == "dragon"
    assert built.startswith("not built:") and "dragon" in built.lower()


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

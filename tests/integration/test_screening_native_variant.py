"""Selection and isolation checks for the native application variant."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "examples/agentic-screening"
VARIANT = ROOT / "examples/agentic-screening-native"


@pytest.fixture
def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(SHARED))
    monkeypatch.syspath_prepend(str(VARIANT))
    return importlib.import_module("miniapp_screening_native")


def test_entrypoint_explicitly_selects_definition_without_global_replacement(
    entry, tmp_path, monkeypatch
):
    from screening.agent import Screening

    services = tmp_path / "services.json"
    services.write_text(json.dumps({"directory": "descriptor"}))
    remote = tmp_path / "remote.json"
    remote.write_text(
        json.dumps(
            {
                "engine": "dragon-batch",
                "native_tools": "screening_native.tools:registry",
                "native_tool_context": {"directory": "descriptor"},
            }
        )
    )
    calls = []

    def run(argv, *, definition_factory):
        from screening.benchmark import Benchmark
        from screening_native import NativeScreening

        obj = definition_factory(Benchmark(agents=1))
        assert isinstance(obj, NativeScreening)
        assert obj.native_services.directory == "descriptor"
        assert obj._directory is None
        calls.append(argv)
        return 0

    monkeypatch.setattr(entry.shared, "main", run)
    assert (
        entry.main(["--native-services", str(services), "--remote", str(remote), "--agents", "8"])
        == 0
    )
    assert calls == [["--agents", "8", "--remote", str(remote)]]
    assert entry.shared.Screening is Screening


def test_entrypoint_refuses_mismatched_service_descriptors(entry, tmp_path):
    services = tmp_path / "services.json"
    remote = tmp_path / "remote.json"
    services.write_text(json.dumps({"directory": "one"}))
    remote.write_text(
        json.dumps(
            {
                "engine": "dragon-batch",
                "native_tools": "screening_native.tools:registry",
                "native_tool_context": {"directory": "two"},
            }
        )
    )
    with pytest.raises(SystemExit):
        entry.main(["--native-services", str(services), "--remote", str(remote)])


def test_native_definitions_own_their_service_descriptors(entry):
    from screening.benchmark import Benchmark
    from screening_native import NativeScreening, NativeServices

    a = NativeScreening(Benchmark(agents=1), services=NativeServices("one"))
    b = NativeScreening(Benchmark(agents=1), services=NativeServices("two"))
    assert a.native_services.directory == "one" and b.native_services.directory == "two"
    assert a.services(Path("/unused")) == ([], [])
    assert a._directory is None and b._directory is None
    with pytest.raises(ValueError):
        NativeServices("")


def test_simulation_uses_explicit_store_without_replacing_module_globals(entry, monkeypatch):
    from autonmi.store import open_store
    from screening import sim
    from screening.benchmark import Benchmark

    def forbidden(spec):
        raise AssertionError("Explicit store should avoid implicit attachment")

    monkeypatch.setattr(sim, "open_store", forbidden)
    store = open_store("memory:variant-explicit-store")
    value = sim.run_simulation(
        "unused",
        "result",
        0,
        900.0,
        0.1,
        Benchmark(agents=1, sim_median_s=0.001, sim_burn=False),
        store=store,
    )
    assert value["key"] == "result"
    assert store.get_tensor("result").shape[0] > 2
    assert sim.open_store is forbidden


def test_shared_definition_factory_is_explicit_and_default_is_original(entry):
    from screening.agent import Screening

    cfg = entry.shared.parse(["--agents", "1"])
    bench = entry.shared.benchmark(cfg)
    assert type(entry.shared.definition(cfg, bench)) is Screening
    seen = []
    sentinel = object()

    def factory(*args, **kwargs):
        seen.append((args, kwargs))
        return sentinel

    cfg.definition_factory = factory
    assert entry.shared.definition(cfg, bench) is sentinel
    assert seen[0][0] == (bench,)
    assert entry.shared.Screening is Screening


def test_native_worker_does_not_replace_shared_simulation_globals(entry, monkeypatch):
    pytest.importorskip("dragon.ai.agent.tools")
    from screening import sim
    from screening_native import tools

    opener = sim.open_store
    captured = []

    def compute(**kwargs):
        captured.append(kwargs)
        return {"key": "result"}

    monkeypatch.setattr(tools, "run_simulation", compute)
    replies = []
    from types import SimpleNamespace

    requests = iter(
        [({"store_spec": "memory:worker-injection"}, SimpleNamespace(put=replies.append)), "STOP"]
    )
    tools.simulation_worker(SimpleNamespace(get=lambda: next(requests)))
    assert captured[0]["store"] is tools.native_store("memory:worker-injection")
    assert replies == [{"key": "result"}]
    assert sim.open_store is opener


def test_variant_definition_import_does_not_require_dragon():
    code = """
import sys,importlib.abc
sys.path[:0]=[sys.argv[1],sys.argv[2]]
class NoDragon(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname == "dragon" or fullname.startswith("dragon."):
            raise ModuleNotFoundError("Dragon unavailable for isolation test")
sys.meta_path.insert(0,NoDragon())
from screening_native import NativeServices
from screening_native.services import managed_services
assert callable(managed_services)
assert NativeServices("descriptor").directory == "descriptor"
assert "screening_native.tools" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(SHARED), str(VARIANT)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr

"""Managed-service ownership without a GPU, Slurm, or real Dragon runtime."""

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "examples/agentic-screening"),
    str(ROOT / "examples/agentic-screening-native"),
]
pytest.importorskip("autonmi.native_tasks")
services = importlib.import_module("screening_native.services")
execution = pytest.importorskip("rhapsody.backends.execution.dragon_tasks")


@contextmanager
def using_backend(agents, workers, fake):
    with (
        patch.object(execution, "_dragon", return_value=fake),
        patch.object(execution, "_resolve", return_value=lambda **kwargs: None),
        patch.object(services, "_dictionary_factory", return_value=fake.DDict),
    ):
        with services.managed_services(agents, workers) as result:
            yield result


def backend(events, *, fail_start=False, join_timeout=False):
    class Dictionary(dict):
        def __init__(self, *args):
            events.append(("dictionary", args))

        def serialize(self):
            return "descriptor"

        def destroy(self):
            events.append("destroy dictionary")

    class Queue:
        def __init__(self, policy):
            self.host = policy.host_name
            events.append(("queue", self.host))

        def put(self, value, timeout):
            events.append(("stop", self.host, value))

        def destroy(self):
            events.append(("destroy queue", self.host))

    class Pool:
        def __init__(self):
            events.append("pool")

        def add_process(self, **kwargs):
            events.append(("workers", kwargs["nproc"], kwargs["template"].policy.host_name))

        def init(self):
            events.append("init")

        def start(self):
            events.append("start")
            if fail_start:
                raise RuntimeError("start failed")

        def join(self, timeout):
            events.append("join")
            if join_timeout:
                raise TimeoutError("join failed")

        def stop(self, patience):
            events.append("force stop")

        def close(self, patience):
            events.append("close pool")

    class Policy:
        Placement = SimpleNamespace(HOST_NAME="hostname")

        def __init__(self, **kwargs):
            self.host_name = kwargs["host_name"]

    return SimpleNamespace(
        DDict=Dictionary,
        Queue=Queue,
        ProcessGroup=Pool,
        Policy=Policy,
        ProcessTemplate=lambda **kw: SimpleNamespace(**kw),
        worker=object(),
        System=lambda: SimpleNamespace(nodes=[0, 1]),
        Node=lambda uid: SimpleNamespace(hostname=f"node-{uid}"),
    )


def test_services_place_workers_and_destroy_in_reverse_order():
    events = []
    with using_backend(512, 2, backend(events)) as (descriptor, hosts):
        assert descriptor.directory == "descriptor" and hosts == ["node-0", "node-1"]
        assert events.count("pool") == 1
        assert ("workers", 2, "node-0") in events and ("workers", 2, "node-1") in events
    assert events.count(("stop", "node-0", "STOP")) == 2
    assert (
        events.index("close pool")
        < events.index(("destroy queue", "node-1"))
        < events.index("destroy dictionary")
    )


@pytest.mark.parametrize("startup_failure", [False, True])
def test_failure_closes_pool_before_storage(startup_failure):
    events = []
    with pytest.raises(RuntimeError):
        with using_backend(512, 2, backend(events, fail_start=startup_failure)):
            raise RuntimeError("workflow failed")
    assert "close pool" in events and "destroy dictionary" in events
    assert not any(isinstance(e, tuple) and e[0] == "stop" for e in events)


def test_graceful_timeout_forces_pool_shutdown():
    events = []
    with using_backend(512, 1, backend(events, join_timeout=True)):
        pass
    assert (
        events.index("force stop") < events.index("close pool") < events.index("destroy dictionary")
    )


def test_entrypoint_owns_services_and_preserves_original_application(tmp_path, monkeypatch):
    entry = importlib.import_module("miniapp_screening_native")
    events = []
    fake = backend(events)
    monkeypatch.setattr(execution, "_dragon", lambda: fake)
    monkeypatch.setattr(execution, "_resolve", lambda task: lambda **kwargs: None)
    monkeypatch.setattr(services, "_dictionary_factory", lambda: fake.DDict)
    original = entry.shared.Screening

    def run(argv, *, definition_factory):
        assert "close pool" not in events
        assert argv[argv.index("--agents") + 1] == "1024"
        assert argv[argv.index("--populations") + 1] == "8"
        import json

        cfg = json.loads(Path(argv[argv.index("--remote") + 1]).read_text())
        assert cfg["native_tool_context"] == {"directory": "descriptor"}
        assert cfg["batch"]["num_nodes"] == 2
        assert [p["hardware"]["node_offset"] for p in cfg["pipelines"]] == [0, 1]
        return 0

    monkeypatch.setattr(entry.shared, "main", run)
    assert (
        entry.main(
            [
                "--model",
                "/models/muse",
                "--sim-workers-per-node",
                "4",
                "--run-dir",
                str(tmp_path / "run"),
            ]
        )
        == 0
    )
    assert "close pool" in events and events[-1] == "destroy dictionary"
    assert entry.shared.Screening is original

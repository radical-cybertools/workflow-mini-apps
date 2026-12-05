"""The agentic screening example (``examples/agentic-screening/``): a mini-app of many AsyncFlow
engines, one per population of agents, whose agents run on the AUTONMI framework.

The framework is installed separately, so the tests that run the example skip without it. The
benchmark's own test and the tests of the pinned commit below run everywhere, and so does the
contract check (``tests/equivalence/contract_check.py``), which reads the example's source.
"""

import asyncio
import importlib.util
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-screening"
SCRIPT = EXAMPLE / "miniapp_screening.py"


def _installed(*modules: str) -> bool:
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except ModuleNotFoundError:
        return False


needs_framework = pytest.mark.skipif(
    not _installed("autonmi.campaign", "flowgentic.telemetry"),
    reason="needs the AUTONMI framework (installed separately)",
)


def run(tmp_path, *args: str) -> tuple[int, dict]:
    """The example in a process of its own, as a user runs it: 30 agents in two populations."""
    run_dir = tmp_path / "run"
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--agents", "30", "--populations", "2", "--workers", "4",
            "--sim-median", "0.01", "--no-burn", "--stagger-interval", "0.01",
            "--run-dir", str(run_dir), *args,
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=tmp_path,
    )  # fmt: skip
    summary = run_dir / "summary.json"
    assert summary.exists(), proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc.returncode, json.loads(summary.read_text())


def test_the_benchmark_verifies_reports_at_each_best_and_refuses_one_far_from_it(monkeypatch):
    """The benchmark is seeded: every candidate's best is known, so a run verifies itself."""
    monkeypatch.syspath_prepend(str(EXAMPLE))  # the pure part: no framework needed
    from screening import physics
    from screening.benchmark import Benchmark
    from screening.verify import verify

    bench = Benchmark(agents=20)
    reports, rows = {}, []
    for i in range(bench.agents):
        c = physics.candidate(i, bench)
        t, d = physics.optimum(c)
        reports[c.cid] = {"temperature": t, "doping": d, "score": physics.score(c, t, d)}
        rows.append({"cid": c.cid, "sims": [(t, d, f"res/{c.cid}/0")], "finished": True})
    assert verify(bench, reports, rows)["verified"] == 20
    far = physics.candidate(3, bench)
    reports[far.cid] = {"temperature": 300.0, "doping": 0.0, "score": 0.0}
    result = verify(bench, reports, rows)
    assert result["verified"] == 19 and result["reasons"] == {"report below tolerance": 1}


def test_a_benchmark_lists_every_invalid_value_at_once(monkeypatch):
    """The checks are independent: one error names each value refused, not only the first."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening.benchmark import Benchmark

    with pytest.raises(ValueError) as refused:
        Benchmark(max_sims=0, lookup_calls=-1, think_policy="greedy", sim_kernel="no_such")
    message = str(refused.value)
    for part in ("max_sims", "lookup_calls", "-1", "'greedy'", "'no_such'"):
        assert part in message, message
    assert message.count(";") == 3  # four values refused


def test_a_simulation_kernel_must_be_a_sized_compute_kernel_of_wfminiapi(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening.benchmark import SIM_KERNELS, Benchmark

    assert Benchmark().sim_kernel == ""  # off by default
    assert {"matMulSimple2D", "axpy"} <= set(SIM_KERNELS)
    from wfMiniAPI.kernels import kernel_params

    assert all(list(kernel_params(k)) == ["device", "size"] for k in SIM_KERNELS)
    Benchmark(sim_kernel="matMulSimple2D", sim_kernel_size=64)
    for bad in (
        {"sim_kernel": "fft"},  # a compute kernel, but not sized by one number
        {"sim_kernel": "axpy", "sim_kernel_size": 0},
        {"sim_kernel": "axpy", "sim_kernel_device": "tpu"},
    ):
        with pytest.raises(ValueError, match="sim_kernel"):
            Benchmark(**bad)


@needs_framework
def test_a_simulation_runs_its_kernel_for_its_drawn_duration_and_writes_the_same_result(
    monkeypatch,
):
    """With a kernel, a simulation runs wfMiniAPI's kernel until its drawn duration has passed,
    in place of spinning; its result is the same. Without one, it never calls a kernel."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from autonmi.store import forget_store, open_store
    from screening.benchmark import Benchmark
    from screening.sim import run_simulation

    import wfMiniAPI.kernels as kernels

    calls = []
    real = kernels.run_kernel
    monkeypatch.setattr(
        kernels, "run_kernel", lambda name, **kw: calls.append((name, kw)) or real(name, **kw)
    )
    knobs = {"sim_distribution": "fixed", "sim_median_s": 0.05, "sim_burn": False}
    try:
        plain = run_simulation("memory:k0", "res/a", 0, 600.0, 0.1, Benchmark(**knobs))
        assert calls == [] and "kernel_calls" not in plain
        heavy = Benchmark(**knobs, sim_kernel="matMulSimple2D", sim_kernel_size=32)
        out = run_simulation("memory:k1", "res/a", 0, 600.0, 0.1, heavy)
        assert out["kernel_calls"] == len(calls) >= 1
        assert {(n, kw["device"], kw["size"]) for n, kw in calls} == {("matMulSimple2D", "cpu", 32)}
        assert out["t_compute_end"] - out["t_start"] >= out["seconds"] == plain["seconds"]
        a, b = (
            open_store("memory:k0").get_tensor("res/a"),
            open_store("memory:k1").get_tensor("res/a"),
        )
        assert list(a) == list(b)
    finally:
        forget_store("memory:k0")
        forget_store("memory:k1")


@needs_framework
def test_a_simulation_records_the_seconds_it_asked_and_the_seconds_it_took(monkeypatch):
    """A simulation's seconds are its cost, not a deadline: it runs at least that long, and its
    result says how long it took. A kernel call longer than the seconds overruns them."""
    import time

    monkeypatch.syspath_prepend(str(EXAMPLE))
    from autonmi.store import forget_store
    from screening.benchmark import Benchmark
    from screening.sim import run_simulation

    import wfMiniAPI.kernels as kernels

    monkeypatch.setattr(kernels, "run_kernel", lambda name, **kw: time.sleep(0.3))
    knobs = {"sim_distribution": "fixed", "sim_median_s": 0.05, "sim_burn": False}
    try:
        plain = run_simulation("memory:s0", "res/a", 0, 600.0, 0.1, Benchmark(**knobs))
        slow = Benchmark(**knobs, sim_kernel="axpy")
        over = run_simulation("memory:s1", "res/a", 0, 600.0, 0.1, slow)
    finally:
        forget_store("memory:s0")
        forget_store("memory:s1")
    assert 0.3 > plain["seconds_taken"] >= plain["seconds"] > 0
    assert over["seconds"] == plain["seconds"] and over["seconds_taken"] >= 0.3
    assert over["kernel_calls"] == 1


@needs_framework
def test_the_run_reports_the_simulations_that_overran_and_does_not_fail_on_them(monkeypatch):
    """Overrunning is not a failure: the results would depend on the machine's speed. The run's
    checks count the simulations that overran their seconds and give the largest overrun; a
    simulation that ended before its seconds had not done its work, and fails the check."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from autonmi.store import forget_store, open_store
    from screening.agent import Screening
    from screening.benchmark import Benchmark

    def row(cid, *seconds):
        sims = [(600.0, 0.1, f"res/{cid}/{i}") for i in range(len(seconds))]
        return {"cid": cid, "agent_id": cid, "sims": sims, "finished": True, "analyses": 1,
                "store_misses": 0, "sim_seconds": [list(s) for s in seconds]}  # fmt: skip

    app = Screening(Benchmark(agents=3))
    store = open_store("memory:overruns")
    try:
        rows = [
            row("mat-000000", (1.0, 1.0004), (2.0, 2.5)),
            row("mat-000001", (1.0, 1.003)),
            row("mat-000002", (3.0, 3.25), (0.5, 0.5)),
        ]
        (check,) = [c for c in app.verify(rows, store) if c.name == "simulations_ran_their_seconds"]
        early = [row("mat-000000", (1.0, 0.5))]
        (failed,) = [c for c in app.verify(early, store) if c.name == check.name]
    finally:
        forget_store("memory:overruns")
    assert check.ok
    assert check.detail == {
        "simulations": 5, "overran": 2, "largest_overrun_s": 0.5, "slack_s": 0.01, "ended_early": 0,
    }  # fmt: skip
    assert not failed.ok and failed.detail["ended_early"] == 1


@needs_framework
def test_the_example_runs_with_a_kernel_in_each_simulation(tmp_path):
    rc, summary = run(tmp_path, "--sim-kernel", "axpy", "--sim-kernel-size", "1000")
    assert rc == 0 and summary["ok"], summary.get("checks")
    rows = [
        json.loads(line)
        for f in (tmp_path / "run" / "app").glob("agents-p*.jsonl")
        for line in f.read_text().splitlines()
    ]
    assert len(rows) == 30 and all(r["kernel_calls"] >= r["simulations"] >= 1 for r in rows)
    m = script()
    b = m.benchmark(m.parse(["--sim-kernel", "matMulSimple2D", "--sim-kernel-size", "128",
                             "--sim-kernel-device", "cpu"]))  # fmt: skip
    assert (b.sim_kernel, b.sim_kernel_size, b.sim_kernel_device) == ("matMulSimple2D", 128, "cpu")


@needs_framework
def test_the_example_verifies_and_verifies_again_offline(tmp_path):
    rc, summary = run(tmp_path, "--lookup-calls", "0")
    assert rc == 0, summary["checks"]
    assert summary["agents"] == 30 and summary["populations"] == 2
    assert summary["exit_hint"] == 0 and all(c["ok"] for c in summary["checks"])
    (seconds,) = [c for c in summary["checks"] if c["name"] == "simulations_ran_their_seconds"]
    assert seconds["detail"]["simulations"] == summary["simulations"] > 0
    (report,) = (tmp_path / "run" / "launcher").glob("*.wfminiapi.report.json")
    report = json.loads(report.read_text())
    assert sorted(report["parts"]) == ["p000", "p001"]
    assert set(report["components"]) == {"flowgentic", "application"}
    for where in (tmp_path / "run", tmp_path / "run" / "launcher"):  # what the run prints, or its
        again = subprocess.run(  # engine's checkpoint directory
            [sys.executable, "-m", "wfMiniAPI.verify", str(where)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]
    pin = json.loads((tmp_path / "run" / "autonmi.json").read_text())
    assert set(pin) == {"commit", "dirty", "from", "version", "pin", "pin_version", "matches_pin"}
    assert pin["pin"] == pinned_module().AUTONMI_COMMIT
    assert pin["pin_version"] == pinned_module().AUTONMI_VERSION


# --- a model behind OpenAI's API, as a model job serves it ------------------------------------


class _Http(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256  # the populations open many connections at once


class StubServer:
    """The example's stub model behind OpenAI's chat API, answering what the mini-app asks a vLLM
    server: `GET /health`, `POST /v1/chat/completions` with the bearer key, and `GET /metrics`,
    whose counters count what it served."""

    def __init__(self, bench, key: str) -> None:
        from screening.stub import ScreeningStub

        self.stub, self.key = ScreeningStub(bench), key
        self.calls = self.prompt_tokens = self.generation_tokens = 0
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                return None

            def reply(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self.reply(200, b"")
                elif self.path == "/metrics":
                    self.reply(200, server.metrics().encode(), "text/plain")
                else:
                    self.reply(404, b"{}")

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self.reply(404, b"{}")
                elif self.headers.get("Authorization") != f"Bearer {server.key}":
                    self.reply(401, b'{"error": {"message": "bad key"}}')
                else:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    self.reply(200, json.dumps(server.complete(body)).encode())

        self.http = _Http(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    def complete(self, body: dict) -> dict:
        extra = {k: body[k] for k in ("thinking_token_budget",) if k in body}
        with self.lock:  # one call at a time: the stub keeps no per-call state, this keeps counts
            reply = asyncio.run(
                self.stub.complete(body["messages"], body.get("tools"), extra_body=extra)
            )
            self.calls += 1
            self.prompt_tokens += reply.usage.prompt_tokens
            self.generation_tokens += reply.usage.completion_tokens
        calls = [
            {"id": c.id, "type": "function",
             "function": {"name": c.name, "arguments": json.dumps(c.args)}}
            for c in reply.tool_calls
        ]  # fmt: skip
        usage = reply.usage
        return {
            "id": f"chatcmpl-{self.calls}",
            "object": "chat.completion",
            "model": body.get("model"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": reply.content or None,
                        "tool_calls": calls or None,
                    },
                    "finish_reason": reply.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            },
        }

    def metrics(self) -> str:
        with self.lock:
            counts = {
                "prompt_tokens_total": self.prompt_tokens,
                "generation_tokens_total": self.generation_tokens,
                "request_success_total": self.calls,
                "prefix_cache_queries_total": self.prompt_tokens,
                "prefix_cache_hits_total": 0,
                "num_preemptions_total": 0,
                "num_requests_running": 0,
                "num_requests_waiting": 0,
                "kv_cache_usage_perc": 0,
            }
        return "".join(f'vllm:{k}{{model_name="stub"}} {float(v)}\n' for k, v in counts.items())

    def __enter__(self) -> "StubServer":
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.http.shutdown()
        self.http.server_close()


@needs_framework
def test_the_example_runs_against_a_model_job_s_servers(tmp_path, monkeypatch):
    """`--model openai`: the mini-app waits for the servers in the endpoints file, sends every call
    there with the key, and samples the servers' counters (`vllm/vllm.json`)."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    m = script()
    flags = ["--agents", "30", "--sim-median", "0.01", "--no-burn"]
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    with StubServer(m.benchmark(m.parse(flags)), key="secret") as server:
        (fleet / "endpoints").write_text(server.url + "\n")
        (fleet / "api-key").write_text("secret\n")
        rc, summary = run(
            tmp_path, "--model", "openai", "--endpoints-file", str(fleet / "endpoints"),
            "--api-key-file", str(fleet / "api-key"), "--model-wait", "60",
            "--vllm-interval", "0.5",
        )  # fmt: skip
    assert rc == 0, summary["checks"]
    assert all(c["ok"] for c in summary["checks"]) and summary["agents"] == 30
    assert server.calls == summary["model_calls"] > 0
    sampled = json.loads((tmp_path / "run" / "vllm" / "vllm.json").read_text())
    assert server.url in json.dumps(sampled)  # the sampler got the fleet's endpoints


# --- the AUTONMI commit: no framework needed ------------------------------------------------


def pinned_module():
    """`screening/pin.py`, which imports nothing of the framework."""
    spec = importlib.util.spec_from_file_location("screening_pin", EXAMPLE / "screening" / "pin.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_readme_installs_the_release_and_the_commit_the_example_pins():
    pin = pinned_module()
    pinned, version = pin.AUTONMI_COMMIT, pin.AUTONMI_VERSION
    assert re.fullmatch(r"[0-9a-f]{40}", pinned) and re.fullmatch(r"\d+\.\d+\.\d+", version)
    readme = (EXAMPLE / "README.md").read_text()
    assert f"autonmi-py=={version}" in readme  # from PyPI
    assert set(re.findall(r"\b[0-9a-f]{40}\b", readme)) == {pinned}
    assert f"git -C autonmi checkout {pinned}" in readme  # a clone, at the release's commit
    assert set(re.findall(r"autonmi-py==([\w.]+)", readme)) == {version}
    for other in (REPO / "docs" / "examples.md", EXAMPLE / "jobs" / "README.md"):
        text = other.read_text()  # one place to change them, besides the README
        assert not re.findall(r"\b[0-9a-f]{40}\b", text), other
        assert not re.findall(r"autonmi-py==", text), other


def git(cwd, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
         "-C", str(cwd), *args],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip


def test_the_commit_of_a_clone_and_its_changes_under_the_package_only(tmp_path):
    pin = pinned_module()
    package = tmp_path / "clone" / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (tmp_path / "clone" / "CHANGELOG.md").write_text("")
    git(tmp_path / "clone", "init", "-q")
    git(tmp_path / "clone", "add", "-A")
    git(tmp_path / "clone", "commit", "-q", "-m", "one")
    head = git(tmp_path / "clone", "rev-parse", "HEAD")
    assert pin.commit_of(package) == {"commit": head, "dirty": False, "from": "git"}
    (tmp_path / "clone" / "CHANGELOG.md").write_text("changed, but not the package")
    assert pin.commit_of(package)["dirty"] is False
    (package / "__init__.py").write_text("x = 1\n")
    assert pin.commit_of(package)["dirty"] is True


def test_the_commit_of_a_copy_made_without_git(tmp_path):
    pin = pinned_module()
    package = tmp_path / "copy" / "src" / "pkg"
    package.mkdir(parents=True)
    mark = tmp_path / "copy" / ".git-commit"
    assert pin.commit_of(package) == {"commit": None, "dirty": None, "from": None}
    mark.write_text("CDDA559FCD78\nsomething else\n")  # its first word, in any case
    got = pin.commit_of(package)
    assert got == {"commit": "cdda559fcd78", "dirty": None, "from": ".git-commit"}
    for broken in (b"\xff\xfe\x00\x81", b"not a commit\n", b""):  # never stops the run
        mark.write_bytes(broken)
        assert pin.commit_of(package)["commit"] is None


def test_the_commit_of_a_package_installed_from_git(tmp_path, monkeypatch):
    pin = pinned_module()
    site = tmp_path / "site"
    (site / "pkgx").mkdir(parents=True)
    (site / "pkgx" / "__init__.py").write_text("")
    info = site / "pkgx-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: pkgx\nVersion: 0.1\n")
    (info / "top_level.txt").write_text("pkgx\n")
    monkeypatch.syspath_prepend(str(site))
    record = info / "direct_url.json"
    record.write_text(json.dumps({"url": "x", "vcs_info": {"vcs": "git", "commit_id": "A" * 40}}))
    got = pin.commit_of(site / "pkgx", "pkgx")
    assert got == {"commit": "a" * 40, "dirty": None, "from": "direct_url.json"}
    for broken in ("{not json", "[1, 2]", '{"vcs_info": null}'):  # never stops the run
        record.write_text(broken)
        assert pin.commit_of(site / "pkgx", "pkgx")["commit"] is None


def test_a_run_warns_when_autonmi_is_not_at_the_pinned_commit(capsys):
    pin = pinned_module()
    pinned = pin.AUTONMI_COMMIT
    for same in (pinned, pinned[:7]):  # a copy's `.git-commit` may hold the short commit
        got = pin.check({"commit": same, "dirty": False, "from": "git"})
        assert got["matches_pin"] and got["pin"] == pinned and capsys.readouterr().err == ""
    assert pin.check({"commit": pinned, "dirty": None, "from": ".git-commit"})["matches_pin"]
    for commit, dirty, said in (
        (pinned, True, f"at the pinned {pinned[:12]}, but with changed files"),
        ("0" * 40, False, f"at 000000000000, not at the pinned {pinned[:12]}"),
        (None, None, "at an unknown commit"),
        (pinned[:6], None, f"at {pinned[:6]}, not at"),  # too short to name a commit
    ):
        got = pin.check({"commit": commit, "dirty": dirty, "from": None}, where="/x/autonmi")
        assert not got["matches_pin"]
        err = capsys.readouterr().err
        assert said in err and "(/x/autonmi)" in err and "screening/pin.py" in err


def a_wheel(site: Path, name: str, version: str, direct_url: dict | None = None) -> Path:
    """`name`'s package, as an installer leaves it in `site`: from a package index, or, with
    `direct_url`, from a URL, a directory or a clone."""
    (site / name).mkdir(parents=True)
    (site / name / "__init__.py").write_text("")
    info = site / f"{name}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "top_level.txt").write_text(f"{name}\n")
    if direct_url is not None:
        (info / "direct_url.json").write_text(json.dumps(direct_url))
    return site / name


def test_a_release_from_a_package_index_is_known_by_its_version(tmp_path, monkeypatch):
    pin = pinned_module()
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    package = a_wheel(tmp_path / "site", "pkgy", "0.1.1")
    got = pin.installed(package, "pkgy")
    assert got == {"commit": None, "dirty": None, "from": "index", "version": "0.1.1"}
    copy = tmp_path / "elsewhere" / "pkgy"  # another copy of it, not the installed files
    copy.mkdir(parents=True)
    assert pin.installed(copy, "pkgy") == {
        "commit": None, "dirty": None, "from": None, "version": None,
    }  # fmt: skip


def test_a_package_installed_from_a_directory_is_not_a_release(tmp_path, monkeypatch):
    pin = pinned_module()
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    package = a_wheel(tmp_path / "site", "pkgz", "0.1.1", {"url": "file:///x", "dir_info": {}})
    assert pin.installed(package, "pkgz") == {
        "commit": None, "dirty": None, "from": None, "version": "0.1.1",
    }  # fmt: skip
    got = pin.check(pin.installed(package, "pkgz"), pin="1" * 40, version="0.1.1")
    assert not got["matches_pin"]  # its files could be any commit's


def test_the_pinned_release_from_a_package_index_matches_without_a_warning(capsys):
    pin = pinned_module()
    version = pin.AUTONMI_VERSION
    release = {"commit": None, "dirty": None, "from": "index", "version": version}
    got = pin.check(release)
    assert got["matches_pin"] and capsys.readouterr().err == ""
    assert got["pin"] == pin.AUTONMI_COMMIT and got["pin_version"] == version
    got = pin.check({**release, "version": "0.0.9"}, where="/x/autonmi")
    assert not got["matches_pin"]
    err = capsys.readouterr().err
    assert f"release 0.0.9, not the pinned {version}" in err and "(/x/autonmi)" in err
    # a clone says its version too, but only its commit can match
    got = pin.check({"commit": "0" * 40, "dirty": False, "from": "git", "version": version})
    assert not got["matches_pin"] and "at 000000000000" in capsys.readouterr().err


@needs_framework
def test_lookups_go_through_the_example_s_own_mcp_servers(tmp_path):
    """Its reference-data MCP servers run as `python -m screening.mcp_server`, from the example."""
    rc, summary = run(tmp_path)
    assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
    services = tmp_path / "run" / "services"
    assert len(list(services.glob("mcp-server-*.log"))) == 4
    done = sorted(services.glob("toolservice-?.json"))
    assert sum(json.loads(p.read_text())["received"] for p in done) == 30  # one lookup per agent


# --- the knobs and the recipes -------------------------------------------------------------

# The README's recipes, as their knobs; each test runs one small (`run`: 12 agents in two
# populations, short simulations that sleep). The stub thinks fast here (--stub-decode-rate).
RECIPES = {
    "cpu-heavy": (),
    "gpu-heavy": ("--plan-calls", "2", "--tool-result-tokens", "2000"),
    "model-traffic-heavy": ("--plan-calls", "4", "--lookup-calls", "3"),
    "reasoning-trade-off": (
        "--think-budget", "256", "--think-gain", "1", "--sim-cost-sigma", "0.5",
        "--think-policy", "proportional", "--stub-decode-rate", "100000",
    ),
    "no-gpus": (
        "--model", "stub", "--stub-latency", "0.001", "--stub-replicas", "2",
        "--stub-kv-tokens", "100000", "--stub-decode-rate", "30", "--stub-think-median", "320",
    ),
}  # fmt: skip


def script():
    """The example's script as a module, for its command line."""
    spec = importlib.util.spec_from_file_location("miniapp_screening", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_framework
def test_each_workload_flag_reaches_the_benchmark():
    m = script()
    cfg = m.parse(
        [
            "--agents", "7", "--seed", "3", "--max-sims", "5", "--sims-per-agent", "2",
            "--lookup-calls", "3", "--sim-distribution", "uniform", "--sim-median", "2.5",
            "--sim-sigma", "0.7", "--sim-range", "1", "4", "--sim-out-elems", "64", "--no-burn",
            "--mcp-latency-ms", "1", "2", "--no-suspend", "--sim-cost-sigma", "0.4",
            "--think-policy", "proportional", "--think-budget-max", "4096", "--think-gain-on",
            "asked", "--plan-calls", "2", "--tool-result-tokens", "500", "--report-receipt",
        ]
    )  # fmt: skip
    b = m.benchmark(cfg)
    assert (b.agents, b.seed, b.max_sims, b.sims_per_agent, b.lookup_calls) == (7, 3, 5, 2, 3)
    assert (b.sim_distribution, b.sim_median_s, b.sim_sigma) == ("uniform", 2.5, 0.7)
    assert b.sim_range_s == (1.0, 4.0) and b.sim_out_elems == 64 and b.sim_burn is False
    assert b.mcp_latency_ms == (1.0, 2.0) and b.suspend_fraction == 0.0
    assert b.sim_cost_sigma == 0.4 and (b.think_policy, b.think_budget_max) == (
        "proportional",
        4096,
    )
    assert b.think_gain_on == "asked" and (b.plan_calls, b.tool_result_tokens) == (2, 500)
    assert b.report_receipt is True
    assert m.benchmark(m.parse([])) == m.Benchmark()  # every default is the knob's


@needs_framework
def test_the_system_flags_reach_the_campaign_and_their_short_names_work():
    m = script()
    cfg = m.parse(
        [
            "--cap", "32", "--cap-tokens", "1000", "--reply-reserve", "16", "--start-batch", "5",
            "--start-interval", "0.2", "--stub-replicas", "3", "--stub-kv-tokens", "50",
            "--managers", "2", "--manager-gib", "1.5", "--mcp-clients", "4",
            "--mcp-per-client", "8",
        ]
    )  # fmt: skip
    assert (cfg.cap_requests, cfg.cap_tokens, cfg.reply_reserve) == (32, 1000, 16)
    assert (cfg.stagger_batch, cfg.stagger_interval) == (5, 0.2)
    assert (cfg.stub_replicas, cfg.stub_kv_tokens) == (3, 50)
    assert (cfg.managers, cfg.manager_gib, cfg.mcp_clients, cfg.mcp_per_client) == (2, 1.5, 4, 8)


@needs_framework
def test_cache_first_admission_is_not_in_this_example_yet_and_says_so():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--admission", "cache"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 2, proc.stderr[-1000:]
    assert "cache-first admission is not in this example yet" in proc.stderr


@pytest.mark.parametrize("recipe", sorted(RECIPES))
@needs_framework
def test_each_recipe_runs_with_the_stub(tmp_path, recipe):
    rc, summary = run(tmp_path, "--agents", "12", *RECIPES[recipe])
    assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
    assert summary["agents"] == 12 and all(c["ok"] for c in summary["checks"])


# --- the reasoning knob ---------------------------------------------------------------


def agent(monkeypatch, tmp_path, **knobs):
    """One population's agent of the example, built as the framework builds it."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from autonmi.agent import PopulationContext
    from flowgentic.store import MemoryStore
    from screening.agent import Screening
    from screening.benchmark import Benchmark

    bench = Benchmark(agents=4, **knobs)
    ids = [f"mat-{i:06d}" for i in range(bench.agents)]
    pop = PopulationContext(0, ids, MemoryStore(), "memory:t", tmp_path, bench)
    return Screening(bench).build(pop), bench


def after_lookup(cid: str) -> list[dict]:
    """A conversation at a decision point: the task, then a reference lookup and its result."""
    call = {"id": "c0", "type": "function", "function": {"name": "lookup_reference"}}
    call["function"]["arguments"] = json.dumps({"material": cid})
    data = {"synthesis_temperature_k": 900.0, "dopant_fraction": 0.1}
    return [
        {"role": "user", "content": f"Candidate material: {cid}."},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c0", "content": json.dumps(data)},
    ]


@needs_framework
def test_a_decision_call_carries_the_agent_s_thinking_budget(monkeypatch, tmp_path):
    a, bench = agent(monkeypatch, tmp_path, think_budget=256)
    kwargs = a.model_kwargs("mat-000001", after_lookup("mat-000001"))
    assert kwargs["extra_body"]["thinking_token_budget"] == 256
    assert kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert kwargs["max_tokens"] == 512 + 256 and kwargs["reserve"] == 256
    simulated = after_lookup("mat-000001")[:2] + [
        {"role": "tool", "tool_call_id": "c0", "content": json.dumps({"result_key": "k"})}
    ]
    simulated[1]["tool_calls"][0]["function"]["name"] = "simulate"
    assert a.model_kwargs("mat-000001", simulated) == {}  # after a simulation: not a decision
    a, _ = agent(monkeypatch, tmp_path)
    assert a.model_kwargs("mat-000001", after_lookup("mat-000001")) == {}  # no budget, no knob


@needs_framework
def test_a_budget_that_rounds_to_0_is_never_sent(monkeypatch, tmp_path):
    """vLLM 0.19 does not stop a thinking call with a budget of 0: that call keeps thinking off."""
    knobs = dict(think_budget=1, think_policy="proportional", sim_cost_sigma=1.0)
    a, bench = agent(monkeypatch, tmp_path, **knobs)
    from screening import physics

    for i in range(4):
        cid = f"mat-{i:06d}"
        kwargs = a.model_kwargs(cid, after_lookup(cid))
        if physics.think_budget(i, bench) == 0:
            assert kwargs == {}
        else:
            assert kwargs["extra_body"]["thinking_token_budget"] >= 1
    assert any(physics.think_budget(i, bench) == 0 for i in range(4))


@needs_framework
def test_each_decision_call_is_recorded_with_its_budget_and_thinking(tmp_path):
    rc, summary = run(
        tmp_path, "--agents", "12", "--think-budget", "256", "--stub-decode-rate", "1000000"
    )
    assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
    rows = [
        json.loads(line)
        for f in (tmp_path / "run" / "app").glob("agents-p*.jsonl")
        for line in f.read_text().splitlines()
    ]
    calls = [c for r in rows for c in r["think_calls"]]
    assert len(calls) == sum(r["simulations"] + 1 for r in rows)  # one per decision point
    assert all(c["budget"] == 256 and 0 < c["thinking"] <= 256 and c["tool_calls"] for c in calls)
    assert sum(c["thinking"] for c in calls) == sum(r["thinking_tokens"] for r in rows)


@needs_framework
def test_the_policy_scales_each_agent_s_budget_by_its_cost_and_clips_it(monkeypatch, tmp_path):
    from screening import physics

    knobs = dict(think_budget=256, think_policy="proportional", sim_cost_sigma=1.0)
    a, bench = agent(monkeypatch, tmp_path, **knobs)
    budgets = [
        a.model_kwargs(c, after_lookup(c))["extra_body"]["thinking_token_budget"]
        for c in (f"mat-{i:06d}" for i in range(4))
    ]
    scales = [physics.cost_scale(i, bench) for i in range(4)]
    assert budgets == [round(256 * s) for s in scales] and len(set(budgets)) > 1
    a, _ = agent(monkeypatch, tmp_path, think_budget_max=200, **knobs)
    clipped = [
        a.model_kwargs(c, after_lookup(c))["extra_body"]["thinking_token_budget"]
        for c in (f"mat-{i:06d}" for i in range(4))
    ]
    assert clipped == [min(b, 200) for b in budgets]


@needs_framework
def test_the_stub_thinks_within_the_budget_at_its_decode_rate(monkeypatch):
    import asyncio
    import time

    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening.benchmark import Benchmark
    from screening.stub import ScreeningStub

    bench = Benchmark(agents=4, think_budget=256)
    messages = after_lookup("mat-000002")

    def ask(stub, budget):
        kw = {"extra_body": {"thinking_token_budget": budget}} if budget else {}
        t0 = time.monotonic()
        reply = asyncio.run(stub.complete(messages, **kw))
        return reply.usage, time.monotonic() - t0

    usage, _ = ask(ScreeningStub(bench, decode_rate=1e9), 0)
    assert usage.reasoning_tokens is None  # no budget, no thinking
    usage, _ = ask(ScreeningStub(bench, decode_rate=1e9, think_median=40), 256)
    assert 0 < usage.reasoning_tokens < 256  # its natural length, under the budget
    usage, seconds = ask(ScreeningStub(bench, decode_rate=1000, think_median=0), 200)
    assert usage.reasoning_tokens == 200 and seconds >= 0.2  # the whole budget, at 1,000 tokens/s


@needs_framework
def test_the_gain_cuts_simulations_and_counts_tokens_used_or_asked(tmp_path):
    def sims(name, *args):
        (tmp_path / name).mkdir()
        rc, summary = run(
            tmp_path / name, "--agents", "40", "--think-budget", "1024",
            "--stub-decode-rate", "1000000", "--stub-think-median", "60", *args,
        )  # fmt: skip
        assert rc == 0 and summary["exit_hint"] == 0, summary["checks"]
        return summary["simulations"]

    without = sims("gain0", "--think-gain", "0")
    used = sims("used", "--think-gain", "1", "--think-gain-on", "used")
    asked = sims("asked", "--think-gain", "1", "--think-gain-on", "asked")
    assert asked < without  # the gain: closer points, fewer simulations
    assert used != asked  # the gain on 60 tokens used, or on the 1,024 asked


@needs_framework
def test_an_agent_that_ends_without_its_report_is_nudged_once(monkeypatch, tmp_path):
    """As the benchmark's original agents: a model that answers in text where it should report (as
    Qwen3-8B does now and then after a forced end of thinking) is told once to report."""
    import asyncio

    monkeypatch.syspath_prepend(str(EXAMPLE))
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store
    from screening import physics
    from screening.agent import Screening
    from screening.benchmark import Benchmark
    from screening.prompts import NUDGE
    from screening.stub import CID, ScreeningStub

    class Forgetful(ScreeningStub):
        """Ends every third agent once without calling report, where the workflow reports."""

        def next_call(self, messages):
            call = super().next_call(messages)
            nudged = messages[-1].get("role") == "user" and messages[-1].get("content") == NUDGE
            task = next(m for m in messages if m.get("role") == "user")
            index = physics.index_of(CID.search(str(task.get("content"))).group(0))
            if call and call[0] == "report" and not nudged and index % 3 == 0:
                return None  # "DONE", no tool call: the agent ends without its report
            return call

    bench = Benchmark(agents=9, lookup_calls=0, sim_median_s=0.01, sim_burn=False)
    app = Screening(bench)
    monkeypatch.setattr(app, "stub", lambda replica: Forgetful(bench))
    spec = "memory:nudge"
    store = open_store(spec)
    cfg = PopulationConfig(workers=2, stagger_interval_s=0.0)
    try:
        result = asyncio.run(run_population(app, 0, list(app.agents()), tmp_path, cfg, store, spec))
        checks = {c.name: c for c in app.verify(result.rows, store)}
    finally:
        forget_store(spec)
    rows = {r["agent_id"]: r for r in result.rows}
    assert {a for a, r in rows.items() if r.get("nudges")} == {
        "mat-000000",
        "mat-000003",
        "mat-000006",
    }
    assert all(r["finished"] for r in rows.values())
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items() if not c.ok}
    assert checks["model_calls_as_scripted"].detail["nudges"] == 3


@needs_framework
def test_a_miscopied_result_key_costs_one_model_call_and_the_check_counts_it(
    monkeypatch, tmp_path
):
    """An agent passes `analyze` a key `simulate` did not return, gets the keys it may use, and
    calls again. The agent still verifies, and the check of the model calls counts one call more
    for the reply, however many wrong keys its tool calls carried."""
    import asyncio
    import dataclasses

    monkeypatch.syspath_prepend(str(EXAMPLE))
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store
    from flowgentic.fleet import ToolCall
    from screening import physics
    from screening.agent import Screening
    from screening.benchmark import Benchmark
    from screening.stub import CID, ScreeningStub, tool_results

    class Miscopying(ScreeningStub):
        """Every third agent miscopies its first result key, twice in one reply, then uses a key
        it was given."""

        async def complete(self, messages, tools=None, **kwargs):
            reply = await super().complete(messages, tools, **kwargs)
            calls = reply.tool_calls
            if len(calls) == 1 and calls[0].args.get("result_key", "").endswith("-miscopied"):
                twin = ToolCall(
                    id=calls[0].id + "-b",
                    name="analyze",
                    args={"result_key": calls[0].args["result_key"] + "-again"},
                )
                return dataclasses.replace(reply, tool_calls=(*calls, twin))
            return reply

        def next_call(self, messages):
            results = tool_results(messages)
            name, data = results[-1] if results else (None, {})
            if name == "analyze" and "result_keys_returned_by_simulate" in data:
                return "analyze", {"result_key": data["result_keys_returned_by_simulate"][-1]}
            call = super().next_call(messages)
            task = next(m for m in messages if m.get("role") == "user")
            index = physics.index_of(CID.search(str(task.get("content"))).group(0))
            done = any(n == "analyze" for n, _ in results)
            if call and call[0] == "analyze" and not done and index % 3 == 0:
                return "analyze", {"result_key": call[1]["result_key"] + "-miscopied"}
            return call

    bench = Benchmark(agents=9, lookup_calls=0, sim_median_s=0.01, sim_burn=False)
    app = Screening(bench)
    monkeypatch.setattr(app, "stub", lambda replica: Miscopying(bench))
    spec = "memory:wrong-keys"
    store = open_store(spec)
    cfg = PopulationConfig(workers=2, stagger_interval_s=0.0)
    try:
        result = asyncio.run(run_population(app, 0, list(app.agents()), tmp_path, cfg, store, spec))
        checks = {c.name: c for c in app.verify(result.rows, store)}
    finally:
        forget_store(spec)
    rows = {r["agent_id"]: r for r in result.rows}
    assert {a for a, r in rows.items() if r["wrong_keys"]} == {
        "mat-000000",
        "mat-000003",
        "mat-000006",
    }
    for r in rows.values():  # two wrong keys in one reply: one call more
        expected = (2, 1) if r["wrong_keys"] else (0, 0)
        assert (len(r["wrong_keys"]), r["wrong_key_calls"]) == expected
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items() if not c.ok}
    detail = checks["model_calls_as_scripted"].detail
    assert detail["wrong_key_calls"] == 3 and detail["nudges"] == 0
    assert detail["model_calls"] == detail["scripted"]


# --- the report's receipt (`report_receipt`) ---------------------------------------------------

PROMPT_BEFORE_THE_RECEIPT = {
    "lookups": (
        {},
        "You are a materials-screening agent. You optimize the synthesis conditions of one "
        "candidate material: the temperature in kelvin (300 to 1500) and the dopant fraction (0.0 "
        "to 0.25). The goal is the highest score for the target property.\n\nTools:\n"
        "- lookup_reference(material): reference data for the material, with suggested starting "
        "conditions.\n"
        "- simulate(temperature, doping): runs a simulation and returns a result_key.\n"
        "- analyze(result_key): scores a simulation's result, says whether the score has "
        "converged, and suggests the next conditions.\n"
        "- report(temperature, doping, score): records your final answer.\n\n"
        "Follow these steps exactly, calling one tool at a time:\n"
        "1. Call lookup_reference with the material's name.\n"
        "2. Call simulate with the reference's synthesis_temperature_k and dopant_fraction.\n"
        "3. Call analyze with the result_key that simulate returned.\n"
        "4. If analyze says converged is false, call simulate with the temperature and doping in "
        'its "next" field, then analyze again. You may run at most 4 simulations in all.\n'
        "5. When analyze says converged is true, or after 4 simulations, call report with the "
        "temperature, doping and score of the best analysis so far.\n"
        "6. After report returns, reply with the single word DONE.",
    ),
    "notes": (
        {"plan_calls": 2, "lookup_calls": 0},
        "You are a materials-screening agent. You optimize the synthesis conditions of one "
        "candidate material: the temperature in kelvin (300 to 1500) and the dopant fraction (0.0 "
        "to 0.25). The goal is the highest score for the target property.\n\nTools:\n"
        "- lookup_reference(material): reference data for the material, with suggested starting "
        "conditions.\n"
        "- simulate(temperature, doping): runs a simulation and returns a result_key.\n"
        "- analyze(result_key): scores a simulation's result, says whether the score has "
        "converged, and suggests the next conditions.\n"
        "- report(temperature, doping, score): records your final answer.\n"
        "- note(text): records a note in your notebook: your plan, or your reflection on a "
        "result.\n\n"
        "Follow these steps exactly, calling one tool at a time:\n"
        "1. Call note twice, one call at a time, to record your plan: which conditions you will "
        "simulate first, and why.\n"
        "2. Call simulate with the starting conditions given in the task.\n"
        "3. Call analyze with the result_key that simulate returned.\n"
        "4. After every analysis, the last one too, call note twice, one call at a time, to "
        "record your reflection on the analysis and your plan for the next step.\n"
        "5. If the analysis said converged is false, call simulate with the temperature and "
        'doping in its "next" field, then analyze and note again. You may run at most 4 '
        "simulations in all.\n"
        "6. When an analysis says converged is true, or after 4 simulations, write its notes, "
        "then call report with the temperature, doping and score of the best analysis so far.\n"
        "7. After report returns, reply with the single word DONE.",
    ),
}
"""The prompt as it was before the receipt, which earlier results used."""


@pytest.mark.parametrize("setting", sorted(PROMPT_BEFORE_THE_RECEIPT))
def test_without_the_receipt_the_prompt_is_the_one_before_it_word_for_word(monkeypatch, setting):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening.benchmark import Benchmark
    from screening.prompts import REPORTED, system_prompt

    knobs, before = PROMPT_BEFORE_THE_RECEIPT[setting]
    assert Benchmark().report_receipt is False  # off by default
    assert system_prompt(Benchmark(**knobs)) == before
    assert REPORTED == "Your report is saved. Reply with the single word DONE."


@pytest.mark.parametrize("setting", sorted(PROMPT_BEFORE_THE_RECEIPT))
def test_with_the_receipt_only_the_report_tool_and_the_last_step_change(monkeypatch, setting):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening.benchmark import Benchmark
    from screening.prompts import (
        LAST_STEP,
        LAST_STEP_RECEIPT,
        REPORT_TOOL,
        REPORT_TOOL_RECEIPT,
        system_prompt,
    )

    knobs, before = PROMPT_BEFORE_THE_RECEIPT[setting]
    on = system_prompt(Benchmark(report_receipt=True, **knobs))
    assert REPORT_TOOL_RECEIPT in on and on.endswith(LAST_STEP_RECEIPT)
    assert "DONE" not in on
    assert on.replace(REPORT_TOOL_RECEIPT, REPORT_TOOL).replace(LAST_STEP_RECEIPT, LAST_STEP) == (
        before
    )


def test_a_receipt_is_seeded_by_the_run_the_agent_and_the_values_reported(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening import physics
    from screening.benchmark import Benchmark

    bench = Benchmark()
    r = physics.receipt("mat-000001", 800.0, 0.1, 0.9, bench)
    assert re.fullmatch(r"R-[0-9a-f]{6}", r)
    assert physics.receipt("mat-000001", 800, 0.1, 0.9, bench) == r  # the same values, as floats
    others = {
        physics.receipt("mat-000002", 800.0, 0.1, 0.9, bench),
        physics.receipt("mat-000001", 801.0, 0.1, 0.9, bench),
        physics.receipt("mat-000001", 800.0, 0.11, 0.9, bench),
        physics.receipt("mat-000001", 800.0, 0.1, 0.91, bench),
        physics.receipt("mat-000001", 800.0, 0.1, 0.9, Benchmark(seed=1)),
    }
    assert r not in others and len(others) == 5


@needs_framework
@pytest.mark.parametrize("receipt", [False, True], ids=["done", "receipt"])
def test_the_stub_answers_with_the_receipt_of_its_last_report(monkeypatch, receipt):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening.benchmark import Benchmark
    from screening.stub import ScreeningStub

    def reported(n: int, result: dict) -> list[dict]:
        call = {"id": f"call-{n}", "function": {"name": "report", "arguments": "{}"}}
        return [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"call-{n}", "content": json.dumps(result)},
        ]

    messages = [
        {"role": "user", "content": "Candidate material: mat-000001. Start now."},
        *reported(1, {"saved": "report/mat-000001", "receipt": "R-000001"}),
        *reported(2, {"saved": "report/mat-000001", "receipt": "R-000002"}),
    ]
    stub = ScreeningStub(Benchmark(report_receipt=receipt))
    assert stub.answer(messages) == ("R-000002" if receipt else "DONE")
    assert stub.answer(messages[:1]) == "DONE"  # no report: nothing to quote


@needs_framework
@pytest.mark.parametrize("receipt", [False, True], ids=["done", "receipt"])
def test_agents_answer_with_their_report_s_receipt_in_the_calls_of_the_script(
    monkeypatch, tmp_path, receipt
):
    """With the receipt, `report` returns one, each agent's final answer quotes it, and its model
    calls are the script's: `report`, then the answer. A note after the report gets a hint that
    asks for the receipt (or for DONE without it)."""
    import asyncio

    monkeypatch.syspath_prepend(str(EXAMPLE))
    from autonmi.population import PopulationConfig, run_population
    from autonmi.store import forget_store, open_store
    from screening import physics
    from screening.agent import Screening
    from screening.benchmark import Benchmark
    from screening.prompts import REPORT_DOC_RECEIPT, REPORTED, REPORTED_RECEIPT, system_prompt
    from screening.stub import CID, ScreeningStub, tool_results

    closing = "mat-000004"  # adds a note after its report: one call off the script
    answers, results, hints, described, prompts = {}, {}, {}, {}, set()

    def agent_of(messages) -> str:
        task = next(m for m in messages if m.get("role") == "user")
        return CID.search(str(task.get("content"))).group(0)

    class Recording(ScreeningStub):
        def next_call(self, messages):
            cid = agent_of(messages)
            done = tool_results(messages)
            if cid == closing and done and done[-1][0] == "report":
                return "note", {"text": "closing note"}
            return super().next_call(messages)

        async def complete(self, messages, tools=None, **kwargs):
            for t in tools or ():  # OpenAI-format tools, as the model gets them
                f = t.get("function", t)
                described[f["name"]] = f.get("description")
            prompts.add(next(m["content"] for m in messages if m.get("role") == "system"))
            reply = await super().complete(messages, tools, **kwargs)
            if not reply.tool_calls:
                cid = agent_of(messages)
                answers[cid] = reply.content
                done = tool_results(list(messages))
                results[cid] = [d for n, d in done if n == "report"][-1]
                hints.update({cid: d["hint"] for n, d in done if n == "note" and "hint" in d})
            return reply

    bench = Benchmark(
        agents=6, lookup_calls=0, plan_calls=1, sim_median_s=0.01, sim_burn=False,
        report_receipt=receipt,
    )  # fmt: skip
    app = Screening(bench)
    monkeypatch.setattr(app, "stub", lambda replica: Recording(bench))
    spec = f"memory:receipt-{receipt}"
    store = open_store(spec)
    cfg = PopulationConfig(workers=2, stagger_interval_s=0.0)
    try:
        result = asyncio.run(run_population(app, 0, list(app.agents()), tmp_path, cfg, store, spec))
        checks = {c.name: c for c in app.verify(result.rows, store)}
    finally:
        forget_store(spec)
    rows = {r["agent_id"]: r for r in result.rows}
    assert set(answers) == set(rows) and all(r["finished"] for r in rows.values())
    assert prompts == {system_prompt(bench)}
    off = (
        "Report the final answer: the best synthesis temperature, dopant fraction and score found."
    )
    assert described["report"] == (REPORT_DOC_RECEIPT if receipt else off)
    for cid, r in rows.items():
        v = r["report"]
        quoted = physics.receipt(cid, v["temperature"], v["doping"], v["score_reported"], bench)
        assert answers[cid] == (quoted if receipt else "DONE")
        assert results[cid] == (
            {"saved": f"report/{cid}", "receipt": quoted} if receipt else {"saved": f"report/{cid}"}
        )
    v = rows[closing]["report"]
    quoted = physics.receipt(closing, v["temperature"], v["doping"], v["score_reported"], bench)
    assert hints == {closing: REPORTED_RECEIPT.format(receipt=quoted) if receipt else REPORTED}
    calls = checks.pop("model_calls_as_scripted")
    assert all(c.ok for c in checks.values()), {n: c.detail for n, c in checks.items() if not c.ok}
    assert calls.detail["model_calls"] == calls.detail["scripted"] + 1  # the closing note

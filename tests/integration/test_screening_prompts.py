"""Explicit candidate inputs in the screening application (no model or GPU needed)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "agentic-screening"


@pytest.fixture
def prompts(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from screening import physics, prompts
    from screening.benchmark import Benchmark

    return prompts, physics, Benchmark


@pytest.mark.parametrize("index", [1, 5, 8191])
@pytest.mark.parametrize("lookups", [0, 1, 3])
@pytest.mark.parametrize("receipt", [False, True])
def test_every_task_supplies_the_actual_id(prompts, index, lookups, receipt):
    prompt, physics, Benchmark = prompts
    bench = Benchmark(agents=8192, lookup_calls=lookups, report_receipt=receipt)
    candidate = physics.candidate(index, bench)
    text = prompt.task_message(candidate, bench)
    assert f"MATERIAL_ID: {candidate.cid}\n" in text
    assert f"TARGET_PROPERTY: {candidate.target}\n" in text
    assert f"Candidate material: {candidate.cid}." in text  # existing stub reads this
    assert "already provided; do not ask the user" in text
    assert "Execute the tool call rather than describing it" in text
    assert "Do not invent tool results or a report receipt" in text
    assert "R-" not in text
    assert "app__" not in text and '"tool_request"' not in text
    if lookups:
        assert f'Call lookup_reference now with material="{candidate.cid}".' in text
    else:
        t, d = physics.reference(candidate, bench)
        assert prompt.TASK_WITH_START.format(
            cid=candidate.cid, target=candidate.target, t=t, d=d
        ) in text
        assert "Call simulate with the starting conditions provided above." in text
        assert "lookup_reference" not in text


def _framework_installed():
    try:
        return importlib.util.find_spec("autonmi.campaign") is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.skipif(not _framework_installed(), reason="needs AUTONMI installed separately")
@pytest.mark.parametrize("engine", [None, "dragon", "dragon-batch", "other:engine"])
@pytest.mark.parametrize("lookups", [0, 1])
def test_all_engines_receive_the_same_explicit_candidate_inputs(prompts, engine, lookups):
    prompt, physics, _ = prompts
    spec = importlib.util.spec_from_file_location(
        "screening_prompt_launcher", EXAMPLE / "miniapp_screening.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = module.parse(["--agents", "2", "--lookup-calls", str(lookups)])
    cfg.remote_agents = SimpleNamespace(engine=engine) if engine else None
    bench = module.benchmark(cfg)
    app = module.definition(cfg, bench)
    for i, agent in enumerate(app.agents()):
        text = agent.input[0]["content"]
        assert text == prompt.task_message(physics.candidate(i, bench), bench)
        assert f"MATERIAL_ID: {agent.id}\n" in text
        assert "app__" not in text and '"tool_request"' not in text

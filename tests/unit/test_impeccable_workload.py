"""The agentic-impeccable workload core: RNG, canonical hashing, the synthetic chemistry funnel and
the config. Bit-exact values are pinned so the workload is identical on every machine."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "agentic-impeccable"
sys.path.insert(0, str(EXAMPLE))

from impeccable.canon import canonical, digest  # noqa: E402
from impeccable.chem import (  # noqa: E402
    Stage,
    cg_set,
    compound_id,
    compound_index,
    cost,
    ddmd_round,
    dock,
    fg_set,
    mean_se,
    ml1_batch,
    true_dg,
)
from impeccable.config import Config, config_hash, load, target_seed  # noqa: E402
from impeccable.rng import mix, normal12, splitmix64, uniform  # noqa: E402

SMALL_PATH = str(EXAMPLE / "configs" / "small.yaml")
PILOT_PATH = str(EXAMPLE / "configs" / "pilot.yaml")
SMALL = load(SMALL_PATH)
CFG = SMALL


def _write(tmp_path, **overrides):
    text = Path(SMALL_PATH).read_text()
    lines = [ln for ln in text.splitlines() if ln.split(":")[0].strip() not in overrides]
    lines += [f"{k}: {v}" for k, v in overrides.items()]
    p = tmp_path / "cfg.yaml"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_splitmix64_reference():
    assert splitmix64(0) == 0xE220A8397B1DCDAF  # published SplitMix64 value
    assert mix(1, 2, 3, 4) == 0xD55CCD4AEB3CCAFB


def test_uniform_range():
    assert uniform(0) == 0.0
    assert uniform((1 << 64) - 1) < 1.0


def test_normal12_bits():
    assert normal12(mix(1, 0, 0, 0)).hex() == "-0x1.fccfa999498e0p-1"


def test_true_dg_bits():
    assert true_dg(1, "c000000").hex() == "-0x1.06292cb84beaap+3"  # -8.1925...
    assert true_dg(1, "c123456").hex() == "-0x1.b331376058c77p+2"  # -6.7999...


def test_lead_count_seed7():
    leads = sum(true_dg(7, compound_id(i)) <= -10.0 for i in range(100_000))
    assert leads == 502


def test_compound_ids_roundtrip():
    assert compound_id(42) == "c000042"
    assert compound_index("c099999") == 99_999
    assert [s.value for s in Stage] == [1, 2, 3, 4, 5]


def test_ml1_batch_shape():
    top = ml1_batch(1, 0, CFG)
    assert len(top) == 50 and top == sorted(top, key=lambda p: (p[1], p[0]))
    assert all(0 <= compound_index(c) < 2000 for c, _ in top)
    assert all(2000 <= compound_index(c) < 4000 for c, _ in ml1_batch(1, 1, CFG))


def test_dock_noise_depends_on_exhaustiveness_and_attempt():
    t = true_dg(1, "c000007")
    a = dock(1, "c000007", 1, 0, CFG)
    assert dock(1, "c000007", 1, 0, CFG) == a
    assert dock(1, "c000007", 1, 1, CFG) != a
    assert abs(dock(1, "c000007", 4, 0, CFG) - t) <= 0.6 * 6
    with pytest.raises(ValueError):
        dock(1, "c000007", 3, 0, CFG)


def test_cg_sets_differ_by_k():
    assert cg_set(1, "c000000", 0, CFG) != cg_set(1, "c000000", 1, CFG)


def test_ddmd_round_shrinks():
    first = ddmd_round(1, "c000000", 1, CFG)
    third = ddmd_round(1, "c000000", 3, CFG)
    assert first == pytest.approx(0.5, abs=0.2)
    assert third == pytest.approx(0.125, abs=0.2)


def test_fg_pose_bias_halves():
    # the same noise draw, more rounds: the estimate moves down by the bias removed
    a = fg_set(1, "c000000", 1, 0, CFG)
    b = fg_set(1, "c000000", 1, 1, CFG)
    assert a - b == pytest.approx(0.5, abs=1e-12)


def test_mean_se():
    assert mean_se([-9.0], 0.3) == (-9.0, 0.3)
    m, se = mean_se([-9.0, -9.4], 0.3)
    assert m == pytest.approx(-9.2) and se == pytest.approx(0.2)


def test_cost_table():
    assert cost("ml1", CFG) == 1
    assert cost("s1", CFG, exhaustiveness=1) == 0.05
    assert cost("s1", CFG, exhaustiveness=4) == 0.2
    assert cost("cg", CFG) == 0.5
    assert cost("s2", CFG) == 4
    assert cost("fg", CFG) == 5
    with pytest.raises(ValueError):
        cost("nope", CFG)


def test_canonical_floats_and_order():
    assert canonical({"b": 0.1, "a": [1, (2, 3)]}) == b'{"a":[1,[2,3]],"b":"0x1.999999999999ap-4"}'


def test_digest_prefix_and_stability():
    d = digest({"x": 1.5})
    assert d.startswith("sha256:") and len(d) == len("sha256:") + 64
    assert d == digest({"x": 1.5}) and d != digest({"x": 1.25})


def test_config_hash_stable_and_sensitive():
    assert config_hash(load(SMALL_PATH)) == config_hash(load(SMALL_PATH))
    assert config_hash(replace(SMALL, budget=119.0)) != config_hash(SMALL)


def test_small_and_pilot_load():
    assert isinstance(SMALL, Config)
    assert SMALL.targets == 4 and SMALL.kernel == "none" and SMALL.work_scale == 0
    assert SMALL.outage_s == 2 and SMALL.timeout_s == 10 and SMALL.max_attempts == 2
    pilot = load(PILOT_PATH)
    assert pilot.kernel == "matMulSimple2D" and pilot.kernel_size == 256
    assert pilot.work_scale == 1 and pilot.config_version == 2 and pilot.model == "Qwen3-8B"
    # version 2: max_tokens 2048, room for the largest legal reply
    assert SMALL.config_version == 2 and pilot.max_tokens == SMALL.max_tokens == 2048
    assert pilot.kernel_s_per_rep > 0


def test_target_seed():
    assert target_seed(SMALL, 2) == mix(SMALL.seed, 2)
    assert target_seed(SMALL, 0) != target_seed(SMALL, 1)


def test_load_refuses_unknown_and_missing_keys(tmp_path):
    with pytest.raises(ValueError, match="bogus"):
        load(_write(tmp_path, bogus=1))
    text = Path(SMALL_PATH).read_text()
    p = tmp_path / "missing.yaml"
    p.write_text("\n".join(ln for ln in text.splitlines() if not ln.startswith("budget:")) + "\n")
    with pytest.raises(ValueError, match="budget"):
        load(str(p))


def test_load_refuses_kernel_without_calibration(tmp_path):
    with pytest.raises(ValueError, match="kernel_s_per_rep"):
        load(_write(tmp_path, kernel="matMulSimple2D", kernel_s_per_rep=0))
    with pytest.raises(ValueError, match="kernel_s_per_rep"):
        load(_write(tmp_path, kernel="matMulSimple2D", kernel_s_per_rep=-1.0))


@pytest.mark.parametrize(
    "model", ["/models/Qwen3-8B", "~/models/Qwen3-8B", "./Qwen3-8B", "../models/Qwen3-8B"]
)
def test_load_refuses_a_model_given_as_a_path(tmp_path, model):
    """``model`` names a served model: a filesystem path is refused, so that none reaches
    config.yaml, run.json or a ModelCall."""
    with pytest.raises(ValueError, match=r"model: .* is a filesystem path"):
        load(_write(tmp_path, model=model))


@pytest.mark.parametrize("model", ["Qwen/Qwen3-8B", "qwen/qwen3-8b", "Qwen3-8B"])
def test_load_takes_a_served_models_id(tmp_path, model):
    """Ids as Hugging Face and OpenRouter give them, an organization and a name, stay valid."""
    assert load(_write(tmp_path, model=model)).model == model


CONFIGS = sorted((EXAMPLE / "configs").glob("*.yaml"))


def _hermes(calls) -> str:
    """A reply's text as a hermes-format model writes its tool calls: one ``<tool_call>`` block
    per call, each a JSON object of the tool's name and arguments."""
    blocks = (json.dumps({"name": name, "arguments": args}) for name, args in calls)
    return "\n".join(f"<tool_call>\n{block}\n</tool_call>" for block in blocks)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_max_tokens_holds_the_largest_legal_reply(path):
    """Each level's largest legal reply fits in ``max_tokens``, counted in characters (a token is
    at least one character, so this bounds the tokens too); else the model is cut off before its
    last tool call and the reply has none. The coordinator's: one ``send`` of a full dock job. An
    executor's: one ``dock`` per compound of a full dock job, at exhaustiveness 4, or the job's
    ``report``. Every compound id as long as the library's longest."""
    cfg = load(path)
    job = max(cfg.send_dock, cfg.send_cg, cfg.send_fg)
    ids = [compound_id(cfg.library_size - 1 - i) for i in range(job)]
    replies = {
        "coordinator send": [("send", {"agent_id": "dock", "message": ",".join(ids)})],
        "executor docks": [("dock", {"compound": c, "exhaustiveness": 4}) for c in ids],
        "executor report": [("report", {"compounds": ids})],
    }
    for name, calls in replies.items():
        assert len(_hermes(calls)) <= cfg.max_tokens, (name, len(_hermes(calls)))

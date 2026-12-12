"""The run's configuration: one frozen dataclass, loaded from YAML, hashed for the run record.

Every key is required and an unknown key is refused, so a config file says everything the run
depends on. ``config_version`` freezes the meaning of the workload values."""

import dataclasses
import typing
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import canon, rng

PATH_STARTS = ("/", "~", ".")  # how a filesystem path starts: refused as a model


@dataclass(frozen=True)
class Config:
    config_version: int
    # the run
    seed: int
    targets: int
    admit: int  # targets admitted at once
    work_scale: float  # 0: no kernel work; 1: the durations below
    kernel: str  # "none" or a wfMiniAPI kernel name
    kernel_size: int
    kernel_s_per_rep: float  # seconds one kernel repetition takes (0 when kernel is none)
    workers: int  # the Dragon backend's workers per node; the Concurrent backend's pool size
    executor_slots: int
    # the library and its true energies (kcal/mol)
    library_size: int
    dg_mean: float
    dg_spread: float
    theta_lead: float
    # ML1
    ml1_batch: int
    ml1_sigma: float
    ml1_top: int
    ml1_device: str
    # S1 (docking)
    sigma_s1_exh1: float
    sigma_s1_exh4: float
    # S3-CG
    sigma_cg: float
    cg_refine_se: float
    # S2 (pose refinement)
    pose_bias: float
    pose_decay: float
    pose_noise: float
    pose_refine: float
    # S3-FG
    sigma_fg: float
    fg_refine_se: float
    confirm_se: float
    # caps per compound
    max_redock: int
    max_cg_sets: int
    max_s2_rounds: int
    max_fg_sets: int
    # caps per send
    send_dock: int
    send_cg: int
    send_fg: int
    # cost, in budget units
    budget: float
    cost_ml1: float
    cost_s1_exh1: float
    cost_s1_exh4: float
    cost_cg: float
    cost_s2: float
    cost_fg: float
    # durations, seconds on a rust node at work_scale 1
    dur_ml1: float
    dur_s1_exh1: float
    dur_s1_exh4: float
    dur_cg: float
    dur_s2: float
    dur_fg: float
    # the fixture planner's thresholds
    fx_fg_threshold: float
    fx_cg_threshold: float
    fx_redock_center: float
    fx_redock_halfwidth: float
    # the planner
    model: str
    temperature: float
    planner_seed: int
    max_tokens: int
    tool_choice: str
    thinking: bool
    max_attempts: int
    max_model_calls: int  # per agent
    timeout_s: float  # per model call
    outage_s: float  # Recovery's outage wait
    mcp_latency_ms: int


def _types() -> dict:
    return typing.get_type_hints(Config)


def _coerce(name: str, value, want: type):
    if want is bool:
        ok = isinstance(value, bool)
    elif want is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif want is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        ok = isinstance(value, want)
    if not ok:
        raise ValueError(f"{name}: expected {want.__name__}, got {value!r}")
    return float(value) if want is float else value


def load(path) -> Config:
    """Read a config file; refuse unknown keys, missing keys, a kernel without calibration and
    a ``model`` given as a filesystem path (``PATH_STARTS``): it names the model the servers
    serve, both levels' (an id such as ``Qwen/Qwen3-8B``), so that no path reaches config.yaml,
    run.json or a ``ModelCall``."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a mapping")
    fields = [f.name for f in dataclasses.fields(Config)]
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ValueError(f"{path}: unknown keys: {', '.join(unknown)}")
    missing = [f for f in fields if f not in data]
    if missing:
        raise ValueError(f"{path}: missing keys: {', '.join(missing)}")
    hints = _types()
    cfg = Config(**{k: _coerce(k, data[k], hints[k]) for k in fields})
    if cfg.kernel != "none" and cfg.kernel_s_per_rep <= 0:
        raise ValueError(f"{path}: kernel_s_per_rep must be > 0 when a kernel is set")
    if cfg.model.startswith(PATH_STARTS):
        raise ValueError(
            f"{path}: model: {cfg.model!r} is a filesystem path; give the id the servers serve "
            "the model as (such as Qwen/Qwen3-8B)"
        )
    return cfg


def config_hash(cfg: Config) -> str:
    return canon.digest(dataclasses.asdict(cfg))


def target_seed(cfg: Config, t: int) -> int:
    """The workload seed of target ``t``."""
    return rng.mix(cfg.seed, t)

"""The synthetic chemistry funnel: a true binding energy (kcal/mol) per compound and a noisy
estimate at each stage. Every draw is ``normal12(mix(seed, compound_index, stage_code, k))``, so the
same question always gets the same answer, on every machine. The numbers come from the config."""

import math
from enum import IntEnum

from .rng import mix, normal12

# The library's true-energy distribution, fixed by ``config_version``; ``Config`` carries the same
# values (``dg_mean``, ``dg_spread``) and a caller holding a config passes it to ``true_dg``.
DG_MEAN = -7.0
DG_SPREAD = 1.2


class Stage(IntEnum):
    ML1 = 1
    S1 = 2
    CG = 3
    S2 = 4
    FG = 5


TRUE_CODE = 0


def compound_id(i: int) -> str:
    return "c%06d" % i


def compound_index(cid: str) -> int:
    return int(cid[1:])


def _n(seed: int, cid: str, stage: int, k: int) -> float:
    return normal12(mix(seed, compound_index(cid), stage, k))


def true_dg(seed: int, cid: str, cfg=None) -> float:
    mean, spread = (DG_MEAN, DG_SPREAD) if cfg is None else (cfg.dg_mean, cfg.dg_spread)
    return mean + spread * _n(seed, cid, TRUE_CODE, 0)


def ml1_batch(seed: int, batch: int, cfg) -> list[tuple[str, float]]:
    """The ``cfg.ml1_top`` best ML1 estimates of batch ``batch``, ascending, ties by id."""
    first = batch * cfg.ml1_batch
    scored = []
    for i in range(first, min(first + cfg.ml1_batch, cfg.library_size)):
        cid = compound_id(i)
        est = true_dg(seed, cid, cfg) + cfg.ml1_sigma * _n(seed, cid, Stage.ML1, 0)
        scored.append((cid, est))
    scored.sort(key=lambda p: (p[1], p[0]))
    return scored[: cfg.ml1_top]


def _sigma_s1(exhaustiveness: int, cfg) -> float:
    if exhaustiveness == 1:
        return cfg.sigma_s1_exh1
    if exhaustiveness == 4:
        return cfg.sigma_s1_exh4
    raise ValueError(f"exhaustiveness must be 1 or 4, got {exhaustiveness}")


def dock(seed: int, cid: str, exhaustiveness: int, attempt: int, cfg) -> float:
    sigma = _sigma_s1(exhaustiveness, cfg)
    return true_dg(seed, cid, cfg) + sigma * _n(seed, cid, Stage.S1, attempt)


def cg_set(seed: int, cid: str, k: int, cfg) -> float:
    return true_dg(seed, cid, cfg) + cfg.sigma_cg * _n(seed, cid, Stage.CG, k)


def _decay(cfg, n: int) -> float:
    """``pose_decay`` to the power ``n`` by repeated multiplication: ``**`` calls the platform's
    libm ``pow``, which need not agree bit for bit across machines."""
    d = 1.0
    for _ in range(n):
        d *= cfg.pose_decay
    return d


def ddmd_round(seed: int, cid: str, r: int, cfg) -> float:
    """The ``pose_shift`` of S2 round ``r`` (>= 1): the bias left to remove, plus noise."""
    bias_removed = cfg.pose_bias * _decay(cfg, r - 1) * cfg.pose_decay
    return bias_removed + cfg.pose_noise * _n(seed, cid, Stage.S2, r)


def fg_set(seed: int, cid: str, k: int, rounds_done: int, cfg) -> float:
    """S3-FG set ``k``: the pose bias left after ``rounds_done`` S2 rounds, plus noise."""
    bias = cfg.pose_bias * _decay(cfg, rounds_done)
    return true_dg(seed, cid, cfg) + bias + cfg.sigma_fg * _n(seed, cid, Stage.FG, k)


def mean_se(values: list[float], sigma: float) -> tuple[float, float]:
    """Mean and standard error of repeated sets; one set has only the nominal ``sigma``."""
    n = len(values)
    if n == 1:
        return values[0], sigma
    mean = math.fsum(values) / n
    var = math.fsum((x - mean) * (x - mean) for x in values) / (n - 1)
    return mean, math.sqrt(var) / math.sqrt(n)


def _lookup(prefix: str, action: str, cfg, kw: dict) -> float:
    if action == "s1":
        name = {1: f"{prefix}_s1_exh1", 4: f"{prefix}_s1_exh4"}.get(kw.get("exhaustiveness"))
    elif action in ("ml1", "cg", "s2", "fg"):
        name = f"{prefix}_{action}"
    else:
        name = None
    if name is None:
        raise ValueError(f"unknown action {action!r} ({kw})")
    return getattr(cfg, name)


def cost(action: str, cfg, **kw) -> float:
    """Budget units one call of ``action`` takes (``s1`` needs ``exhaustiveness``)."""
    return _lookup("cost", action, cfg, kw)


def duration(action: str, cfg, **kw) -> float:
    """Seconds one call of ``action`` takes on a rust node at ``work_scale`` 1."""
    return _lookup("dur", action, cfg, kw)

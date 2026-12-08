"""The task bodies: one tool call becomes one workflow task. The body computes the synthetic value
from ``chem``, burns a calibrated amount of compute with a wfMiniAPI kernel that never touches the
value, and dates its own start and readiness.

A ``TaskInput`` is a plain dict, so it travels as a task argument. ``input_hash`` covers the
scientific input only (target seed, compound or batch, tool, args, k, rounds_done, params, parents);
``work`` is how much compute to burn and stays outside it, so a delayed or rescaled run of the same
call has the same hash. A delayed call (``run --delay``) carries ``work["delay_s"]``: the body
sleeps that long after the burn, before it dates its readiness.

With the Dragon runtime the body runs in a pool worker, another process: RHAPSODY pickles the
task's function with cloudpickle, and ``run_tool``, a top-level function, goes by name, so the
workers import this package (the example's folder on their ``PYTHONPATH``, which
``miniapp_impeccable.py`` sets); its input and output are plain dicts. Its clock stamps share
the driver's clock domain on the driver's node.

The kernel (``matMulSimple2D``) multiplies ``np.empty`` matrices, whose leftover values can
overflow or give NaNs; numpy's warnings about that would go into the job's output, so the burn
and ``kernel_once`` run the kernel with those warnings off (``_QUIET``)."""

import time
from types import SimpleNamespace
from typing import Any, TypedDict

import numpy as np

from . import chem, clock
from .canon import digest

# tool -> (chem action, the config fields chem reads for it)
_DG = ("dg_mean", "dg_spread")
TOOLS = {
    "ml1": ("ml1", ("library_size", *_DG, "ml1_batch", "ml1_sigma", "ml1_top")),
    "dock": ("s1", (*_DG, "sigma_s1_exh1", "sigma_s1_exh4")),
    "esmacs_cg": ("cg", (*_DG, "sigma_cg")),
    "ddmd_round": ("s2", ("pose_bias", "pose_decay", "pose_noise")),
    "esmacs_fg": ("fg", (*_DG, "pose_bias", "pose_decay", "sigma_fg")),
}
_HASHED = ("target_seed", "cid", "batch", "tool", "args", "k", "rounds_done", "params", "parents")
_QUIET = {"over": "ignore", "invalid": "ignore"}  # numpy's errstate for the kernel's garbage


class TaskInput(TypedDict, total=False):
    """The keys of a task input; ``cid`` is set for a compound tool and ``batch`` for ``ml1``."""

    target_seed: int
    cid: str | None
    batch: int | None
    tool: str
    args: dict[str, Any]
    k: int | None
    rounds_done: int | None
    params: dict[str, Any]
    parents: list[list[str]]
    input_hash: str
    work: dict[str, Any]


def work_for(tool: str, cfg, **kw) -> dict:
    """The kernel work of one call: ``reps`` repetitions, 0 when there is no kernel or no scale."""
    action = TOOLS[tool][0]
    seconds = chem.duration(action, cfg, **kw)
    if cfg.kernel == "none" or cfg.work_scale <= 0:
        reps = 0
    else:
        reps = round(seconds * cfg.work_scale / cfg.kernel_s_per_rep)
    device = cfg.ml1_device if tool == "ml1" else "cpu"
    return {"kernel": cfg.kernel, "size": cfg.kernel_size, "reps": reps, "device": device}


def _hash(inp: TaskInput) -> str:
    return digest({k: inp[k] for k in _HASHED})


def make_input(
    *,
    seed: int,
    tool: str,
    cfg,
    cid: str | None = None,
    batch: int | None = None,
    k: int | None = None,
    rounds_done: int | None = None,
    parents: list | None = None,
    **args,
) -> TaskInput:
    """The input of one tool call. ``args`` holds ``exhaustiveness`` and ``attempt`` for a dock;
    ``k`` is the set number (CG, FG) or the round number (S2)."""
    inp: TaskInput = {
        "target_seed": seed,
        "cid": cid,
        "batch": batch,
        "tool": tool,
        "args": args,
        "k": k,
        "rounds_done": rounds_done,
        "params": {name: getattr(cfg, name) for name in TOOLS[tool][1]},
        "parents": [list(p) for p in parents or []],
    }
    inp["input_hash"] = _hash(inp)
    inp["work"] = work_for(tool, cfg, **args)
    return inp


def kernel_once(size: int, kernel: str = "matMulSimple2D", device: str = "cpu") -> float:
    """Wall seconds of one repetition of the kernel; the calibration of ``kernel_s_per_rep``."""
    from wfMiniAPI.kernels import run_kernel

    with np.errstate(**_QUIET):
        t0 = time.monotonic()
        run_kernel(kernel, device=device, size=size)
        return time.monotonic() - t0


def _burn(work: dict) -> None:
    if work["reps"] <= 0 or work["kernel"] == "none":
        return
    from wfMiniAPI.kernels import run_kernel

    device = work.get("device", "cpu")
    if device == "gpu":
        try:
            import cupy  # noqa: F401
        except ImportError:
            device = "cpu"
    with np.errstate(**_QUIET):
        for _ in range(work["reps"]):
            run_kernel(work["kernel"], device=device, size=work["size"])


def _value(inp: TaskInput) -> dict:
    cfg = SimpleNamespace(**inp["params"])
    seed, cid, k, args = inp["target_seed"], inp["cid"], inp["k"], inp["args"]
    tool = inp["tool"]
    if tool == "ml1":
        return {"top": [[c, e] for c, e in chem.ml1_batch(seed, inp["batch"], cfg)]}
    if tool == "dock":
        return {"estimate": chem.dock(seed, cid, args["exhaustiveness"], args["attempt"], cfg)}
    if tool == "esmacs_cg":
        return {"estimate": chem.cg_set(seed, cid, k, cfg)}
    if tool == "ddmd_round":
        return {"pose_shift": chem.ddmd_round(seed, cid, k, cfg)}
    if tool == "esmacs_fg":
        return {"estimate": chem.fg_set(seed, cid, k, inp["rounds_done"], cfg)}
    raise ValueError(f"unknown tool {tool!r}")


def run_tool(inp: TaskInput) -> dict:
    """Run one tool call: check the input, compute the value, burn the work, date both ends."""
    started = clock.now()
    if _hash(inp) != inp["input_hash"]:
        raise ValueError("input hash mismatch")
    value = _value(inp)
    _burn(inp["work"])
    delay = inp["work"].get("delay_s", 0)
    if delay > 0:  # run --delay: held, for testing; outside the input hash
        time.sleep(delay)
    return {
        "value": value,
        "started": started,
        "ready": clock.now(),
        "payload_hash": digest(value),
        "input_hash": inp["input_hash"],
    }

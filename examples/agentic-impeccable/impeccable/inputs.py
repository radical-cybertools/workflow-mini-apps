"""A task call's input (``workers.make_input``), built from the agent's state when it calls."""

from .config import Config, target_seed
from .state import JobState, TargetState
from .workers import TaskInput, make_input


def task_input(cfg: Config, target: TargetState, job: JobState | None, tool: str, args: dict):
    """The input of a task call (``workers.make_input``) from the agent's state now: a screen's
    batch is the next one; a dock's ``attempt``, a set's ``k`` and an S2 round's number count
    the compound's results and calls in flight; the parents are the agent's evidence."""
    parents = (job if job is not None else target).evidence
    if tool == "screen":
        batch = target.next_batch
        return make_input(seed=target.seed, tool="ml1", cfg=cfg, batch=batch, parents=parents)
    cid = args["compound"]
    raw = job.raw(cid) if cid in job.compounds else {"values": [], "rounds": []}
    fly = job.in_flight(tool, cid)
    sets, rounds = len(raw["values"]), len(raw["rounds"])
    common = {"seed": target.seed, "tool": tool, "cfg": cfg, "cid": cid, "parents": parents}
    if tool == "dock":
        exh = args["exhaustiveness"]
        return make_input(**common, exhaustiveness=exh, attempt=sets + fly)
    if tool == "esmacs_cg":
        return make_input(**common, k=len(target.cg.get(cid, [])) + sets + fly)
    if tool == "ddmd_round":
        return make_input(**common, k=len(target.rounds.get(cid, [])) + rounds + fly + 1)
    if tool == "esmacs_fg":
        done = len(target.rounds.get(cid, [])) + rounds
        return make_input(**common, k=len(target.fg.get(cid, [])) + sets + fly, rounds_done=done)
    raise ValueError(f"unknown task tool {tool!r}")


def warmup_input(cfg: Config, tool: str) -> TaskInput:
    """A warm-up task's input: the tool on target 0's first compound or batch, nobody's evidence."""
    seed = target_seed(cfg, 0)
    if tool == "screen":
        return make_input(seed=seed, tool="ml1", cfg=cfg, batch=0)
    extra = {
        "dock": {"exhaustiveness": 1, "attempt": 0},
        "esmacs_cg": {"k": 0},
        "ddmd_round": {"k": 1},
        "esmacs_fg": {"k": 0, "rounds_done": 0},
    }[tool]
    return make_input(seed=seed, tool=tool, cfg=cfg, cid="c000000", **extra)

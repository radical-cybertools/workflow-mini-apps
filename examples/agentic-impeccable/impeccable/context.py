"""What one run's hooks, tools and driver share: ``RunContext``."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config, target_seed
from .decisions import DecisionLog
from .inputs import task_input, warmup_input
from .prompts import WARMUP, JobRegistry
from .state import JobState, Refused, TargetState
from .workers import TaskInput

log = logging.getLogger(__name__)


@dataclass
class Replies:
    """An executor job's committing replies so far: the latest one's Flowgentic ``seq``, its
    number ``r``, its last call's ``index``, and the compounds its calls named."""

    seq: int | None = None
    r: int = 0
    index: int = -1
    compounds: set = field(default_factory=set)


@dataclass
class RunContext:
    """What both hooks, the tools and the driver share in one run: the config, the run
    directory, ``emit`` (``Emitter.emit``), the decision log, the targets' and jobs' states, the
    executors' run ids (``registry``), the fleets' listeners by level, what the hooks keep
    between calls, the run's delay (``{"tool", "target", "seconds"}`` or None: that tool's
    tasks of that target sleep in their body), why each target ended where the trace must say
    (``TargetEnded``'s ``reason``), and the jobs whose ``send`` has ended."""

    cfg: Config
    run_dir: Path
    emit: Callable[..., Any]
    log: DecisionLog
    targets: dict[str, TargetState]
    registry: JobRegistry = field(default_factory=JobRegistry)
    jobs: dict[str, JobState] = field(default_factory=dict)
    listeners: dict[str, Any] = field(default_factory=dict)  # level -> FleetListener
    job_by_key: dict[str, str] = field(default_factory=dict)  # a send's runtime key -> its job
    records: dict[str, dict] = field(default_factory=dict)  # runtime key -> decision record
    reports: dict[str, dict] = field(default_factory=dict)  # job id -> its report
    replies: dict[str, Replies] = field(default_factory=dict)  # job id -> its numbering
    warmup: list[dict] = field(default_factory=list)  # the warm-up tasks' records
    delay: dict | None = None
    reasons: dict[str, str] = field(default_factory=dict)  # target -> why it ended there
    ended_jobs: set[str] = field(default_factory=set)  # jobs whose send has ended

    @classmethod
    def create(
        cls, cfg: Config, run_dir: Path, emit: Callable[..., Any], delay: dict | None = None
    ) -> "RunContext":
        path = run_dir / "decisions.jsonl"
        path.touch()
        targets = {f"T{t}": TargetState(t, target_seed(cfg, t), cfg) for t in range(cfg.targets)}
        return cls(cfg, run_dir, emit, DecisionLog(path), targets, delay=delay)

    def lookup(self, agent: str) -> TargetState | JobState:
        """An agent's state by its logical id: a target (``T0``) or a job (``T0/d3``)."""
        if agent in self.targets:
            return self.targets[agent]
        return self.jobs[agent]

    def who(self, agent_id: str) -> tuple[str, TargetState, JobState | None]:
        """Flowgentic's agent id as ``(level, target, job)``: a coordinator's id is its target's;
        an executor's run id is paired with its job by its first ``trim``."""
        if agent_id in self.targets:
            return "coordinator", self.targets[agent_id], None
        job = self.jobs.get(self.registry.job_of(agent_id) or "")
        if job is None:
            raise Refused(f"no target or job runs as agent {agent_id}")
        return "executor", job.target, job

    def prepared(self, agent_id: str, tool: str, args: dict) -> TaskInput | None:
        """A task call's input, for its tool's ``prepare``; None when it cannot be built, and
        then admission refuses the call. A call the run's delay names holds its body (its
        ``work``'s ``delay_s``); a warm-up task never does."""
        try:
            if agent_id == WARMUP:
                return warmup_input(self.cfg, tool)
            _, target, job = self.who(agent_id)
            inp = task_input(self.cfg, target, job, tool, args)
            d = self.delay
            if d is not None and (d["tool"], d["target"]) == (tool, f"T{target.t}"):
                inp["work"] = {**inp["work"], "delay_s": d["seconds"]}
            return inp
        except (KeyError, Refused, TypeError, ValueError) as exc:
            log.warning(
                "no input for %s's %s %s: %s: %s", agent_id, tool, args, type(exc).__name__, exc
            )
            return None

    def write_result(self, lid: str, data: dict) -> None:
        path = self.run_dir / "results" / f"{lid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, sort_keys=True) + "\n")

    def drain_replies(self) -> None:
        """Append the fleets' raw replies kept so far to ``model/replies.jsonl``."""
        rows = [r for listener in self.listeners.values() for r in listener.drain_replies()]
        if not rows:
            return
        path = self.run_dir / "model" / "replies.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)

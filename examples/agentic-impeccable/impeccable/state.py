"""The funnel's state and the rules both agent levels follow.

``TargetState`` is one target's funnel: what each stage has produced, the budget left, the actions
allowed now. ``JobState`` is one executor job (one ``send``): which tools it may call on which
compounds, and the report built from the results it recorded. The ``check_*`` methods return
``None`` or raise ``Refused``; the message is what the model reads. Nothing here chooses an
action, and nothing here touches a clock or a random source.

The caller (the runtime's admit and listener hooks) owns the sequence: check, commit, ``charge``
the cost, run the task, then ``apply_*`` the result. ``apply_screen`` does not advance
``next_batch`` and nothing here counts ``decisions``: the commitment does.

Evidence: the ``apply_*`` methods take ``evidence=(id, payload_hash)``, the result's logical id
and hash. ``TargetState.evidence`` is then the last applied screen or job report;
``JobState.evidence`` the results of the job's highest applied reply, in call-index order. An
agent's next decision cites that evidence (the observation's marker, the task's parents)."""

import re

from . import chem

STAGES = ("dock", "cg", "fg")
SEND_CAPS = {"dock": "send_dock", "cg": "send_cg", "fg": "send_fg"}
# the tools of each stage; compound_info (MCP reference data) is open to all of them
STAGE_TOOLS = {
    "dock": ("dock",),
    "cg": ("esmacs_cg",),
    "fg": ("ddmd_round", "esmacs_fg"),
}
_EPS = 1e-9
_TASK_ID = re.compile(r"r(?P<reply>\d+)\.(?P<index>\d+)/task")  # a call's result, in its job


class Refused(Exception):
    """A call the rules do not allow; the message tells the model why."""


class TargetEnd(Exception):
    """Raised to end a target with a terminal outcome (``budget_exhausted``,
    ``planner_invalid_output``, ...)."""

    def __init__(self, outcome: str):
        super().__init__(outcome)
        self.outcome = outcome


def _fits(cost: float, left: float) -> bool:
    return cost <= left + _EPS


class TargetState:
    def __init__(self, t: int, seed: int, cfg):
        self.t = t
        self.seed = seed
        self.cfg = cfg
        self.budget_left: float = cfg.budget
        self.next_batch: int = 0
        self.screened: dict[str, float] = {}  # ML1 estimate
        self.docked: dict[str, float] = {}  # latest S1 estimate
        # S1 runs behind it, and the latest run's exhaustiveness: a compound's first dock runs
        # at 1 and a re-dock at 4 (``JobState.check_tool``)
        self.docks: dict[str, int] = {}
        self.dock_exh: dict[str, int] = {}
        self.cg: dict[str, list[float]] = {}  # S3-CG set estimates
        self.rounds: dict[str, list[float]] = {}  # S2 pose_shift per round
        self.fg: dict[str, list[float]] = {}  # S3-FG set estimates
        self.decisions: int = 0
        self.outstanding: str | None = None  # a committed decision whose evidence has not arrived
        self.outcome: str | None = None
        self.evidence: list[list[str]] = []  # [[id, payload_hash]] of the last applied result
        self.last_result: dict | None = None  # the last applied screen or job report

    # ---- what the funnel knows

    def _batches(self) -> int:
        c = self.cfg
        return -(-c.library_size // c.ml1_batch)

    def _estimate(self, stage: str, cid: str):
        if stage == "ML1":
            return self.screened.get(cid)
        if stage == "S1":
            return self.docked.get(cid)
        if stage == "CG":
            vals = self.cg.get(cid)
            return chem.mean_se(vals, self.cfg.sigma_cg)[0] if vals else None
        if stage == "FG":
            vals = self.fg.get(cid)
            return chem.mean_se(vals, self.cfg.sigma_fg)[0] if vals else None
        raise ValueError(f"unknown stage {stage!r}")

    def best(self, stage: str, n: int) -> list[str]:
        """The ``n`` compounds with the lowest estimate at ``stage`` (ML1, S1, CG, FG)."""
        pool = {"ML1": self.screened, "S1": self.docked, "CG": self.cg, "FG": self.fg}.get(stage)
        if pool is None:
            raise ValueError(f"unknown stage {stage!r}")
        scored = sorted((self._estimate(stage, c), c) for c in pool)
        return [c for _, c in scored[:n]]

    def lead_confirmed(self, cid: str) -> bool:
        vals = self.fg.get(cid)
        if not vals:
            return False
        mean, se = chem.mean_se(vals, self.cfg.sigma_fg)
        return mean <= self.cfg.theta_lead and se <= self.cfg.confirm_se

    def _min_send_cost(self, stage: str) -> float:
        c = self.cfg
        if stage == "dock":
            return c.cost_s1_exh1
        if stage == "cg":
            return c.cost_cg
        return min(c.cost_s2, c.cost_fg)

    def _eligible(self, stage: str) -> list[str]:
        c = self.cfg
        if stage == "dock":
            return [x for x in self.screened if x not in self.docked]
        if stage == "cg":
            return [x for x in self.docked if len(self.cg.get(x, [])) < c.max_cg_sets]
        return [x for x in self.cg if len(self.fg.get(x, [])) < c.max_fg_sets]

    def allowed(self) -> set[str]:
        """The actions the coordinator may take now. Contract: it is asked only when no decision
        is outstanding (the listener applies the evidence first); with one outstanding it
        raises ``RuntimeError`` rather than return actions, or an empty set that would read as
        ``budget_exhausted``."""
        if self.outstanding is not None:
            raise RuntimeError("decision outstanding")
        if self.outcome is not None:
            return set()
        c = self.cfg
        out = set()
        if self.next_batch < self._batches() and _fits(c.cost_ml1, self.budget_left):
            out.add("screen")
        if self.send_stages():
            out.add("send")
        if any(self.lead_confirmed(x) for x in self.fg):
            out.add("stop")
        return out

    def send_stages(self) -> list[str]:
        """The stages a ``send`` may go to now, in funnel order: affordable, with a compound
        eligible for them."""
        return [
            s
            for s in STAGES
            if _fits(self._min_send_cost(s), self.budget_left) and self._eligible(s)
        ]

    # ---- the coordinator's rules

    def check_screen(self) -> None:
        if self.outcome is not None:
            raise Refused(f"the target has ended ({self.outcome})")
        if self.outstanding is not None:
            raise Refused(f"an action is outstanding ({self.outstanding}); wait for its result")
        if self.next_batch >= self._batches():
            raise Refused("no batches left to screen")
        if not _fits(self.cfg.cost_ml1, self.budget_left):
            raise Refused(f"budget left {self.budget_left:g} is below the cost of a batch")

    def check_send(self, stage: str, compounds: list[str]) -> None:
        if self.outcome is not None:
            raise Refused(f"the target has ended ({self.outcome})")
        if self.outstanding is not None:
            raise Refused(f"an action is outstanding ({self.outstanding}); wait for its result")
        if stage not in STAGES:
            raise Refused(f"unknown stage {stage!r}; use one of {list(STAGES)}")
        if not compounds:
            raise Refused("send needs at least one compound")
        cap = getattr(self.cfg, SEND_CAPS[stage])
        if len(compounds) > cap:
            raise Refused(f"send to {stage} takes at most {cap} compounds, got {len(compounds)}")
        if len(set(compounds)) != len(compounds):
            raise Refused("duplicate compounds in send")
        for cid in compounds:
            if cid not in self.screened:
                raise Refused(f"{cid} is not screened")
            if stage == "dock" and cid in self.docked:
                raise Refused(f"{cid} is already docked")
            if stage == "cg":
                if cid not in self.docked:
                    raise Refused(f"{cid} is not docked")
                if len(self.cg.get(cid, [])) >= self.cfg.max_cg_sets:
                    raise Refused(f"{cid} has reached the S3-CG cap")
            if stage == "fg":
                if cid not in self.cg:
                    raise Refused(f"{cid} has no S3-CG estimate")
                if len(self.fg.get(cid, [])) >= self.cfg.max_fg_sets:
                    raise Refused(f"{cid} has reached the S3-FG cap")
        need = self._min_send_cost(stage)
        if not _fits(need, self.budget_left):
            raise Refused(f"budget left {self.budget_left:g} is below the cost {need:g}")

    def check_stop(self, lead: str) -> None:
        if self.outcome is not None:
            raise Refused(f"the target has ended ({self.outcome})")
        if self.outstanding is not None:
            raise Refused(f"an action is outstanding ({self.outstanding}); wait for its result")
        if not self.lead_confirmed(lead):
            raise Refused(
                f"{lead} is not confirmed: need an S3-FG mean <= {self.cfg.theta_lead:g} "
                f"with a standard error <= {self.cfg.confirm_se:g}"
            )

    # ---- changes

    def charge(self, amount: float) -> None:
        """Spend ``amount`` when a call is committed."""
        if amount < 0 or amount > self.budget_left + _EPS:
            raise ValueError(f"cannot charge {amount} with {self.budget_left} left")
        self.budget_left = max(0.0, round(self.budget_left - amount, 9))

    def _applied(self, result: dict, evidence: tuple[str, str] | None) -> None:
        eid = None
        if evidence is not None:
            eid, payload_hash = evidence
            self.evidence = [[eid, payload_hash]]
        self.last_result = {"id": eid, **result}
        self.outstanding = None

    def apply_screen(
        self, top: list[tuple[str, float]], evidence: tuple[str, str] | None = None
    ) -> None:
        """A batch's top compounds with their ML1 estimates arrived. ``evidence``: the screen
        task's ``(id, payload_hash)``, which becomes the target's evidence."""
        for cid, est in top:
            self.screened[cid] = est
        self._applied({"action": "screen", "top": [[c, e] for c, e in top]}, evidence)

    def apply_job(
        self,
        report: dict,
        stage: str | None = None,
        raw: dict | None = None,
        evidence: tuple[str, str] | None = None,
    ) -> None:
        """An executor job's report arrived. ``stage`` is the job's stage; without it it is told
        by the ``rounds`` key (fg) or must be given. ``raw`` is the job's recorded values per
        compound (``JobState.finish`` passes it); without it each compound keeps its estimate.
        ``evidence``: the report's ``(id, payload_hash)``, which becomes the target's evidence."""
        if stage is None:
            if any("rounds" in v for v in report.values()):
                stage = "fg"
            else:
                raise ValueError("apply_job needs the job's stage")
        raw = raw or {}
        for cid, entry in report.items():
            values = raw.get(cid, {}).get("values", [entry["estimate"]])
            if stage == "dock":
                self.docked[cid] = entry["estimate"]
                n = entry.get("n", len(values))
                self.docks[cid] = n
                self.dock_exh[cid] = 1 if n == 1 else 4
            elif stage == "cg":
                self.cg.setdefault(cid, []).extend(values)
            elif stage == "fg":
                self.fg.setdefault(cid, []).extend(values)
            else:
                raise ValueError(f"unknown stage {stage!r}")
            if stage == "fg" and "rounds" in raw.get(cid, {}):
                self.rounds.setdefault(cid, []).extend(raw[cid]["rounds"])
        entries = {cid: dict(entry) for cid, entry in report.items()}
        self._applied({"action": "send", "stage": stage, "report": entries}, evidence)


class JobState:
    """One executor job: the stage, its compounds and the results recorded so far."""

    def __init__(self, job_id: str, target: TargetState, stage: str, compounds: list[str]):
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        self.job_id = job_id
        self.target = target
        self.stage = stage
        self.compounds = list(compounds)
        self.cfg = target.cfg
        self._sets: dict[str, list[float]] = {c: [] for c in self.compounds}  # dock/cg/fg values
        self._shifts: dict[str, list[float]] = {c: [] for c in self.compounds}  # S2 pose_shift
        self._flight: dict[tuple[str, str], int] = {}  # committed calls without a result yet
        self.evidence: list[list[str]] = []  # [[id, payload_hash]] of the latest reply's results
        self.last_results: list[dict] = []  # those results: id, tool, compound, value
        self._reply: int | None = None  # the highest reply with an applied result
        self._latest: dict[int, tuple[list[str], dict]] = {}  # its results by call index

    # ---- the executor's rules

    def _cost(self, tool: str, **args) -> float:
        if tool == "dock":
            return chem.cost("s1", self.cfg, exhaustiveness=args.get("exhaustiveness"))
        return chem.cost({"esmacs_cg": "cg", "ddmd_round": "s2", "esmacs_fg": "fg"}[tool], self.cfg)

    def check_tool(self, tool: str, cid: str, **args) -> None:
        if tool != "compound_info" and tool not in STAGE_TOOLS[self.stage]:
            raise Refused(f"{tool} is not available in a {self.stage} job")
        if cid not in self.compounds:
            raise Refused(f"{cid} is not in this job")
        if tool == "compound_info":
            return
        cfg, tgt = self.cfg, self.target
        done = len(self._sets[cid])
        fly = self._flight.get((tool, cid), 0)
        if tool == "dock":
            exh = args.get("exhaustiveness")
            if exh not in (1, 4):
                raise Refused("exhaustiveness must be 1 or 4")
            if done == 0 and exh != 1:
                raise Refused(
                    "exhaustiveness 4 is a re-dock: it needs a first result, "
                    f"and {cid} has no result yet"
                )
            if done == 0 and fly:
                raise Refused(f"the first dock of {cid} is still running")
            if done > 0:
                if exh != 4:
                    raise Refused("a re-dock runs at exhaustiveness 4")
                if done - 1 + fly >= cfg.max_redock:
                    raise Refused(f"{cid} has reached the re-dock cap ({cfg.max_redock})")
        elif tool == "esmacs_cg":
            if len(tgt.cg.get(cid, [])) + done + fly >= cfg.max_cg_sets:
                raise Refused(f"{cid} has reached the S3-CG cap ({cfg.max_cg_sets} sets)")
        elif tool == "ddmd_round":
            if len(tgt.rounds.get(cid, [])) + len(self._shifts[cid]) + fly >= cfg.max_s2_rounds:
                raise Refused(f"{cid} has reached the S2 cap ({cfg.max_s2_rounds} rounds)")
        else:
            if len(tgt.fg.get(cid, [])) + done + fly >= cfg.max_fg_sets:
                raise Refused(f"{cid} has reached the S3-FG cap ({cfg.max_fg_sets} sets)")
        cost = self._cost(tool, **args)
        if not _fits(cost, tgt.budget_left):
            raise Refused(f"budget left {tgt.budget_left:g} is below the cost {cost:g}")

    def commit(self, tool: str, cid: str, args: dict | None = None) -> None:
        """A call was admitted (after ``check_tool``, before it runs): until its result is
        applied it counts toward the per-compound caps. Budget is charged by the caller."""
        if tool != "compound_info":
            self._flight[(tool, cid)] = self._flight.get((tool, cid), 0) + 1

    def in_flight(self, tool: str, cid: str) -> int:
        """The committed ``tool`` calls on ``cid`` without a result yet."""
        return self._flight.get((tool, cid), 0)

    def release(self, tool: str, cid: str) -> None:
        """A committed call failed or was cancelled: it leaves the in-flight count. The budget
        charged at commit is not refunded."""
        if self._flight.get((tool, cid), 0) <= 0:
            raise ValueError(f"no {tool} call in flight for {cid}")
        self._flight[(tool, cid)] -= 1

    def apply(
        self, tool: str, cid: str, result: dict, evidence: tuple[str, str] | None = None
    ) -> None:
        """Record a task's result (only results ever enter the report); it ends the call's
        time in flight. ``evidence``: the task's ``(id, payload_hash)``, its id
        ``<job>/r<reply>.<index>/task``; the results of the highest reply are the job's
        evidence, in call-index order."""
        at = None
        if evidence is not None:
            prefix, eid = f"{self.job_id}/", evidence[0]
            if eid.startswith(prefix):
                at = _TASK_ID.fullmatch(eid[len(prefix) :])
            if at is None:
                raise ValueError(f"evidence {eid!r} is not a task of job {self.job_id}")
        if self._flight.get((tool, cid), 0) > 0:
            self._flight[(tool, cid)] -= 1
        if cid not in self.compounds:
            raise ValueError(f"{cid} is not in job {self.job_id}")
        key = "pose_shift" if tool == "ddmd_round" else "estimate"
        if key not in result:
            raise ValueError(f"{tool} result for {cid} has no {key}")
        (self._shifts if tool == "ddmd_round" else self._sets)[cid].append(float(result[key]))
        if at is None:
            return
        reply, index = int(at["reply"]), int(at["index"])
        if self._reply is None or reply > self._reply:
            self._reply, self._latest = reply, {}
        if reply == self._reply:
            entry = {"id": evidence[0], "tool": tool, "compound": cid, "value": dict(result)}
            self._latest[index] = ([evidence[0], evidence[1]], entry)
            self.evidence = [self._latest[i][0] for i in sorted(self._latest)]
            self.last_results = [self._latest[i][1] for i in sorted(self._latest)]

    def allowed_calls(self, cid: str) -> list[tuple[str, dict]]:
        """The simulation calls the rules allow now on ``cid``, as ``(tool, args)``: a dock at
        the exhaustiveness its next result needs, or each tool of the stage that fits."""
        probes = {
            "dock": [("dock", {"exhaustiveness": 1 if not self._sets[cid] else 4})],
            "cg": [("esmacs_cg", {})],
            "fg": [("ddmd_round", {}), ("esmacs_fg", {})],
        }[self.stage]
        out = []
        for tool, args in probes:
            try:
                self.check_tool(tool, cid, **args)
            except Refused:
                continue
            out.append((tool, args))
        return out

    def _can_call(self, cid: str) -> bool:
        return bool(self.allowed_calls(cid))

    def raw(self, cid: str) -> dict:
        """The job's recorded values for ``cid``: S1, S3-CG or S3-FG ``values`` and the S2
        pose shifts (``rounds``), in the order they were applied."""
        return {"values": list(self._sets[cid]), "rounds": list(self._shifts[cid])}

    def affordable(self) -> bool:
        """Is there a call the rules still allow on some compound of the job?"""
        return any(self._can_call(c) for c in self.compounds)

    def check_report(self, compounds: list[str]) -> None:
        running = sum(self._flight.values())
        if running:
            raise Refused(f"wait: {running} calls are still running")
        extra = [c for c in compounds if c not in self.compounds]
        if extra:
            raise Refused(f"{', '.join(extra)} not in this job")
        missing = [c for c in self.compounds if c not in compounds]
        if missing:
            raise Refused(f"unreported compounds: {', '.join(missing)}")
        waiting = [c for c in self.compounds if not self._sets[c] and self._can_call(c)]
        if waiting:
            raise Refused(f"no result yet for {', '.join(waiting)}; run a call first")

    def report(self) -> dict:
        """Per compound: estimate, SE, n (and rounds for fg), from the recorded results only."""
        sigma = {"dock": None, "cg": self.cfg.sigma_cg, "fg": self.cfg.sigma_fg}[self.stage]
        out = {}
        for cid in self.compounds:
            vals = self._sets[cid]
            if not vals:
                continue
            if self.stage == "dock":
                out[cid] = {
                    "estimate": vals[-1],
                    "se": self.cfg.sigma_s1_exh1 if len(vals) == 1 else self.cfg.sigma_s1_exh4,
                    "n": len(vals),
                }
                continue
            mean, se = chem.mean_se(vals, sigma)
            out[cid] = {"estimate": mean, "se": se, "n": len(vals)}
            if self.stage == "fg":
                out[cid]["rounds"] = len(self._shifts[cid])
        return out

    def finish(self, evidence: tuple[str, str] | None = None) -> dict:
        """Fold the job's results into the target and return the report. ``evidence``: the
        report's ``(id, payload_hash)``, passed to ``TargetState.apply_job``."""
        report = self.report()
        raw = {c: self.raw(c) for c in report}
        self.target.apply_job(report, self.stage, raw, evidence=evidence)
        return report

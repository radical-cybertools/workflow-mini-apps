"""The check of the agents' model calls (`model_calls_as_scripted`), on the local side and the
remote.

The check compares the model calls the rows count with the calls an agent that follows the workflow
makes (`Benchmark.model_calls_per_agent`), plus one for each nudge and one for each reply that
passed `analyze` a wrong key.

- **Local side** (AUTONMI 0.1.1, and `PopulationConfig.remote` unset). Each population's fleet makes
  the model calls. AUTONMI counts them in the rows' `model_calls`; the screening's own listener on
  the fleet (`ToolAgent.on_call`) counts the replies, so it knows which reply carried a wrong key
  (`wrong_key_calls`). The calls must equal the script's.
- **Remote side** (`PopulationConfig.remote` set, AUTONMI's remote-side agents). An engine, such as
  Dragon's agents, makes the model calls; no fleet does, and the screening's listener never hears
  one. AUTONMI counts each agent's calls from the engine's usage, summed over its turns
  (`model_calls`), and adds `REMOTE_FIELDS` to every row. The check reads those: every row must
  carry them, no turn may have failed, and every turn must have reported its usage in full
  (`usage_partial` 0), or the calls cannot be counted. Nothing groups an agent's wrong keys by
  reply (Dragon's agents may put several tool calls in one reply), so each agent with wrong keys
  adds at least one call and at most one per wrong key: the calls must lie in that range, which is
  one number when no agent had a wrong key. The engine reports no thinking tokens, so the remote
  side counts none.

The side is the rows': remote when any row carries one of `REMOTE_FIELDS`, which AUTONMI adds to
every row exactly when the population config sets `remote`. `side` overrides it.

Nothing here imports the framework, so its tests run without it.
"""

from __future__ import annotations

from .benchmark import Benchmark

REMOTE_FIELDS: tuple[str, ...] = (
    "turns",
    "turns_failed",
    "prompt_tokens",
    "output_tokens",
    "cached_prompt_tokens",
    "usage_partial",
    "session_ended",
    "pipeline",
)
"""The fields AUTONMI adds to every row of a remote-side agent: `autonmi.agent.REMOTE_ROW_FIELDS`.
A copy, as AUTONMI 0.1.1, which this example pins, has no remote side; a test keeps the two equal
where AUTONMI has them."""

COUNTS: tuple[str, ...] = (
    "model_calls",
    "turns",
    "turns_failed",
    "prompt_tokens",
    "output_tokens",
    "cached_prompt_tokens",
    "usage_partial",
)
"""The remote-side fields that count, summed over an agent's turns: each a whole number, 0 or
more."""

EXAMPLES = 10
"""How many agents the remote-side detail names for each reason it fails."""


def remote_rows(rows: list[dict]) -> bool:
    """Whether `rows` are a remote-side run's: any row carries one of `REMOTE_FIELDS`."""
    return any(f in row for row in rows for f in REMOTE_FIELDS)


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def model_calls(bench: Benchmark, rows: list[dict], side: str | None = None) -> tuple[bool, dict]:
    """The check of the model calls over the whole campaign's rows: whether it passes, and its
    detail. `side` is "local" or "remote"; None takes it from the rows (`remote_rows`)."""
    if side is None:
        side = "remote" if remote_rows(rows) else "local"
    if side == "local":
        return _local(bench, rows)
    if side == "remote":
        return _remote(bench, rows)
    raise ValueError(f"side is 'local', 'remote' or None, not {side!r}")


def _local(bench: Benchmark, rows: list[dict]) -> tuple[bool, dict]:
    """The fleet's calls, counted by AUTONMI, against the script, with the listener's replies."""
    calls = sum(r.get("model_calls", 0) for r in rows)
    nudges = sum(r.get("nudges", 0) for r in rows)
    wrong_key_calls = sum(r.get("wrong_key_calls") or 0 for r in rows)
    scripted = sum(bench.model_calls_per_agent(len(r["sims"])) for r in rows)
    scripted += nudges + wrong_key_calls
    detail = {
        "model_calls": calls,
        "scripted": scripted,
        "nudges": nudges,
        "wrong_key_calls": wrong_key_calls,
    }
    return calls == scripted, detail


def _remote(bench: Benchmark, rows: list[dict]) -> tuple[bool, dict]:
    """The engine's calls, from AUTONMI's remote-side fields, against the script."""
    missing: dict[str, int] = {}
    examples: dict[str, list[str]] = {}

    def note(why: str, row: dict) -> None:
        names = examples.setdefault(why, [])
        if len(names) < EXAMPLES:
            names.append(str(row.get("agent_id")))

    sums = dict.fromkeys(COUNTS, 0)
    for row in rows:
        absent = [f for f in ("model_calls", *REMOTE_FIELDS) if f not in row]
        absent += [f for f in COUNTS if f in row and not _count(row[f])]
        for f in absent:
            missing[f] = missing.get(f, 0) + 1
        if absent:
            note("fields missing", row)
        for f in COUNTS:
            if _count(row.get(f)):
                sums[f] += row[f]
        if _count(row.get("turns_failed")) and row["turns_failed"]:
            note("a turn failed", row)
        if _count(row.get("usage_partial")) and row["usage_partial"]:
            note("usage missing or partial", row)

    calls = sums["model_calls"]
    nudges = sum(r.get("nudges", 0) for r in rows)
    wrong_keys = sum(len(r.get("wrong_keys") or ()) for r in rows)
    with_wrong_keys = sum(1 for r in rows if r.get("wrong_keys"))
    script = sum(bench.model_calls_per_agent(len(r["sims"])) for r in rows) + nudges
    least, most = script + with_wrong_keys, script + wrong_keys
    pipelines: dict[str, int] = {}
    for r in rows:
        if r.get("pipeline") is not None:
            pipelines[str(r["pipeline"])] = pipelines.get(str(r["pipeline"]), 0) + 1
    detail = {
        "side": "remote",
        "model_calls": calls,
        "scripted": least,
        "scripted_most": most,
        "nudges": nudges,
        "wrong_keys": wrong_keys,
        "agents_with_wrong_keys": with_wrong_keys,
        "turns": sums["turns"],
        "turns_failed": sums["turns_failed"],
        "usage_partial": sums["usage_partial"],
        "prompt_tokens": sums["prompt_tokens"],
        "output_tokens": sums["output_tokens"],
        "cached_prompt_tokens": sums["cached_prompt_tokens"],
        "sessions_ended": sum(1 for r in rows if r.get("session_ended") is True),
        "pipelines": dict(sorted(pipelines.items())),
        "thinking_tokens": None,  # the engine reports none
        "missing": dict(sorted(missing.items())),
        "examples": examples,
    }
    ok = (
        not missing
        and sums["turns_failed"] == 0
        and sums["usage_partial"] == 0
        and least <= calls <= most
    )
    return ok, detail

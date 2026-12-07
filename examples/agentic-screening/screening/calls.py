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
  reply (Dragon's agents may put several tool calls in one reply), so an agent with wrong keys
  makes at least one call more than the script and at most one per wrong key. Each agent's calls
  must lie in its own range, which is one number for an agent with no wrong key: one agent's wrong
  keys cannot hide another's calls off the script. The engine reports no thinking tokens, so the
  remote side counts none.

The detail of the local side gives the script's calls as `scripted`, which the calls must equal.
That of the remote side gives the campaign's range instead, `scripted_least` to `scripted_most`:
the sums of the agents' own ranges.

Both sides count one model call per reply, and assume that each of the script's tool calls, and each
wrong key, has a reply of its own, as the stub model's do. A model that puts two of the script's
tool calls in one reply, or a wrong key beside one of them, makes fewer calls than the check
expects, and fails it.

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
more. A row where one of them is not (None too) fails the check, under `not_whole_numbers`."""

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
    """The engine's calls, from AUTONMI's remote-side fields, against the script, agent by agent.
    The detail gives the campaign's totals: `scripted_least` and `scripted_most` bound the calls of
    the whole campaign, and `agents_off_script` counts the agents whose calls are outside their own
    range. An agent whose row lacks `model_calls` counts under `missing`, and one whose
    `model_calls` is not a whole number under `not_whole_numbers`; neither is compared with its
    script."""
    missing: dict[str, int] = {}
    not_whole: dict[str, int] = {}
    examples: dict[str, list[str]] = {}

    def note(why: str, row: dict) -> None:
        names = examples.setdefault(why, [])
        if len(names) < EXAMPLES:
            names.append(str(row.get("agent_id")))

    sums = dict.fromkeys(COUNTS, 0)
    off = 0
    for row in rows:
        absent = [f for f in ("model_calls", *REMOTE_FIELDS) if f not in row]
        for f in absent:
            missing[f] = missing.get(f, 0) + 1
        if absent:
            note("fields missing", row)
        bad = [f for f in COUNTS if f in row and not _count(row[f])]
        for f in bad:
            not_whole[f] = not_whole.get(f, 0) + 1
        if bad:
            note("fields not whole numbers", row)
        for f in COUNTS:
            if _count(row.get(f)):
                sums[f] += row[f]
        if _count(row.get("turns_failed")) and row["turns_failed"]:
            note("a turn failed", row)
        if _count(row.get("usage_partial")) and row["usage_partial"]:
            note("usage missing or partial", row)
        if _count(row.get("model_calls")):  # each agent against its own script
            keys = len(row.get("wrong_keys") or ())
            extra = row["model_calls"] - bench.model_calls_per_agent(len(row["sims"]))
            extra -= row.get("nudges", 0)
            if not min(keys, 1) <= extra <= keys:
                off += 1
                note("calls off the script", row)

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
        "scripted_least": least,
        "scripted_most": most,
        "nudges": nudges,
        "wrong_keys": wrong_keys,
        "agents_with_wrong_keys": with_wrong_keys,
        "agents_off_script": off,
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
        "not_whole_numbers": dict(sorted(not_whole.items())),
        "examples": examples,
    }
    ok = not (missing or not_whole or off or sums["turns_failed"] or sums["usage_partial"])
    return ok, detail

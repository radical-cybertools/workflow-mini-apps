"""``run.json``, the manifest of one run, written atomically."""

import json
import os
import tempfile
from pathlib import Path

# Required keys, each with what it holds.
RUN_JSON_FIELDS = {
    "run_id": "the run's id",
    "pair_id": "ties a live run to its replay",
    "mode": "live | replay | fixture",
    "planner_backend": "dict per level (coordinator, executor): the fleet's actor[:provider]",
    "label": "the name analysis groups runs by",
    "replay_of": "the run_id of the live run a replay re-ran, or null",
    "config_hash": "digest of the frozen config",
    "config_path": "the config file used",
    "seed": "the run's seed",
    "targets": "the target ids run",
    "admit": "the admission policy",
    "runtime": "concurrent | dragon",
    "allocation": "dict (cpus, gpus, gpu_name, node, job_id) from --allocation-file, or null",
    "delay": "dict (tool, target, seconds) from --delay, or null",
    "versions": "dict: python, wfMiniAPI, flowgentic, rhapsody, asyncflow, dragon (None without "
    "it), and model when live "
    "(per level: on local servers {provider: local, model, servers: [{models: [{id, root?, "
    "revision?}], vllm, error?}]}; on OpenRouter {provider: openrouter, model, pinned, "
    "allow_fallbacks}; live.describe). No filesystem path: an id or root that is an absolute "
    "path is reduced to its snapshot hash (a path with snapshots/<hash>), else its last "
    "component (live.unpathed)",
    "t_start": "wall time the run started (run_once's start, before the reference server, the "
    "runtime and the engine start): ER3's window starts here, and the deadline counts from here",
    "outcomes": "{target: outcome}",
}
# Optional: the key is absent until the run ended.
OPTIONAL_FIELDS = {"ended": "wall time the run ended"}


def _check(record: dict) -> None:
    unknown = sorted(set(record) - set(RUN_JSON_FIELDS) - set(OPTIONAL_FIELDS))
    if unknown:
        raise ValueError(f"run.json: unknown keys {unknown}")
    missing = sorted(set(RUN_JSON_FIELDS) - set(record))
    if missing:
        raise ValueError(f"run.json: missing keys {missing}")


def write_run_json(path, record: dict) -> None:
    """Write atomically: a temp file in the same directory, fsynced, then renamed over."""
    _check(record)
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_run_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mark_ended(path, outcomes: dict, t_wall: float) -> None:
    record = read_run_json(path)
    record["outcomes"] = outcomes
    record["ended"] = t_wall
    write_run_json(path, record)

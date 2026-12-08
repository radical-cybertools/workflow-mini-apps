"""The decision log: one JSON line per committed decision, flushed and fsynced, so a crash
loses at most the line being written. Replay reads it back."""

import json
import os
from pathlib import Path

RECORD_KEYS = (
    "decision_id",
    "target",
    "level",
    "agent",
    "reply",
    "index",
    "tool",
    "args",
    "evidence_ids",
    "obs_hash",
    "key",
    "attempt",
    "t_mono_ns",
    "t_wall",
    "clock_domain",
)


class DecisionLog:
    def __init__(self, path):
        self.path = Path(path)
        self._records = []
        if self.path.exists():
            self.read(self.path)  # refuses a damaged middle line before anything is cut
            self._drop_torn_tail()
            self._records = self.read(self.path)
        self._seen = {r["key"] for r in self._records}

    def _drop_torn_tail(self) -> None:
        """Cut bytes after the last newline: a record a crash left half written was never
        committed, and the next append must not run on to it."""
        data = self.path.read_bytes()
        end = data.rfind(b"\n") + 1
        if end == len(data):
            return
        with self.path.open("r+b") as f:
            f.truncate(end)
            f.flush()
            os.fsync(f.fileno())

    def append(self, rec: dict) -> None:
        missing = [k for k in RECORD_KEYS if k not in rec]
        if missing:
            raise ValueError(f"decision record lacks {missing}")
        line = json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._records.append(rec)
        self._seen.add(rec["key"])

    def seen(self, key) -> bool:
        return key in self._seen

    def records(self) -> list[dict]:
        return list(self._records)

    @staticmethod
    def read(path) -> list[dict]:
        """All records. A torn last line (no newline, invalid JSON) is skipped; an invalid line
        anywhere else raises ValueError naming its number."""
        lines = Path(path).read_text(encoding="utf-8").split("\n")
        out = []
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if n == len(lines):  # the piece after the last newline: torn by a crash
                    continue
                raise ValueError(f"{path}: line {n} is not valid JSON") from exc
        return out

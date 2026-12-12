"""Canonical bytes and digests, so a hash means the same thing on every machine."""

import hashlib
import json


def _prep(obj):
    if isinstance(obj, float):
        return obj.hex()
    if isinstance(obj, dict):
        return {str(k): _prep(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_prep(v) for v in obj]
    return obj


def canonical(obj) -> bytes:
    """Sorted keys, no spaces, floats as ``float.hex`` strings, tuples as lists."""
    return json.dumps(_prep(obj), sort_keys=True, separators=(",", ":")).encode()


def digest(obj) -> str:
    return "sha256:" + hashlib.sha256(canonical(obj)).hexdigest()

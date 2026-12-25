"""Strict JSON discipline: decode, canonical form, record dumps, stdout emission."""

from __future__ import annotations

import json
from typing import Any


def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate keys, keeping last-write-wins from ever hiding a collision."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise DuplicateKeyError(key)
        obj[key] = value
    return obj


class DuplicateKeyError(ValueError):
    """Raised by strict_loads on a JSON object with a duplicate key."""

    def __init__(self, key: str) -> None:
        super().__init__(f"duplicate object key: {key}")
        self.key = key


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {name}")


def strict_loads(text: str) -> Any:
    """Decode JSON strictly: duplicate keys and NaN/Infinity are errors."""
    return json.loads(text, object_pairs_hook=_pairs_hook, parse_constant=_reject_constant)


def canonical_json(obj: Any) -> bytes:
    """Canonical byte form: sorted keys, compact separators, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def dumps_record(obj: dict[str, Any]) -> str:
    """Render a record for disk: 2-space indent, key order as written, trailing newline."""
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def emit_json(obj: Any) -> str:
    """Render compact JSON for stdout, data only, with a trailing newline."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n"

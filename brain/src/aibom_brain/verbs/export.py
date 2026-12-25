"""brain export: dump ledger records as one JSON document or NDJSON lines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aibom_brain.jsonio import emit_json
from aibom_brain.records import read_ledger

EXPORT_KINDS = ("claims", "assessments", "proposals", "dispositions")


def run(root: Path, fmt: str = "json", kind: str | None = None) -> str:
    """Return the rendered export (already compact JSON text for both formats)."""
    ledger = read_ledger(root)
    if fmt == "ndjson":
        return _ndjson(ledger, kind)
    return emit_json(_document(ledger, kind))


def _selected(kind: str | None) -> tuple[str, ...]:
    return EXPORT_KINDS if kind is None else (kind,)


def _document(ledger: Any, kind: str | None) -> dict[str, list[dict[str, Any]]]:
    """JSON document with all four keys present; unselected kinds are empty arrays."""
    selected = set(_selected(kind))
    return {name: _records(ledger, name) if name in selected else [] for name in EXPORT_KINDS}


def _ndjson(ledger: Any, kind: str | None) -> str:
    lines = []
    for name in _selected(kind):
        for record in _records(ledger, name):
            lines.append(emit_json(record).rstrip("\n"))
    return "".join(line + "\n" for line in lines)


def _records(ledger: Any, name: str) -> list[dict[str, Any]]:
    store = ledger.store(name.removesuffix("s"))
    return [store[rid] for rid in sorted(store)]

"""brain lint: run the full lint registry over a ledger root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aibom_brain.errors import RefusalError
from aibom_brain.lint import lint


def run(root: Path) -> dict[str, Any]:
    """Clean ledger => exit-0 envelope; findings raise RefusalError (exit 3)."""
    findings = lint(root)
    if findings:
        raise RefusalError(
            f"lint found {len(findings)} finding(s) in {root}",
            findings,
        )
    return {"ok": True, "count": 0, "findings": []}

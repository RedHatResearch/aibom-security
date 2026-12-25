"""brain return: disposition a proposal back to its proposer (status "returned")."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aibom_brain.errors import ConflictError, NotFoundError
from aibom_brain.jsonio import dumps_record
from aibom_brain.records import read_ledger
from aibom_brain.verbs import (
    SCHEMA_VERSION,
    UsageError,
    now_utc,
    resolve_record,
    resolve_reviewer,
    tty_gate,
)


def run(
    root: Path,
    ref: str,
    reason: str,
    note: str,
    reviewer: str | None = None,
    yes: bool = False,
) -> dict[str, Any]:
    """Write dispositions/<pid>.json; already-accepted proposals refuse (exit 5)."""
    if not reason or not note:
        raise UsageError("--reason and --note must be nonempty")
    tty_gate(yes)
    ledger = read_ledger(root)
    pid = resolve_record(ledger, ref)
    if pid not in ledger.proposals:
        raise NotFoundError(f"unknown proposal: {ref!r}")
    status = ledger.proposal_status(pid)
    if status == "accepted":
        raise ConflictError(f"proposal {pid} is already accepted")
    if status == "returned":
        raise ConflictError(f"proposal {pid} is already returned")
    who = resolve_reviewer(reviewer, root)
    disposition = {
        "proposal": pid,
        "status": "returned",
        "reviewer": who,
        "at": now_utc(),
        "reason": reason,
        "note": note,
        "schema_version": SCHEMA_VERSION,
    }
    directory = root / "dispositions"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{pid}.json"
    path.write_text(dumps_record(disposition), encoding="utf-8")
    return {"returned": pid, "path": str(path)}

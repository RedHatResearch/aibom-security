"""brain propose: validate a proposal, mint its id, append it to the ledger."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from aibom_brain.errors import Finding, OperationalError, RefusalError
from aibom_brain.ids import proposal_id
from aibom_brain.jsonio import strict_loads
from aibom_brain.records import Ledger
from aibom_brain.validate import validate_proposal, validate_proposal_input
from aibom_brain.verbs import now_utc


def _decode_finding(path: str, message: str) -> Finding:
    """Envelope item for a strict-decode or shape failure."""
    return Finding("L-JSON-01", "", path, f"{path}: {message}", "fix the proposal JSON")


def run(root: Path, file: str) -> dict[str, Any]:
    """Append one proposal; replay of identical content is created:false, exit 0."""
    text = sys.stdin.read() if file == "-" else Path(file).read_text(encoding="utf-8")
    try:
        doc = strict_loads(text)
    except ValueError as exc:
        raise RefusalError(str(exc), [_decode_finding("$", str(exc))]) from exc
    if not isinstance(doc, dict):
        raise RefusalError(
            "proposal must be a JSON object",
            [_decode_finding("$", f"not an object: {type(doc).__name__}")],
        )
    findings = validate_proposal_input(doc)
    if findings:
        raise RefusalError(
            f"proposal failed validation with {len(findings)} finding(s)",
            [
                Finding("L-SCHEMA-01", "", f.path, f"{f.path}: {f.message}", "fix the proposal")
                for f in findings
            ],
        )
    # The CLI owns id and proposed_at: any input values are ignored, never stored.
    for field in ("id", "proposed_at"):
        doc.pop(field, None)
    doc["id"] = proposal_id(doc)
    doc["proposed_at"] = now_utc()
    stamped = validate_proposal(doc)
    if stamped:  # unreachable: stamping only adds well-formed id/proposed_at
        raise OperationalError(
            "stamped proposal failed stored-form validation: "
            + "; ".join(f"{f.path}: {f.message}" for f in stamped)
        )
    ledger = Ledger(root=root)
    created, pid, path = ledger.write_proposal(doc, pid=doc["id"])
    return {"created": created, "id": pid, "path": str(path)}

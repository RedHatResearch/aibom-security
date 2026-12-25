"""brain accept: ratify a proposal into claim and/or assessment records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aibom_brain.errors import ConflictError, NotFoundError
from aibom_brain.ids import assessment_id, claim_id
from aibom_brain.jsonio import dumps_record
from aibom_brain.records import RECORD_DIRS, Ledger, read_ledger
from aibom_brain.verbs import SCHEMA_VERSION, now_utc, resolve_record, resolve_reviewer, tty_gate


def run(root: Path, ref: str, reviewer: str | None = None, yes: bool = False) -> dict[str, Any]:
    """Mint the record(s) a proposal stands for; already-disposed proposals refuse."""
    tty_gate(yes)
    ledger = read_ledger(root)
    pid = resolve_record(ledger, ref)
    if pid not in ledger.proposals:
        raise NotFoundError(f"unknown proposal: {ref!r}")
    status = ledger.proposal_status(pid)
    if status != "pending":
        raise ConflictError(f"proposal {pid} is already {status}")
    who = resolve_reviewer(reviewer, root)
    at = now_utc()
    written = _write_accepted(root, ledger, ledger.proposals[pid], pid, who, at)
    return {
        "accepted": [pid],
        "written": [{"kind": kind, "id": rid, "path": str(path)} for kind, rid, path in written],
    }


def _write_accepted(
    root: Path,
    ledger: Ledger,
    proposal: dict[str, Any],
    pid: str,
    reviewer: str,
    at: str,
) -> list[tuple[str, str, Path]]:
    """Mint and append the accepted records; returns (kind, id, path) per record."""
    written: list[tuple[str, str, Path]] = []
    if proposal["kind"] == "assessment":
        record = _assessment_record(
            assessment_id(taken=ledger.assessments),
            proposal["claim"],
            proposal["verdict"],
            proposal["evidence"],
            reviewer,
            at,
            proposal["note"],
            pid,
            supersedes=proposal["supersedes"],
        )
        written.append(_append(root, "assessment", record))
    else:
        cid = claim_id(proposal)
        existing = ledger.claims.get(cid)
        if existing is not None:  # claims are immutable; acceptance only appends
            raise ConflictError(
                f"claim {cid} already exists; claims are immutable "
                f"(existing claim at {ledger.paths[cid]})"
            )
        claim = {
            "id": cid,
            "statement": proposal["statement"],
            "scope": proposal["scope"],
            "evidence": proposal["evidence"],
            "from_proposal": pid,
            "schema_version": SCHEMA_VERSION,
        }
        written.append(_append(root, "claim", claim))
        initial = proposal.get("assessment")
        if initial is not None:
            assessment = _assessment_record(
                assessment_id(taken=ledger.assessments),
                cid,
                initial["verdict"],
                initial["evidence"],
                reviewer,
                at,
                f"accepted with claim {cid}",
                pid,
            )
            written.append(_append(root, "assessment", assessment))
    return written


def _assessment_record(
    assessment_id: str,
    cid: str,
    verdict: str,
    evidence: list[dict[str, Any]],
    reviewer: str,
    at: str,
    note: str,
    pid: str,
    supersedes: str | None = None,
) -> dict[str, Any]:
    """One accepted assessment record."""
    return {
        "id": assessment_id,
        "claim": cid,
        "verdict": verdict,
        "supersedes": supersedes,
        "evidence": evidence,
        "reviewer": reviewer,
        "at": at,
        "note": note,
        "from_proposal": pid,
        "schema_version": SCHEMA_VERSION,
    }


def _append(root: Path, kind: str, record: dict[str, Any]) -> tuple[str, str, Path]:
    """Write one record file named by its id; an existing different record conflicts."""
    dirname = RECORD_DIRS[kind]
    directory = root / dirname
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['id']}.json"
    if path.exists():
        raise ConflictError(f"{kind} {record['id']} already exists: {path}")
    path.write_text(dumps_record(record), encoding="utf-8")
    return kind, record["id"], path

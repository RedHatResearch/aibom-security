"""brain import: bulk-ratify pre-decided records into the ledger (human-only).

Manifest shape: NDJSON — one JSON object per line, blank lines ignored. Each
line is one claim row (``statement``, ``scope``, ``evidence``,
``schema_version``) carrying an optional ``assessment`` object (``verdict``,
``evidence``, optional ``note``/``supersedes``) and an optional per-row
``reviewer`` handle; ``--file -`` reads the manifest from stdin. Per row,
import writes a claim (``from_proposal: null``) and, when the row carries an
``assessment``, an assessment whose id is content-addressed over
claim/verdict/supersedes/evidence/note/schema_version (``at`` and ``reviewer``
excluded). Reviewer precedence per row: manifest row ``reviewer`` >
``--reviewer`` flag > ``BRAIN_REVIEWER`` env > ``git config github.user`` in
the ledger root.

Atomicity: two-phase preflight-then-write. Phase 1 performs every check with
NO writes — decode all lines, validate all rows against import-input, reject
within-manifest duplicate claims, compose all records, resolve the reviewer
once, load the ledger, check every target id against the on-disk ledger (an
existing file that failed to load conflicts, and is never overwritten), and
check that each assessment's ``supersedes`` target exists and leaves the
claim's chain well-formed (the same analysis ``brain lint`` runs, applied to
the post-import state) — and collects every failing row: any failure aborts
the whole import before anything is written, with all failing rows reported
in one findings envelope.
Phase 2 writes claim then assessment per row. A mid-phase-2 disk crash can
leave a partial ledger, but re-running is safe: every id is content-addressed
and deterministic, so replay converges to ``created: false`` for whatever
landed — re-running the same manifest is a no-op (a replayed assessment keeps
its original ``reviewer`` and ``at``; both are excluded from the id and the
existing-body compare, so a differently resolved reviewer still converges).
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aibom_brain.errors import (
    ConflictError,
    Finding,
    NotFoundError,
    OperationalError,
    RefusalError,
)
from aibom_brain.ids import IMPORT_ID_EXCLUDED, claim_id, import_assessment_id
from aibom_brain.jsonio import strict_loads
from aibom_brain.records import RECORD_DIRS, analyze_chain, append_record, read_ledger
from aibom_brain.validate import validate, validate_import_input
from aibom_brain.verbs import now_utc, resolve_reviewer, tty_gate


def run(root: Path, file: str, reviewer: str | None = None, yes: bool = False) -> dict[str, Any]:
    """Import an NDJSON manifest; replay of identical content is created:false, exit 0."""
    tty_gate(yes)
    if file == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(file).read_text(encoding="utf-8")
        except OSError as exc:
            raise NotFoundError(f"cannot read manifest: {file}") from exc
    # Phase 1 — preflight, NO writes. Every failing row lands in one envelope.
    decode_findings: list[Finding] = []
    rows = list(_iter_rows(text, decode_findings))
    findings = list(decode_findings)
    valid: list[tuple[int, dict[str, Any]]] = []
    for lineno, row in rows:
        row_findings = validate_import_input(row)
        if row_findings:
            findings.extend(
                Finding(
                    "L-SCHEMA-01",
                    f"line {lineno}",
                    f.path,
                    f"{f.path}: {f.message}",
                    "fix the manifest row",
                )
                for f in row_findings
            )
        else:
            valid.append((lineno, row))
    findings.extend(_dup_findings(valid))
    if findings:
        raise RefusalError(f"manifest failed preflight with {len(findings)} finding(s)", findings)
    composed = _compose(valid, reviewer, root)
    _stamped_check(composed)
    ledger = read_ledger(root)
    plan: list[PlanRow] = []
    conflicts: list[str] = []
    for claim, assessment in composed:
        cpath = root / RECORD_DIRS["claim"] / f"{claim['id']}.json"
        claim_created = not cpath.exists()
        if not claim_created and claim["id"] not in ledger.claims:
            conflicts.append(f"claim {claim['id']} exists at {cpath} but failed to load")
        assessment_created = assessment is not None
        if assessment is not None:
            existing = ledger.assessments.get(assessment["id"])
            if existing is not None:
                if _compare_body(assessment) != _compare_body(existing):
                    conflicts.append(f"assessment {assessment['id']} exists with different content")
                else:
                    assessment_created = False
            else:
                apath = root / RECORD_DIRS["assessment"] / f"{assessment['id']}.json"
                if apath.exists():
                    conflicts.append(
                        f"assessment {assessment['id']} exists at {apath} but failed to load"
                    )
        plan.append(PlanRow(claim, assessment, claim_created, assessment_created))
    for row in plan:
        # Supersedes targets must exist and keep the chain well-formed: the
        # same analysis the read path runs (brain lint, standing) must hold
        # on the post-import ledger, checked here before any write. Rows that
        # replay existing records change nothing and are skipped.
        if row.assessment is None or not row.assessment_created:
            continue
        cid = row.claim["id"]
        mine = [
            *(a for a in ledger.assessments.values() if a["claim"] == cid),
            *(
                r.assessment
                for r in plan
                if r.assessment is not None and r.assessment_created and r.claim["id"] == cid
            ),
        ]
        chain = analyze_chain(mine)
        if chain.problem is not None:
            conflicts.append(
                f"assessment {row.assessment['id']} would leave claim "
                f"{cid} with a corrupt chain: {chain.problem}"
            )
    if conflicts:
        raise ConflictError("; ".join(conflicts))
    # Phase 2 — write claim then assessment per row; ids are deterministic.
    records: list[dict[str, Any]] = []
    created_rows = 0
    for index, row in enumerate(plan):
        if row.claim_created:
            append_record(root, "claim", row.claim)
        if row.assessment is not None and row.assessment_created:
            append_record(root, "assessment", row.assessment)
        created_rows += row.claim_created or row.assessment_created
        records.append(
            {
                "index": index,
                "claim": {"id": row.claim["id"], "created": row.claim_created},
                "assessment": (
                    {"id": row.assessment["id"], "created": row.assessment_created}
                    if row.assessment is not None
                    else None
                ),
            }
        )
    return {
        "count": len(records),
        "created": created_rows,
        "skipped": len(records) - created_rows,
        "records": records,
    }


@dataclass(slots=True)
class PlanRow:
    """One row's write plan: the minted records plus their created flags."""

    claim: dict[str, Any]
    assessment: dict[str, Any] | None
    claim_created: bool
    assessment_created: bool  # False also covers "no assessment in this row"


def _iter_rows(text: str, findings: list[Finding]) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (lineno, row) per decodable object line; bad lines append findings."""
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = strict_loads(line)
        except ValueError as exc:
            findings.append(
                Finding(
                    "L-JSON-01",
                    f"line {lineno}",
                    f"line {lineno}",
                    f"line {lineno}: {exc}",
                    "fix the manifest JSON",
                )
            )
            continue
        if not isinstance(obj, dict):
            findings.append(
                Finding(
                    "L-JSON-01",
                    f"line {lineno}",
                    f"line {lineno}",
                    f"line {lineno}: not a JSON object: {type(obj).__name__}",
                    "one JSON object per line",
                )
            )
            continue
        yield lineno, obj


def _compare_body(assessment: dict[str, Any]) -> dict[str, Any]:
    """The fields the replay compare looks at: the id's fields, nothing else."""
    return {k: v for k, v in assessment.items() if k not in IMPORT_ID_EXCLUDED}


def _dup_findings(rows: list[tuple[int, dict[str, Any]]]) -> list[Finding]:
    """One finding per row whose claim id repeats an earlier row's."""
    findings: list[Finding] = []
    seen: dict[str, int] = {}
    for lineno, row in rows:
        cid = claim_id(row)
        if cid in seen:
            findings.append(
                Finding(
                    "L-SCHEMA-01",
                    f"line {lineno}",
                    f"line {lineno}",
                    f"duplicate claim in manifest (matches line {seen[cid]})",
                    "keep one row per claim",
                )
            )
        else:
            seen[cid] = lineno
    return findings


def _compose(
    rows: list[tuple[int, dict[str, Any]]], reviewer: str | None, root: Path
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Mint stored claim/assessment pairs for validated, duplicate-free rows."""
    fallback = None
    if reviewer is not None:
        fallback = resolve_reviewer(reviewer, root)  # validates the flag even when unused
    elif any("assessment" in row and "reviewer" not in row for _, row in rows):
        fallback = resolve_reviewer(None, root)
    at = now_utc()  # one timestamp for the whole run
    composed: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for _, row in rows:
        claim = {
            "id": claim_id(row),
            "statement": row["statement"],
            "scope": row["scope"],
            "evidence": row["evidence"],
            "from_proposal": None,
            "schema_version": row["schema_version"],
        }
        initial = row.get("assessment")
        assessment = (
            None if initial is None else _assessment(row, initial, claim["id"], fallback, at)
        )
        composed.append((claim, assessment))
    return composed


def _assessment(
    row: dict[str, Any],
    initial: dict[str, Any],
    cid: str,
    fallback: str | None,
    at: str,
) -> dict[str, Any]:
    """One assessment record minted from a manifest row's ``assessment`` object."""
    # Row reviewer is schema-validated (import-input pins REVIEWER_PATTERN);
    # absent reviewers take the fallback resolved once in _compose.
    resolved = row.get("reviewer", fallback)
    note = initial.get("note")
    if note is None:
        note = f"imported with claim {cid}"
    return {
        "id": import_assessment_id(
            {
                "claim": cid,
                "verdict": initial["verdict"],
                "supersedes": initial.get("supersedes"),
                "evidence": initial["evidence"],
                "note": note,
                "schema_version": row["schema_version"],
            }
        ),
        "claim": cid,
        "verdict": initial["verdict"],
        "supersedes": initial.get("supersedes"),
        "evidence": initial["evidence"],
        "reviewer": resolved,
        "at": at,
        "note": note,
        "from_proposal": None,
        "schema_version": row["schema_version"],
    }


def _stamped_check(composed: list[tuple[dict[str, Any], dict[str, Any] | None]]) -> None:
    """Composed records must satisfy their stored-form schemas before writing."""
    for claim, assessment in composed:
        findings = validate(claim, "claim")
        if assessment is not None:
            findings = [*findings, *validate(assessment, "assessment")]
        if findings:  # unreachable: composition only assembles schema-valid fields
            raise OperationalError(
                "composed record failed stored-form validation: "
                + "; ".join(f"{f.path}: {f.message}" for f in findings)
            )

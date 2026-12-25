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
NO writes — decode all lines, validate all rows against import-input, compose
all records, reject within-manifest duplicate claims, resolve the reviewer
once, load the ledger, and compare existing claim/assessment files — and
collects every failing row: any failure aborts the whole import before
anything is written, with all failing rows reported in one findings envelope.
Phase 2 writes claim then assessment per row. A mid-phase-2 disk crash can
leave a partial ledger, but re-running is safe: every id is content-addressed
and deterministic, so replay converges to ``created: false`` for whatever
landed — re-running the same manifest is a no-op.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from aibom_brain.errors import (
    ConflictError,
    Finding,
    NotFoundError,
    OperationalError,
    RefusalError,
)
from aibom_brain.ids import claim_id, import_assessment_id
from aibom_brain.jsonio import strict_loads
from aibom_brain.records import append_record, read_ledger
from aibom_brain.validate import validate, validate_import_input
from aibom_brain.verbs import REVIEWER_PATTERN, now_utc, resolve_reviewer, tty_gate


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
    findings = [
        *decode_findings,
        *(
            Finding(
                "L-SCHEMA-01",
                f"line {lineno}",
                f.path,
                f"{f.path}: {f.message}",
                "fix the manifest row",
            )
            for lineno, row in rows
            for f in validate_import_input(row)
        ),
    ]
    if findings:
        raise RefusalError(f"manifest failed preflight with {len(findings)} finding(s)", findings)
    composed = _compose(rows, reviewer, root)
    _stamped_check(composed)
    ledger = read_ledger(root)
    plan: list[tuple[dict[str, Any], dict[str, Any] | None, bool, bool]] = []
    for claim, assessment in composed:
        claim_created = claim["id"] not in ledger.claims
        assessment_created = assessment is not None
        if assessment is not None:
            existing = ledger.assessments.get(assessment["id"])
            if existing is not None:
                body = {k: v for k, v in assessment.items() if k != "at"}
                existing_body = {k: v for k, v in existing.items() if k != "at"}
                if body != existing_body:
                    raise ConflictError(
                        f"assessment {assessment['id']} exists with different content"
                    )
                assessment_created = False
        plan.append((claim, assessment, claim_created, assessment_created))
    # Phase 2 — write claim then assessment per row; ids are deterministic.
    records: list[dict[str, Any]] = []
    created_rows = 0
    for index, (claim, assessment, claim_created, assessment_created) in enumerate(plan):
        if claim_created:
            append_record(root, "claim", claim)
        if assessment is not None and assessment_created:
            append_record(root, "assessment", assessment)
        row_created = claim_created or assessment_created
        created_rows += row_created
        records.append(
            {
                "index": index,
                "claim": {"id": claim["id"], "created": claim_created},
                "assessment": (
                    {"id": assessment["id"], "created": assessment_created}
                    if assessment is not None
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


def _compose(
    rows: list[tuple[int, dict[str, Any]]], flag: str | None, root: Path
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Mint stored claim/assessment pairs; duplicate claims refuse (exit 3)."""
    composed_rows: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    seen: dict[str, int] = {}
    dup_findings: list[Finding] = []
    for lineno, row in rows:
        cid = claim_id(row)
        if cid in seen:
            dup_findings.append(
                Finding(
                    "L-SCHEMA-01",
                    f"line {lineno}",
                    f"line {lineno}",
                    f"duplicate claim in manifest (matches line {seen[cid]})",
                    "keep one row per claim",
                )
            )
            continue
        seen[cid] = lineno
        composed_rows.append(
            (
                lineno,
                row,
                {
                    "id": cid,
                    "statement": row["statement"],
                    "scope": row["scope"],
                    "evidence": row["evidence"],
                    "from_proposal": None,
                    "schema_version": row["schema_version"],
                },
            )
        )
    if dup_findings:
        raise RefusalError(
            f"manifest failed preflight with {len(dup_findings)} finding(s)", dup_findings
        )
    needs_fallback = any(
        "assessment" in row and "reviewer" not in row for _, row, _ in composed_rows
    )
    fallback = resolve_reviewer(flag, root) if needs_fallback else None
    at = now_utc()  # one timestamp for the whole run
    composed: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for lineno, row, claim in composed_rows:
        initial = row.get("assessment")
        assessment = (
            None
            if initial is None
            else _assessment(row, initial, claim["id"], fallback, at, lineno)
        )
        composed.append((claim, assessment))
    return composed


def _assessment(
    row: dict[str, Any],
    initial: dict[str, Any],
    cid: str,
    fallback: str | None,
    at: str,
    lineno: int,
) -> dict[str, Any]:
    """One assessment record minted from a manifest row's ``assessment`` object."""
    resolved = row.get("reviewer")
    if resolved is None:
        resolved = fallback  # resolved once in _compose for exactly this case
    elif not REVIEWER_PATTERN.fullmatch(resolved):
        # Unreachable: import-input pins the same pattern; kept as a safety net.
        raise RefusalError(
            f"line {lineno}: invalid reviewer",
            [
                Finding(
                    "L-SCHEMA-01",
                    f"line {lineno}",
                    f"line {lineno}",
                    f"line {lineno}: reviewer {resolved!r} must match ^[A-Za-z0-9-]+$",
                    "slug the reviewer handle",
                )
            ],
        )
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

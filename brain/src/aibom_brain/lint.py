"""Lint registry: every rule fails closed, collects all findings, never writes."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from importlib import resources
from pathlib import Path
from typing import Any

from aibom_brain.errors import Finding, OperationalError
from aibom_brain.jsonio import canonical_json, strict_loads
from aibom_brain.records import Ledger, analyze_chain, chain_rule, run_git

__all__ = ["RULES", "Finding", "lint", "sort_findings"]

RULES: tuple[str, ...] = (
    "L-JSON-01",
    "L-SCHEMA-01",
    "L-SCHEMA-02",
    "L-ID-01",
    "L-ID-02",
    "L-REF-01",
    "L-REF-02",
    "L-CHAIN-01",
    "L-CHAIN-02",
    "L-CHAIN-03",
    "L-DISP-01",
    "L-GIT-01",
    "L-GIT-02",
    "L-GIT-03",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}


def sort_findings(findings: Iterable[Finding]) -> list[Finding]:
    """Stable order: by rule registry order, then path."""
    return sorted(findings, key=lambda f: (_RULE_ORDER.get(f.rule, len(RULES)), f.path))


_REMEDIATIONS = {
    "L-CHAIN-01": "break the supersedes cycle",
    "L-CHAIN-02": "keep one successor per assessment",
    "L-CHAIN-03": "keep a single root and a single tip per claim",
    "L-REF-01": "add the referenced record or fix the reference",
}

_RECORD_DIRS = ("claims", "assessments", "proposals", "dispositions")


def lint(root: Path) -> list[Finding]:
    """Collect every lint finding for the ledger at ``root``. Never writes."""
    findings: list[Finding] = []
    ledger = Ledger.load(root)
    kinds = ("claim", "assessment", "proposal", "disposition")

    # L-JSON-01 / L-SCHEMA-01: files that failed strict decode or their schema
    for error in ledger.load_errors:
        rel = error.path.relative_to(root)
        record_id = error.path.stem
        if error.json_error is not None:
            findings.append(
                Finding(
                    "L-JSON-01",
                    record_id,
                    str(rel),
                    error.json_error,
                    "fix the file to be strictly decodable JSON",
                )
            )
        for vf in error.schema_findings:
            findings.append(
                Finding(
                    "L-SCHEMA-01",
                    record_id,
                    str(rel),
                    f"{vf.path}: {vf.message}",
                    f"edit the record to conform to the {record_id} schema",
                )
            )

    # L-SCHEMA-02: packaged schemas vs the ledger's schemas/ copy
    findings.extend(_schema_drift(root))

    # L-ID-01 / L-ID-02
    for kind, record, path in _stores(ledger, kinds):
        rel = path.relative_to(root)
        rid = record["id"] if kind != "disposition" else record["proposal"]
        if path.name != f"{rid}.json":
            suffix = " (dispositions are named by proposal id)" if kind == "disposition" else ""
            findings.append(
                Finding(
                    "L-ID-02",
                    rid,
                    str(rel),
                    f"filename {path.name} does not match record id {rid}",
                    "rename the file to match the record id" + suffix,
                )
            )
    # duplicates the loader already caught (a duplicate id never reaches the store)
    for _kind, rid, dup_path in ledger.duplicates:
        first = ledger.paths[rid].relative_to(root)
        findings.append(
            Finding(
                "L-ID-01",
                rid,
                str(dup_path.relative_to(root)),
                f"duplicate id {rid} (first record at {first})",
                "remove or re-mint one of the colliding records",
            )
        )

    # L-REF-01 / L-REF-02
    claim_ids = set(ledger.claims)
    assessment_ids = set(ledger.assessments)
    for record in sorted(ledger.claims.values(), key=lambda r: r["id"]):
        path = ledger.paths[record["id"]]
        rel = str(path.relative_to(root))
        if record.get("supersedes") is not None and record["supersedes"] not in claim_ids:
            findings.append(_ref01(record["id"], rel, f"supersedes {record['supersedes']}"))
        pid = record.get("from_proposal")
        proposal = ledger.proposals.get(pid)
        if pid is not None and proposal is None:
            findings.append(_ref01(record["id"], rel, f"from_proposal {pid}"))
        elif proposal is not None and proposal.get("kind") != "claim":
            findings.append(
                Finding(
                    "L-REF-02",
                    record["id"],
                    rel,
                    f"from_proposal {record['from_proposal']} is a {proposal['kind']} proposal",
                    "point from_proposal at the claim proposal it came from",
                )
            )
    for record in sorted(ledger.assessments.values(), key=lambda r: r["id"]):
        path = ledger.paths[record["id"]]
        rel = str(path.relative_to(root))
        if record["claim"] not in claim_ids:
            findings.append(_ref01(record["id"], rel, f"claim {record['claim']}"))
        if record["supersedes"] is not None and record["supersedes"] not in assessment_ids:
            findings.append(_ref01(record["id"], rel, f"supersedes {record['supersedes']}"))
        proposal = ledger.proposals.get(record["from_proposal"])
        if record["from_proposal"] is not None and proposal is None:
            findings.append(_ref01(record["id"], rel, f"from_proposal {record['from_proposal']}"))
        elif proposal is not None and proposal.get("kind") != "assessment":
            findings.append(
                Finding(
                    "L-REF-02",
                    record["id"],
                    rel,
                    f"from_proposal {record['from_proposal']} is a {proposal['kind']} proposal",
                    "point from_proposal at the assessment proposal it came from",
                )
            )
        predecessor = ledger.assessments.get(record["supersedes"])
        if predecessor is not None and predecessor["claim"] != record["claim"]:
            findings.append(
                Finding(
                    "L-REF-02",
                    record["id"],
                    rel,
                    f"supersedes {record['supersedes']} belongs to claim {predecessor['claim']}",
                    "supersede an assessment on the same claim",
                )
            )
    for record in sorted(ledger.dispositions.values(), key=lambda r: r["proposal"]):
        path = ledger.paths[record["proposal"]]
        rel = str(path.relative_to(root))
        if record["proposal"] not in ledger.proposals:
            findings.append(_ref01(record["proposal"], rel, "proposal"))

    # L-CHAIN-*: structural chain analysis per claim
    for claim_id in sorted(ledger.claims):
        chain = ledger.chain(claim_id)
        if chain.problem is None:
            continue
        rule = chain_rule(chain.problem)
        findings.append(
            Finding(
                rule,
                claim_id,
                str(ledger.paths[claim_id].relative_to(root)),
                chain.problem,
                _REMEDIATIONS[rule],
            )
        )
    # assessments grouped by claim even when the claim record itself is missing
    orphans: dict[str, list[dict[str, Any]]] = {}
    for record in ledger.assessments.values():
        if record["claim"] not in ledger.claims:
            orphans.setdefault(record["claim"], []).append(record)
    for claim_id, mine in sorted(orphans.items()):
        chain = analyze_chain(mine)
        if chain.problem is not None:
            findings.append(
                Finding(
                    chain_rule(chain.problem),
                    claim_id,
                    "",
                    chain.problem,
                    _REMEDIATIONS[chain_rule(chain.problem)],
                )
            )

    # L-DISP-01: proposal both accepted and returned
    for pid in sorted(ledger.proposals):
        accepted = any(
            record.get("from_proposal") == pid
            for record in list(ledger.assessments.values()) + list(ledger.claims.values())
        )
        if accepted and pid in ledger.dispositions:
            findings.append(
                Finding(
                    "L-DISP-01",
                    pid,
                    str(ledger.paths[pid].relative_to(root)),
                    "proposal is both accepted and returned",
                    "remove the disposition or the from_proposal link",
                )
            )

    # L-GIT-01/02/03
    findings.extend(_git_findings(root))

    return sort_findings(findings)


def _stores(ledger: Ledger, kinds: tuple[str, ...]) -> list[tuple[str, dict[str, Any], Path]]:
    out: list[tuple[str, dict[str, Any], Path]] = []
    for kind in kinds:
        store = ledger.store(kind)
        for rid in sorted(store):
            out.append((kind, store[rid], ledger.paths[rid]))
    return out


def _ref01(rid: str, rel: str, what: str) -> Finding:
    return Finding(
        "L-REF-01",
        rid,
        rel,
        f"unresolvable reference: {what}",
        "add the referenced record or fix the reference",
    )


def _schema_drift(root: Path) -> list[Finding]:
    """L-SCHEMA-02: the ledger's schemas/ copy must byte-match the packaged schemas."""
    package_dir = resources.files("aibom_brain").joinpath("schemas")
    ledger_schemas = root / "schemas"
    if not ledger_schemas.is_dir():
        return []
    findings: list[Finding] = []
    names = sorted(p.name for p in package_dir.iterdir())
    for schema_name in names:
        packaged_text = package_dir.joinpath(schema_name).read_text(encoding="utf-8")
        target = ledger_schemas / schema_name
        if not target.is_file():
            findings.append(
                Finding(
                    "L-SCHEMA-02",
                    "",
                    f"schemas/{schema_name}",
                    "schema file missing from ledger schemas/ copy",
                    "copy the packaged schema into the ledger",
                )
            )
            continue
        try:
            local_text = target.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append(
                Finding(
                    "L-SCHEMA-02",
                    "",
                    f"schemas/{schema_name}",
                    f"unreadable ledger schema copy: {exc}",
                    "copy the packaged schema into the ledger",
                )
            )
            continue
        if canonical_json(strict_loads(local_text)) != canonical_json(json.loads(packaged_text)):
            findings.append(
                Finding(
                    "L-SCHEMA-02",
                    "",
                    f"schemas/{schema_name}",
                    "ledger schemas/ copy differs from the packaged schema",
                    "copy the packaged schema into the ledger",
                )
            )
    for extra in sorted(ledger_schemas.glob("*.schema.json")):
        if extra.name not in names:
            findings.append(
                Finding(
                    "L-SCHEMA-02",
                    "",
                    f"schemas/{extra.name}",
                    "ledger schemas/ copy has a file the package does not",
                    "copy the packaged schema into the ledger",
                )
            )
    return findings


def _git_findings(root: Path) -> list[Finding]:
    """L-GIT-01/02/03: append-only discipline enforced through Git."""
    is_repo = run_git(root, "rev-parse", "--is-inside-work-tree")
    if is_repo.returncode != 0 or is_repo.stdout.strip() != "true":
        return [
            Finding(
                "L-GIT-01",
                "",
                str(root),
                "ledger root is not a Git repository",
                "git init the ledger root and commit every record",
            )
        ]
    findings: list[Finding] = []
    status = run_git(root, "status", "--porcelain", "--", *_RECORD_DIRS)
    if status.returncode != 0:
        raise OperationalError(f"git status failed in {root}: {status.stderr.strip()}")
    for line in status.stdout.splitlines():
        code, name = line[:2], line[3:]
        findings.append(
            Finding(
                "L-GIT-03",
                "",
                name,
                f"uncommitted change ({code.strip()}) to append-only record",
                "commit the ledger change; never leave record edits uncommitted",
            )
        )
    log = run_git(root, "log", "--name-status", "--format=%H", "--", *_RECORD_DIRS)
    if log.returncode != 0 and "does not have any commits yet" not in log.stderr:
        raise OperationalError(f"git log failed in {root}: {log.stderr.strip()}")
    current_commit = ""
    for line in log.stdout.splitlines():
        if not line:
            continue
        if re.fullmatch(r"[0-9a-f]{40}", line):
            current_commit = line
            continue
        status_code, _, name = line.partition("\t")
        if status_code and status_code[0] in "MDR":
            findings.append(
                Finding(
                    "L-GIT-02",
                    "",
                    name,
                    f"history {current_commit[:12]} shows {status_code} on append-only record",
                    "rewrite history to make the ledger append-only",
                )
            )
    return findings

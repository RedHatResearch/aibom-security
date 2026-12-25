"""Ledger loading, derived standing, proposal status, and proposal writing."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aibom_brain import validate
from aibom_brain.errors import ConflictError, Finding, NotFoundError, RefusalError
from aibom_brain.ids import resolve_prefix
from aibom_brain.jsonio import DuplicateKeyError, dumps_record, strict_loads

__all__ = [
    "RECORD_DIRS",
    "Chain",
    "Ledger",
    "LoadError",
    "analyze_chain",
    "append_record",
    "chain_rule",
    "git_available",
    "read_ledger",
    "run_git",
]

RECORD_DIRS: dict[str, str] = {
    "claim": "claims",
    "assessment": "assessments",
    "proposal": "proposals",
    "disposition": "dispositions",
}


@dataclass(frozen=True, slots=True)
class LoadError:
    """A record file that failed strict decode or schema validation."""

    path: Path
    json_error: str | None = None
    schema_findings: list[validate.SchemaFinding] = field(default_factory=list)


@dataclass(slots=True)
class Chain:
    """The supersedes chain for one claim: ordered root-to-tip if well-formed."""

    ordered: list[dict[str, Any]] | None = None
    problem: str | None = None  # fork / cycle / multi-tip / multi-root / dangling


@dataclass(slots=True)
class Ledger:
    """Append-only ledger loaded from a root directory. Never mutates files on read."""

    root: Path
    claims: dict[str, dict[str, Any]] = field(default_factory=dict)
    assessments: dict[str, dict[str, Any]] = field(default_factory=dict)
    proposals: dict[str, dict[str, Any]] = field(default_factory=dict)
    dispositions: dict[str, dict[str, Any]] = field(default_factory=dict)
    load_errors: list[LoadError] = field(default_factory=list)
    paths: dict[str, Path] = field(default_factory=dict)  # record id -> file path
    duplicates: list[tuple[str, str, Path]] = field(
        default_factory=list
    )  # (kind, id, path) of files reusing a stored id
    _chains: dict[str, Chain] = field(default_factory=dict)  # claim id -> chain analysis

    @classmethod
    def load(cls, root: Path) -> Ledger:
        """Load all four record dirs. Missing dirs are simply absent records."""
        ledger = cls(root=root)
        for kind, dirname in RECORD_DIRS.items():
            directory = root / dirname
            if not directory.is_dir():
                continue
            store = ledger.store(kind)
            for path in sorted(directory.glob("*.json")):
                ledger._load_file(path, kind, store)
        return ledger

    def store(self, kind: str) -> dict[str, dict[str, Any]]:
        """The record map for a kind ("claim" -> self.claims, ...)."""
        return getattr(self, f"{kind}s")

    def _load_file(self, path: Path, kind: str, store: dict[str, dict[str, Any]]) -> None:
        try:
            record = strict_loads(path.read_text(encoding="utf-8"))
        except (DuplicateKeyError, ValueError) as exc:
            self.load_errors.append(LoadError(path=path, json_error=str(exc)))
            return
        if not isinstance(record, dict):
            self.load_errors.append(LoadError(path=path, json_error="record is not a JSON object"))
            return
        findings = validate.validate(record, kind)
        if findings:
            self.load_errors.append(LoadError(path=path, schema_findings=findings))
            return
        record_id = record["id"] if kind != "disposition" else record["proposal"]
        if record_id in store:
            self.duplicates.append((kind, record_id, path))
        store[record_id] = record
        self.paths[record_id] = path

    # -- derived state ----------------------------------------------------

    def claim_ids(self) -> list[str]:
        return sorted(self.claims)

    def standing(self, claim_id: str) -> str:
        """Standing: unassessed, or the tip verdict; invalid chains refuse (exit 3)."""
        chain = self.chain(claim_id)
        if chain.problem is not None:
            raise RefusalError(
                f"corrupt supersedes chain for claim {claim_id}: {chain.problem}",
                [
                    Finding(
                        rule=chain_rule(chain.problem),
                        record_id=claim_id,
                        path=str(self.paths.get(claim_id, self.root / "claims")),
                        detail=chain.problem,
                        remediation="",
                    )
                ],
            )
        if not chain.ordered:
            return "unassessed"
        return chain.ordered[-1]["verdict"]

    def chain(self, claim_id: str) -> Chain:
        """Analyze a claim's supersedes chain; cached per claim."""
        cached = self._chains.get(claim_id)
        if cached is not None:
            return cached
        mine = [a for a in self.assessments.values() if a["claim"] == claim_id]
        chain = analyze_chain(mine)
        self._chains[claim_id] = chain
        return chain

    def proposal_status(self, pid: str) -> str:
        """Derived: accepted (from_proposal hit) > returned (disposition) > pending."""
        accepted = any(
            record.get("from_proposal") == pid
            for record in (*self.assessments.values(), *self.claims.values())
        )
        if accepted:
            return "accepted"
        if pid in self.dispositions:
            return "returned"
        return "pending"

    def all_ids(self) -> list[str]:
        """Every addressable id: claims, assessments, proposals (dispositions share p-ids)."""
        return (
            list(self.claims)
            + list(self.assessments)
            + list(self.proposals)
            + [pid for pid in self.dispositions if pid not in self.proposals]
        )

    def find(self, prefix: str) -> tuple[str, list[str]]:
        """Resolve an id or prefix to (id, []); ("", matches) when ambiguous."""
        return resolve_prefix(self.all_ids(), prefix)

    # -- writing (propose verb helper) --------------------------------------

    def write_proposal(self, doc: dict[str, Any], *, pid: str) -> tuple[bool, str, Path]:
        """Append a proposal. Identical replay => (False, id, path); divergence => ConflictError."""
        target = self.root / "proposals" / f"{pid}.json"
        if target.exists():
            existing = strict_loads(target.read_text(encoding="utf-8"))
            replay_body = {k: v for k, v in doc.items() if k != "proposed_at"}
            existing_body = {k: v for k, v in existing.items() if k != "proposed_at"}
            if replay_body == existing_body:
                return False, existing.get("id", pid), target
            raise ConflictError(f"proposal {pid} exists with different content: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        record = dict(doc)
        record.setdefault("id", pid)
        target.write_text(dumps_record(record), encoding="utf-8")
        return True, pid, target


def analyze_chain(mine: list[dict[str, Any]]) -> Chain:
    """Find the root->tip order of one claim's assessments; any defect is a problem."""
    by_id = {a["id"]: a for a in mine}
    if any(a["supersedes"] is not None and a["supersedes"] not in by_id for a in mine):
        return Chain(problem="dangling supersedes")
    successors: dict[str | None, list[str]] = {}
    for assessment in mine:
        successors.setdefault(assessment["supersedes"], []).append(assessment["id"])
    roots = successors.get(None, [])
    if not roots:
        if mine:
            # no root and no dangling target: following predecessors must loop
            return Chain(problem="cycle")
        return Chain()
    if len(roots) > 1:
        return Chain(problem="multiple roots")
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    current: str | None = roots[0]
    while current is not None:
        if current in seen:
            return Chain(problem="cycle")
        seen.add(current)
        ordered.append(by_id[current])
        children = successors.get(current, [])
        if len(children) > 1:
            return Chain(problem="fork")
        current = children[0] if children else None
    tips = [a["id"] for a in mine if not successors.get(a["id"])]
    if len(tips) > 1:
        return Chain(problem="multi-tip")
    return Chain(ordered=ordered)


_CHAIN_RULES = {
    "cycle": "L-CHAIN-01",
    "fork": "L-CHAIN-02",
    "multi-tip": "L-CHAIN-03",
    "multiple roots": "L-CHAIN-03",
    "dangling supersedes": "L-REF-01",
}


def chain_rule(problem: str) -> str:
    """Map a chain-analysis problem to its lint rule id (L-CHAIN-01 on unknowns)."""
    return _CHAIN_RULES.get(problem, "L-CHAIN-01")


def read_ledger(root: Path) -> Ledger:
    """Load and return the ledger; missing claims/ dir is NotFound for read verbs."""
    if not (root / "claims").is_dir():
        raise NotFoundError(f"no claims directory under root: {root}")
    return Ledger.load(root)


def append_record(root: Path, kind: str, record: dict[str, Any]) -> Path:
    """Write one record file named by its id; an existing different record conflicts."""
    dirname = RECORD_DIRS[kind]
    directory = root / dirname
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['id']}.json"
    if path.exists():
        raise ConflictError(f"{kind} {record['id']} already exists: {path}")
    path.write_text(dumps_record(record), encoding="utf-8")
    return path


def run_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run git in the ledger root; the caller interprets the result."""
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def git_available(root: Path) -> bool:
    """True when ``root`` sits inside a Git repository (read verbs never require it)."""
    result = run_git(root, "rev-parse", "--is-inside-work-tree")
    return result.returncode == 0 and result.stdout.strip() == "true"

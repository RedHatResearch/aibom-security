"""Verb modules: one per command. Handlers print their payload and raise.

Only cli.py maps exceptions to exit codes; verbs raise errors.* (or UsageError
below) and never call sys.exit themselves.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aibom_brain.errors import BrainError, NotFoundError
from aibom_brain.ids import claim_id
from aibom_brain.records import Ledger, run_git

SCHEMA_VERSION = "1.0.0"
REVIEWER_PATTERN = re.compile(r"^[A-Za-z0-9-]+$")
# Derived standing values, one home: list.py re-exports for cli.py, schema.py
# builds its cli.json enum from it.
STANDINGS = ("unassessed", "supported", "contradicted", "inconclusive")


class UsageError(BrainError):
    """Usage failure raised by verbs (TTY gate, unresolvable reviewer); exit 2."""

    exit_code = 2


def now_utc() -> str:
    """UTC Z timestamp for CLI-generated fields; tests monkeypatch the verb binding."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def tty_gate(yes: bool) -> None:
    """Human confirmation gate: refuse non-TTY stdin unless ``--yes``."""
    if not yes and not sys.stdin.isatty():
        raise UsageError("stdin is not a TTY; pass --yes to confirm")


def resolve_reviewer(flag: str | None, root: Path) -> str:
    """--reviewer flag > BRAIN_REVIEWER env > git config github.user in the ledger."""
    reviewer = flag or os.environ.get("BRAIN_REVIEWER")
    if not reviewer:
        reviewer = _git_github_user(root)
    if not reviewer:
        raise UsageError(
            "no reviewer resolved: pass --reviewer, set BRAIN_REVIEWER, "
            "or set git config github.user"
        )
    if not REVIEWER_PATTERN.fullmatch(reviewer):
        raise UsageError(f"reviewer {reviewer!r} must match ^[A-Za-z0-9-]+$")
    return reviewer


def _git_github_user(root: Path) -> str | None:
    """github.user from the ledger root's Git config; None when unset or git missing."""
    try:
        result = run_git(root, "config", "--get", "github.user")
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def resolve_record(ledger: Ledger, ref: str) -> str:
    """Resolve an id-or-prefix to a record id; NotFoundError when unusable."""
    try:
        rid, matches = ledger.find(ref)
    except ValueError as exc:
        raise NotFoundError(str(exc)) from exc
    if rid:
        return rid
    if matches:
        raise NotFoundError(f"ambiguous prefix {ref!r}: {', '.join(matches)}")
    raise NotFoundError(f"unknown id or prefix: {ref!r}")


def proposal_matches_claim(proposal: dict[str, Any], cid: str) -> bool:
    """Does the proposal target this claim?

    Assessment proposals name the claim; claim proposals hash to it (the claim
    card id is content-addressed over the same fields the proposal carries).
    """
    if proposal["kind"] == "assessment":
        return proposal["claim"] == cid
    return claim_id(proposal) == cid

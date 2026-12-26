"""Record id minting and prefix resolution."""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Iterable, Mapping
from typing import Any

from aibom_brain.jsonio import canonical_json

ID_PATTERNS: dict[str, re.Pattern[str]] = {
    "claim": re.compile(r"^c-[0-9a-f]{12}$"),
    "assessment": re.compile(r"^a-[0-9a-f]{12}$"),
    "proposal": re.compile(r"^p-[0-9a-f]{12}$"),
    "disposition": re.compile(r"^p-[0-9a-f]{12}$"),  # files keyed by proposal id
}

_ASSESSMENT_RETRIES = 8


def claim_id(fields: Mapping[str, Any]) -> str:
    """Content-addressed: same statement/scope/evidence/schema_version => same id."""
    digest = hashlib.sha256(
        canonical_json(
            {
                "statement": fields["statement"],
                "scope": fields["scope"],
                "evidence": fields["evidence"],
                "schema_version": fields["schema_version"],
            }
        )
    ).hexdigest()
    return f"c-{digest[:12]}"


def proposal_id(doc: Mapping[str, Any]) -> str:
    """Content-addressed over the doc minus id and proposed_at (retries converge)."""
    body = {key: value for key, value in doc.items() if key not in ("id", "proposed_at")}
    digest = hashlib.sha256(canonical_json(body)).hexdigest()
    return f"p-{digest[:12]}"


def assessment_id(rng: Any = None, taken: Iterable[str] = ()) -> str:
    """Mint a fresh random assessment id, retrying against a taken-set (bounded)."""
    token = rng if rng is not None else secrets
    taken_set = set(taken)
    for _ in range(_ASSESSMENT_RETRIES):
        candidate = f"a-{token.token_hex(6)}"
        if candidate not in taken_set:
            return candidate
    raise RuntimeError(f"assessment id minting exhausted {_ASSESSMENT_RETRIES} attempts")


#: fields excluded from the import assessment id: the id is stable across
# replay time (at) and reviewer, so re-importing a manifest converges.
IMPORT_ID_EXCLUDED = ("at", "reviewer")

#: fields hashed into the import assessment id; kept in sync with the stored
# assessment schema minus IMPORT_ID_EXCLUDED.
IMPORT_ID_FIELDS = (
    "claim",
    "verdict",
    "supersedes",
    "evidence",
    "note",
    "schema_version",
)


def import_assessment_id(fields: Mapping[str, Any]) -> str:
    """Content-addressed import assessment id, excluding ``at`` and ``reviewer``.

    Hashes IMPORT_ID_FIELDS so the same ratification decision converges to the
    same id on replay (idempotency).
    """
    digest = hashlib.sha256(
        canonical_json({name: fields[name] for name in IMPORT_ID_FIELDS})
    ).hexdigest()
    return f"a-{digest[:12]}"


_PREFIX_RE = re.compile(r"^([cap])-")


def resolve_prefix(records_index: Iterable[str], prefix: str) -> tuple[str, list[str]]:
    """Resolve an id prefix to (id, []) or raise; returns ("", matches) when ambiguous.

    The prefix must carry its type letter (``c-``/``a-``/``p-``); a bare hex or
    unknown-letter prefix is an error. Raises ValueError on an unusable prefix —
    callers translate to NotFoundError with the match list on stderr.
    """
    if not _PREFIX_RE.match(prefix):
        raise ValueError(f"prefix must start with a type letter: {prefix!r}")
    matches = sorted(rid for rid in records_index if rid.startswith(prefix))
    if len(matches) == 1:
        return matches[0], []
    return "", matches

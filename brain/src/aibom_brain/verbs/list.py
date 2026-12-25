"""brain list: enumerate claims with derived standing and pending-proposal flag."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aibom_brain.records import read_ledger
from aibom_brain.verbs import STANDINGS, proposal_matches_claim

__all__ = ["STANDINGS", "run"]


def run(
    root: Path,
    source: str | None = None,
    standing: str | None = None,
    has_pending: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """List claims sorted by id, filtered, paginated; corrupt chains fail closed."""
    ledger = read_ledger(root)
    items: list[dict[str, Any]] = []
    for cid in ledger.claim_ids():
        record = ledger.claims[cid]
        if source is not None and not _matches_source(record, source):
            continue
        claim_standing = ledger.standing(cid)  # RefusalError exit 3 on corrupt chain
        if standing is not None and claim_standing != standing:
            continue
        pending = [
            proposal
            for proposal in ledger.proposals.values()
            if proposal_matches_claim(proposal, cid)
            and ledger.proposal_status(str(proposal["id"])) == "pending"
        ]
        if has_pending and not pending:
            continue
        items.append(
            {
                "id": cid,
                "statement": record["statement"],
                "standing": claim_standing,
                "pending": bool(pending),
            }
        )
    total = len(items)
    window = items if limit == 0 else items[offset : offset + limit]
    return {
        "items": window,
        "total": total,
        "limit": limit,
        "offset": offset,
        "truncated": len(window) < total,
    }


def _matches_source(record: dict[str, Any], source: str) -> bool:
    """--source matches as a substring of any evidence[].source."""
    return any(source in item["source"] for item in record["evidence"])

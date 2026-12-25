"""brain show: full record view for a claim, assessment, or proposal id."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aibom_brain.errors import NotFoundError
from aibom_brain.records import read_ledger
from aibom_brain.verbs import proposal_matches_claim, resolve_record


def run(root: Path, ref: str) -> dict[str, Any]:
    """Resolve an id or typed prefix and render its view; corrupt chains fail closed."""
    ledger = read_ledger(root)
    rid = resolve_record(ledger, ref)
    if rid in ledger.claims:
        return _claim_view(ledger, rid)
    if rid in ledger.assessments:
        return {
            "assessment": ledger.assessments[rid],
            "claim": ledger.claims.get(ledger.assessments[rid]["claim"]),
        }
    if rid in ledger.proposals:
        return {"proposal": ledger.proposals[rid], "status": ledger.proposal_status(rid)}
    raise NotFoundError(f"no record view for {rid}")  # pragma: no cover — dispositions


def _claim_view(ledger: Any, cid: str) -> dict[str, Any]:
    chain = ledger.chain(cid)
    if chain.problem is not None:
        # forces the shared exit-3 refusal envelope with the chain's lint rule
        ledger.standing(cid)  # raises RefusalError (exit 3) on a corrupt chain
    proposals = []
    for pid in sorted(ledger.proposals):
        proposal = ledger.proposals[pid]
        if not proposal_matches_claim(proposal, cid):
            continue
        proposals.append(
            {
                "id": pid,
                "kind": proposal["kind"],
                "status": ledger.proposal_status(pid),
                "proposed_by": proposal["proposed_by"],
                "proposed_at": proposal["proposed_at"],
            }
        )
    return {
        "claim": ledger.claims[cid],
        "assessments": chain.ordered or [],
        "proposals": proposals,
    }

"""Tests for the Ledger: load, standing, proposal status, replay/propose writing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import (
    SCHEMA_VERSION,
    make_assessment,
    make_claim,
    make_disposition,
    make_proposal_claim,
    write,
)

from aibom_brain.errors import ConflictError, NotFoundError, RefusalError
from aibom_brain.records import Ledger, read_ledger

# re-exported for the other test modules (imported as `from test_records import ...`)
__all__ = [
    "SCHEMA_VERSION",
    "make_assessment",
    "make_claim",
    "make_disposition",
    "make_proposal_claim",
    "write",
]


class TestLoad:
    def test_missing_claims_dir_is_not_found_for_read(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty-root"
        empty.mkdir()
        with pytest.raises(NotFoundError):
            read_ledger(empty)

    def test_ledger_load_allows_missing_dirs(self, root: Path) -> None:
        ledger = Ledger.load(root)
        assert ledger.claims == {} and ledger.load_errors == []

    def test_loads_all_four_kinds(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(root, "assessments", make_assessment(str(claim["id"])))
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(str(proposal["id"])))
        ledger = Ledger.load(root)
        assert ledger.claims[str(claim["id"])] == claim
        assert len(ledger.assessments) == 1
        assert len(ledger.proposals) == 1
        assert len(ledger.dispositions) == 1

    def test_bad_json_recorded_as_load_error(self, root: Path) -> None:
        (root / "claims" / "bad.json").write_text("{not json", encoding="utf-8")
        ledger = Ledger.load(root)
        assert len(ledger.load_errors) == 1
        assert ledger.load_errors[0].json_error is not None

    def test_schema_failure_recorded_as_load_error(self, root: Path) -> None:
        claim = make_claim()
        claim["statement"] = ""  # violates minLength 1
        write(root, "claims", claim)
        ledger = Ledger.load(root)
        assert len(ledger.load_errors) == 1
        assert ledger.load_errors[0].schema_findings


class TestStanding:
    def test_unassessed(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        ledger = Ledger.load(root)
        assert ledger.standing(str(claim["id"])) == "unassessed"

    def test_unassessed_differs_from_inconclusive(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(root, "assessments", make_assessment(str(claim["id"]), verdict="inconclusive"))
        ledger = Ledger.load(root)
        assert ledger.standing(str(claim["id"])) == "inconclusive"
        other = make_claim("model Z descends from W")
        write(root, "claims", other)
        assert ledger.standing(str(other["id"])) == "unassessed"

    def test_single_assessment_tip_verdict(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(root, "assessments", make_assessment(str(claim["id"]), verdict="supported"))
        ledger = Ledger.load(root)
        assert ledger.standing(str(claim["id"])) == "supported"

    def test_chain_walks_to_tip(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(root, "assessments", make_assessment(str(claim["id"]), rid="a-000000000001"))
        write(
            root,
            "assessments",
            make_assessment(
                str(claim["id"]), "contradicted", supersedes="a-000000000001", rid="a-000000000002"
            ),
        )
        ledger = Ledger.load(root)
        assert ledger.standing(str(claim["id"])) == "contradicted"
        ordered = ledger.chain(str(claim["id"])).ordered or []
        assert [a["id"] for a in ordered] == ["a-000000000001", "a-000000000002"]

    def test_fork_refuses_on_read(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        cid = str(claim["id"])
        write(root, "assessments", make_assessment(cid, rid="a-000000000001"))
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000001", rid="a-000000000002"),
        )
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000001", rid="a-000000000003"),
        )
        ledger = Ledger.load(root)
        with pytest.raises(RefusalError) as excinfo:
            ledger.standing(cid)
        assert excinfo.value.findings[0].rule == "L-CHAIN-02"

    def test_cycle_refuses_on_read(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        cid = str(claim["id"])
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000002", rid="a-000000000001"),
        )
        write(
            root,
            "assessments",
            make_assessment(cid, supersedes="a-000000000001", rid="a-000000000002"),
        )
        ledger = Ledger.load(root)
        with pytest.raises(RefusalError):
            ledger.standing(cid)

    def test_dangling_supersedes_refuses_on_read(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        write(
            root,
            "assessments",
            make_assessment(str(claim["id"]), supersedes="a-ffffffffffff"),
        )
        ledger = Ledger.load(root)
        with pytest.raises(RefusalError):
            ledger.standing(str(claim["id"]))

    def test_two_roots_refuse_on_read(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        cid = str(claim["id"])
        write(root, "assessments", make_assessment(cid, rid="a-000000000001"))
        write(root, "assessments", make_assessment(cid, rid="a-000000000002"))
        ledger = Ledger.load(root)
        with pytest.raises(RefusalError) as excinfo:
            ledger.standing(cid)
        assert excinfo.value.findings[0].rule == "L-CHAIN-03"


class TestProposalStatus:
    def test_pending(self, root: Path) -> None:
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        ledger = Ledger.load(root)
        assert ledger.proposal_status(str(proposal["id"])) == "pending"

    def test_returned_via_disposition(self, root: Path) -> None:
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(str(proposal["id"])))
        ledger = Ledger.load(root)
        assert ledger.proposal_status(str(proposal["id"])) == "returned"

    def test_accepted_beats_returned(self, root: Path) -> None:
        proposal = make_proposal_claim()
        pid = str(proposal["id"])
        write(root, "proposals", proposal)
        claim = make_claim("accepted claim")
        write(root, "claims", claim)
        write(root, "dispositions", make_disposition(pid))
        write(
            root,
            "assessments",
            make_assessment(str(claim["id"]), from_proposal=pid),
        )
        ledger = Ledger.load(root)
        assert ledger.proposal_status(pid) == "accepted"

    def test_returned_leaves_standing_unchanged(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        proposal = make_proposal_claim()
        write(root, "proposals", proposal)
        write(root, "dispositions", make_disposition(str(proposal["id"])))
        ledger = Ledger.load(root)
        assert ledger.proposal_status(str(proposal["id"])) == "returned"
        assert ledger.standing(str(claim["id"])) == "unassessed"


class TestFind:
    def test_resolve_exact_and_prefix(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        ledger = Ledger.load(root)
        rid, _ = ledger.find(str(claim["id"]))
        assert rid == claim["id"]
        rid, _ = ledger.find(str(claim["id"])[:8])
        assert rid == claim["id"]

    def test_ambiguous(self, root: Path) -> None:
        claim = make_claim()
        write(root, "claims", claim)
        cid = str(claim["id"])
        write(root, "assessments", make_assessment(cid, rid="a-000000000001"))
        write(root, "assessments", make_assessment(cid, rid="a-000000000002"))
        ledger = Ledger.load(root)
        rid, matches = ledger.find("a-")
        assert rid == "" and matches == ["a-000000000001", "a-000000000002"]


class TestWriteProposal:
    def test_write_then_replay_created_false(self, root: Path) -> None:
        doc = make_proposal_claim()
        pid = str(doc["id"])
        ledger = Ledger.load(root)
        created, rid, path = ledger.write_proposal(doc, pid=pid)
        assert created is True and rid == pid
        assert path == root / "proposals" / f"{pid}.json"
        replay_doc = dict(doc)
        replay_doc["proposed_at"] = "2026-12-26T00:00:00Z"  # different timestamp, same content
        created2, rid2, path2 = ledger.write_proposal(replay_doc, pid=pid)
        assert created2 is False and rid2 == pid and path2 == path
        assert json.loads(path.read_text(encoding="utf-8"))["proposed_at"] == doc["proposed_at"]

    def test_collision_different_content_conflict(self, root: Path) -> None:
        doc = make_proposal_claim()
        pid = str(doc["id"])
        ledger = Ledger.load(root)
        ledger.write_proposal(doc, pid=pid)
        other = dict(doc)
        other["statement"] = "different"
        with pytest.raises(ConflictError):
            ledger.write_proposal(other, pid=pid)

    def test_written_file_is_two_space_indented_with_newline(self, root: Path) -> None:
        doc = make_proposal_claim()
        pid = str(doc["id"])
        ledger = Ledger.load(root)
        _, _, path = ledger.write_proposal(doc, pid=pid)
        text = path.read_text(encoding="utf-8")
        assert text.endswith("\n")
        assert '\n  "kind":' in text

    def test_proposal_id_excludes_proposed_at_so_retry_converges(self) -> None:
        doc_a = make_proposal_claim()
        doc_b = make_proposal_claim()
        doc_b["proposed_at"] = "2026-12-26T00:00:00Z"
        assert doc_a["id"] == doc_b["id"]


class TestTwoAgentConvergence:
    def test_same_claim_from_two_agents_one_id(self, root: Path) -> None:
        agent_a = make_claim()
        agent_b = make_claim(str(agent_a["statement"]))
        assert agent_a["id"] == agent_b["id"]
        write(root, "claims", agent_a)
        ledger = Ledger.load(root)
        assert list(ledger.claims) == [str(agent_a["id"])]

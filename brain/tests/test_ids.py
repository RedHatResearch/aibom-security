"""Tests for id minting and prefix resolution."""

from __future__ import annotations

import pytest

from aibom_brain.ids import ID_PATTERNS, assessment_id, claim_id, proposal_id, resolve_prefix


class TestClaimId:
    def _fields(self) -> dict[str, object]:
        return {
            "statement": "model X descends from model Y",
            "scope": "weights",
            "evidence": [{"source": "hf", "pin": "abc123", "location": "config.json"}],
            "schema_version": "1.0.0",
        }

    def test_matches_id_pattern(self) -> None:
        assert ID_PATTERNS["claim"].fullmatch(claim_id(self._fields()))

    def test_same_content_converges(self) -> None:
        assert claim_id(self._fields()) == claim_id(self._fields())

    def test_two_agents_same_content_same_id(self) -> None:
        agent_a = self._fields()
        agent_b = {
            "statement": "model X descends from model Y",
            "scope": "weights",
            "evidence": [{"source": "hf", "pin": "abc123", "location": "config.json"}],
            "schema_version": "1.0.0",
        }
        assert claim_id(agent_a) == claim_id(agent_b)

    def test_different_statement_diverges(self) -> None:
        fields = self._fields()
        other = dict(fields)
        other["statement"] = "model X descends from model Z"
        assert claim_id(fields) != claim_id(other)

    def test_different_evidence_order_diverges(self) -> None:
        fields = self._fields()
        other = dict(fields)
        other["evidence"] = [
            {"source": "hf", "pin": "abc123"},
            {"source": "other", "pin": "zzz"},
        ]
        assert claim_id(fields) != claim_id(other)


class TestProposalId:
    def _doc(self) -> dict[str, object]:
        return {
            "id": "p-000000000000",
            "kind": "claim",
            "statement": "s",
            "scope": "sc",
            "evidence": [{"source": "hf", "pin": "p"}],
            "proposed_by": "harness/model-id",
            "proposed_at": "2026-12-25T00:00:00Z",
            "schema_version": "1.0.0",
        }

    def test_matches_id_pattern(self) -> None:
        assert ID_PATTERNS["proposal"].fullmatch(proposal_id(self._doc()))

    def test_excludes_proposed_at(self) -> None:
        doc_a = self._doc()
        doc_b = self._doc()
        doc_b["proposed_at"] = "2026-12-26T12:34:56Z"
        assert proposal_id(doc_a) == proposal_id(doc_b)

    def test_excludes_id(self) -> None:
        doc_a = self._doc()
        doc_b = self._doc()
        doc_b["id"] = "p-ffffffffffff"
        assert proposal_id(doc_a) == proposal_id(doc_b)

    def test_includes_proposed_by(self) -> None:
        doc_a = self._doc()
        doc_b = self._doc()
        doc_b["proposed_by"] = "other-harness/model-id"
        assert proposal_id(doc_a) != proposal_id(doc_b)

    def test_includes_schema_version(self) -> None:
        doc_a = self._doc()
        doc_b = self._doc()
        doc_b["schema_version"] = "1.0.1"
        assert proposal_id(doc_a) != proposal_id(doc_b)

    def test_retry_converges(self) -> None:
        # The CLI computes the id from the doc minus proposed_at, then stamps
        # proposed_at and re-inserts the id; the id stays stable across retries.
        doc = self._doc()
        first = proposal_id(doc)
        doc = dict(doc)
        doc["id"] = first
        doc["proposed_at"] = "2026-12-25T09:00:00Z"
        assert proposal_id(doc) == first


class TestAssessmentId:
    def test_fresh_id_matches_pattern(self) -> None:
        assert ID_PATTERNS["assessment"].fullmatch(assessment_id())

    def test_unique(self) -> None:
        assert assessment_id() != assessment_id()

    def test_retry_avoids_taken_set(self) -> None:
        class _AlwaysTaken:
            def __init__(self) -> None:
                self.calls = 0

            def token_hex(self, _n: int) -> str:
                self.calls += 1
                return "000000000000" if self.calls == 1 else "111111111111"

        rng = _AlwaysTaken()
        taken = {"a-000000000000"}
        assert assessment_id(rng=rng, taken=taken) == "a-111111111111"

    def test_exhaustion_raises(self) -> None:
        class _AlwaysTaken:
            def token_hex(self, _n: int) -> str:
                return "000000000000"

        with pytest.raises(RuntimeError, match="exhausted"):
            assessment_id(rng=_AlwaysTaken(), taken={"a-000000000000"})


class TestResolvePrefix:
    def test_exact_id(self) -> None:
        rid, matches = resolve_prefix(["c-aaaaaaaaaaaa", "c-bbbbbbbbbbbb"], "c-aaaaaaaaaaaa")
        assert (rid, matches) == ("c-aaaaaaaaaaaa", [])

    def test_unique_prefix(self) -> None:
        rid, matches = resolve_prefix(["c-aaaa00000000", "c-bbbb00000000"], "c-aaaa")
        assert (rid, matches) == ("c-aaaa00000000", [])

    def test_ambiguous_prefix_returns_matches(self) -> None:
        _, matches = resolve_prefix(["c-aaaa00000000", "c-aaaa11111111"], "c-aaaa")
        assert matches == ["c-aaaa00000000", "c-aaaa11111111"]

    def test_no_match(self) -> None:
        rid, matches = resolve_prefix(["c-aaaa00000000"], "c-zzzz")
        assert rid == "" and matches == []

    def test_bare_hex_rejected(self) -> None:
        with pytest.raises(ValueError, match="type letter"):
            resolve_prefix(["c-aaaa00000000"], "aaaa")

    def test_unknown_letter_rejected(self) -> None:
        with pytest.raises(ValueError, match="type letter"):
            resolve_prefix(["c-aaaa00000000"], "x-aaaa")

    def test_uppercase_rejected(self) -> None:
        with pytest.raises(ValueError, match="type letter"):
            resolve_prefix(["c-aaaa00000000"], "C-AAAA")

"""Tests for the pinned-subset schema validator (schemas + validate.py)."""

import copy
from typing import Any

import pytest

from aibom_brain.validate import (
    SchemaFinding,
    UnsupportedSchemaError,
    load_schema,
    validate,
    validate_proposal,
    validate_proposal_input,
    walk,
)

CLAIM: dict[str, Any] = {
    "id": "c-0123456789ab",
    "statement": "Model X cites dataset Y.",
    "scope": "provenance",
    "evidence": [{"source": "model-card", "pin": "sha256:abc", "location": "sec 2"}],
    "schema_version": "1.0.0",
}

ASSESSMENT: dict[str, Any] = {
    "id": "a-0123456789ab",
    "claim": "c-0123456789ab",
    "verdict": "supported",
    "supersedes": None,
    "evidence": [],
    "reviewer": "human-1",
    "at": "2026-12-25T00:00:00Z",
    "note": "Checks out.",
    "from_proposal": "p-0123456789ab",
    "schema_version": "1.0.0",
}

PROPOSAL_CLAIM: dict[str, Any] = {
    "id": "p-0123456789ab",
    "kind": "claim",
    "statement": "Model X cites dataset Y.",
    "scope": "provenance",
    "evidence": [{"source": "model-card", "pin": "sha256:abc"}],
    "proposed_by": "codex/o3",
    "proposed_at": "2026-12-25T00:00:00Z",
    "schema_version": "1.0.0",
}

PROPOSAL_ASSESSMENT: dict[str, Any] = {
    "id": "p-0123456789ab",
    "kind": "assessment",
    "claim": "c-0123456789ab",
    "verdict": "contradicted",
    "supersedes": None,
    "evidence": [{"source": "audit", "pin": "sha256:def"}],
    "note": "Citation is to dataset Z, not Y.",
    "proposed_by": "codex/o3",
    "proposed_at": "2026-12-25T00:00:00Z",
    "schema_version": "1.0.0",
}

DISPOSITION: dict[str, Any] = {
    "proposal": "p-0123456789ab",
    "status": "returned",
    "reviewer": "human-1",
    "at": "2026-12-25T00:00:00Z",
    "reason": "evidence-gap",
    "note": "Pin does not resolve.",
    "schema_version": "1.0.0",
}


def assert_invalid(record: dict, schema_name: str, needle: str) -> list[SchemaFinding]:
    findings = validate(record, schema_name)
    assert any(needle in finding.message for finding in findings), findings
    return findings


# --- happy paths -----------------------------------------------------------


@pytest.mark.parametrize(
    ("record", "name"),
    [
        (CLAIM, "claim"),
        (ASSESSMENT, "assessment"),
        (DISPOSITION, "disposition"),
    ],
)
def test_record_happy_path(record: dict, name: str) -> None:
    assert validate(record, name) == []


def test_proposal_claim_kind_valid() -> None:
    assert validate_proposal(PROPOSAL_CLAIM) == []


def test_proposal_claim_kind_with_initial_assessment_valid() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["assessment"] = {
        "verdict": "supported",
        "evidence": [{"source": "model-card", "pin": "sha256:abc"}],
    }
    assert validate_proposal(doc) == []


def test_proposal_assessment_kind_valid() -> None:
    assert validate_proposal(PROPOSAL_ASSESSMENT) == []


def test_assessment_supersedes_null_and_ref_both_valid() -> None:
    with_ref = dict(ASSESSMENT)
    with_ref["supersedes"] = "a-fedcba987654"
    assert validate(with_ref, "assessment") == []
    assert validate(ASSESSMENT, "assessment") == []


def test_from_proposal_null_valid() -> None:
    doc = dict(ASSESSMENT)
    doc["from_proposal"] = None
    assert validate(doc, "assessment") == []


# --- rejected shapes -------------------------------------------------------


def test_missing_required_property() -> None:
    doc = dict(CLAIM)
    del doc["statement"]
    assert_invalid(doc, "claim", "missing required property 'statement'")


def test_extra_top_level_property() -> None:
    doc = dict(CLAIM)
    doc["confidence"] = 0.9
    findings = assert_invalid(doc, "claim", "unexpected property 'confidence'")
    assert findings[-1].path == "$.confidence"


def test_extra_property_inside_evidence_entry() -> None:
    doc = copy.deepcopy(CLAIM)
    doc["evidence"][0]["weight"] = 3
    assert_invalid(doc, "claim", "unexpected property 'weight'")


def test_wrong_verdict_enum() -> None:
    doc = dict(ASSESSMENT)
    doc["verdict"] = "verified"
    assert_invalid(doc, "assessment", "value not in enum")


def test_bad_claim_id_pattern() -> None:
    doc = dict(CLAIM)
    doc["id"] = "c-ABC"
    assert_invalid(doc, "claim", "pattern")


def test_bad_assessment_id_pattern() -> None:
    doc = dict(ASSESSMENT)
    doc["id"] = "a-0123456789AB"
    assert_invalid(doc, "assessment", "pattern")


def test_bad_timestamp_pattern() -> None:
    doc = dict(ASSESSMENT)
    doc["at"] = "2026-12-25 00:00:00"
    assert_invalid(doc, "assessment", "pattern")


def test_bad_schema_version_pattern() -> None:
    doc = dict(CLAIM)
    doc["schema_version"] = "1.0"
    assert_invalid(doc, "claim", "pattern")


def test_bad_reviewer_pattern() -> None:
    doc = dict(ASSESSMENT)
    doc["reviewer"] = "human 1"
    assert_invalid(doc, "assessment", "pattern")


def test_empty_note_rejected() -> None:
    doc = dict(ASSESSMENT)
    doc["note"] = ""
    assert_invalid(doc, "assessment", "minLength 1")


def test_empty_statement_rejected() -> None:
    doc = dict(CLAIM)
    doc["statement"] = ""
    assert_invalid(doc, "claim", "minLength 1")


def test_empty_evidence_entry_field_rejected() -> None:
    doc = copy.deepcopy(CLAIM)
    doc["evidence"][0]["pin"] = ""
    assert_invalid(doc, "claim", "minLength 1")


def test_claim_evidence_must_be_non_empty_array() -> None:
    doc = dict(CLAIM)
    doc["evidence"] = []
    assert_invalid(doc, "claim", "at least 1 items")


def test_assessment_evidence_may_be_empty_array() -> None:
    doc = dict(ASSESSMENT)
    doc["evidence"] = []
    assert validate(doc, "assessment") == []


def test_wrong_type_for_field() -> None:
    doc = dict(CLAIM)
    doc["statement"] = 42
    assert_invalid(doc, "claim", "expected type string")


def test_wrong_type_null_not_accepted_for_string() -> None:
    doc = dict(CLAIM)
    doc["scope"] = None
    assert_invalid(doc, "claim", "expected type string")


def test_evidence_entry_wrong_type() -> None:
    doc = dict(CLAIM)
    doc["evidence"] = ["model-card"]
    assert_invalid(doc, "claim", "expected type object")


def test_wrong_status_enum() -> None:
    doc = dict(DISPOSITION)
    doc["status"] = "accepted"
    assert_invalid(doc, "disposition", "value not in enum")


def test_empty_reason_rejected() -> None:
    doc = dict(DISPOSITION)
    doc["reason"] = ""
    assert_invalid(doc, "disposition", "minLength 1")


def test_supersedes_wrong_type_rejected() -> None:
    doc = dict(ASSESSMENT)
    doc["supersedes"] = 7
    findings = validate(doc, "assessment")
    assert any("expected type" in finding.message for finding in findings)


def test_supersedes_wrong_id_shape_rejected() -> None:
    doc = dict(ASSESSMENT)
    doc["supersedes"] = "a-bad"
    assert_invalid(doc, "assessment", "pattern")


# --- proposal kind variants ------------------------------------------------


def test_proposal_missing_kind_field() -> None:
    doc = dict(PROPOSAL_CLAIM)
    del doc["kind"]
    findings = validate_proposal(doc)
    assert any("missing required property 'kind'" in finding.message for finding in findings)


def test_proposal_unknown_kind_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["kind"] = "disposition"
    findings = validate_proposal(doc)
    assert any("value not in enum" in finding.message for finding in findings)


def test_proposal_claim_missing_statement() -> None:
    doc = dict(PROPOSAL_CLAIM)
    del doc["statement"]
    findings = validate_proposal(doc)
    assert any("missing required property 'statement'" in finding.message for finding in findings)


def test_proposal_claim_empty_scope_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["scope"] = ""
    findings = validate_proposal(doc)
    assert any("minLength" in finding.message for finding in findings)


def test_proposal_claim_empty_evidence_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["evidence"] = []
    findings = validate_proposal(doc)
    assert any("at least 1 items" in finding.message for finding in findings)


def test_proposal_claim_assessment_missing_evidence_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["assessment"] = {"verdict": "supported"}
    findings = validate_proposal(doc)
    assert any("missing required property 'evidence'" in finding.message for finding in findings)


def test_proposal_claim_assessment_bad_verdict_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["assessment"] = {"verdict": "verified", "evidence": [{"source": "s", "pin": "p"}]}
    findings = validate_proposal(doc)
    assert any("value not in enum" in finding.message for finding in findings)


def test_proposal_claim_assessment_extra_field_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["assessment"] = {
        "verdict": "supported",
        "evidence": [{"source": "s", "pin": "p"}],
        "note": "extra",
    }
    findings = validate_proposal(doc)
    assert any("unexpected property 'note'" in finding.message for finding in findings)


def test_proposal_claim_with_assessment_fields_is_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["verdict"] = "supported"
    findings = validate_proposal(doc)
    assert any("unexpected property 'verdict'" in finding.message for finding in findings)


def test_proposal_assessment_missing_note_rejected() -> None:
    doc = dict(PROPOSAL_ASSESSMENT)
    del doc["note"]
    findings = validate_proposal(doc)
    assert any("missing required property 'note'" in finding.message for finding in findings)


def test_proposal_assessment_bad_claim_pattern_rejected() -> None:
    doc = dict(PROPOSAL_ASSESSMENT)
    doc["claim"] = "c-nope"
    findings = validate_proposal(doc)
    assert any("pattern" in finding.message for finding in findings)


def test_proposal_assessment_supersedes_null_valid() -> None:
    doc = dict(PROPOSAL_ASSESSMENT)
    doc["supersedes"] = None
    assert validate_proposal(doc) == []


def test_proposal_assessment_supersedes_wrong_type_rejected() -> None:
    doc = dict(PROPOSAL_ASSESSMENT)
    doc["supersedes"] = 42
    findings = validate_proposal(doc)
    assert any("expected type" in finding.message for finding in findings)


def test_proposal_assessment_supersedes_bad_shape_rejected() -> None:
    doc = dict(PROPOSAL_ASSESSMENT)
    doc["supersedes"] = "a-XYZ"
    findings = validate_proposal(doc)
    assert any("pattern" in finding.message for finding in findings)


def test_proposal_assessment_with_claim_fields_is_rejected() -> None:
    doc = dict(PROPOSAL_ASSESSMENT)
    doc["statement"] = "Model X cites dataset Y."
    findings = validate_proposal(doc)
    assert any("unexpected property 'statement'" in finding.message for finding in findings)


def test_proposal_extra_field_rejected_by_base() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["urgency"] = "high"
    findings = validate_proposal(doc)
    assert any("unexpected property 'urgency'" in finding.message for finding in findings)


# --- proposal input (pre-stamp) form ----------------------------------------


def test_proposal_input_without_id_or_proposed_at_valid() -> None:
    doc = dict(PROPOSAL_CLAIM)
    del doc["id"]
    del doc["proposed_at"]
    assert validate_proposal_input(doc) == []


def test_proposal_input_with_id_and_proposed_at_valid() -> None:
    assert validate_proposal_input(PROPOSAL_CLAIM) == []


def test_proposal_input_assessment_kind_valid() -> None:
    doc = dict(PROPOSAL_ASSESSMENT)
    del doc["id"]
    del doc["proposed_at"]
    assert validate_proposal_input(doc) == []


def test_proposal_input_bad_id_pattern_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["id"] = "p-ABC"
    findings = validate_proposal_input(doc)
    assert any(finding.path == "$.id" and "pattern" in finding.message for finding in findings)


def test_proposal_input_bad_proposed_at_pattern_rejected() -> None:
    doc = dict(PROPOSAL_CLAIM)
    doc["proposed_at"] = "2026-12-25 00:00:00"
    findings = validate_proposal_input(doc)
    assert any(
        finding.path == "$.proposed_at" and "pattern" in finding.message for finding in findings
    )


def test_proposal_input_still_requires_the_other_fields() -> None:
    doc = dict(PROPOSAL_CLAIM)
    del doc["id"]
    del doc["proposed_at"]
    doc["statement"] = ""
    findings = validate_proposal_input(doc)
    assert any("minLength" in finding.message for finding in findings)


def test_proposal_input_kind_variant_still_applies() -> None:
    doc = dict(PROPOSAL_CLAIM)
    del doc["id"]
    del doc["proposed_at"]
    doc["note"] = "assessment-only field"
    findings = validate_proposal_input(doc)
    assert any("unexpected property 'note'" in finding.message for finding in findings)


def test_stored_form_validation_still_requires_id_and_proposed_at() -> None:
    doc = dict(PROPOSAL_CLAIM)
    del doc["id"]
    del doc["proposed_at"]
    findings = validate_proposal(doc)
    paths = {finding.message for finding in findings}
    assert any("missing required property 'id'" in message for message in paths)
    assert any("missing required property 'proposed_at'" in message for message in paths)


# --- fail-closed schema handling ------------------------------------------


def test_unsupported_keyword_fails_closed() -> None:
    schema = {"type": "string", "format": "date-time"}
    with pytest.raises(UnsupportedSchemaError):
        walk(schema, "2026-12-25T00:00:00Z")


def test_unsupported_keyword_nested_fails_closed() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "string", "title": "X"}}}
    with pytest.raises(UnsupportedSchemaError):
        walk(schema, {"x": "y"})


def test_unsupported_keyword_fails_closed_before_validation() -> None:
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string", "$ref": "#"}},
        "required": ["x"],
    }
    with pytest.raises(UnsupportedSchemaError):
        walk(schema, {})


def test_dollar_schema_rejected() -> None:
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object"}
    with pytest.raises(UnsupportedSchemaError):
        walk(schema, {})


def test_unsupported_type_name_rejected() -> None:
    with pytest.raises(UnsupportedSchemaError):
        walk({"type": "map"}, {})


def test_bad_pattern_rejected_at_precheck() -> None:
    with pytest.raises(UnsupportedSchemaError):
        walk({"type": "string", "pattern": "("}, "x")


def test_min_length_non_integer_rejected() -> None:
    with pytest.raises(UnsupportedSchemaError):
        walk({"type": "string", "minLength": "1"}, "x")


# --- packaged schemas + API ------------------------------------------------


def test_packaged_schemas_use_only_pinned_keywords() -> None:
    for name in (
        "claim",
        "assessment",
        "proposal",
        "proposal-input",
        "proposal-claim",
        "proposal-assessment",
        "import-input",
        "disposition",
    ):
        load_schema(name)  # raises UnsupportedSchemaError on any drift


def test_load_schema_returns_independent_copies() -> None:
    first = load_schema("claim")
    first["properties"]["id"]["pattern"] = "^x$"
    assert load_schema("claim")["properties"]["id"]["pattern"] == "^c-[0-9a-f]{12}$"


def test_finding_path_and_message_shape() -> None:
    findings = validate({"id": "bad"}, "claim")
    assert all(isinstance(finding, SchemaFinding) for finding in findings)
    assert any(finding.path == "$.id" and "pattern" in finding.message for finding in findings)
    assert any(
        finding.path == "$" and "missing required property 'statement'" in finding.message
        for finding in findings
    )


def test_evidence_items_blocks_identical() -> None:
    """The evidence-items object must be identical everywhere it appears.

    The pinned subset forbids $ref, so the {source, pin, location} block is
    duplicated by hand across the record schemas (import-input carries it
    twice: row evidence and initial-assessment evidence). This converts a
    partial edit during a future schema_version bump into a test failure.
    """

    def evidence_items(schema: dict[str, Any]) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []

        def walk_schema(node: Any) -> None:
            if isinstance(node, dict):
                props: Any = node.get("properties", {})
                evidence: Any = props.get("evidence", {})
                if isinstance(evidence, dict) and "items" in evidence:
                    found.append(evidence["items"])
                for sub in node.values():
                    walk_schema(sub)
            elif isinstance(node, list):
                for sub in node:
                    walk_schema(sub)

        walk_schema(schema)
        return found

    blocks: list[dict[str, Any]] = []
    for name in (
        "claim",
        "assessment",
        "proposal-claim",
        "proposal-assessment",
        "import-input",
    ):
        blocks.extend(evidence_items(load_schema(name)))
    assert len(blocks) == 7
    assert all(block == blocks[0] for block in blocks[1:])

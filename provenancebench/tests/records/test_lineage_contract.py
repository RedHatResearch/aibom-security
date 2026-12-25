"""Lineage-specific lifecycle, scope, and evidence-seal tests."""

from __future__ import annotations

import copy

from pbench.records.canonical import content_digest
from pbench.records.model import RECORD_MEDIA_TYPE

from .test_consumer import (
    digest,
    lineage_pair,
    seal,
    verify_record,
)


def test_conflict_scope_includes_result_type_and_claim_predicate():
    store, registry, run, decision, manifest = lineage_pair()
    _, _, reject_run, other, _ = lineage_pair(score="-2.7", outcome="contradicted")
    # Same result type and claim predicate with opposite decisive outcomes.
    result = verify_record(
        decision,
        [run, reject_run, decision, other],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "conflict"
    assert result.outcome is None
    assert result.gate == "hold"

    # A different claim predicate starts a different conflict scope.
    other_predicate = copy.deepcopy(other)
    other_predicate["claim"] = {
        **other["claim"],
        "predicate": "urn:aibom:lineage:predicate:quantized-from:1",
    }
    other_predicate = seal(other_predicate)
    result = verify_record(
        decision,
        [run, reject_run, decision, other_predicate],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "accepted"
    assert result.outcome == "satisfied"

    # The conflict scope also includes the result type; a distinct registered
    # type starts a different scope even with the same claim predicate.
    other_type = copy.deepcopy(other)
    other_type["result"] = {
        **other["result"],
        "type": "urn:aibom:result:other-lineage-decision:1",
    }
    other_type = seal(other_type)
    result = verify_record(
        decision,
        [run, reject_run, decision, other_type],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "accepted"
    assert result.outcome == "satisfied"


def test_expired_decisions_do_not_conflict():
    store, registry, run, decision, manifest = lineage_pair()
    expired = copy.deepcopy(decision)
    expired["issuedAt"] = "2025-01-01T00:00:00Z"
    expired["lifecycle"] = {"state": "active", "expiresAt": "2025-06-01T00:00:00Z"}
    expired["decision"] = {"outcome": "contradicted"}
    expired = seal(expired)
    # The expired record itself is stale, and it cannot make the current
    # decision conflict.
    result = verify_record(
        decision,
        [run, decision, expired],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert (result.status, result.outcome) == ("accepted", "satisfied")
    stale = verify_record(
        expired,
        [run, decision, expired],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert stale.status == "stale"
    assert stale.reasons == ("expired",)


def test_evidence_must_be_digest_valid_and_record_evidence_sealed():
    store, registry, run, decision, manifest = lineage_pair()
    # Non-record evidence bytes that do not match the pinned digest are invalid.
    store[digest("null")["value"]] = b"tampered evidence bytes"
    result = verify_record(
        decision, [run, decision], store, registry, {"type": "rep:manifest", "digest": manifest}
    )
    assert result.status == "invalid"
    assert result.reasons == ("evidence_digest_mismatch",)

    # Record evidence must carry a valid recordId and canonical record bytes.
    # Use a fresh store: the previous assertion deliberately corrupted one blob.
    store, registry, run, decision, manifest = lineage_pair()
    evidence_run = copy.deepcopy(run)
    evidence_ref = {
        "role": "supporting-run",
        "uri": "urn:aibom:record:" + evidence_run["id"],
        "digest": content_digest({k: v for k, v in evidence_run.items() if k != "id"}),
        "mediaType": RECORD_MEDIA_TYPE,
        "recordId": evidence_run["id"],
    }
    decision2 = copy.deepcopy(decision)
    decision2["evidence"] = [*decision["evidence"], evidence_ref]
    decision2 = seal(decision2)
    bad_run = copy.deepcopy(evidence_run)
    bad_run["result"]["value"]["statistic"]["value"] = "9.9"  # id no longer matches
    result = verify_record(
        decision2,
        [bad_run, decision2],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status in {"indeterminate", "invalid"}

    # With the intact run available, the same record evidence resolves.
    result = verify_record(
        decision2,
        [evidence_run, decision2],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "accepted"


def test_supersession_requires_same_issuer_and_scope():
    store, registry, run, decision, manifest = lineage_pair()
    replacement = copy.deepcopy(decision)
    replacement["issuedAt"] = "2026-12-20T11:00:00Z"
    replacement["lifecycle"] = {
        "state": "active",
        "expiresAt": "2027-12-20T10:00:00Z",
        "supersedes": [decision["id"]],
    }
    replacement = seal(replacement)
    result = verify_record(
        decision,
        [run, decision, replacement],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "stale"
    assert result.reasons == ("superseded",)
    assert result.outcome is None

    # A different issuer cannot supersede.
    other_issuer = copy.deepcopy(replacement)
    other_issuer["issuer"] = "https://example.org/other"
    other_issuer = seal(other_issuer)
    result = verify_record(
        decision,
        [run, decision, other_issuer],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "accepted"


def test_lineage_scope_ignores_tensor_subset_but_binds_claim():
    store, registry, run, decision, manifest = lineage_pair()
    _, _, reject_run, other, _ = lineage_pair(score="-2.7", outcome="contradicted")
    other["subjects"] = [
        dict(decision["subjects"][0]),
        {**decision["subjects"][1], "digest": digest("different-tensor")},
    ]
    other = seal(other)
    result = verify_record(
        decision,
        [run, reject_run, decision, other],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "conflict"

    changed_claim = copy.deepcopy(other)
    changed_claim["claim"] = copy.deepcopy(other["claim"])
    changed_claim["claim"]["parameters"] = {
        **other["claim"]["parameters"],
        "declared_completeness": "incomplete",
    }
    changed_claim = seal(changed_claim)
    result = verify_record(
        decision,
        [run, reject_run, decision, changed_claim],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "accepted"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))

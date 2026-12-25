"""Carrier round-trip and binding tests (offline, no signature authentication)."""

from __future__ import annotations

import base64

import pytest

from pbench.records.canonical import canonical_bytes, seal_record
from pbench.records.carriers import (
    CDX_SPEC_VERSION,
    DSSE_PAYLOAD_TYPE,
    PLACEHOLDER_KEY_ID,
    STATEMENT_TYPE,
    CarrierError,
    make_cyclonedx_bom,
    make_dsse,
    make_statement,
    verify_carrier,
    verify_cyclonedx_bom,
    verify_dsse,
    verify_statement,
)
from pbench.records.model import ENVELOPE_URI, RECORD_MEDIA_TYPE

from .test_consumer import ISSUER, digest, subject


def decision_record() -> dict:
    record = {
        "envelope": ENVELOPE_URI,
        "envelopeVersion": "1.0",
        "kind": "decision",
        "issuer": ISSUER,
        "issuedAt": "2026-12-20T10:00:00Z",
        "lifecycle": {"state": "active"},
        "subjects": [
            subject(
                "tested",
                "rep:manifest",
                "carrier-model",
                locator="https://example.org/m@1",
            ),
            subject("candidate", "rep:manifest", "carrier-candidate"),
        ],
        "contract": {
            "id": "urn:aibom:contract:lineage:1",
            "version": "1.0",
            "digest": digest("contract"),
            "mediaType": "application/json",
        },
        "result": {
            "type": "urn:aibom:result:lineage-decision:1",
            "typeVersion": "1.0",
            "value": {"relation": "descent"},
        },
        "claim": {"predicate": "urn:example:predicate", "parameters": {}},
        "observations": [
            {"id": "sha256:" + "1" * 64, "mediaType": RECORD_MEDIA_TYPE},
        ],
        "policy": {
            "id": "urn:example:policy",
            "version": "1",
            "digest": digest("policy"),
            "parameters": {},
        },
        "decision": {"outcome": "inconclusive", "reasons": ["score_in_abstention_band"]},
    }
    return seal_record(record)


def expected_subject() -> dict:
    return {"type": "rep:manifest", "digest": digest("carrier-model")}


def test_in_toto_statement_round_trip_and_subject_binding():
    record = decision_record()
    statement = make_statement(record)
    assert statement["_type"] == STATEMENT_TYPE
    assert statement["predicateType"] == ENVELOPE_URI
    assert statement["predicate"] == record
    result = verify_statement(statement, expected_subject=expected_subject())
    assert result["valid"] is True
    assert result["authenticated"] is False
    assert result["record_id"] == record["id"]
    assert (
        verify_carrier(statement, expected_subject=expected_subject())["record_id"] == record["id"]
    )


def test_in_toto_statement_rejects_tampered_subject_mapping():
    statement = make_statement(decision_record())
    statement["subject"][0]["digest"] = {"sha256": "0" * 64}
    with pytest.raises(CarrierError):
        verify_statement(statement)


def test_in_toto_statement_rejects_non_decision_predicate():
    record = decision_record()
    record["kind"] = "run"
    record["run"] = {
        "status": "completed",
        "method": {"id": "urn:m", "version": "1", "digest": digest("m")},
    }
    for key in ("claim", "observations", "policy", "decision"):
        record.pop(key, None)
    record = seal_record({k: v for k, v in record.items() if k != "id"})
    with pytest.raises(CarrierError):
        make_statement(record)


def test_direct_dsse_round_trip_uses_canonical_payload_and_placeholder():
    record = decision_record()
    envelope = make_dsse(record)
    assert envelope["payloadType"] == DSSE_PAYLOAD_TYPE
    assert envelope["payloadType"] == RECORD_MEDIA_TYPE
    assert base64.b64decode(envelope["payload"]) == canonical_bytes(record)
    assert envelope["signatures"][0]["keyid"] == PLACEHOLDER_KEY_ID
    result = verify_dsse(envelope, expected_subject=expected_subject())
    assert result["valid"] is True
    assert result["authenticated"] is False
    assert result["placeholder_signature"] is True
    assert verify_carrier(envelope)["record_id"] == record["id"]


def test_direct_dsse_rejects_non_canonical_payload_and_bad_base64():
    record = decision_record()
    envelope = make_dsse(record)
    payload = bytearray(base64.b64decode(envelope["payload"]))
    payload.extend(b"\n")
    envelope["payload"] = base64.b64encode(bytes(payload)).decode("ascii")
    with pytest.raises(CarrierError):
        verify_dsse(envelope)

    envelope = make_dsse(record)
    envelope["payload"] = "!!!not-base64!!!"
    with pytest.raises(CarrierError):
        verify_dsse(envelope)


def test_dsse_rejects_unlabelled_placeholder_signature():
    record = decision_record()
    envelope = make_dsse(record)
    envelope["signatures"][0]["sig"] = base64.b64encode(b"forged").decode("ascii")
    with pytest.raises(CarrierError):
        verify_dsse(envelope)


def test_cyclonedx_bom_round_trip_and_deterministic_serial():
    record = decision_record()
    bom = make_cyclonedx_bom(record)
    assert bom["bomFormat"] == "CycloneDX"
    assert bom["specVersion"] == CDX_SPEC_VERSION
    assert bom["serialNumber"].startswith("urn:uuid:")
    assert bom["components"][0]["hashes"] == [
        {"alg": "SHA-256", "content": record["subjects"][0]["digest"]["value"]}
    ]
    assert bom["components"][0]["properties"] == [
        {"name": "aibom:representation", "value": "rep:manifest"},
        {"name": "aibom:role", "value": "tested"},
    ]
    assert bom["components"][0]["type"] == "application"
    result = verify_cyclonedx_bom(bom, expected_subject=expected_subject())
    assert result["valid"] is True
    assert result["authenticated"] is False
    assert result["serial"] == make_cyclonedx_bom(record)["serialNumber"]
    assert verify_carrier(bom)["record_id"] == record["id"]


def test_cyclonedx_rejects_attachment_or_component_substitution():
    record = decision_record()
    bom = make_cyclonedx_bom(record)
    attachment = bom["declarations"]["evidence"][0]["data"][0]["contents"]["attachment"]
    attachment["content"] = base64.b64encode(b"{}").decode("ascii")
    with pytest.raises(CarrierError):
        verify_cyclonedx_bom(bom)

    bom = make_cyclonedx_bom(record)
    bom["components"][0]["hashes"][0]["content"] = "0" * 64
    with pytest.raises(CarrierError):
        verify_cyclonedx_bom(bom)

    bom = make_cyclonedx_bom(record)
    bom["serialNumber"] = "urn:uuid:00000000-0000-5000-8000-000000000000"
    with pytest.raises(CarrierError):
        verify_cyclonedx_bom(bom)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

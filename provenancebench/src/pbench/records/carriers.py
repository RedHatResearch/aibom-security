"""Offline carrier profiles for assessment records.

Three carriers are provided:

* an in-toto Statement v1 whose ``predicate`` is the complete decision record;
* a direct DSSE envelope whose payload is the RFC 8785 canonical record bytes;
* a CycloneDX 1.6 BOM carrying the record as a digest-bound attachment.

None of these helpers authenticates a signature.  DSSE signatures are fixed,
clearly labelled placeholders, and verification reports
``authenticated: False`` while still checking canonical payload bytes, record
identity, and carrier-to-subject bindings.  A trust layer must replace the
placeholder with a real signature profile before relying on issuer identity.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from pbench.records import canonical
from pbench.records.model import ENVELOPE_URI, RECORD_MEDIA_TYPE

STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
DSSE_PAYLOAD_TYPE = RECORD_MEDIA_TYPE
CDX_SCHEMA = "http://cyclonedx.org/schema/bom-1.6.schema.json"
CDX_SPEC_VERSION = "1.6"
PLACEHOLDER_KEY_ID = "urn:aibom:key:placeholder-not-a-real-key"
PLACEHOLDER_SIGNATURE_TEXT = "PLACEHOLDER: not a real signature; offline carrier only"
PLACEHOLDER_SIGNATURE = base64.b64encode(PLACEHOLDER_SIGNATURE_TEXT.encode("utf-8")).decode("ascii")
RECORD_ATTACHMENT_PROPERTY = "aibom:record"
REPRESENTATION_PROPERTY = "aibom:representation"
ROLE_PROPERTY = "aibom:role"
KIND_PROPERTY = "aibom:kind"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_UUID_URN = re.compile(r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class CarrierError(ValueError):
    """Raised when a carrier is malformed or its bindings do not verify."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CarrierError(message)


def _record_dict(record: Any) -> dict[str, Any]:
    if isinstance(record, Mapping):
        value = dict(record)
    elif isinstance(record, (bytes, bytearray, str)):
        value = canonical.loads(record)
    elif hasattr(record, "to_dict"):
        value = record.to_dict()
    else:
        raise CarrierError("record must be a mapping, JSON bytes, or Record")
    _require(isinstance(value, dict), "record must be a JSON object")
    _require(isinstance(value.get("id"), str), "record has no id")
    _require(canonical.verify_record_id(value), "record id does not match canonical body")
    return value


def _subject_name(subject: Mapping[str, Any]) -> str:
    locator = subject.get("locator")
    if isinstance(locator, str) and locator:
        return locator
    return f"{subject.get('role', 'subject')}:{subject.get('kind', 'artifact')}"


def _subject_descriptor(subject: Mapping[str, Any]) -> dict[str, Any]:
    digest = subject["digest"]
    descriptor: dict[str, Any] = {
        "name": _subject_name(subject),
        "digest": {digest["alg"]: digest["value"]},
        "annotations": {
            REPRESENTATION_PROPERTY: subject["type"],
            ROLE_PROPERTY: subject["role"],
            KIND_PROPERTY: subject["kind"],
        },
    }
    if isinstance(subject.get("locator"), str):
        descriptor["uri"] = subject["locator"]
    return descriptor


def make_statement(record: Any) -> dict[str, Any]:
    """Build an in-toto Statement v1 with the complete decision as predicate."""

    value = _record_dict(record)
    _require(value.get("kind") == "decision", "statement predicate must be a decision record")
    return {
        "_type": STATEMENT_TYPE,
        "subject": [_subject_descriptor(subject) for subject in value["subjects"]],
        "predicateType": ENVELOPE_URI,
        "predicate": value,
    }


def verify_statement(
    statement: Any,
    *,
    expected_subject: Any = None,
    record: Any = None,
) -> dict[str, Any]:
    """Validate Statement structure, record id, and subject mappings.

    ``expected_subject`` may be a mapping with ``type`` and ``digest`` or a
    sequence of such mappings.  The result never claims signature
    authentication.
    """

    if isinstance(statement, (bytes, bytearray, str)):
        statement = canonical.loads(statement)
    _require(isinstance(statement, Mapping), "statement must be an object")
    _require(statement.get("_type") == STATEMENT_TYPE, "unsupported in-toto statement type")
    _require(
        set(statement) <= {"_type", "subject", "predicateType", "predicate"},
        "statement has unknown members",
    )
    _require(statement.get("predicateType") == ENVELOPE_URI, "predicateType mismatch")
    predicate = _record_dict(statement.get("predicate"))
    _require(predicate.get("kind") == "decision", "predicate must be a decision record")
    if record is not None:
        supplied = _record_dict(record)
        _require(
            canonical.canonical_bytes(supplied) == canonical.canonical_bytes(predicate),
            "statement predicate differs from supplied record",
        )
    subjects = statement.get("subject")
    _require(isinstance(subjects, list) and bool(subjects), "statement has no subjects")
    expected_descriptors = [_subject_descriptor(item) for item in predicate["subjects"]]
    _require(
        canonical.canonical_bytes(subjects) == canonical.canonical_bytes(expected_descriptors),
        "statement subject mapping does not match record subjects",
    )
    if expected_subject is not None:
        expected = (
            expected_subject if isinstance(expected_subject, (list, tuple)) else [expected_subject]
        )
        for wanted in expected:
            _require(isinstance(wanted, Mapping), "expected subject must be a mapping")
            digest = wanted.get("digest", wanted)
            wanted_type = wanted.get("type", "*")
            _require(
                any(
                    descriptor["digest"] == {digest["alg"]: digest["value"]}
                    and (
                        wanted_type == "*"
                        or descriptor["annotations"][REPRESENTATION_PROPERTY] == wanted_type
                    )
                    for descriptor in subjects
                ),
                "statement is not bound to the expected subject",
            )
    return {
        "valid": True,
        "authenticated": False,
        "record": predicate,
        "record_id": predicate["id"],
        "subject_count": len(subjects),
    }


def make_dsse(record: Any) -> dict[str, Any]:
    """Build a direct DSSE envelope with a fixed, labelled placeholder signature."""

    value = _record_dict(record)
    payload = canonical.canonical_bytes(value)
    return {
        "payloadType": DSSE_PAYLOAD_TYPE,
        "payload": base64.b64encode(payload).decode("ascii"),
        "signatures": [
            {
                "keyid": PLACEHOLDER_KEY_ID,
                "sig": PLACEHOLDER_SIGNATURE,
            }
        ],
    }


def _b64decode(value: Any, *, field_name: str) -> bytes:
    _require(isinstance(value, str) and bool(value), f"{field_name} is not base64")
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise CarrierError(f"{field_name} is not valid base64") from exc


def verify_dsse(
    envelope: Any,
    *,
    expected_subject: Any = None,
    record: Any = None,
) -> dict[str, Any]:
    """Validate a direct DSSE carrier without claiming signature authentication."""

    if isinstance(envelope, (bytes, bytearray, str)):
        envelope = canonical.loads(envelope)
    _require(isinstance(envelope, Mapping), "DSSE envelope must be an object")
    _require(
        set(envelope) <= {"payloadType", "payload", "signatures"},
        "DSSE envelope has unknown members",
    )
    _require(
        envelope.get("payloadType") == DSSE_PAYLOAD_TYPE,
        "DSSE payloadType mismatch",
    )
    payload = _b64decode(envelope.get("payload"), field_name="payload")
    try:
        parsed = canonical.loads(payload)
    except canonical.CanonicalError as exc:
        raise CarrierError("DSSE payload is not strict JSON") from exc
    _require(isinstance(parsed, Mapping), "DSSE payload is not a record object")
    predicate = _record_dict(parsed)
    _require(
        canonical.canonical_bytes(predicate) == payload,
        "DSSE payload is not the RFC 8785 canonical record bytes",
    )
    if record is not None:
        supplied = _record_dict(record)
        _require(
            canonical.canonical_bytes(supplied) == payload,
            "DSSE payload differs from supplied record",
        )
    if expected_subject is not None:
        expected = (
            expected_subject if isinstance(expected_subject, (list, tuple)) else [expected_subject]
        )
        for wanted in expected:
            _require(isinstance(wanted, Mapping), "expected subject must be a mapping")
            digest = wanted.get("digest", wanted)
            wanted_type = wanted.get("type", "*")
            _require(
                any(
                    subject["digest"] == digest
                    and (wanted_type == "*" or subject["type"] == wanted_type)
                    for subject in predicate["subjects"]
                ),
                "DSSE record is not bound to the expected subject",
            )
    signatures = envelope.get("signatures")
    _require(isinstance(signatures, list) and bool(signatures), "DSSE envelope has no signatures")
    placeholder = False
    for signature in signatures:
        _require(
            isinstance(signature, Mapping) and set(signature) <= {"keyid", "sig"},
            "DSSE signature entry is malformed",
        )
        _require(
            isinstance(signature.get("keyid"), str) and isinstance(signature.get("sig"), str),
            "DSSE signature entry is malformed",
        )
        _b64decode(signature["sig"], field_name="signature")
        if signature["keyid"] == PLACEHOLDER_KEY_ID:
            placeholder = True
            _require(
                _b64decode(signature["sig"], field_name="signature").decode(
                    "utf-8", errors="replace"
                )
                == PLACEHOLDER_SIGNATURE_TEXT,
                "placeholder signature label mismatch",
            )
    return {
        "valid": True,
        "authenticated": False,
        "placeholder_signature": placeholder,
        "record": predicate,
        "record_id": predicate["id"],
    }


def _deterministic_serial(record_id: str) -> str:
    digest = hashlib.sha256(f"cyclonedx-1.6\x00{record_id}".encode()).hexdigest()
    # RFC 4122 version 5 (name-based SHA-1) layout with our deterministic bytes.
    chars = list(digest[:32])
    chars[12] = "5"
    chars[16] = format(8 | (int(chars[16], 16) & 3), "x")
    value = "".join(chars)
    return f"urn:uuid:{value[0:8]}-{value[8:12]}-{value[12:16]}-{value[16:20]}-{value[20:32]}"


def _bom_ref(prefix: str, record_id: str, index: int = 0) -> str:
    digest = hashlib.sha256(f"{prefix}\x00{record_id}\x00{index}".encode()).hexdigest()[:16]
    return f"aibom-{prefix}-{digest}"


def make_cyclonedx_bom(record: Any) -> dict[str, Any]:
    """Build a CycloneDX 1.6 BOM with a deterministic serial and attachment."""

    value = _record_dict(record)
    _require(value.get("kind") == "decision", "BOM attachment must be a decision record")
    record_id = value["id"]
    components = []
    for index, subject in enumerate(value["subjects"]):
        digest = subject["digest"]
        component: dict[str, Any] = {
            "type": "machine-learning-model"
            if subject["kind"] == "model"
            else "data"
            if subject["kind"] == "dataset"
            else "application",
            "bom-ref": _bom_ref("component", record_id, index),
            "name": _subject_name(subject),
            "hashes": [{"alg": "SHA-256", "content": digest["value"]}],
            "properties": [
                {"name": REPRESENTATION_PROPERTY, "value": subject["type"]},
                {"name": ROLE_PROPERTY, "value": subject["role"]},
                {"name": KIND_PROPERTY, "value": subject["kind"]},
            ],
        }
        if isinstance(subject.get("locator"), str):
            component["externalReferences"] = [{"type": "distribution", "url": subject["locator"]}]
        components.append(component)
    attachment = base64.b64encode(canonical.canonical_bytes(value)).decode("ascii")
    evidence_ref = _bom_ref("evidence", record_id)
    issued = value["issuedAt"]
    parsed = datetime.fromisoformat(issued.replace("Z", "+00:00")).astimezone(UTC)
    timestamp = parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "$schema": CDX_SCHEMA,
        "bomFormat": "CycloneDX",
        "specVersion": CDX_SPEC_VERSION,
        "serialNumber": _deterministic_serial(record_id),
        "version": 1,
        "metadata": {"timestamp": timestamp},
        "components": components,
        "declarations": {
            "evidence": [
                {
                    "bom-ref": evidence_ref,
                    "propertyName": RECORD_ATTACHMENT_PROPERTY,
                    "description": (
                        "Complete assessment decision record carried byte for byte "
                        "as RFC 8785 canonical JSON in a base64 attachment."
                    ),
                    "data": [
                        {
                            "name": f"assessment-decision-{record_id.split(':', 1)[1][:12]}.json",
                            "contents": {
                                "attachment": {
                                    "contentType": RECORD_MEDIA_TYPE,
                                    "encoding": "base64",
                                    "content": attachment,
                                }
                            },
                            "classification": "public",
                        }
                    ],
                    "created": timestamp,
                }
            ]
        },
    }


def verify_cyclonedx_bom(
    bom: Any,
    *,
    expected_subject: Any = None,
    record: Any = None,
) -> dict[str, Any]:
    """Validate a CycloneDX carrier and its record/subject bindings."""

    if isinstance(bom, (bytes, bytearray, str)):
        bom = canonical.loads(bom)
    _require(isinstance(bom, Mapping), "BOM must be an object")
    _require(bom.get("bomFormat") == "CycloneDX", "not a CycloneDX BOM")
    _require(bom.get("specVersion") == CDX_SPEC_VERSION, "unsupported CycloneDX version")
    _require(bom.get("$schema") == CDX_SCHEMA, "CycloneDX $schema mismatch")
    serial = bom.get("serialNumber")
    _require(isinstance(serial, str) and bool(_UUID_URN.fullmatch(serial)), "invalid serial")
    _require(_is_positive_int(bom.get("version")), "invalid BOM version")
    components = bom.get("components")
    _require(isinstance(components, list), "BOM components missing")
    declarations = bom.get("declarations")
    _require(isinstance(declarations, Mapping), "BOM declarations missing")
    evidence = declarations.get("evidence")
    _require(isinstance(evidence, list) and bool(evidence), "BOM record evidence missing")
    attachments = [
        item
        for item in evidence
        if isinstance(item, Mapping) and item.get("propertyName") == RECORD_ATTACHMENT_PROPERTY
    ]
    _require(len(attachments) == 1, "expected exactly one record attachment")
    data = attachments[0].get("data")
    _require(isinstance(data, list) and len(data) == 1, "record attachment data missing")
    contents = data[0].get("contents") if isinstance(data[0], Mapping) else None
    _require(isinstance(contents, Mapping), "record attachment contents missing")
    assert isinstance(contents, Mapping)
    attachment = contents.get("attachment")
    _require(isinstance(attachment, Mapping), "record attachment missing")
    _require(
        attachment.get("contentType") == RECORD_MEDIA_TYPE
        and attachment.get("encoding") == "base64",
        "record attachment media type or encoding mismatch",
    )
    payload = _b64decode(attachment.get("content"), field_name="record attachment")
    try:
        parsed = canonical.loads(payload)
    except canonical.CanonicalError as exc:
        raise CarrierError("record attachment is not strict JSON") from exc
    predicate = _record_dict(parsed)
    _require(
        canonical.canonical_bytes(predicate) == payload,
        "record attachment is not canonical record bytes",
    )
    if record is not None:
        supplied = _record_dict(record)
        _require(
            canonical.canonical_bytes(supplied) == payload,
            "BOM attachment differs from supplied record",
        )
    _require(
        serial == _deterministic_serial(predicate["id"]),
        "BOM serial is not deterministic for the attached record",
    )
    _require(
        len(components) == len(predicate["subjects"]),
        "BOM component count does not match record subjects",
    )
    for index, subject in enumerate(predicate["subjects"]):
        component = components[index]
        _require(isinstance(component, Mapping), "BOM component is malformed")
        hashes = component.get("hashes")
        _require(
            isinstance(hashes, list)
            and {"alg": "SHA-256", "content": subject["digest"]["value"]} in hashes,
            "BOM component hash does not match record subject",
        )
        properties = {
            item.get("name"): item.get("value")
            for item in component.get("properties", [])
            if isinstance(item, Mapping)
        }
        _require(
            properties.get(REPRESENTATION_PROPERTY) == subject["type"]
            and properties.get(ROLE_PROPERTY) == subject["role"]
            and properties.get(KIND_PROPERTY) == subject["kind"],
            "BOM component representation does not match record subject",
        )
    if expected_subject is not None:
        expected = (
            expected_subject if isinstance(expected_subject, (list, tuple)) else [expected_subject]
        )
        for wanted in expected:
            _require(isinstance(wanted, Mapping), "expected subject must be a mapping")
            digest = wanted.get("digest", wanted)
            wanted_type = wanted.get("type", "*")
            _require(
                any(
                    subject["digest"] == digest
                    and (wanted_type == "*" or subject["type"] == wanted_type)
                    for subject in predicate["subjects"]
                ),
                "BOM record is not bound to the expected subject",
            )
    return {
        "valid": True,
        "authenticated": False,
        "record": predicate,
        "record_id": predicate["id"],
        "serial": serial,
        "component_count": len(components),
    }


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def verify_carrier(
    carrier: Any, *, expected_subject: Any = None, record: Any = None
) -> dict[str, Any]:
    """Dispatch verification by carrier shape."""

    if isinstance(carrier, Mapping):
        if carrier.get("bomFormat") == "CycloneDX":
            return verify_cyclonedx_bom(carrier, expected_subject=expected_subject, record=record)
        if "payloadType" in carrier or "payload" in carrier:
            return verify_dsse(carrier, expected_subject=expected_subject, record=record)
        if "predicateType" in carrier or "_type" in carrier:
            return verify_statement(carrier, expected_subject=expected_subject, record=record)
    raise CarrierError("unrecognized carrier")


# Readable aliases for callers that prefer build/verify naming.
build_statement = make_statement
build_dsse_envelope = make_dsse
build_cyclonedx_bom = make_cyclonedx_bom
verify_dsse_envelope = verify_dsse
verify_in_toto_statement = verify_statement
verify_bom = verify_cyclonedx_bom


__all__ = [
    "CDX_SCHEMA",
    "CDX_SPEC_VERSION",
    "CarrierError",
    "DSSE_PAYLOAD_TYPE",
    "PLACEHOLDER_KEY_ID",
    "PLACEHOLDER_SIGNATURE",
    "RECORD_ATTACHMENT_PROPERTY",
    "REPRESENTATION_PROPERTY",
    "STATEMENT_TYPE",
    "build_cyclonedx_bom",
    "build_dsse_envelope",
    "build_statement",
    "make_cyclonedx_bom",
    "make_dsse",
    "make_statement",
    "verify_bom",
    "verify_carrier",
    "verify_cyclonedx_bom",
    "verify_dsse",
    "verify_dsse_envelope",
    "verify_in_toto_statement",
    "verify_statement",
]

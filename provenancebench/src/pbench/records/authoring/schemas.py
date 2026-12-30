"""JSON Schema 2020-12 generation for the record envelope and six contracts.

Every generated schema is self-contained: it has no external ``$ref`` and can
be validated by an offline validator after being loaded from disk. Per
ADR-0006 every object and property carries a ``description`` authored here;
the generated schemas are never hand-edited.
"""

from __future__ import annotations

from typing import Any

from pbench.records.model import (
    DECISION_RESULT_TYPES,
    DECISION_SCHEMA_IDS,
    DOMAIN_NAMES,
    ENVELOPE_URI,
    ENVELOPE_VERSION,
    RECORD_MEDIA_TYPE,
    REGISTRY_FORMAT,
    REGISTRY_VERSION,
    RUN_RESULT_TYPES,
    RUN_SCHEMA_IDS,
    SCHEMA_DIALECT,
)

JsonObject = dict[str, Any]

MAX_UINT = (1 << 53) - 1
TOKEN_PATTERN = r"^[a-z][a-z0-9_.-]*$"
VERSION_PATTERN = r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
DECIMAL_PATTERN = r"^-?(0|[1-9][0-9]*)(\.[0-9]+)?$"
HEX_PATTERN = r"^[0-9a-f]{64}$"
RECORD_ID_PATTERN = r"^sha256:[0-9a-f]{64}$"
URI_PATTERN = r"^[A-Za-z][A-Za-z0-9+.-]*:"
DATETIME_PATTERN = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?"
    r"(Z|[+-][0-9]{2}:[0-9]{2})$"
)
RELATION_TOKEN_PATTERN = r"^[a-z][a-z0-9_]*$"


def _obj(
    properties: JsonObject,
    required: list[str] | None = None,
    *,
    additional: bool = False,
    description: str | None = None,
) -> JsonObject:
    schema: JsonObject = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    schema["additionalProperties"] = additional
    if description is not None:
        schema["description"] = description
    return schema


def _string(
    *,
    pattern: str | None = None,
    min_length: int | None = None,
    max_length: int | None = None,
    enum: list[str] | None = None,
    const: str | None = None,
    description: str | None = None,
) -> JsonObject:
    schema: JsonObject = {"type": "string"}
    if pattern is not None:
        schema["pattern"] = pattern
    if min_length is not None:
        schema["minLength"] = min_length
    if max_length is not None:
        schema["maxLength"] = max_length
    if enum is not None:
        schema["enum"] = enum
    if const is not None:
        schema["const"] = const
    if description is not None:
        schema["description"] = description
    return schema


def _desc(schema: JsonObject, description: str) -> JsonObject:
    """Attach a description to an already-built subschema."""
    schema["description"] = description
    return schema


def _uint(*, minimum: int = 0, description: str | None = None) -> JsonObject:
    schema: JsonObject = {"type": "integer", "minimum": minimum, "maximum": MAX_UINT}
    if description is not None:
        schema["description"] = description
    return schema


def _boolean(description: str) -> JsonObject:
    return {"type": "boolean", "description": description}


def _decimal(*, description: str | None = None) -> JsonObject:
    schema: JsonObject = {"type": "string", "pattern": DECIMAL_PATTERN}
    if description is not None:
        schema["description"] = description
    return schema


def _nullable(schema: JsonObject, *, description: str | None = None) -> JsonObject:
    inner = dict(schema)
    inner.setdefault("description", "Value when present.")
    result: JsonObject = {
        "anyOf": [
            inner,
            {"type": "null", "description": "Explicit null when the value is absent."},
        ]
    }
    if description is not None:
        result["description"] = description
    return result


def _array(
    items: JsonObject,
    *,
    min_items: int | None = None,
    unique: bool = False,
    description: str | None = None,
) -> JsonObject:
    schema: JsonObject = {"type": "array", "items": items}
    if min_items is not None:
        schema["minItems"] = min_items
    if unique:
        schema["uniqueItems"] = True
    if description is not None:
        schema["description"] = description
    return schema


def _ref(name: str, *, description: str | None = None) -> JsonObject:
    result: JsonObject = {"$ref": f"#/$defs/{name}"}
    if description is not None:
        result["description"] = description
    return result


def primitive_defs() -> JsonObject:
    """Core primitive and envelope component definitions."""
    digest = _obj(
        {
            "alg": _string(const="sha256", description="Digest algorithm; v1 allows sha256 only."),
            "value": _string(
                pattern=HEX_PATTERN, description="64 lowercase hexadecimal digest octets."
            ),
        },
        ["alg", "value"],
        description="Core Digest over exact bytes or RFC 8785 canonical bytes.",
    )
    extensions = {
        "type": "object",
        "description": (
            "Contract-defined extensions; unknown critical members make the record "
            "unsupported for a must-understand consumer."
        ),
        "propertyNames": {"pattern": URI_PATTERN, "description": "Extension name as a URI."},
        "additionalProperties": _obj(
            {
                "critical": _boolean(
                    "True when a consumer that does not understand the extension "
                    "MUST treat the record as unsupported."
                ),
                "value": True,
            },
            ["critical", "value"],
            description="One extension: a criticality flag and a free-form value.",
        ),
    }
    subject = _obj(
        {
            "role": _string(
                pattern=TOKEN_PATTERN,
                description="The subject's function in the assessment, such as tested.",
            ),
            "type": _string(
                min_length=1,
                description="Representation type: what the digest covers, e.g. rep:manifest.",
            ),
            "digest": _ref("Digest", description="Digest over the subject's representation bytes."),
            "locator": _string(
                pattern=URI_PATTERN,
                description="Optional retrieval hint; never a substitute for the digest.",
            ),
            "mediaType": _string(
                min_length=1, description="Optional IANA media type of the bytes."
            ),
        },
        ["role", "type", "digest"],
        description=(
            "A digest-bound artifact the record is about; binding compares (role, type, digest)."
        ),
    )
    resource_ref = _obj(
        {
            "role": _string(
                pattern=TOKEN_PATTERN,
                description="Input role fixed by the contract, such as candidate.",
            ),
            "type": _string(
                min_length=1,
                description="Representation type of the input artifact.",
            ),
            "uri": _string(
                pattern=URI_PATTERN,
                description="Optional retrieval hint; the digest is the identity.",
            ),
            "digest": _ref("Digest", description="Digest over the input artifact bytes."),
            "mediaType": _string(
                min_length=1, description="Optional IANA media type of the input bytes."
            ),
        },
        ["type", "digest"],
        description="A digest-pinned input artifact consumed by the run.",
    )
    record_ref = _obj(
        {
            "id": _string(
                pattern=RECORD_ID_PATTERN, description="Content-addressed id of the cited record."
            ),
            "uri": _string(
                pattern=URI_PATTERN,
                description="Optional retrieval hint for the cited record.",
            ),
            "mediaType": _string(
                const=RECORD_MEDIA_TYPE, description="Media type of an assessment record."
            ),
        },
        ["id", "mediaType"],
        description="A digest-pinned reference to another assessment record.",
    )
    evidence_ref = _obj(
        {
            "role": _string(
                pattern=TOKEN_PATTERN,
                description="Evidence role fixed by the contract, such as null or fit.",
            ),
            "uri": _string(
                pattern=URI_PATTERN, description="Retrieval hint; the digest is the identity."
            ),
            "digest": _ref("Digest", description="Digest over the evidence artifact bytes."),
            "mediaType": _string(
                min_length=1, description="IANA media type of the evidence bytes."
            ),
            "recordId": _string(
                pattern=RECORD_ID_PATTERN,
                description="Required id of the record carried as evidence.",
            ),
        },
        ["uri", "digest", "mediaType"],
        description="A digest-pinned artifact or record relied on as evidence.",
    )
    evidence_ref["allOf"] = [
        {
            "if": {
                "properties": {"mediaType": {"const": RECORD_MEDIA_TYPE}},
                "required": ["mediaType"],
            },
            "then": {"required": ["recordId"]},
            "else": {"not": {"required": ["recordId"]}},
        }
    ]
    _desc(
        evidence_ref["allOf"][0],
        "A record-typed evidence reference must carry recordId; other evidence must not.",
    )
    coverage = _obj(
        {
            "examined": _uint(description="Number of population units the method examined."),
            "total": _nullable(
                _uint(),
                description="Population size; null only when genuinely unknown.",
            ),
            "unit": _string(
                pattern=TOKEN_PATTERN, description="Population unit token, such as tensors."
            ),
        },
        ["examined", "total", "unit"],
        description="How much of the declared population the method examined.",
    )
    method = _obj(
        {
            "id": _string(
                pattern=URI_PATTERN, description="URI identifying the method implementation."
            ),
            "version": _string(min_length=1, description="Publisher-defined method version."),
            "digest": _ref("Digest", description="Digest over the method implementation bytes."),
            "uri": _string(
                pattern=URI_PATTERN,
                description="Optional retrieval hint for the method implementation.",
            ),
            "mediaType": _string(
                min_length=1, description="Optional media type of the method artifact."
            ),
        },
        ["id", "version", "digest"],
        description="The digest-pinned code or procedure that produced the run.",
    )
    schema_ref = _obj(
        {
            "uri": _string(
                pattern=URI_PATTERN, description="$id of the JSON Schema that validates the value."
            ),
            "version": _string(
                pattern=VERSION_PATTERN,
                description="Schema version, independent of the result type.",
            ),
            "digest": _ref("Digest", description="Digest over the exact schema artifact bytes."),
        },
        ["uri", "version", "digest"],
        description="A digest-pinned JSON Schema artifact reference.",
    )
    contract_ref = _obj(
        {
            "id": _string(
                pattern=URI_PATTERN, description="URI identifying the assessment contract."
            ),
            "version": _string(
                pattern=VERSION_PATTERN, description="Contract version as MAJOR.MINOR."
            ),
            "digest": _ref("Digest", description="Digest over the exact contract artifact bytes."),
            "mediaType": _string(min_length=1, description="Media type of the contract artifact."),
        },
        ["id", "version", "digest", "mediaType"],
        description="A digest-pinned machine-readable assessment contract reference.",
    )
    lifecycle = _obj(
        {
            "state": _string(
                enum=["active", "withdrawn"],
                description="active records are current; withdrawn records retract themselves.",
            ),
            "expiresAt": _string(
                pattern=DATETIME_PATTERN, description="Optional RFC 3339 expiry timestamp."
            ),
            "supersedes": _array(
                _string(pattern=RECORD_ID_PATTERN, description="Id of the superseded record."),
                min_items=1,
                unique=True,
                description="Record ids this record replaces under the same scope.",
            ),
        },
        ["state"],
        description="Lifecycle state and supersession links for this record.",
    )
    result = _obj(
        {
            "type": _string(
                pattern=URI_PATTERN,
                description="Result type URI identifying the payload semantics.",
            ),
            "typeVersion": _string(
                pattern=VERSION_PATTERN, description="Major.minor version of the result type."
            ),
            "schema": _ref(
                "SchemaRef",
                description="Optional digest-pinned schema that validates the value.",
            ),
            "value": {
                "type": "object",
                "description": "Typed payload validated by the result schema.",
            },
        },
        ["type", "typeVersion", "value"],
        description="The typed result: semantics id, version, schema, and payload.",
    )
    run = _obj(
        {
            "status": _string(
                enum=["completed", "cannot_analyse", "out_of_scope"],
                description="completed means the method ran; the other tokens record refusals.",
            ),
            "method": _ref("Method", description="The method that produced this run."),
            "inputs": _array(
                _ref("ResourceRef", description="One digest-pinned input artifact."),
                description="Digest-pinned artifacts the method consumed.",
            ),
            "startedAt": _string(
                pattern=DATETIME_PATTERN, description="RFC 3339 start of the execution."
            ),
            "endedAt": _string(
                pattern=DATETIME_PATTERN, description="RFC 3339 end of the execution."
            ),
            "coverage": _ref("Coverage", description="Population coverage of the execution."),
            "reasons": _array(
                _string(
                    pattern=TOKEN_PATTERN,
                    description="Open lowercase snake-case reason token.",
                ),
                description="Reasons; required non-empty for cannot_analyse and out_of_scope.",
            ),
        },
        ["status", "method"],
        description="The execution record: method, inputs, status, coverage, reasons.",
    )
    run["allOf"] = [
        {
            "if": {
                "properties": {"status": {"enum": ["cannot_analyse", "out_of_scope"]}},
                "required": ["status"],
            },
            "then": {"required": ["reasons"], "properties": {"reasons": {"minItems": 1}}},
        }
    ]
    _desc(run["allOf"][0], "A refusing run must carry at least one reason token.")
    claim = _obj(
        {
            "id": _string(
                min_length=1,
                description="Optional local identifier; MUST NOT carry the claim mode.",
            ),
            "predicate": _string(
                pattern=URI_PATTERN,
                description="URI naming the proposition under test.",
            ),
            "asserter": _string(
                pattern=URI_PATTERN, description="Optional URI of the party that made the claim."
            ),
            "parameters": {
                "type": "object",
                "description": "Claim parameters; shape fixed by the assessment contract.",
            },
            "source": _ref("EvidenceRef", description="Optional artifact the claim was read from."),
        },
        ["predicate"],
        description="The assertion under test, not a detector's label.",
    )
    policy = _obj(
        {
            "id": _string(
                pattern=URI_PATTERN, description="URI identifying the assessment policy artifact."
            ),
            "uri": _string(
                pattern=URI_PATTERN,
                description="Retrieval hint for the policy artifact.",
            ),
            "version": _string(min_length=1, description="Publisher-defined policy version."),
            "digest": _ref("Digest", description="Digest over the exact policy artifact bytes."),
            "parameters": {
                "type": "object",
                "description": "Effective policy parameters; shape fixed by the contract.",
            },
            "mediaType": _string(
                min_length=1, description="Media type of the policy artifact bytes."
            ),
        },
        ["id", "version", "digest", "parameters"],
        description="The criteria and effective parameters used to reach the outcome.",
    )
    decision = _obj(
        {
            "outcome": _string(
                enum=["satisfied", "contradicted", "inconclusive"],
                description="The core policy judgment about the claim.",
            ),
            "reasons": _array(
                _string(
                    pattern=TOKEN_PATTERN,
                    description="Open lowercase snake-case reason token.",
                ),
                description="Reasons; required non-empty for an inconclusive outcome.",
            ),
            "coverage": _ref(
                "Coverage", description="Optional coverage readback copied from the cited run."
            ),
        },
        ["outcome"],
        description="The policy outcome and its reasons.",
    )
    decision["allOf"] = [
        {
            "if": {"properties": {"outcome": {"const": "inconclusive"}}, "required": ["outcome"]},
            "then": {"required": ["reasons"], "properties": {"reasons": {"minItems": 1}}},
        }
    ]
    _desc(decision["allOf"][0], "An inconclusive outcome must carry at least one reason token.")
    return {
        "Digest": digest,
        "Extensions": extensions,
        "Subject": subject,
        "ResourceRef": resource_ref,
        "RecordRef": record_ref,
        "EvidenceRef": evidence_ref,
        "Coverage": coverage,
        "Method": method,
        "SchemaRef": schema_ref,
        "ContractRef": contract_ref,
        "Lifecycle": lifecycle,
        "Result": result,
        "Run": run,
        "Claim": claim,
        "Policy": policy,
        "Decision": decision,
    }


def envelope_schema() -> JsonObject:
    """Closed two-kind assessment-record envelope."""
    defs = primitive_defs()
    envelope_all_of = [
        {
            "if": {"properties": {"kind": {"const": "run"}}, "required": ["kind"]},
            "then": {
                "required": ["run"],
                "not": {
                    "anyOf": [
                        {"required": ["claim"]},
                        {"required": ["observations"]},
                        {"required": ["policy"]},
                        {"required": ["decision"]},
                    ]
                },
            },
        },
        {
            "if": {"properties": {"kind": {"const": "decision"}}, "required": ["kind"]},
            "then": {
                "required": ["contract", "claim", "observations", "policy", "decision"],
                "not": {"required": ["run"]},
            },
        },
    ]
    _desc(envelope_all_of[0], "A run carries run and no decision members.")
    _desc(envelope_all_of[1], "A decision carries the decision members and no run member.")
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": ENVELOPE_URI,
        "title": "AI-BOM assessment record envelope 1.0",
        "description": (
            "Closed envelope for the two record kinds; subject entries carry "
            "role, representation type, and digest."
        ),
        "type": "object",
        "properties": {
            "envelope": _string(
                const=ENVELOPE_URI, description="Envelope identifier for this version."
            ),
            "envelopeVersion": _string(
                const=ENVELOPE_VERSION, description="Envelope version as MAJOR.MINOR."
            ),
            "id": _string(
                pattern=RECORD_ID_PATTERN,
                description="sha256 over the RFC 8785 canonical body with id removed.",
            ),
            "kind": _string(
                enum=["run", "decision"],
                description="run records an execution; decision records a policy outcome.",
            ),
            "issuer": _string(
                pattern=URI_PATTERN, description="URI claiming the record's issuer identity."
            ),
            "issuedAt": _string(
                pattern=DATETIME_PATTERN, description="RFC 3339 issuance timestamp."
            ),
            "lifecycle": _ref("Lifecycle", description="Lifecycle state and supersession links."),
            "subjects": _array(
                _ref("Subject", description="One digest-bound subject entry."),
                min_items=1,
                description="The artifacts this record is about.",
            ),
            "contract": _ref(
                "ContractRef", description="The machine contract that governs this record."
            ),
            "result": _ref("Result", description="The typed result payload."),
            "run": _ref("Run", description="Execution member; present on runs only."),
            "claim": _ref("Claim", description="The assertion under test; decisions only."),
            "observations": _array(
                _ref("RecordRef", description="One cited run reference."),
                min_items=1,
                description="The runs this decision interprets.",
            ),
            "policy": _ref("Policy", description="The assessment policy; decisions only."),
            "decision": _ref("Decision", description="The outcome; decisions only."),
            "evidence": _array(
                _ref("EvidenceRef", description="One digest-pinned evidence artifact."),
                description="Evidence artifacts and records this record relies on.",
            ),
            "extensions": _ref("Extensions", description="Contract-defined extensions."),
        },
        "required": [
            "envelope",
            "envelopeVersion",
            "id",
            "kind",
            "issuer",
            "issuedAt",
            "lifecycle",
            "subjects",
            "result",
        ],
        "additionalProperties": False,
        "allOf": envelope_all_of,
        "$defs": defs,
    }


def registry_schema() -> JsonObject:
    defs = primitive_defs()
    entry_all_of = [
        {
            "if": {
                "properties": {"status": {"enum": ["deprecated", "withdrawn"]}},
                "required": ["status"],
            },
            "then": {"required": ["statusAt"]},
        }
    ]
    _desc(
        entry_all_of[0],
        "A non-active status must record when the status was set.",
    )
    entry = _obj(
        {
            "type": _string(pattern=URI_PATTERN, description="Result type URI this entry maps."),
            "version": _string(
                pattern=VERSION_PATTERN, description="Result type version as MAJOR.MINOR."
            ),
            "kind": _string(
                enum=["run", "decision"],
                description="Record kind the result type belongs to.",
            ),
            "status": _string(
                enum=["active", "deprecated", "withdrawn"],
                description="Registry lifecycle status of this result type.",
            ),
            "statusAt": _string(
                pattern=DATETIME_PATTERN,
                description="When a deprecated/withdrawn status was set.",
            ),
            "schema": _ref("SchemaRef", description="Digest-pinned result schema for this entry."),
            "contracts": _array(
                _ref("ContractRef", description="One compatible contract reference."),
                min_items=1,
                description="Contracts that assess this result type.",
            ),
        },
        ["type", "version", "kind", "status"],
        description="One (type, version, kind) mapping to a schema and contracts.",
    )
    entry["allOf"] = entry_all_of
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": REGISTRY_FORMAT,
        "title": "AI-BOM result-type registry index 1.0",
        "description": "Discovery index mapping result types to schemas and contracts.",
        "type": "object",
        "properties": {
            "format": _string(const=REGISTRY_FORMAT, description="Registry format identifier."),
            "version": _string(const=REGISTRY_VERSION, description="Registry version."),
            "revision": _uint(description="Monotonic registry revision counter."),
            "id": _string(
                pattern=RECORD_ID_PATTERN,
                description="Content-addressed id over the registry body.",
            ),
            "issuedAt": _string(
                pattern=DATETIME_PATTERN, description="RFC 3339 publication timestamp."
            ),
            "entries": _array(
                _ref("RegistryEntry", description="One result-type mapping entry."),
                description="Canonical-order entries covering every result type.",
            ),
            "extensions": _ref("Extensions", description="Registry extensions."),
        },
        "required": ["format", "version", "revision", "id", "entries"],
        "additionalProperties": False,
        "$defs": {**defs, "RegistryEntry": entry},
    }


def contract_schema() -> JsonObject:
    """Schema for the generated machine-readable contract artifacts."""
    decision_row = _obj(
        {
            "when": _string(min_length=1, description="Condition expression selecting this row."),
            "outcome": _string(
                enum=["satisfied", "contradicted", "inconclusive"],
                description="Outcome this row yields when its condition holds.",
            ),
            "reasons": _array(
                _string(
                    pattern=TOKEN_PATTERN,
                    description="Reason token explaining the outcome.",
                ),
                description="Reasons carried with this row's outcome.",
            ),
            "notes": _string(description="Optional clarification for implementers."),
        },
        ["when", "outcome"],
        description="One ordered decision-table row.",
    )
    semantics = _obj(
        {
            "claims": _array(
                {"type": "object", "description": "One claim predicate specification."},
                min_items=1,
                description="Claim predicates this contract assesses.",
            ),
            "policyParameters": {
                "type": "object",
                "description": "Effective policy parameter shapes.",
            },
            "procedure": _array(
                {"type": "object", "description": "One procedure step with its rules."},
                min_items=1,
                description="Ordered deterministic decision procedure.",
            ),
            "scopeDefinitions": {
                "type": "object",
                "description": "Supersession and conflict scope projections.",
            },
            "consistencyRules": _array(
                _string(min_length=1, description="One consistency rule statement."),
                min_items=1,
                description="Cross-record consistency rules.",
            ),
        },
        [
            "claims",
            "policyParameters",
            "procedure",
            "scopeDefinitions",
            "consistencyRules",
        ],
        additional=False,
        description="Machine-checkable decision semantics embedded in the contract.",
    )
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": "urn:aibom:schema:assessment-contract:1",
        "title": "AI-BOM machine-readable assessment contract",
        "description": (
            "Artifact carrying the identifiers and rules needed to check records offline."
        ),
        "type": "object",
        "properties": {
            "id": _string(pattern=URI_PATTERN, description="URI identifying this contract."),
            "version": _string(
                pattern=VERSION_PATTERN, description="Contract version as MAJOR.MINOR."
            ),
            "mediaType": _string(
                min_length=1, description="Media type of the contract artifact bytes."
            ),
            "domain": _string(
                enum=list(DOMAIN_NAMES),
                description="Assessment domain this contract governs.",
            ),
            "title": _string(min_length=1, description="Human-readable contract title."),
            "source": _string(
                min_length=1,
                description="Path of the normative prose contract document.",
            ),
            "resultTypes": _obj(
                {
                    "run": _obj(
                        {
                            "type": _string(
                                pattern=URI_PATTERN,
                                description="Run result type URI.",
                            ),
                            "typeVersion": _string(
                                pattern=VERSION_PATTERN,
                                description="Run result type version.",
                            ),
                        },
                        ["type", "typeVersion"],
                        description="Run result type binding.",
                    ),
                    "decision": _obj(
                        {
                            "type": _string(
                                pattern=URI_PATTERN,
                                description="Decision result type URI.",
                            ),
                            "typeVersion": _string(
                                pattern=VERSION_PATTERN,
                                description="Decision result type version.",
                            ),
                        },
                        ["type", "typeVersion"],
                        description="Decision result type binding.",
                    ),
                },
                ["run", "decision"],
                description="Result type URIs and versions for both record kinds.",
            ),
            "schemas": _obj(
                {
                    "run": _obj(
                        {
                            "uri": _string(pattern=URI_PATTERN, description="Run schema $id."),
                            "version": _string(
                                pattern=VERSION_PATTERN, description="Run schema version."
                            ),
                            "digest": _ref(
                                "Digest", description="Digest over the run schema bytes."
                            ),
                            "file": _string(
                                min_length=1,
                                description="Pack-relative path of the run schema.",
                            ),
                        },
                        ["uri", "version", "digest", "file"],
                        description="Run result schema binding.",
                    ),
                    "decision": _obj(
                        {
                            "uri": _string(pattern=URI_PATTERN, description="Decision schema $id."),
                            "version": _string(
                                pattern=VERSION_PATTERN, description="Decision schema version."
                            ),
                            "digest": _ref(
                                "Digest", description="Digest over the decision schema bytes."
                            ),
                            "file": _string(
                                min_length=1,
                                description="Pack-relative path of the decision schema.",
                            ),
                        },
                        ["uri", "version", "digest", "file"],
                        description="Decision result schema binding.",
                    ),
                },
                ["run", "decision"],
                description="Digest-pinned result schema bindings for both kinds.",
            ),
            "schemaLess": _boolean(
                "True when the contract permits records without a result schema."
            ),
            "contractRequiredOnRun": _boolean("True when runs must carry a contract reference."),
            "requirements": {
                "type": "object",
                "description": "Subject, method, input, evidence, and claim requirements.",
            },
            "payloads": {
                "type": "object",
                "description": "Run and decision payload bindings and descriptions.",
            },
            "decisionTable": _array(
                decision_row,
                description="Ordered rows from conditions to outcomes and reasons.",
            ),
            "scope": {
                "type": "object",
                "description": "Supersession and conflict scope members.",
            },
            "semantics": semantics,
            "reasonCodes": {
                "type": "object",
                "description": "Open reason vocabulary per record kind.",
            },
            "reasonVocabulary": _string(
                enum=["open", "closed"],
                description="Whether unknown reason tokens are permitted.",
            ),
            "deterministic": _boolean("True when the decision procedure is deterministic."),
            "extensions": {
                "type": "object",
                "description": "Envelope and payload extension policies.",
            },
        },
        "required": [
            "id",
            "version",
            "mediaType",
            "domain",
            "title",
            "source",
            "resultTypes",
            "schemas",
            "schemaLess",
            "contractRequiredOnRun",
            "requirements",
            "payloads",
            "decisionTable",
            "scope",
            "semantics",
            "reasonCodes",
            "reasonVocabulary",
            "deterministic",
        ],
        "additionalProperties": False,
        "$defs": primitive_defs(),
    }


def all_schemas() -> dict[str, JsonObject]:
    """Return filename -> schema for every generated schema artifact."""
    from pbench.records.authoring._payload_schemas import SCHEMA_BUILDERS

    schemas: dict[str, JsonObject] = {
        "envelope.schema.json": envelope_schema(),
        "registry.schema.json": registry_schema(),
        "contract.schema.json": contract_schema(),
    }
    for domain in DOMAIN_NAMES:
        run_builder, decision_builder = SCHEMA_BUILDERS[domain]
        schemas[f"{domain}-run.schema.json"] = run_builder()
        schemas[f"{domain}-decision.schema.json"] = decision_builder()
    return schemas


def schema_id_for(domain: str, kind: str) -> str:
    if kind == "run":
        return RUN_SCHEMA_IDS[domain]
    if kind == "decision":
        return DECISION_SCHEMA_IDS[domain]
    raise ValueError(f"unknown record kind: {kind}")


def result_type_for(domain: str, kind: str) -> str:
    if kind == "run":
        return RUN_RESULT_TYPES[domain]
    if kind == "decision":
        return DECISION_RESULT_TYPES[domain]
    raise ValueError(f"unknown record kind: {kind}")

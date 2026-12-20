"""JSON Schema 2020-12 generation for the record envelope and six contracts.

Every generated schema is self-contained: it has no external ``$ref`` and can
be validated by an offline validator after being loaded from disk.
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


def _obj(
    properties: JsonObject,
    required: list[str] | None = None,
    *,
    additional: bool = False,
) -> JsonObject:
    schema: JsonObject = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    schema["additionalProperties"] = additional
    return schema


def _string(
    *,
    pattern: str | None = None,
    min_length: int | None = None,
    max_length: int | None = None,
    enum: list[str] | None = None,
    const: str | None = None,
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
    return schema


def _uint(*, minimum: int = 0) -> JsonObject:
    return {"type": "integer", "minimum": minimum, "maximum": MAX_UINT}


def _decimal() -> JsonObject:
    return {"type": "string", "pattern": DECIMAL_PATTERN}


def _nullable(schema: JsonObject) -> JsonObject:
    return {"anyOf": [schema, {"type": "null"}]}


def _array(items: JsonObject, *, min_items: int | None = None, unique: bool = False) -> JsonObject:
    schema: JsonObject = {"type": "array", "items": items}
    if min_items is not None:
        schema["minItems"] = min_items
    if unique:
        schema["uniqueItems"] = True
    return schema


def _ref(name: str) -> JsonObject:
    return {"$ref": f"#/$defs/{name}"}


def primitive_defs() -> JsonObject:
    """Core primitive and envelope component definitions."""
    digest = _obj(
        {"alg": _string(const="sha256"), "value": _string(pattern=HEX_PATTERN)},
        ["alg", "value"],
    )
    extensions = {
        "type": "object",
        "propertyNames": {"pattern": URI_PATTERN},
        "additionalProperties": _obj(
            {"critical": {"type": "boolean"}, "value": True}, ["critical", "value"]
        ),
    }
    subject = _obj(
        {
            "role": _string(pattern=TOKEN_PATTERN),
            "kind": _string(pattern=TOKEN_PATTERN),
            "type": _string(min_length=1),
            "digest": _ref("Digest"),
            "locator": _string(pattern=URI_PATTERN),
            "mediaType": _string(min_length=1),
        },
        ["role", "kind", "type", "digest"],
    )
    resource_ref = _obj(
        {
            "role": _string(pattern=TOKEN_PATTERN),
            "type": _string(min_length=1),
            "uri": _string(pattern=URI_PATTERN),
            "digest": _ref("Digest"),
            "mediaType": _string(min_length=1),
        },
        ["type", "digest"],
    )
    record_ref = _obj(
        {
            "id": _string(pattern=RECORD_ID_PATTERN),
            "uri": _string(pattern=URI_PATTERN),
            "mediaType": _string(const=RECORD_MEDIA_TYPE),
        },
        ["id", "mediaType"],
    )
    evidence_ref = _obj(
        {
            "role": _string(pattern=TOKEN_PATTERN),
            "uri": _string(pattern=URI_PATTERN),
            "digest": _ref("Digest"),
            "mediaType": _string(min_length=1),
            "recordId": _string(pattern=RECORD_ID_PATTERN),
        },
        ["uri", "digest", "mediaType"],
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
    coverage = _obj(
        {
            "examined": _uint(),
            "total": _nullable(_uint()),
            "unit": _string(pattern=TOKEN_PATTERN),
        },
        ["examined", "total", "unit"],
    )
    method = _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(min_length=1),
            "digest": _ref("Digest"),
            "uri": _string(pattern=URI_PATTERN),
            "mediaType": _string(min_length=1),
        },
        ["id", "version", "digest"],
    )
    schema_ref = _obj(
        {
            "uri": _string(pattern=URI_PATTERN),
            "version": _string(pattern=VERSION_PATTERN),
            "digest": _ref("Digest"),
        },
        ["uri", "version", "digest"],
    )
    contract_ref = _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(pattern=VERSION_PATTERN),
            "digest": _ref("Digest"),
            "mediaType": _string(min_length=1),
        },
        ["id", "version", "digest", "mediaType"],
    )
    lifecycle = _obj(
        {
            "state": _string(enum=["active", "withdrawn"]),
            "expiresAt": _string(pattern=DATETIME_PATTERN),
            "supersedes": _array(_string(pattern=RECORD_ID_PATTERN), min_items=1, unique=True),
        },
        ["state"],
    )
    result = _obj(
        {
            "type": _string(pattern=URI_PATTERN),
            "typeVersion": _string(pattern=VERSION_PATTERN),
            "schema": _ref("SchemaRef"),
            "value": {"type": "object"},
        },
        ["type", "typeVersion", "value"],
    )
    run = _obj(
        {
            "status": _string(enum=["completed", "cannot_analyse", "out_of_scope"]),
            "method": _ref("Method"),
            "inputs": _array(_ref("ResourceRef")),
            "startedAt": _string(pattern=DATETIME_PATTERN),
            "endedAt": _string(pattern=DATETIME_PATTERN),
            "coverage": _ref("Coverage"),
            "reasons": _array(_string(pattern=TOKEN_PATTERN)),
        },
        ["status", "method"],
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
    claim = _obj(
        {
            "id": _string(min_length=1),
            "predicate": _string(pattern=URI_PATTERN),
            "asserter": _string(pattern=URI_PATTERN),
            "parameters": {"type": "object"},
            "source": _ref("EvidenceRef"),
        },
        ["predicate"],
    )
    policy = _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "uri": _string(pattern=URI_PATTERN),
            "version": _string(min_length=1),
            "digest": _ref("Digest"),
            "parameters": {"type": "object"},
            "mediaType": _string(min_length=1),
        },
        ["id", "version", "digest", "parameters"],
    )
    decision = _obj(
        {
            "outcome": _string(enum=["satisfied", "contradicted", "inconclusive"]),
            "reasons": _array(_string(pattern=TOKEN_PATTERN)),
            "coverage": _ref("Coverage"),
        },
        ["outcome"],
    )
    decision["allOf"] = [
        {
            "if": {"properties": {"outcome": {"const": "inconclusive"}}, "required": ["outcome"]},
            "then": {"required": ["reasons"], "properties": {"reasons": {"minItems": 1}}},
        }
    ]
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
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": ENVELOPE_URI,
        "title": "AI-BOM assessment record envelope 1.0",
        "type": "object",
        "properties": {
            "envelope": _string(const=ENVELOPE_URI),
            "envelopeVersion": _string(const=ENVELOPE_VERSION),
            "id": _string(pattern=RECORD_ID_PATTERN),
            "kind": _string(enum=["run", "decision"]),
            "issuer": _string(pattern=URI_PATTERN),
            "issuedAt": _string(pattern=DATETIME_PATTERN),
            "lifecycle": _ref("Lifecycle"),
            "subjects": _array(_ref("Subject"), min_items=1),
            "contract": _ref("ContractRef"),
            "result": _ref("Result"),
            "run": _ref("Run"),
            "claim": _ref("Claim"),
            "observations": _array(_ref("RecordRef"), min_items=1),
            "policy": _ref("Policy"),
            "decision": _ref("Decision"),
            "evidence": _array(_ref("EvidenceRef")),
            "extensions": _ref("Extensions"),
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
        "allOf": [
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
        ],
        "$defs": defs,
    }


def registry_schema() -> JsonObject:
    defs = primitive_defs()
    entry = _obj(
        {
            "type": _string(pattern=URI_PATTERN),
            "version": _string(pattern=VERSION_PATTERN),
            "kind": _string(enum=["run", "decision"]),
            "status": _string(enum=["active", "deprecated", "withdrawn"]),
            "statusAt": _string(pattern=DATETIME_PATTERN),
            "schema": _ref("SchemaRef"),
            "contracts": _array(_ref("ContractRef"), min_items=1),
        },
        ["type", "version", "kind", "status"],
    )
    entry["allOf"] = [
        {
            "if": {
                "properties": {"status": {"enum": ["deprecated", "withdrawn"]}},
                "required": ["status"],
            },
            "then": {"required": ["statusAt"]},
        }
    ]
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": REGISTRY_FORMAT,
        "title": "AI-BOM result-type registry index 1.0",
        "type": "object",
        "properties": {
            "format": _string(const=REGISTRY_FORMAT),
            "version": _string(const=REGISTRY_VERSION),
            "revision": _uint(),
            "id": _string(pattern=RECORD_ID_PATTERN),
            "issuedAt": _string(pattern=DATETIME_PATTERN),
            "entries": _array(entry),
            "extensions": _ref("Extensions"),
        },
        "required": ["format", "version", "revision", "id", "entries"],
        "additionalProperties": False,
        "$defs": {**defs, "RegistryEntry": entry},
    }


def contract_schema() -> JsonObject:
    """Schema for the generated machine-readable contract artifacts."""
    decision_row = _obj(
        {
            "when": _string(min_length=1),
            "outcome": _string(enum=["satisfied", "contradicted", "inconclusive"]),
            "reasons": _array(_string(pattern=TOKEN_PATTERN)),
            "notes": _string(),
        },
        ["when", "outcome"],
    )
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": "urn:aibom:schema:assessment-contract:1",
        "title": "AI-BOM machine-readable assessment contract",
        "type": "object",
        "properties": {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(pattern=VERSION_PATTERN),
            "mediaType": _string(min_length=1),
            "domain": _string(enum=list(DOMAIN_NAMES)),
            "title": _string(min_length=1),
            "source": _string(min_length=1),
            "resultTypes": _obj(
                {
                    "run": _obj(
                        {
                            "type": _string(pattern=URI_PATTERN),
                            "typeVersion": _string(pattern=VERSION_PATTERN),
                        },
                        ["type", "typeVersion"],
                    ),
                    "decision": _obj(
                        {
                            "type": _string(pattern=URI_PATTERN),
                            "typeVersion": _string(pattern=VERSION_PATTERN),
                        },
                        ["type", "typeVersion"],
                    ),
                },
                ["run", "decision"],
            ),
            "schemas": _obj(
                {
                    "run": _obj(
                        {
                            "uri": _string(pattern=URI_PATTERN),
                            "version": _string(pattern=VERSION_PATTERN),
                            "digest": _ref("Digest"),
                            "file": _string(min_length=1),
                        },
                        ["uri", "version", "digest", "file"],
                    ),
                    "decision": _obj(
                        {
                            "uri": _string(pattern=URI_PATTERN),
                            "version": _string(pattern=VERSION_PATTERN),
                            "digest": _ref("Digest"),
                            "file": _string(min_length=1),
                        },
                        ["uri", "version", "digest", "file"],
                    ),
                },
                ["run", "decision"],
            ),
            "schemaLess": {"type": "boolean"},
            "contractRequiredOnRun": {"type": "boolean"},
            "requirements": {"type": "object"},
            "payloads": {"type": "object"},
            "decisionTable": _array(decision_row),
            "scope": {"type": "object"},
            "semantics": {
                "type": "object",
                "properties": {
                    "claims": {"type": "array", "minItems": 1},
                    "policyParameters": {"type": "object"},
                    "procedure": {"type": "array", "minItems": 1},
                    "scopeDefinitions": {"type": "object"},
                    "consistencyRules": {"type": "array", "minItems": 1},
                },
                "required": [
                    "claims",
                    "policyParameters",
                    "procedure",
                    "scopeDefinitions",
                    "consistencyRules",
                ],
                "additionalProperties": False,
            },
            "reasonCodes": {"type": "object"},
            "reasonVocabulary": _string(enum=["open", "closed"]),
            "deterministic": {"type": "boolean"},
            "extensions": {"type": "object"},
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

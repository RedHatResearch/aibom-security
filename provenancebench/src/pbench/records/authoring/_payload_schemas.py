"""Domain-specific result.value schemas, composed with the core envelope."""

from __future__ import annotations

from typing import Any

from pbench.records.authoring.schemas import (
    DATETIME_PATTERN,
    TOKEN_PATTERN,
    URI_PATTERN,
    _array,
    _decimal,
    _nullable,
    _obj,
    _ref,
    _string,
    _uint,
    primitive_defs,
)
from pbench.records.model import (
    DECISION_SCHEMA_IDS,
    RUN_SCHEMA_IDS,
)

JsonObject = dict[str, Any]


def _base_defs() -> JsonObject:
    return primitive_defs()


def _envelope_with_payload(
    payload_def: str, defs: JsonObject, title: str, schema_id: str
) -> JsonObject:
    """Build a self-contained schema for a contract's ``result.value``.

    Result schemas validate only the typed payload, not the envelope. The
    envelope schema is separate and is applied first by consumers.
    """
    root: JsonObject = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": schema_id,
        "title": title,
        "$defs": defs,
    }
    root.update(defs[payload_def])
    return root


def _score(unit: str | None = None, *, nullable: bool = False) -> JsonObject:
    value = _nullable(_decimal()) if nullable else _decimal()
    unit_schema = _string(const=unit) if unit is not None else _string(pattern=TOKEN_PATTERN)
    return _obj({"value": value, "unit": unit_schema}, ["value", "unit"])


def _calibration_ref(role: str) -> JsonObject:
    return _obj(
        {
            "role": _string(const=role),
            "uri": _string(pattern=URI_PATTERN),
            "digest": _ref("Digest"),
            "mediaType": _string(min_length=1),
        },
        ["role", "uri", "digest", "mediaType"],
    )


def _calibration() -> JsonObject:
    refs = {
        "nullDistribution": _ref("NullRef"),
        "fit": _ref("FitRef"),
        "domain": _ref("DomainRef"),
    }
    schema = _obj(
        {
            "status": _string(enum=["valid", "missing", "out_of_domain"]),
            "nullDistribution": _nullable(_ref("NullRef")),
            "fit": _nullable(_ref("FitRef")),
            "domain": _nullable(_ref("DomainRef")),
            "digest": _nullable(_ref("Digest")),
        },
        ["status", "nullDistribution", "fit", "domain", "digest"],
    )
    schema["allOf"] = [
        {
            "if": {
                "properties": {"status": {"const": "valid"}},
                "required": ["status"],
            },
            "then": {"properties": {**refs, "digest": _ref("Digest")}},
        },
        {
            "if": {
                "properties": {"status": {"const": "missing"}},
                "required": ["status"],
            },
            "then": {
                "properties": {
                    "nullDistribution": {"type": "null"},
                    "fit": {"type": "null"},
                    "domain": {"type": "null"},
                }
            },
        },
        {
            "if": {
                "properties": {"status": {"const": "out_of_domain"}},
                "required": ["status"],
            },
            "then": {"properties": {**refs, "digest": _ref("Digest")}},
        },
    ]
    return schema


def _calibration_defs() -> JsonObject:
    return {
        "NullRef": _calibration_ref("null"),
        "FitRef": _calibration_ref("fit"),
        "DomainRef": _calibration_ref("calibration_domain"),
        "Calibration": _calibration(),
    }


def _lineage_failure() -> JsonObject:
    return _obj(
        {
            "status": _string(enum=["cannot_analyse", "out_of_scope"]),
            "attemptedRole": _string(pattern=TOKEN_PATTERN),
            "attemptedType": _string(min_length=1),
            "locator": _string(pattern=URI_PATTERN),
            "reason": _string(pattern=TOKEN_PATTERN),
        },
        ["status", "attemptedRole", "attemptedType", "reason"],
    )


def lineage_run_schema() -> JsonObject:
    defs = _base_defs()
    defs.update(_calibration_defs())
    defs["Statistic"] = _score(nullable=True)
    defs["LineageFailure"] = _lineage_failure()
    value = _obj(
        {
            "relation": _string(pattern=r"^[a-z][a-z0-9_]*$"),
            "transformationClass": _string(pattern=TOKEN_PATTERN),
            "statistic": _ref("Statistic"),
            "calibration": _ref("Calibration"),
            "failure": _ref("LineageFailure"),
        },
        ["relation", "transformationClass", "statistic"],
    )
    value["allOf"] = [
        {
            "if": {"required": ["failure"]},
            "then": {
                "not": {"required": ["calibration"]},
                "properties": {
                    "statistic": {
                        "properties": {"value": {"type": "null"}},
                        "required": ["value"],
                    }
                },
            },
            "else": {
                "required": ["calibration"],
                "not": {"required": ["failure"]},
            },
        }
    ]
    defs["LineageRunValue"] = value
    return _envelope_with_payload(
        "LineageRunValue", defs, "Lineage run result.value", RUN_SCHEMA_IDS["lineage"]
    )


def lineage_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs.update(_calibration_defs())
    defs["Score"] = _score(nullable=True)
    defs["LineageDecisionValue"] = _obj(
        {
            "relation": _string(pattern=r"^[a-z][a-z0-9_]*$"),
            "transformationClass": _string(pattern=TOKEN_PATTERN),
            "score": _ref("Score"),
            "calibration": _ref("Calibration"),
        },
        ["relation", "transformationClass", "score", "calibration"],
    )
    return _envelope_with_payload(
        "LineageDecisionValue",
        defs,
        "Lineage decision result.value",
        DECISION_SCHEMA_IDS["lineage"],
    )


def _tool_identity() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "name": _string(min_length=1),
            "version": _string(min_length=1),
            "digest": _ref("Digest"),
            "uri": _string(pattern=URI_PATTERN),
            "mediaType": _string(min_length=1),
        },
        ["id", "version", "digest"],
    )


def _licence_source() -> JsonObject:
    return _obj(
        {
            "kind": _string(
                enum=["hub-metadata", "licence-file", "spdx-document", "bom", "scan-report"]
            ),
            "uri": _string(pattern=URI_PATTERN),
            "digest": _ref("Digest"),
            "mediaType": _string(min_length=1),
            "location": _string(min_length=1),
            "evidenceRole": _string(pattern=TOKEN_PATTERN),
            "observedAt": _string(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T"),
        },
        ["kind", "uri", "digest", "mediaType", "location", "evidenceRole"],
    )


def _licence_observation() -> JsonObject:
    schema = _obj(
        {
            "subjectRole": _string(enum=["base", "candidate"]),
            "status": _string(enum=["observed", "not_found", "unparsed", "unreadable"]),
            "expression": _nullable(_string()),
            "basis": _string(enum=["declared", "concluded", "normalized"]),
            "rawExpression": _string(),
            "source": _ref("LicenceSource"),
            "coverage": _ref("Coverage"),
        },
        ["subjectRole", "status", "expression", "source"],
    )
    schema["allOf"] = [
        {
            "if": {
                "properties": {"status": {"const": "observed"}},
                "required": ["status"],
            },
            "then": {
                "required": ["basis", "expression"],
                "properties": {"expression": {"type": "string"}},
            },
        },
        {
            "if": {
                "properties": {"status": {"enum": ["not_found", "unparsed", "unreadable"]}},
                "required": ["status"],
            },
            "then": {"properties": {"expression": {"type": "null"}}},
        },
        {
            "if": {
                "properties": {"basis": {"const": "normalized"}},
                "required": ["basis"],
            },
            "then": {"required": ["rawExpression"]},
        },
    ]
    return schema


def _attempted_licence_source() -> JsonObject:
    return _obj(
        {
            "kind": _string(
                enum=["hub-metadata", "licence-file", "spdx-document", "bom", "scan-report"]
            ),
            "uri": _string(pattern=URI_PATTERN),
            "location": _string(min_length=1),
            "reason": _string(pattern=TOKEN_PATTERN),
            "mediaType": _string(min_length=1),
            "observedAt": _string(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T"),
            "unverifiedDigest": _ref("Digest"),
        },
        ["kind", "uri", "location", "reason"],
    )


def licence_run_schema() -> JsonObject:
    defs = _base_defs()
    defs["ToolIdentity"] = _tool_identity()
    defs["LicenceSource"] = _licence_source()
    defs["AttemptedLicenceSource"] = _attempted_licence_source()
    defs["LicenceObservation"] = _licence_observation()
    defs["LicenceRunValue"] = _obj(
        {
            "tool": _ref("ToolIdentity"),
            "subjects": _array(_ref("Subject"), min_items=2),
            "inputs": _array(_ref("ResourceRef"), min_items=2),
            "observations": _array(_ref("LicenceObservation"), min_items=1),
            "attemptedSources": _array(_ref("AttemptedLicenceSource")),
            "coverage": _ref("Coverage"),
            "notes": _string(),
        },
        ["tool", "subjects", "inputs", "observations", "coverage"],
    )
    return _envelope_with_payload(
        "LicenceRunValue", defs, "Licence run result.value", RUN_SCHEMA_IDS["licence"]
    )


def _violation() -> JsonObject:
    return _obj(
        {
            "rule": _string(
                enum=[
                    "candidate_denied",
                    "candidate_not_allowed",
                    "pair_not_compatible",
                    "restrictive_to_permissive",
                ]
            ),
            "base": _string(),
            "candidate": _string(),
        },
        ["rule", "base", "candidate"],
    )


def _derivation() -> JsonObject:
    return _obj(
        {
            "status": _string(enum=["not_required", "established", "not_established"]),
            "basis": _string(enum=["lineage-decision", "derivation-attestation", "none"]),
            "evidence": _array(_ref("Digest")),
        },
        ["status", "basis", "evidence"],
    )


def licence_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["Violation"] = _violation()
    defs["EffectiveLicences"] = _obj(
        {"base": _string(), "candidate": _string()}, ["base", "candidate"]
    )
    defs["DerivationStatus"] = _derivation()
    defs["LicenceDecisionValue"] = _obj(
        {
            "score": _nullable(
                _obj(
                    {"value": _uint(), "unit": _string(const="violations")},
                    ["value", "unit"],
                )
            ),
            "violations": _array(_ref("Violation")),
            "effectiveLicences": _ref("EffectiveLicences"),
            "derivation": _ref("DerivationStatus"),
            "notes": _string(),
        },
        ["score", "violations", "derivation"],
    )
    return _envelope_with_payload(
        "LicenceDecisionValue",
        defs,
        "Licence decision result.value",
        DECISION_SCHEMA_IDS["licence"],
    )


def _database() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "snapshot": _string(min_length=1),
            "digest": _ref("Digest"),
            "createdAt": _string(pattern=DATETIME_PATTERN),
            "retrievedAt": _string(pattern=DATETIME_PATTERN),
            "sources": _array(_string(pattern=URI_PATTERN)),
        },
        ["id", "snapshot", "digest", "retrievedAt"],
    )


def _scanner() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(min_length=1),
            "configurationDigest": _ref("Digest"),
            "database": _ref("Database"),
        },
        ["id", "version"],
    )


def _cvss() -> JsonObject:
    return _obj(
        {
            "version": _string(enum=["2.0", "3.0", "3.1", "4.0"]),
            "vector": _string(),
            "score": _decimal(),
            "source": _string(),
        },
        ["version", "score"],
    )


def _fix() -> JsonObject:
    return _obj(
        {
            "state": _string(enum=["fixed", "not_fixed", "wont_fix", "unknown", "not_applicable"]),
            "versions": _array(_string()),
            "advisory": _string(pattern=URI_PATTERN),
        },
        ["state", "versions"],
    )


def _affected() -> JsonObject:
    return _obj(
        {
            "locator": _string(min_length=1),
            "version": _string(min_length=1),
            "digest": _ref("Digest"),
        },
        ["locator", "version"],
    )


def _reachability() -> JsonObject:
    return _obj(
        {
            "state": _string(enum=["reachable", "not_reachable", "unknown", "not_applicable"]),
            "scannerReported": {"type": "boolean"},
            "reason": _string(pattern=TOKEN_PATTERN),
            "method": _ref("Method"),
            "evidence": _array(_ref("EvidenceRef")),
        },
        ["state"],
    )


def _finding() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1),
            "severity": _string(enum=["unknown", "none", "low", "medium", "high", "critical"]),
            "scannerSeverity": _string(),
            "cvss": _array(_ref("Cvss")),
            "fix": _ref("Fix"),
            "source": _string(min_length=1),
            "affected": _array(_ref("Affected"), min_items=1),
            "reachability": _ref("Reachability"),
            "references": _array(_ref("EvidenceRef")),
        },
        ["id", "severity", "fix", "source", "affected"],
    )


def _supplier_statement() -> JsonObject:
    return _obj(
        {
            "vulnerabilityId": _string(min_length=1),
            "component": _string(min_length=1),
            "status": _string(enum=["not_affected", "affected", "fixed", "under_investigation"]),
            "justification": _string(pattern=TOKEN_PATTERN),
            "issuer": _string(pattern=URI_PATTERN),
            "statement": _ref("EvidenceRef"),
        },
        ["vulnerabilityId", "component", "status", "issuer", "statement"],
    )


def _exclusion() -> JsonObject:
    return _obj(
        {
            "locator": _string(min_length=1),
            "reason": _string(enum=["not_scanned", "unsupported", "unreadable", "not_applicable"]),
            "count": _uint(),
            "detail": _string(),
        },
        ["locator", "reason"],
    )


def cve_run_schema() -> JsonObject:
    defs = _base_defs()
    for name, builder in [
        ("Database", _database),
        ("Scanner", _scanner),
        ("Cvss", _cvss),
        ("Fix", _fix),
        ("Affected", _affected),
        ("Reachability", _reachability),
        ("Finding", _finding),
        ("SupplierStatement", _supplier_statement),
        ("Exclusion", _exclusion),
    ]:
        defs[name] = builder()
    defs["CveRunValue"] = _obj(
        {
            "scanner": _ref("Scanner"),
            "findings": _array(_ref("Finding")),
            "score": _obj(
                {"value": _nullable(_decimal()), "unit": _string(const="findings")},
                ["value", "unit"],
            ),
            "exclusions": _array(_ref("Exclusion")),
            "supplierStatements": _array(_ref("SupplierStatement")),
        },
        ["scanner", "findings", "score"],
    )
    return _envelope_with_payload(
        "CveRunValue", defs, "CVE run result.value", RUN_SCHEMA_IDS["cve"]
    )


def _indeterminate_finding() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1),
            "affected": _string(),
            "reason": _string(pattern=TOKEN_PATTERN),
        },
        ["id", "reason"],
    )


def _excepted_finding() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1),
            "affected": _string(),
            "mode": _string(enum=["allowed", "ignored"]),
            "justification": _string(min_length=1),
        },
        ["id", "mode", "justification"],
    )


def cve_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["IndeterminateFinding"] = _indeterminate_finding()
    defs["ExceptedFinding"] = _excepted_finding()
    defs["CveDecisionValue"] = _obj(
        {
            "procedure": _string(const="urn:aibom:procedure:cve-policy:1"),
            "score": _obj(
                {
                    "value": _nullable(_decimal()),
                    "unit": _string(const="policy_violations"),
                },
                ["value", "unit"],
            ),
            "evaluatedFindings": _uint(),
            "policyRelevantFindings": _uint(),
            "indeterminateFindings": _array(_ref("IndeterminateFinding")),
            "exceptedFindings": _array(_ref("ExceptedFinding")),
            "coverageComplete": {"type": "boolean"},
        },
        [
            "procedure",
            "score",
            "evaluatedFindings",
            "policyRelevantFindings",
            "indeterminateFindings",
            "exceptedFindings",
            "coverageComplete",
        ],
    )
    return _envelope_with_payload(
        "CveDecisionValue",
        defs,
        "CVE decision result.value",
        DECISION_SCHEMA_IDS["cve"],
    )


def _mcp_server() -> JsonObject:
    return _obj(
        {
            "uri": _string(pattern=URI_PATTERN),
            "protocolVersion": _nullable(_string()),
            "implementation": _nullable(
                _obj({"name": _string(), "version": _string()}, ["name", "version"])
            ),
            "transport": _string(pattern=TOKEN_PATTERN),
            "capabilities": {"type": "object"},
        },
        ["uri", "protocolVersion", "transport"],
    )


def _mcp_tool() -> JsonObject:
    schema = _obj(
        {
            "name": _string(min_length=1),
            "descriptorDigest": _ref("Digest"),
            "assessment": _string(enum=["assessed", "not_assessed"]),
            "notAssessedReason": _string(pattern=TOKEN_PATTERN),
        },
        ["name", "assessment"],
    )
    schema["allOf"] = [
        {
            "if": {
                "properties": {"assessment": {"const": "assessed"}},
                "required": ["assessment"],
            },
            "then": {
                "required": ["descriptorDigest"],
                "not": {"required": ["notAssessedReason"]},
            },
            "else": {"required": ["notAssessedReason"]},
        }
    ]
    return schema


def _mcp_finding() -> JsonObject:
    return _obj(
        {
            "tool": _string(min_length=1),
            "rule": _string(min_length=1),
            "severity": _string(enum=["info", "low", "medium", "high", "critical"]),
            "effect": _string(enum=["restrict", "observe"]),
            "message": _string(max_length=4096),
        },
        ["tool", "rule", "severity", "effect"],
    )


def _mcp_ruleset_ref() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(min_length=1),
            "digest": _ref("Digest"),
            "uri": _string(pattern=URI_PATTERN),
            "mediaType": _string(const="application/json"),
        },
        ["id", "version", "digest", "mediaType"],
    )


def _mcp_enumeration() -> JsonObject:
    schema = _obj(
        {
            "complete": {"type": "boolean"},
            "reason": _string(pattern=TOKEN_PATTERN),
        },
        ["complete"],
    )
    schema["allOf"] = [
        {
            "if": {
                "properties": {"complete": {"const": False}},
                "required": ["complete"],
            },
            "then": {"required": ["reason"]},
        }
    ]
    return schema


def _mcp_snapshot() -> JsonObject:
    return _obj(
        {
            "endpoint": _string(pattern=URI_PATTERN),
            "transport": _string(pattern=TOKEN_PATTERN),
            "observedAt": _string(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T"),
            "inventoryDigest": _ref("Digest"),
            "transcriptDigest": _ref("Digest"),
        },
        ["endpoint", "transport", "observedAt", "inventoryDigest", "transcriptDigest"],
    )


def _mcp_summary() -> JsonObject:
    severity_counts = _obj(
        {name: _uint() for name in ("info", "low", "medium", "high", "critical")},
        ["info", "low", "medium", "high", "critical"],
    )
    return _obj(
        {
            "toolsEnumerated": _uint(),
            "toolsAssessed": _uint(),
            "unrestrictedTools": _uint(),
            "findingsTotal": _uint(),
            "findingsBySeverity": severity_counts,
        },
        [
            "toolsEnumerated",
            "toolsAssessed",
            "unrestrictedTools",
            "findingsTotal",
            "findingsBySeverity",
        ],
    )


def _mcp_attempt() -> JsonObject:
    return _obj(
        {
            "endpoint": _string(pattern=URI_PATTERN),
            "transport": _string(pattern=TOKEN_PATTERN),
            "attemptedAt": _string(pattern=DATETIME_PATTERN),
            "method": _string(pattern=TOKEN_PATTERN),
            "failureReason": _string(pattern=TOKEN_PATTERN),
        },
        ["endpoint", "transport", "attemptedAt", "method", "failureReason"],
    )


def mcp_run_schema() -> JsonObject:
    defs = _base_defs()
    defs["McpServer"] = _mcp_server()
    defs["McpTool"] = _mcp_tool()
    defs["McpFinding"] = _mcp_finding()
    defs["McpRulesetRef"] = _mcp_ruleset_ref()
    defs["McpEnumeration"] = _mcp_enumeration()
    defs["McpSnapshot"] = _mcp_snapshot()
    defs["McpAttempt"] = _mcp_attempt()
    defs["McpSummary"] = _mcp_summary()
    defs["McpRunValue"] = _obj(
        {
            "observationMode": _string(enum=["static_package", "live_endpoint"]),
            "server": _ref("McpServer"),
            "tools": _array(_ref("McpTool")),
            "findings": _array(_ref("McpFinding")),
            "ruleset": _ref("McpRulesetRef"),
            "enumeration": _ref("McpEnumeration"),
            "inventoryDigest": _ref("Digest"),
            "snapshot": _ref("McpSnapshot"),
            "attempt": _ref("McpAttempt"),
            "score": _score("findings", nullable=True),
            "summary": _ref("McpSummary"),
        },
        [
            "observationMode",
            "server",
            "tools",
            "findings",
            "enumeration",
            "score",
            "summary",
        ],
    )
    return _envelope_with_payload(
        "McpRunValue", defs, "MCP run result.value", RUN_SCHEMA_IDS["mcp"]
    )


def _mcp_decision_score() -> JsonObject:
    return _obj(
        {
            "value": _nullable(_decimal()),
            "unit": _string(
                enum=["unrestricted_tools", "findings_at_or_above", "disallowed_tools"]
            ),
        },
        ["value", "unit"],
    )


def mcp_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["McpFinding"] = _mcp_finding()
    defs["McpDecisionScore"] = _mcp_decision_score()
    defs["McpDecisionValue"] = _obj(
        {
            "predicate": _string(
                enum=[
                    "no_unrestricted_tool",
                    "no_high_severity_findings",
                    "only_allowed_tools",
                ]
            ),
            "rulesetDigest": _ref("Digest"),
            "evaluatedTools": _uint(),
            "exemptTools": _uint(),
            "notAssessedTools": _array(_string(min_length=1)),
            "violatingTools": _array(_string(min_length=1)),
            "violatingFindings": _array(_ref("McpFinding")),
            "suppressedFindings": _uint(),
            "coverage": _ref("Coverage"),
            "score": _ref("McpDecisionScore"),
        },
        [
            "predicate",
            "rulesetDigest",
            "evaluatedTools",
            "exemptTools",
            "notAssessedTools",
            "violatingTools",
            "violatingFindings",
            "suppressedFindings",
            "coverage",
            "score",
        ],
    )
    return _envelope_with_payload(
        "McpDecisionValue",
        defs,
        "MCP decision result.value",
        DECISION_SCHEMA_IDS["mcp"],
    )


def _permission_source() -> JsonObject:
    schema = _obj(
        {
            "kind": _string(
                enum=[
                    "bundle_manifest",
                    "skill_metadata",
                    "package_metadata",
                    "external_report",
                    "other",
                ]
            ),
            "status": _string(enum=["parsed", "empty", "not_present", "unreadable"]),
            "path": _string(min_length=1),
            "digest": _ref("Digest"),
            "digestStatus": _string(enum=["verified", "unverified"]),
            "uri": _string(pattern=URI_PATTERN),
            "mediaType": _string(min_length=1),
            "declarationPath": _string(min_length=1),
            "reason": _string(pattern=TOKEN_PATTERN),
        },
        ["kind", "status"],
    )
    schema["allOf"] = [
        {
            "if": {
                "properties": {"status": {"const": "unreadable"}},
                "required": ["status"],
            },
            "then": {"required": ["reason"]},
            "else": {"required": ["digest"]},
        },
        {
            "if": {"required": ["digest"]},
            "then": {"required": ["digestStatus"]},
        },
    ]
    return schema


def _skill_script() -> JsonObject:
    schema = _obj(
        {
            "path": _string(min_length=1),
            "digest": _ref("Digest"),
            "language": _string(min_length=1),
            "entryPoint": {"type": "boolean"},
            "capabilities": _array(_string()),
            "inspected": {"type": "boolean"},
            "reason": _nullable(_string(pattern=TOKEN_PATTERN)),
        },
        [
            "path",
            "digest",
            "language",
            "entryPoint",
            "capabilities",
            "inspected",
            "reason",
        ],
    )
    schema["allOf"] = [
        {
            "if": {
                "properties": {"inspected": {"const": False}},
                "required": ["inspected"],
            },
            "then": {"required": ["reason"], "properties": {"reason": {"type": "string"}}},
        }
    ]
    return schema


def _skill_entry_point() -> JsonObject:
    schema = _obj(
        {
            "path": _string(min_length=1),
            "digest": _ref("Digest"),
            "kind": _string(enum=["script", "manifest_command", "binary", "other"]),
            "command": _string(),
            "capabilities": _array(_string()),
            "inspected": {"type": "boolean"},
            "reason": _nullable(_string(pattern=TOKEN_PATTERN)),
        },
        ["path", "kind", "capabilities", "inspected"],
    )
    schema["allOf"] = [
        {
            "if": {
                "properties": {"inspected": {"const": False}},
                "required": ["inspected"],
            },
            "then": {"required": ["reason"]},
        }
    ]
    return schema


def _skill_flag() -> JsonObject:
    return _obj(
        {
            "code": _string(pattern=TOKEN_PATTERN),
            "capability": _string(),
            "path": _string(),
            "message": _string(),
            "evidenceRef": _ref("EvidenceRef"),
        },
        ["code"],
    )


def _skill_finding() -> JsonObject:
    return _obj(
        {
            "ruleId": _string(min_length=1),
            "severity": _string(min_length=1),
            "message": _string(),
            "capability": _string(),
            "path": _string(),
            "line": _uint(minimum=1),
            "column": _uint(minimum=1),
            "fingerprint": _string(),
            "evidenceRef": _ref("EvidenceRef"),
        },
        ["ruleId", "severity", "message"],
    )


def _skill_capability() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1),
            "basis": _string(enum=["permission", "script", "entry_point", "flag", "finding"]),
            "evidencePaths": _array(_string()),
        },
        ["id", "basis"],
    )


def _coverage_counts(unit_pattern: str = TOKEN_PATTERN) -> JsonObject:
    return _obj(
        {
            "examined": _uint(),
            "total": _nullable(_uint()),
            "unit": _string(pattern=unit_pattern),
        },
        ["examined", "total", "unit"],
    )


def _skill_coverage_detail() -> JsonObject:
    omission = _obj(
        {
            "path": _string(min_length=1),
            "reason": _string(pattern=TOKEN_PATTERN),
            "count": _uint(),
        },
        ["reason"],
    )
    return _obj(
        {
            "files": _coverage_counts(),
            "bytes": _coverage_counts(),
            "entryPoints": _coverage_counts(),
            "permissionSources": _coverage_counts(),
            "complete": {"type": "boolean"},
            "omissions": _array(omission),
        },
        [
            "files",
            "bytes",
            "entryPoints",
            "permissionSources",
            "complete",
            "omissions",
        ],
    )


def skills_run_schema() -> JsonObject:
    defs = _base_defs()
    defs["PermissionSource"] = _permission_source()
    defs["SkillScript"] = _skill_script()
    defs["SkillEntryPoint"] = _skill_entry_point()
    defs["SkillFlag"] = _skill_flag()
    defs["SkillFinding"] = _skill_finding()
    defs["SkillCapability"] = _skill_capability()
    defs["SkillCoverageDetail"] = _skill_coverage_detail()
    defs["SkillBundle"] = _obj(
        {
            "digest": _ref("Digest"),
            "digestStatus": _string(enum=["verified", "unverified", "mismatch"]),
            "observedDigest": _ref("Digest"),
            "format": _string(min_length=1),
            "files": _nullable(_uint()),
            "bytes": _nullable(_uint()),
            "entries": _nullable(_uint()),
        },
        ["digest", "digestStatus", "format", "files", "bytes", "entries"],
    )
    defs["SkillPermissions"] = _obj(
        {
            "state": _string(enum=["declared", "empty", "absent", "unreadable"]),
            "declared": _array(_string(), unique=True),
            "sources": _array(_ref("PermissionSource"), min_items=1),
        },
        ["state", "declared", "sources"],
    )
    defs["SkillsRunValue"] = _obj(
        {
            "score": _obj(
                {
                    "value": _nullable(_uint()),
                    "unit": _string(const="static_findings"),
                },
                ["value", "unit"],
            ),
            "bundle": _ref("SkillBundle"),
            "permissions": _ref("SkillPermissions"),
            "scripts": _array(_ref("SkillScript")),
            "entryPoints": _array(_ref("SkillEntryPoint")),
            "flags": _array(_ref("SkillFlag")),
            "findings": _array(_ref("SkillFinding")),
            "capabilities": _array(_ref("SkillCapability")),
            "coverage": _ref("SkillCoverageDetail"),
            "limitations": _array(_string(pattern=TOKEN_PATTERN), min_items=1),
        },
        [
            "score",
            "bundle",
            "permissions",
            "scripts",
            "entryPoints",
            "flags",
            "findings",
            "capabilities",
            "coverage",
            "limitations",
        ],
    )
    return _envelope_with_payload(
        "SkillsRunValue", defs, "Skills run result.value", RUN_SCHEMA_IDS["skills"]
    )


def _skill_review_readback() -> JsonObject:
    return _obj(
        {
            "capability": _string(min_length=1),
            "evidenceRef": _ref("EvidenceRef"),
            "reviewer": _string(pattern=URI_PATTERN),
            "disposition": _string(enum=["approved", "rejected"]),
            "reviewedAt": _string(pattern=DATETIME_PATTERN),
        },
        ["capability", "evidenceRef", "reviewer", "disposition", "reviewedAt"],
    )


def skills_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["SkillReviewReadback"] = _skill_review_readback()
    value = _obj(
        {
            "score": _obj(
                {
                    "value": _nullable(_uint()),
                    "unit": _string(enum=["denied_permissions", "unreviewed_capabilities"]),
                },
                ["value", "unit"],
            ),
            "bundleDigest": _ref("Digest"),
            "deniedPermissions": _array(_string(), unique=True),
            "reviewedCapabilities": _array(_string(), unique=True),
            "unreviewedCapabilities": _array(_string(), unique=True),
            "reviews": _array(_ref("SkillReviewReadback")),
            "limitations": _array(_string(pattern=TOKEN_PATTERN)),
        },
        ["score", "bundleDigest", "limitations"],
    )
    value["allOf"] = [
        {"properties": {"limitations": {"contains": {"const": "static_inspection_only"}}}}
    ]
    defs["SkillsDecisionValue"] = value
    return _envelope_with_payload(
        "SkillsDecisionValue",
        defs,
        "Skills decision result.value",
        DECISION_SCHEMA_IDS["skills"],
    )


def _benchmark_binding() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(min_length=1),
            "revision": _string(min_length=1),
            "digest": _ref("Digest"),
        },
        ["id", "version", "revision", "digest"],
    )


def _subject_binding() -> JsonObject:
    return _obj(
        {
            "type": _string(min_length=1),
            "digest": _ref("Digest"),
            "revision": _nullable(_string(min_length=1)),
            "locator": _string(pattern=URI_PATTERN),
        },
        ["type", "digest"],
    )


def _harness_binding() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(min_length=1),
            "revision": _string(min_length=1),
            "digest": _ref("Digest"),
        },
        ["id", "version", "digest"],
    )


def _method_binding() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "version": _string(min_length=1),
            "digest": _ref("Digest"),
        },
        ["id", "version", "digest"],
    )


def _dataset_binding() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN),
            "revision": _string(min_length=1),
            "split": _string(min_length=1),
            "digest": _ref("Digest"),
        },
        ["id", "revision", "split", "digest"],
    )


def _uncertainty() -> JsonObject:
    schema = _obj(
        {
            "method": _string(pattern=TOKEN_PATTERN),
            "level": _decimal(),
            "lower": _decimal(),
            "upper": _decimal(),
            "standardError": _decimal(),
            "resamples": _uint(),
            "seed": _string(),
        },
        ["method"],
    )
    schema["allOf"] = [
        {
            "if": {"anyOf": [{"required": ["lower"]}, {"required": ["upper"]}]},
            "then": {"required": ["level", "lower", "upper"]},
        }
    ]
    return schema


def _metric() -> JsonObject:
    return _obj(
        {
            "name": _string(pattern=TOKEN_PATTERN),
            "slice": _string(min_length=1),
            "aggregation": _string(pattern=TOKEN_PATTERN),
            "value": _nullable(_decimal()),
            "unit": _string(pattern=TOKEN_PATTERN),
            "direction": _string(enum=["higher_is_better", "lower_is_better", "informational"]),
            "sampleCount": _uint(),
            "uncertainty": _ref("Uncertainty"),
        },
        [
            "name",
            "slice",
            "aggregation",
            "value",
            "unit",
            "direction",
            "sampleCount",
        ],
    )


def _metric_selector() -> JsonObject:
    return _obj(
        {
            "name": _string(pattern=TOKEN_PATTERN),
            "slice": _string(min_length=1),
            "aggregation": _string(pattern=TOKEN_PATTERN),
        },
        ["name", "slice", "aggregation"],
    )


def _sample_counts() -> JsonObject:
    return _obj(
        {
            "total": _nullable(_uint()),
            "attempted": _uint(),
            "scored": _uint(),
            "failed": _uint(),
            "skipped": _nullable(_uint()),
        },
        ["total", "attempted", "scored", "failed", "skipped"],
    )


def _external_result() -> JsonObject:
    mapping = _obj(
        {
            "metric": _ref("MetricSelector"),
            "nativeName": _string(min_length=1),
            "pointer": _string(),
        },
        ["metric", "nativeName"],
    )
    return _obj(
        {
            "format": _string(min_length=1),
            "role": _string(enum=["native_output", "imported_source", "published_reference"]),
            "uri": _string(pattern=URI_PATTERN),
            "digest": _ref("Digest"),
            "mediaType": _string(min_length=1),
            "nativeRunId": _string(),
            "schemaVersion": _string(),
            "metricMappings": _array(mapping),
        },
        ["format", "role", "uri", "digest", "mediaType"],
    )


def benchmark_run_schema() -> JsonObject:
    defs = _base_defs()
    defs["BenchmarkBinding"] = _benchmark_binding()
    defs["SubjectBinding"] = _subject_binding()
    defs["HarnessBinding"] = _harness_binding()
    defs["MethodBinding"] = _method_binding()
    defs["DatasetBinding"] = _dataset_binding()
    defs["Uncertainty"] = _uncertainty()
    defs["Metric"] = _metric()
    defs["MetricSelector"] = _metric_selector()
    defs["SampleCounts"] = _sample_counts()
    defs["ExternalResult"] = _external_result()
    defs["BenchmarkRunValue"] = _obj(
        {
            "benchmark": _ref("BenchmarkBinding"),
            "subject": _ref("SubjectBinding"),
            "harness": _ref("HarnessBinding"),
            "method": _ref("MethodBinding"),
            "dataset": _ref("DatasetBinding"),
            "configuration": _obj({"digest": _ref("Digest")}, ["digest"]),
            "metrics": _array(_ref("Metric")),
            "sampleCounts": _ref("SampleCounts"),
            "externalResults": _array(_ref("ExternalResult")),
        },
        [
            "benchmark",
            "subject",
            "harness",
            "method",
            "dataset",
            "configuration",
            "metrics",
            "sampleCounts",
        ],
    )
    return _envelope_with_payload(
        "BenchmarkRunValue",
        defs,
        "Benchmark run result.value",
        RUN_SCHEMA_IDS["benchmark"],
    )


def _decision_binding() -> JsonObject:
    return _obj(
        {
            "subject": _ref("SubjectBinding"),
            "benchmark": _ref("BenchmarkBinding"),
            "harness": _ref("HarnessBinding"),
            "method": _ref("MethodBinding"),
            "dataset": _ref("DatasetBinding"),
            "configurationDigest": _ref("Digest"),
        },
        ["subject", "benchmark", "harness", "method", "dataset", "configurationDigest"],
    )


def benchmark_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["BenchmarkBinding"] = _benchmark_binding()
    defs["SubjectBinding"] = _subject_binding()
    defs["HarnessBinding"] = _harness_binding()
    defs["MethodBinding"] = _method_binding()
    defs["DatasetBinding"] = _dataset_binding()
    defs["MetricSelector"] = _metric_selector()
    defs["DecisionBinding"] = _decision_binding()
    defs["BenchmarkDecisionValue"] = _obj(
        {
            "state": _string(enum=["evaluated", "inconclusive", "error", "not_evaluated"]),
            "binding": _ref("DecisionBinding"),
            "metric": _ref("MetricSelector"),
            "score": _score(nullable=True),
            "baselineScore": _score(nullable=True),
            "delta": _nullable(_decimal()),
        },
        ["state", "binding", "metric", "score"],
    )
    return _envelope_with_payload(
        "BenchmarkDecisionValue",
        defs,
        "Benchmark decision result.value",
        DECISION_SCHEMA_IDS["benchmark"],
    )


SCHEMA_BUILDERS = {
    "lineage": (lineage_run_schema, lineage_decision_schema),
    "licence": (licence_run_schema, licence_decision_schema),
    "cve": (cve_run_schema, cve_decision_schema),
    "mcp": (mcp_run_schema, mcp_decision_schema),
    "skills": (skills_run_schema, skills_decision_schema),
    "benchmark": (benchmark_run_schema, benchmark_decision_schema),
}

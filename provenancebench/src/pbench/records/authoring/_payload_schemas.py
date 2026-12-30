"""Domain-specific result.value schemas, composed with the core envelope.

Per ADR-0006 every object and property carries a description authored here,
and the lineage payloads key their conditional requirements on the closed
claim-mode vocabulary instead of the removed A1-A4 claim classes.
"""

from __future__ import annotations

from typing import Any

from pbench.records.authoring.schemas import (
    DATETIME_PATTERN,
    TOKEN_PATTERN,
    URI_PATTERN,
    _array,
    _boolean,
    _decimal,
    _desc,
    _nullable,
    _obj,
    _ref,
    _string,
    _uint,
    primitive_defs,
)
from pbench.records.model import (
    DECISION_SCHEMA_IDS,
    LINEAGE_MODES,
    RUN_SCHEMA_IDS,
)

JsonObject = dict[str, Any]

MODE_ENUM = list(LINEAGE_MODES)

QUANTIZATION_RECIPE_TYPE = "urn:aibom:rep:quantization-recipe"
TRANSFORM_GROUP_TYPE = "urn:aibom:rep:transform-group"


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
        "description": (
            "Self-contained schema for this contract's result.value payload; "
            "the envelope schema is applied first and is separate."
        ),
        "$defs": defs,
    }
    root.update(defs[payload_def])
    return root


def _score(unit: str | None = None, *, nullable: bool = False) -> JsonObject:
    value = _nullable(_decimal()) if nullable else _decimal()
    unit_schema = _string(const=unit) if unit is not None else _string(pattern=TOKEN_PATTERN)
    return _obj(
        {
            "value": _desc(
                value,
                "Decimal score value; null when no usable score exists.",
            )
            if nullable
            else _desc(value, "Decimal score value."),
            "unit": _desc(
                unit_schema,
                f"Score unit token{f' fixed to {unit}' if unit is not None else ''}.",
            ),
        },
        ["value", "unit"],
        description="A score and its unit.",
    )


def _calibration_ref(role: str) -> JsonObject:
    return _obj(
        {
            "role": _string(
                const=role,
                description=f"Calibration role fixed to {role}.",
            ),
            "uri": _string(
                pattern=URI_PATTERN,
                description="Retrieval hint for the calibration artifact.",
            ),
            "digest": _ref("Digest", description="Digest over the calibration artifact bytes."),
            "mediaType": _string(
                min_length=1, description="Media type of the calibration artifact."
            ),
        },
        ["role", "uri", "digest", "mediaType"],
        description=f"The {role} calibration reference.",
    )


def _calibration() -> JsonObject:
    refs = {
        "nullDistribution": _ref("NullRef"),
        "fit": _ref("FitRef"),
        "domain": _ref("DomainRef"),
    }
    schema = _obj(
        {
            "status": _string(
                enum=["valid", "missing", "out_of_domain"],
                description=(
                    "valid means the null/fit/domain references resolve and match; "
                    "missing and out_of_domain make the outcome inconclusive."
                ),
            ),
            "nullDistribution": _nullable(
                _ref("NullRef"),
                description="Null distribution reference; null when status is missing.",
            ),
            "fit": _nullable(
                _ref("FitRef"),
                description="Calibration fit reference; null when status is missing.",
            ),
            "domain": _nullable(
                _ref("DomainRef"),
                description=(
                    "Calibration domain reference covering the transformation "
                    "class and family; null when status is missing."
                ),
            ),
            "digest": _nullable(
                _ref("Digest"),
                description=(
                    "Digest over the calibration body (all members but this "
                    "digest); null when status is missing."
                ),
            ),
        },
        ["status", "nullDistribution", "fit", "domain", "digest"],
        description="Calibration state readback: null distribution, fit, domain, digest.",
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
    _desc(schema["allOf"][0], "A valid calibration carries all three references and a digest.")
    _desc(
        schema["allOf"][1],
        "A missing calibration carries all-null references.",
    )
    _desc(
        schema["allOf"][2],
        "An out-of-domain calibration carries its references and digest.",
    )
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
            "status": _string(
                enum=["cannot_analyse", "out_of_scope"],
                description="Run status the failure records; equals run.status.",
            ),
            "attemptedRole": _string(
                pattern=TOKEN_PATTERN,
                description="Role of the input the method attempted to use.",
            ),
            "attemptedType": _string(
                min_length=1,
                description="Representation type the method attempted to probe.",
            ),
            "locator": _string(
                pattern=URI_PATTERN,
                description="Optional retrieval hint for the attempted artifact.",
            ),
            "reason": _string(
                pattern=TOKEN_PATTERN,
                description="Reason token carried from the run reasons.",
            ),
        },
        ["status", "attemptedRole", "attemptedType", "reason"],
        description="The closed failure object carried by a refusing run.",
    )


def _pinned_input_ref(rep_type: str, description: str) -> JsonObject:
    """A digest-bound claim parameter pinned to one representation type."""
    return _obj(
        {
            "type": _string(const=rep_type, description=f"Representation type {rep_type}."),
            "digest": _ref("Digest", description="Digest over the pinned artifact bytes."),
        },
        ["type", "digest"],
        description=description,
    )


def _mode_keyed_all_of() -> list[JsonObject]:
    """Per-mode conditional requirements for lineage run and decision values.

    ``recipe`` requires ``quantizationRecipe``; ``correspondence`` requires
    ``transformGroup``; ``descent`` requires ``referenceSet`` distinct from the
    null and fit references. Identity follows the reserved declaration and is
    exempt from the calibration-domain requirement (§3.1 of the lineage
    contract); composition is non-decisive in v1.
    """
    return [
        {
            "if": {"properties": {"relation": {"const": "recipe"}}, "required": ["relation"]},
            "then": {"required": ["quantizationRecipe"]},
        },
        {
            "if": {
                "properties": {"relation": {"const": "correspondence"}},
                "required": ["relation"],
            },
            "then": {"required": ["transformGroup"]},
        },
        {
            "if": {
                "properties": {"relation": {"const": "descent"}},
                "required": ["relation"],
            },
            "then": {"required": ["referenceSet"]},
        },
    ]


def lineage_run_schema() -> JsonObject:
    defs = _base_defs()
    defs.update(_calibration_defs())
    defs["Statistic"] = _score(nullable=True)
    defs["LineageFailure"] = _lineage_failure()
    defs["QuantizationRecipe"] = _pinned_input_ref(
        QUANTIZATION_RECIPE_TYPE,
        "The declared quantization recipe R; must equal the cited run input.",
    )
    defs["TransformGroup"] = _pinned_input_ref(
        TRANSFORM_GROUP_TYPE,
        "The declared transform group; must equal the cited run input.",
    )
    defs["ReferenceSet"] = _pinned_input_ref(
        "urn:aibom:rep:catalogue-rows",
        "The declared reference set against which the candidate was ranked.",
    )
    value = _obj(
        {
            "relation": _string(
                enum=MODE_ENUM,
                description=(
                    "Assessed mode of this run: identity, recipe, correspondence, "
                    "descent, or composition."
                ),
            ),
            "transformationClass": _string(
                pattern=TOKEN_PATTERN,
                description=(
                    "Open transformation token the calibration covers: identity, "
                    "quantization, homology, training_descent, composite, or a "
                    "registered extension."
                ),
            ),
            "quantizationRecipe": _ref(
                "QuantizationRecipe",
                description="REQUIRED for recipe runs; must equal the cited run input.",
            ),
            "transformGroup": _ref(
                "TransformGroup",
                description="REQUIRED for correspondence runs; must equal the cited run input.",
            ),
            "referenceSet": _ref(
                "ReferenceSet",
                description="REQUIRED for descent runs; distinct from null and fit.",
            ),
            "statistic": _ref(
                "Statistic",
                description=(
                    "The run's statistic; identity uses unit canonical_tensor_match "
                    "with value 1/0/null."
                ),
            ),
            "calibration": _ref(
                "Calibration",
                description=(
                    "Calibration readback; identity may carry the all-null missing "
                    "calibration because equality is not calibrated against a null."
                ),
            ),
            "failure": _ref(
                "LineageFailure",
                description="Failure object carried by cannot_analyse/out_of_scope runs.",
            ),
        },
        ["relation", "transformationClass", "statistic"],
        description="Lineage run observation: assessed mode, transformation, statistic.",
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
        },
        *[
            _desc(rule, description)
            for rule, description in zip(
                _mode_keyed_all_of(),
                (
                    "A recipe run must carry the quantization recipe it applied.",
                    "A correspondence run must carry the transform group it tested.",
                    "A descent run must carry the reference set it ranked against.",
                ),
                strict=True,
            )
        ],
    ]
    _desc(
        value["allOf"][0],
        "Failure runs carry a null statistic and no calibration; completed runs "
        "carry calibration and no failure.",
    )
    defs["LineageRunValue"] = value
    return _envelope_with_payload(
        "LineageRunValue", defs, "Lineage run result.value", RUN_SCHEMA_IDS["lineage"]
    )


def lineage_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs.update(_calibration_defs())
    defs["Score"] = _score(nullable=True)
    defs["QuantizationRecipe"] = _pinned_input_ref(
        QUANTIZATION_RECIPE_TYPE,
        "The declared quantization recipe R; must equal the cited run input.",
    )
    defs["TransformGroup"] = _pinned_input_ref(
        TRANSFORM_GROUP_TYPE,
        "The declared transform group; must equal the cited run input.",
    )
    defs["ReferenceSet"] = _pinned_input_ref(
        "urn:aibom:rep:catalogue-rows",
        "The declared reference set against which the candidate was ranked.",
    )
    value = _obj(
        {
            "relation": _string(
                enum=MODE_ENUM,
                description=(
                    "Assessed mode of the cited run: identity, recipe, correspondence, "
                    "descent, or composition."
                ),
            ),
            "transformationClass": _string(
                pattern=TOKEN_PATTERN,
                description=("Open transformation token equal to the cited run's class."),
            ),
            "quantizationRecipe": _ref(
                "QuantizationRecipe",
                description="REQUIRED for recipe claims; must equal the cited run input.",
            ),
            "transformGroup": _ref(
                "TransformGroup",
                description="REQUIRED for correspondence claims; must equal the run input.",
            ),
            "referenceSet": _ref(
                "ReferenceSet",
                description="REQUIRED for descent claims; distinct from null and fit.",
            ),
            "score": _ref(
                "Score",
                description=(
                    "Score readback equal to the cited run's statistic; a decision "
                    "citing a failure run carries a null score."
                ),
            ),
            "calibration": _ref(
                "Calibration",
                description=(
                    "Calibration readback; a decision citing a failure run carries "
                    "the fixed missing calibration."
                ),
            ),
        },
        ["relation", "transformationClass", "score", "calibration"],
        description=(
            "Lineage decision readback: assessed mode, transformation, score, and calibration."
        ),
    )
    value["allOf"] = [
        *[
            _desc(rule, description)
            for rule, description in zip(
                _mode_keyed_all_of(),
                (
                    "A recipe decision must carry the quantization recipe it assessed.",
                    "A correspondence decision must carry the transform group tested.",
                    "A descent decision must carry the reference set it ranked against.",
                ),
                strict=True,
            )
        ],
    ]
    defs["LineageDecisionValue"] = value
    return _envelope_with_payload(
        "LineageDecisionValue",
        defs,
        "Lineage decision result.value",
        DECISION_SCHEMA_IDS["lineage"],
    )


def _tool_identity() -> JsonObject:
    return _obj(
        {
            "id": _string(
                pattern=URI_PATTERN, description="URI identifying the tool implementation."
            ),
            "name": _string(min_length=1, description="Human-readable tool name."),
            "version": _string(min_length=1, description="Publisher-defined tool version."),
            "digest": _ref("Digest", description="Digest over the tool implementation bytes."),
            "uri": _string(
                pattern=URI_PATTERN,
                description="Optional retrieval hint for the tool implementation.",
            ),
            "mediaType": _string(
                min_length=1, description="Optional media type of the tool artifact."
            ),
        },
        ["id", "version", "digest"],
        description="Digest-pinned identity of the licence-reading tool.",
    )


def _licence_source() -> JsonObject:
    return _obj(
        {
            "kind": _string(
                enum=["hub-metadata", "licence-file", "spdx-document", "bom", "scan-report"],
                description="Kind of source the expression was read from.",
            ),
            "uri": _string(
                pattern=URI_PATTERN, description="Retrieval hint for the source artifact."
            ),
            "digest": _ref("Digest", description="Digest over the source artifact bytes."),
            "mediaType": _string(min_length=1, description="Media type of the source artifact."),
            "location": _string(
                min_length=1,
                description="Where in the source the expression was read, e.g. a pointer.",
            ),
            "evidenceRole": _string(
                pattern=TOKEN_PATTERN,
                description="Evidence role matching the run's evidence entry.",
            ),
            "observedAt": _string(
                pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T",
                description="RFC 3339 timestamp prefix of the observation.",
            ),
        },
        ["kind", "uri", "digest", "mediaType", "location", "evidenceRole"],
        description="A digest-pinned licence source and where the expression was read.",
    )


def _licence_observation() -> JsonObject:
    schema = _obj(
        {
            "subjectRole": _string(
                enum=["base", "candidate"],
                description="Which subject the observation is about.",
            ),
            "status": _string(
                enum=["observed", "not_found", "unparsed", "unreadable"],
                description="Observation status for this side.",
            ),
            "expression": _nullable(
                _string(),
                description="Licence expression as observed; null unless observed.",
            ),
            "basis": _string(
                enum=["declared", "concluded", "normalized"],
                description="Basis of the expression; required when status is observed.",
            ),
            "rawExpression": _string(
                description="Verbatim source expression before normalization.",
            ),
            "source": _ref("LicenceSource", description="The source this was read from."),
            "coverage": _ref("Coverage", description="Coverage of the source examination."),
        },
        ["subjectRole", "status", "expression", "source"],
        description="One side's licence observation from one source.",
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
            "if": {"properties": {"basis": {"const": "normalized"}}, "required": ["basis"]},
            "then": {"required": ["rawExpression"]},
        },
    ]
    _desc(
        schema["allOf"][0],
        "An observed status carries a basis and a non-null expression.",
    )
    _desc(
        schema["allOf"][1],
        "A failed observation carries a null expression.",
    )
    _desc(
        schema["allOf"][2],
        "A normalized basis requires the raw source expression.",
    )
    return schema


def _attempted_licence_source() -> JsonObject:
    return _obj(
        {
            "kind": _string(
                enum=["hub-metadata", "licence-file", "spdx-document", "bom", "scan-report"],
                description="Kind of source that was attempted.",
            ),
            "uri": _string(
                pattern=URI_PATTERN, description="Retrieval hint for the attempted source."
            ),
            "location": _string(
                min_length=1, description="Where in the source the read was attempted."
            ),
            "reason": _string(
                pattern=TOKEN_PATTERN, description="Why the source yielded no expression."
            ),
            "mediaType": _string(min_length=1, description="Media type of the attempted source."),
            "observedAt": _string(
                pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T",
                description="RFC 3339 timestamp prefix of the attempt.",
            ),
            "unverifiedDigest": _ref(
                "Digest",
                description="Digest of bytes that could not be verified against the claim.",
            ),
        },
        ["kind", "uri", "location", "reason"],
        description="A source that was attempted but yielded no usable expression.",
    )


def licence_run_schema() -> JsonObject:
    defs = _base_defs()
    defs["ToolIdentity"] = _tool_identity()
    defs["LicenceSource"] = _licence_source()
    defs["AttemptedLicenceSource"] = _attempted_licence_source()
    defs["LicenceObservation"] = _licence_observation()
    defs["LicenceRunValue"] = _obj(
        {
            "tool": _ref("ToolIdentity", description="The licence-reading tool."),
            "subjects": _array(
                _ref("Subject", description="One subject readback entry."),
                min_items=2,
                description="Readback of the record's subjects; equals the envelope member.",
            ),
            "inputs": _array(
                _ref("ResourceRef", description="One input readback entry."),
                min_items=2,
                description="Readback of run.inputs; equals the envelope member.",
            ),
            "observations": _array(
                _ref("LicenceObservation", description="One side's licence observation."),
                min_items=1,
                description="Licence observations for the base and candidate.",
            ),
            "attemptedSources": _array(
                _ref("AttemptedLicenceSource", description="One attempted source entry."),
                description="Sources that were attempted but yielded no expression.",
            ),
            "coverage": _ref("Coverage", description="Source-level coverage of the examination."),
            "notes": _string(description="Free-form producer notes."),
        },
        ["tool", "subjects", "inputs", "observations", "coverage"],
        description="Licence run observation: tool, readbacks, and licence observations.",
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
                ],
                description="Policy rule that failed.",
            ),
            "base": _string(description="Effective base licence expression."),
            "candidate": _string(description="Effective candidate licence expression."),
        },
        ["rule", "base", "candidate"],
        description="One licence-policy rule violation.",
    )


def _derivation() -> JsonObject:
    return _obj(
        {
            "status": _string(
                enum=["not_required", "established", "not_established"],
                description="Whether derivation between base and candidate is established.",
            ),
            "basis": _string(
                enum=["lineage-decision", "derivation-attestation", "none"],
                description="What the derivation status rests on.",
            ),
            "evidence": _array(
                _ref("Digest", description="Digest of one derivation evidence artifact."),
                description="Digests of the derivation evidence.",
            ),
        },
        ["status", "basis", "evidence"],
        description="Derivation status between the base and candidate artifacts.",
    )


def licence_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["Violation"] = _violation()
    defs["EffectiveLicences"] = _obj(
        {
            "base": _string(description="Effective base licence expression."),
            "candidate": _string(description="Effective candidate licence expression."),
        },
        ["base", "candidate"],
        description="The effective licence expressions per side.",
    )
    defs["DerivationStatus"] = _derivation()
    defs["LicenceDecisionValue"] = _obj(
        {
            "score": _nullable(
                _obj(
                    {
                        "value": _uint(
                            description="Number of policy violations; null when inconclusive."
                        ),
                        "unit": _string(
                            const="violations", description="Unit fixed to violations."
                        ),
                    },
                    ["value", "unit"],
                    description="Violation count and unit.",
                ),
                description="Violation-count score; null when no decisive count exists.",
            ),
            "violations": _array(
                _ref("Violation", description="One failed policy rule."),
                description="Exactly the failed policy rules.",
            ),
            "effectiveLicences": _ref(
                "EffectiveLicences", description="Effective licence expressions per side."
            ),
            "derivation": _ref("DerivationStatus", description="Derivation status and evidence."),
            "notes": _string(description="Free-form producer notes."),
        },
        ["score", "violations", "derivation"],
        description="Licence decision: violation count, failed rules, derivation.",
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
            "id": _string(
                pattern=URI_PATTERN, description="URI identifying the vulnerability database."
            ),
            "snapshot": _string(min_length=1, description="Snapshot identifier of the database."),
            "digest": _ref("Digest", description="Digest over the database snapshot bytes."),
            "createdAt": _string(
                pattern=DATETIME_PATTERN,
                description="When the snapshot was built.",
            ),
            "retrievedAt": _string(
                pattern=DATETIME_PATTERN, description="When the snapshot was retrieved."
            ),
            "sources": _array(
                _string(pattern=URI_PATTERN, description="One upstream source URI."),
                description="Upstream advisory sources of the snapshot.",
            ),
        },
        ["id", "snapshot", "digest", "retrievedAt"],
        description="The vulnerability database snapshot the scanner used.",
    )


def _scanner() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN, description="Scanner URI; equals run.method.id."),
            "version": _string(
                min_length=1, description="Scanner version; equals run.method.version."
            ),
            "configurationDigest": _ref(
                "Digest", description="Digest over the scanner configuration."
            ),
            "database": _ref("Database", description="The database snapshot used."),
        },
        ["id", "version"],
        description="Scanner identity readback matching the run method.",
    )


def _cvss() -> JsonObject:
    return _obj(
        {
            "version": _string(
                enum=["2.0", "3.0", "3.1", "4.0"],
                description="CVSS version of the vector.",
            ),
            "vector": _string(description="CVSS vector string."),
            "score": _decimal(description="CVSS score as a Decimal string."),
            "source": _string(description="Who produced the CVSS assessment."),
        },
        ["version", "score"],
        description="One CVSS assessment of the finding.",
    )


def _fix() -> JsonObject:
    return _obj(
        {
            "state": _string(
                enum=["fixed", "not_fixed", "wont_fix", "unknown", "not_applicable"],
                description="Fix state for the affected component.",
            ),
            "versions": _array(
                _string(description="One version that contains the fix."),
                description="Versions containing the fix.",
            ),
            "advisory": _string(
                pattern=URI_PATTERN, description="Advisory URI describing the fix."
            ),
        },
        ["state", "versions"],
        description="Fix state for the finding.",
    )


def _affected() -> JsonObject:
    return _obj(
        {
            "locator": _string(
                min_length=1, description="Package locator of the affected component."
            ),
            "version": _string(min_length=1, description="Affected version string."),
            "digest": _ref(
                "Digest", description="Optional digest binding to the subject or inventory."
            ),
        },
        ["locator", "version"],
        description="One affected component binding.",
    )


def _reachability() -> JsonObject:
    return _obj(
        {
            "state": _string(
                enum=["reachable", "not_reachable", "unknown", "not_applicable"],
                description="Reachability state of the vulnerable code.",
            ),
            "scannerReported": _boolean(
                "True when the scanner itself reported the reachability state."
            ),
            "reason": _string(
                pattern=TOKEN_PATTERN,
                description="Reason token when the state is not definitive.",
            ),
            "method": _ref("Method", description="Digest-pinned reachability method when applied."),
            "evidence": _array(
                _ref("EvidenceRef", description="One reachability evidence reference."),
                description="Evidence artifacts supporting the state.",
            ),
        },
        ["state"],
        description="Reachability assessment for one finding.",
    )


def _finding() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1, description="Vulnerability identifier, e.g. a CVE id."),
            "severity": _string(
                enum=["unknown", "none", "low", "medium", "high", "critical"],
                description="Effective severity after scanner/CVSS combination.",
            ),
            "scannerSeverity": _string(description="Raw scanner severity string."),
            "cvss": _array(
                _ref("Cvss", description="One CVSS assessment."),
                description="CVSS assessments of the finding.",
            ),
            "fix": _ref("Fix", description="Fix state for the finding."),
            "source": _string(min_length=1, description="Advisory source of the finding."),
            "affected": _array(
                _ref("Affected", description="One affected component."),
                min_items=1,
                description="Components the finding binds to.",
            ),
            "reachability": _ref("Reachability", description="Reachability assessment."),
            "references": _array(
                _ref("EvidenceRef", description="One supporting evidence reference."),
                description="Evidence references for the finding.",
            ),
        },
        ["id", "severity", "fix", "source", "affected"],
        description="One vulnerability finding bound to affected components.",
    )


def _supplier_statement() -> JsonObject:
    return _obj(
        {
            "vulnerabilityId": _string(
                min_length=1, description="Vulnerability id the statement is about."
            ),
            "component": _string(min_length=1, description="Component the statement is about."),
            "status": _string(
                enum=["not_affected", "affected", "fixed", "under_investigation"],
                description="Supplier status for the vulnerability.",
            ),
            "justification": _string(
                pattern=TOKEN_PATTERN, description="Justification category token."
            ),
            "issuer": _string(pattern=URI_PATTERN, description="URI of the statement's issuer."),
            "statement": _ref("EvidenceRef", description="Digest-pinned statement artifact."),
        },
        ["vulnerabilityId", "component", "status", "issuer", "statement"],
        description="One supplier (VEX-style) statement.",
    )


def _exclusion() -> JsonObject:
    return _obj(
        {
            "locator": _string(min_length=1, description="Locator of the excluded component."),
            "reason": _string(
                enum=["not_scanned", "unsupported", "unreadable", "not_applicable"],
                description="Why the component was excluded from the scan.",
            ),
            "count": _uint(description="Number of excluded units."),
            "detail": _string(description="Free-form exclusion detail."),
        },
        ["locator", "reason"],
        description="One scan exclusion.",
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
            "scanner": _ref("Scanner", description="Scanner identity readback."),
            "findings": _array(
                _ref("Finding", description="One vulnerability finding."),
                description="Findings bound to the tested subjects.",
            ),
            "score": _obj(
                {
                    "value": _nullable(
                        _decimal(),
                        description="Finding count; null when no count is usable.",
                    ),
                    "unit": _string(const="findings", description="Unit fixed to findings."),
                },
                ["value", "unit"],
                description="Finding-count score.",
            ),
            "exclusions": _array(
                _ref("Exclusion", description="One exclusion entry."),
                description="Components excluded from the scan.",
            ),
            "supplierStatements": _array(
                _ref("SupplierStatement", description="One supplier statement."),
                description="Supplier statements considered.",
            ),
        },
        ["scanner", "findings", "score"],
        description="CVE run observation: scanner, findings, exclusions, statements.",
    )
    return _envelope_with_payload(
        "CveRunValue", defs, "CVE run result.value", RUN_SCHEMA_IDS["cve"]
    )


def _indeterminate_finding() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1, description="Vulnerability id of the finding."),
            "affected": _string(description="Affected component description."),
            "reason": _string(
                pattern=TOKEN_PATTERN, description="Why the finding is indeterminate."
            ),
        },
        ["id", "reason"],
        description="One finding that could not be classified.",
    )


def _excepted_finding() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1, description="Vulnerability id of the finding."),
            "affected": _string(description="Affected component description."),
            "mode": _string(
                enum=["allowed", "ignored"],
                description="Whether the finding is allowed or ignored by policy.",
            ),
            "justification": _string(min_length=1, description="Why the exception applies."),
        },
        ["id", "mode", "justification"],
        description="One finding excepted by policy.",
    )


def cve_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["IndeterminateFinding"] = _indeterminate_finding()
    defs["ExceptedFinding"] = _excepted_finding()
    defs["CveDecisionValue"] = _obj(
        {
            "procedure": _string(
                const="urn:aibom:procedure:cve-policy:1",
                description="Fixed procedure URI for the CVE policy evaluation.",
            ),
            "score": _obj(
                {
                    "value": _nullable(
                        _decimal(),
                        description="Policy violation count; null when uncountable.",
                    ),
                    "unit": _string(
                        const="policy_violations",
                        description="Unit fixed to policy_violations.",
                    ),
                },
                ["value", "unit"],
                description="Policy-violation count score.",
            ),
            "evaluatedFindings": _uint(
                description="Number of findings the policy evaluated.",
            ),
            "policyRelevantFindings": _uint(
                description="Number of findings relevant to the policy.",
            ),
            "indeterminateFindings": _array(
                _ref("IndeterminateFinding", description="One indeterminate finding."),
                description="Findings that could not be classified.",
            ),
            "exceptedFindings": _array(
                _ref("ExceptedFinding", description="One excepted finding."),
                description="Findings allowed or ignored by policy.",
            ),
            "coverageComplete": _boolean(
                "True when the scan covered the whole declared population."
            ),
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
        description="CVE decision: procedure, violation count, and coverage completeness.",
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
            "uri": _string(pattern=URI_PATTERN, description="Server URI or package locator."),
            "protocolVersion": _nullable(
                _string(),
                description="Negotiated MCP protocol version; null when unknown.",
            ),
            "implementation": _nullable(
                _obj(
                    {
                        "name": _string(description="Implementation name."),
                        "version": _string(description="Implementation version."),
                    },
                    ["name", "version"],
                    description="Server implementation identity.",
                ),
                description="Implementation identity; null when unknown.",
            ),
            "transport": _string(
                pattern=TOKEN_PATTERN, description="Transport token, e.g. package or http."
            ),
            "capabilities": {
                "type": "object",
                "description": "Open capability object reported by the server.",
            },
        },
        ["uri", "protocolVersion", "transport"],
        description="Identity of the observed MCP server.",
    )


def _mcp_tool() -> JsonObject:
    schema = _obj(
        {
            "name": _string(min_length=1, description="Tool name as enumerated."),
            "descriptorDigest": _ref(
                "Digest", description="Digest over the tool descriptor bytes."
            ),
            "assessment": _string(
                enum=["assessed", "not_assessed"],
                description="Whether the ruleset was applied to this tool.",
            ),
            "notAssessedReason": _string(
                pattern=TOKEN_PATTERN,
                description="Why the tool was not assessed.",
            ),
        },
        ["name", "assessment"],
        description="One enumerated MCP tool and its assessment state.",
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
    _desc(
        schema["allOf"][0],
        "An assessed tool carries its descriptor digest; an unassessed one a reason.",
    )
    return schema


def _mcp_finding() -> JsonObject:
    return _obj(
        {
            "tool": _string(min_length=1, description="Tool name the finding is about."),
            "rule": _string(min_length=1, description="Ruleset rule id that fired."),
            "severity": _string(
                enum=["info", "low", "medium", "high", "critical"],
                description="Severity of the finding.",
            ),
            "effect": _string(
                enum=["restrict", "observe"],
                description="Whether the finding restricts the tool or is informational.",
            ),
            "message": _string(max_length=4096, description="Human-readable finding message."),
        },
        ["tool", "rule", "severity", "effect"],
        description="One ruleset finding about one tool.",
    )


def _mcp_ruleset_ref() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN, description="Ruleset URI."),
            "version": _string(min_length=1, description="Ruleset version."),
            "digest": _ref("Digest", description="Digest over the ruleset bytes."),
            "uri": _string(pattern=URI_PATTERN, description="Retrieval hint for the ruleset."),
            "mediaType": _string(const="application/json", description="Media type fixed to JSON."),
        },
        ["id", "version", "digest", "mediaType"],
        description="Digest-pinned ruleset the audit applied.",
    )


def _mcp_enumeration() -> JsonObject:
    schema = _obj(
        {
            "complete": _boolean("True when the tool inventory is known to be complete."),
            "reason": _string(
                pattern=TOKEN_PATTERN,
                description="Why enumeration is incomplete.",
            ),
        },
        ["complete"],
        description="Tool enumeration completeness.",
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
    _desc(schema["allOf"][0], "An incomplete enumeration must say why.")
    return schema


def _mcp_snapshot() -> JsonObject:
    return _obj(
        {
            "endpoint": _string(pattern=URI_PATTERN, description="Endpoint URI that was observed."),
            "transport": _string(
                pattern=TOKEN_PATTERN, description="Transport used for the observation."
            ),
            "observedAt": _string(
                pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T",
                description="RFC 3339 timestamp prefix of the observation.",
            ),
            "inventoryDigest": _ref("Digest", description="Digest over the inventory artifact."),
            "transcriptDigest": _ref("Digest", description="Digest over the session transcript."),
        },
        ["endpoint", "transport", "observedAt", "inventoryDigest", "transcriptDigest"],
        description="Live-endpoint snapshot binding.",
    )


def _mcp_summary() -> JsonObject:
    severity_counts = _obj(
        {
            name: _uint(description=f"Number of {name} findings.")
            for name in ("info", "low", "medium", "high", "critical")
        },
        ["info", "low", "medium", "high", "critical"],
        description="Finding counts per severity.",
    )
    return _obj(
        {
            "toolsEnumerated": _uint(description="Number of enumerated tools."),
            "toolsAssessed": _uint(description="Number of assessed tools."),
            "unrestrictedTools": _uint(
                description="Number of assessed tools with no restrict finding."
            ),
            "findingsTotal": _uint(description="Total number of findings."),
            "findingsBySeverity": severity_counts,
        },
        [
            "toolsEnumerated",
            "toolsAssessed",
            "unrestrictedTools",
            "findingsTotal",
            "findingsBySeverity",
        ],
        description="Audit summary counts.",
    )


def _mcp_attempt() -> JsonObject:
    return _obj(
        {
            "endpoint": _string(
                pattern=URI_PATTERN, description="Endpoint URI that was attempted."
            ),
            "transport": _string(
                pattern=TOKEN_PATTERN, description="Transport used for the attempt."
            ),
            "attemptedAt": _string(
                pattern=DATETIME_PATTERN, description="RFC 3339 attempt timestamp."
            ),
            "method": _string(pattern=TOKEN_PATTERN, description="Connection method attempted."),
            "failureReason": _string(pattern=TOKEN_PATTERN, description="Why the attempt failed."),
        },
        ["endpoint", "transport", "attemptedAt", "method", "failureReason"],
        description="One failed connection attempt.",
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
            "observationMode": _string(
                enum=["static_package", "live_endpoint"],
                description="How the server was observed.",
            ),
            "server": _ref("McpServer", description="The observed server."),
            "tools": _array(
                _ref("McpTool", description="One enumerated tool."),
                description="Enumerated tools sorted by name.",
            ),
            "findings": _array(
                _ref("McpFinding", description="One finding."),
                description="Findings sorted by (tool, rule).",
            ),
            "ruleset": _ref("McpRulesetRef", description="The applied ruleset."),
            "enumeration": _ref("McpEnumeration", description="Enumeration completeness."),
            "inventoryDigest": _ref("Digest", description="Digest over the inventory artifact."),
            "snapshot": _ref("McpSnapshot", description="Live-endpoint snapshot binding."),
            "attempt": _ref("McpAttempt", description="Failed connection attempt."),
            "score": _score(
                "findings",
                nullable=True,
            ),
            "summary": _ref("McpSummary", description="Audit summary counts."),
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
        description="MCP run observation: server, tools, findings, summary.",
    )
    return _envelope_with_payload(
        "McpRunValue", defs, "MCP run result.value", RUN_SCHEMA_IDS["mcp"]
    )


def _mcp_decision_score() -> JsonObject:
    return _obj(
        {
            "value": _nullable(_decimal(), description="Score value; null when uncountable."),
            "unit": _string(
                enum=["unrestricted_tools", "findings_at_or_above", "disallowed_tools"],
                description="Unit selected by the claim predicate.",
            ),
        },
        ["value", "unit"],
        description="Predicate-dependent decision score.",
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
                ],
                description="Semantic token of the claim predicate.",
            ),
            "rulesetDigest": _ref("Digest", description="Digest of the applied ruleset."),
            "evaluatedTools": _uint(description="Number of evaluated tools."),
            "exemptTools": _uint(description="Number of policy-exempt tools."),
            "notAssessedTools": _array(
                _string(min_length=1, description="One tool name."),
                description="Enumerated tools that were not assessed.",
            ),
            "violatingTools": _array(
                _string(min_length=1, description="One tool name."),
                description="Tools that violate the predicate.",
            ),
            "violatingFindings": _array(
                _ref("McpFinding", description="One violating finding."),
                description="Findings that violate the predicate.",
            ),
            "suppressedFindings": _uint(description="Findings suppressed by exemptions."),
            "coverage": _ref("Coverage", description="Coverage readback from the run."),
            "score": _ref("McpDecisionScore", description="Decision score."),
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
        description="MCP decision: predicate evaluation over the cited run.",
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
                ],
                description="Kind of permission source.",
            ),
            "status": _string(
                enum=["parsed", "empty", "not_present", "unreadable"],
                description="Parse status of the source.",
            ),
            "path": _string(min_length=1, description="Path of the source within the bundle."),
            "digest": _ref("Digest", description="Digest over the source bytes."),
            "digestStatus": _string(
                enum=["verified", "unverified"],
                description="Whether the source digest was verified.",
            ),
            "uri": _string(pattern=URI_PATTERN, description="Optional retrieval hint."),
            "mediaType": _string(min_length=1, description="Media type of the source."),
            "declarationPath": _string(
                min_length=1, description="JSON Pointer to the permission declaration."
            ),
            "reason": _string(pattern=TOKEN_PATTERN, description="Why the source was unreadable."),
        },
        ["kind", "status"],
        description="One permission declaration source within the bundle.",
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
    _desc(
        schema["allOf"][0],
        "An unreadable source carries a reason; every other status carries a digest.",
    )
    _desc(
        schema["allOf"][1],
        "A digest implies its verification status.",
    )
    return schema


def _skill_script() -> JsonObject:
    schema = _obj(
        {
            "path": _string(min_length=1, description="Path of the script within the bundle."),
            "digest": _ref("Digest", description="Digest over the script bytes."),
            "language": _string(min_length=1, description="Detected language of the script."),
            "entryPoint": _boolean("True when this script is a bundle entry point."),
            "capabilities": _array(
                _string(description="One capability token."),
                description="Capabilities the static inspection attributed to the script.",
            ),
            "inspected": _boolean("True when the script content was statically inspected."),
            "reason": _nullable(
                _string(
                    pattern=TOKEN_PATTERN,
                    description="Why the script was not inspected.",
                ),
                description="Not-inspected reason; null after inspection.",
            ),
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
        description="One script in the bundle and its static inspection.",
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
    _desc(schema["allOf"][0], "An uninspected script must say why.")
    return schema


def _skill_entry_point() -> JsonObject:
    schema = _obj(
        {
            "path": _string(min_length=1, description="Path of the entry point within the bundle."),
            "digest": _ref("Digest", description="Digest over the entry point bytes."),
            "kind": _string(
                enum=["script", "manifest_command", "binary", "other"],
                description="Kind of entry point.",
            ),
            "command": _string(description="Command line that invokes the entry point."),
            "capabilities": _array(
                _string(description="One capability token."),
                description="Capabilities attributed to the entry point.",
            ),
            "inspected": _boolean("True when the entry point content was inspected."),
            "reason": _nullable(
                _string(
                    pattern=TOKEN_PATTERN,
                    description="Why the entry point was not inspected.",
                ),
                description="Not-inspected reason; null after inspection.",
            ),
        },
        ["path", "kind", "capabilities", "inspected"],
        description="One bundle entry point and its inspection.",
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
    _desc(schema["allOf"][0], "An uninspected entry point must say why.")
    return schema


def _skill_flag() -> JsonObject:
    return _obj(
        {
            "code": _string(pattern=TOKEN_PATTERN, description="Static-inspection flag code."),
            "capability": _string(description="Capability the flag contributes to."),
            "path": _string(description="Path the flag was found at."),
            "message": _string(description="Human-readable flag message."),
            "evidenceRef": _ref("EvidenceRef", description="Digest-pinned evidence for the flag."),
        },
        ["code"],
        description="One static-inspection flag.",
    )


def _skill_finding() -> JsonObject:
    return _obj(
        {
            "ruleId": _string(min_length=1, description="Rule id that produced the finding."),
            "severity": _string(min_length=1, description="Severity of the finding."),
            "message": _string(description="Human-readable finding message."),
            "capability": _string(description="Capability the finding concerns."),
            "path": _string(description="Path the finding is about."),
            "line": _uint(minimum=1, description="Line number of the finding."),
            "column": _uint(minimum=1, description="Column number of the finding."),
            "fingerprint": _string(description="Stable fingerprint of the finding."),
            "evidenceRef": _ref(
                "EvidenceRef", description="Digest-pinned evidence for the finding."
            ),
        },
        ["ruleId", "severity", "message"],
        description="One static-analysis finding.",
    )


def _skill_capability() -> JsonObject:
    return _obj(
        {
            "id": _string(min_length=1, description="Capability identifier."),
            "basis": _string(
                enum=["permission", "script", "entry_point", "flag", "finding"],
                description="What the capability was derived from.",
            ),
            "evidencePaths": _array(
                _string(description="One evidence path."),
                description="Paths the capability was derived from.",
            ),
        },
        ["id", "basis"],
        description="One capability attributed to the bundle.",
    )


def _coverage_counts(unit_pattern: str = TOKEN_PATTERN) -> JsonObject:
    return _obj(
        {
            "examined": _uint(description="Units examined."),
            "total": _nullable(
                _uint(),
                description="Total units; null only when genuinely unknown.",
            ),
            "unit": _string(pattern=unit_pattern, description="Unit token for this count."),
        },
        ["examined", "total", "unit"],
        description="Coverage counts for one unit.",
    )


def _skill_coverage_detail() -> JsonObject:
    omission = _obj(
        {
            "path": _string(min_length=1, description="Path that was omitted."),
            "reason": _string(pattern=TOKEN_PATTERN, description="Why the path was omitted."),
            "count": _uint(description="Number of omitted units."),
        },
        ["reason"],
        description="One coverage omission.",
    )
    return _obj(
        {
            "files": _coverage_counts(),
            "bytes": _coverage_counts(),
            "entryPoints": _coverage_counts(),
            "permissionSources": _coverage_counts(),
            "complete": _boolean("True when static inspection covered the whole bundle."),
            "omissions": _array(
                omission,
                description="Omitted paths and why.",
            ),
        },
        [
            "files",
            "bytes",
            "entryPoints",
            "permissionSources",
            "complete",
            "omissions",
        ],
        description="Detailed static-inspection coverage.",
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
            "digest": _ref("Digest", description="Digest over the bundle bytes."),
            "digestStatus": _string(
                enum=["verified", "unverified", "mismatch"],
                description="Whether the bundle digest matched the subject.",
            ),
            "observedDigest": _ref("Digest", description="Digest observed when it differs."),
            "format": _string(min_length=1, description="Bundle format, e.g. tar."),
            "files": _nullable(_uint(), description="Number of files; null when unknown."),
            "bytes": _nullable(_uint(), description="Number of bytes; null when unknown."),
            "entries": _nullable(
                _uint(), description="Number of archive entries; null when unknown."
            ),
        },
        ["digest", "digestStatus", "format", "files", "bytes", "entries"],
        description="The skill bundle binding and its size.",
    )
    defs["SkillPermissions"] = _obj(
        {
            "state": _string(
                enum=["declared", "empty", "absent", "unreadable"],
                description="State of the permission declaration.",
            ),
            "declared": _array(
                _string(description="One declared permission token."),
                unique=True,
                description="Declared permissions, sorted and unique.",
            ),
            "sources": _array(
                _ref("PermissionSource", description="One permission source."),
                min_items=1,
                description="Sources the declaration was read from.",
            ),
        },
        ["state", "declared", "sources"],
        description="The bundle's permission declaration and its sources.",
    )
    defs["SkillsRunValue"] = _obj(
        {
            "score": _obj(
                {
                    "value": _nullable(
                        _uint(),
                        description="Number of static findings; null when uncountable.",
                    ),
                    "unit": _string(
                        const="static_findings",
                        description="Unit fixed to static_findings.",
                    ),
                },
                ["value", "unit"],
                description="Static-findings count score.",
            ),
            "bundle": _ref("SkillBundle", description="The bundle binding."),
            "permissions": _ref("SkillPermissions", description="The permission declaration."),
            "scripts": _array(
                _ref("SkillScript", description="One inspected script."),
                description="Scripts found in the bundle.",
            ),
            "entryPoints": _array(
                _ref("SkillEntryPoint", description="One entry point."),
                description="Entry points found in the bundle.",
            ),
            "flags": _array(
                _ref("SkillFlag", description="One flag."),
                description="Static-inspection flags.",
            ),
            "findings": _array(
                _ref("SkillFinding", description="One finding."),
                description="Static-analysis findings.",
            ),
            "capabilities": _array(
                _ref("SkillCapability", description="One capability."),
                description="Capabilities attributed to the bundle.",
            ),
            "coverage": _ref("SkillCoverageDetail", description="Detailed coverage."),
            "limitations": _array(
                _string(
                    pattern=TOKEN_PATTERN,
                    description="One limitation token.",
                ),
                min_items=1,
                description="Limitations of the static inspection.",
            ),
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
        description="Skills run observation: bundle, permissions, scripts, findings.",
    )
    return _envelope_with_payload(
        "SkillsRunValue", defs, "Skills run result.value", RUN_SCHEMA_IDS["skills"]
    )


def _skill_review_readback() -> JsonObject:
    return _obj(
        {
            "capability": _string(
                min_length=1, description="Capability the review approves or rejects."
            ),
            "evidenceRef": _ref("EvidenceRef", description="Digest-pinned review artifact."),
            "reviewer": _string(pattern=URI_PATTERN, description="URI of the reviewer."),
            "disposition": _string(
                enum=["approved", "rejected"],
                description="The review's disposition.",
            ),
            "reviewedAt": _string(
                pattern=DATETIME_PATTERN, description="RFC 3339 review timestamp."
            ),
        },
        ["capability", "evidenceRef", "reviewer", "disposition", "reviewedAt"],
        description="One capability review readback.",
    )


def skills_decision_schema() -> JsonObject:
    defs = _base_defs()
    defs["SkillReviewReadback"] = _skill_review_readback()
    value = _obj(
        {
            "score": _obj(
                {
                    "value": _nullable(
                        _uint(),
                        description="Count; null when uncountable.",
                    ),
                    "unit": _string(
                        enum=["denied_permissions", "unreviewed_capabilities"],
                        description="Unit selected by the claim predicate.",
                    ),
                },
                ["value", "unit"],
                description="Predicate-dependent count score.",
            ),
            "bundleDigest": _ref("Digest", description="Digest of the reviewed bundle."),
            "deniedPermissions": _array(
                _string(description="One denied permission token."),
                unique=True,
                description="Declared permissions denied by policy.",
            ),
            "reviewedCapabilities": _array(
                _string(description="One reviewed capability."),
                unique=True,
                description="Capabilities with accepted reviews.",
            ),
            "unreviewedCapabilities": _array(
                _string(description="One unreviewed capability."),
                unique=True,
                description="Capabilities lacking the required approvals.",
            ),
            "reviews": _array(
                _ref("SkillReviewReadback", description="One review readback."),
                description="Reviews relied on by the decision.",
            ),
            "limitations": _array(
                _string(pattern=TOKEN_PATTERN, description="One limitation token."),
                description="Limitations carried from the inspection.",
            ),
        },
        ["score", "bundleDigest", "limitations"],
        description="Skills decision: permission and review evaluation readbacks.",
    )
    value["allOf"] = [
        {"properties": {"limitations": {"contains": {"const": "static_inspection_only"}}}}
    ]
    _desc(
        value["allOf"][0],
        "The limitations must state static_inspection_only.",
    )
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
            "id": _string(pattern=URI_PATTERN, description="Benchmark URI."),
            "version": _string(min_length=1, description="Benchmark version."),
            "revision": _string(min_length=1, description="Benchmark revision under test."),
            "digest": _ref("Digest", description="Digest over the benchmark definition bytes."),
        },
        ["id", "version", "revision", "digest"],
        description="The benchmark under test.",
    )


def _subject_binding() -> JsonObject:
    return _obj(
        {
            "type": _string(min_length=1, description="Representation type of the subject."),
            "digest": _ref("Digest", description="Digest over the subject bytes."),
            "revision": _nullable(
                _string(min_length=1),
                description="Subject revision; null when not revision-pinned.",
            ),
            "locator": _string(pattern=URI_PATTERN, description="Optional retrieval hint."),
        },
        ["type", "digest"],
        description="The tested subject binding.",
    )


def _harness_binding() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN, description="Harness URI."),
            "version": _string(min_length=1, description="Harness version."),
            "revision": _string(min_length=1, description="Harness revision used."),
            "digest": _ref("Digest", description="Digest over the harness implementation bytes."),
        },
        ["id", "version", "digest"],
        description="The evaluation harness binding.",
    )


def _method_binding() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN, description="Method URI."),
            "version": _string(min_length=1, description="Method version."),
            "digest": _ref("Digest", description="Digest over the method implementation bytes."),
        },
        ["id", "version", "digest"],
        description="The method under test binding.",
    )


def _dataset_binding() -> JsonObject:
    return _obj(
        {
            "id": _string(pattern=URI_PATTERN, description="Dataset URI."),
            "revision": _string(min_length=1, description="Dataset revision used."),
            "split": _string(min_length=1, description="Dataset split used."),
            "digest": _ref("Digest", description="Digest over the dataset snapshot bytes."),
        },
        ["id", "revision", "split", "digest"],
        description="The dataset snapshot binding.",
    )


def _uncertainty() -> JsonObject:
    schema = _obj(
        {
            "method": _string(pattern=TOKEN_PATTERN, description="Uncertainty method token."),
            "level": _decimal(description="Confidence level, e.g. 0.95."),
            "lower": _decimal(description="Lower bound of the interval."),
            "upper": _decimal(description="Upper bound of the interval."),
            "standardError": _decimal(description="Standard error estimate."),
            "resamples": _uint(description="Number of resamples used."),
            "seed": _string(description="Resampling seed for reproducibility."),
        },
        ["method"],
        description="Uncertainty estimate; informational only.",
    )
    schema["allOf"] = [
        {
            "if": {"anyOf": [{"required": ["lower"]}, {"required": ["upper"]}]},
            "then": {"required": ["level", "lower", "upper"]},
        }
    ]
    _desc(
        schema["allOf"][0],
        "A bounded interval requires its level and both endpoints.",
    )
    return schema


def _metric() -> JsonObject:
    return _obj(
        {
            "name": _string(pattern=TOKEN_PATTERN, description="Metric name token."),
            "slice": _string(min_length=1, description="Population slice the metric covers."),
            "aggregation": _string(
                pattern=TOKEN_PATTERN, description="Aggregation token, e.g. mean."
            ),
            "value": _nullable(_decimal(), description="Metric value; null when unmeasured."),
            "unit": _string(pattern=TOKEN_PATTERN, description="Metric unit token."),
            "direction": _string(
                enum=["higher_is_better", "lower_is_better", "informational"],
                description="Direction the metric is interpreted in.",
            ),
            "sampleCount": _uint(description="Number of samples behind the value."),
            "uncertainty": _ref("Uncertainty", description="Optional uncertainty estimate."),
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
        description="One metric measurement.",
    )


def _metric_selector() -> JsonObject:
    return _obj(
        {
            "name": _string(pattern=TOKEN_PATTERN, description="Metric name token."),
            "slice": _string(min_length=1, description="Population slice the metric covers."),
            "aggregation": _string(pattern=TOKEN_PATTERN, description="Aggregation token."),
        },
        ["name", "slice", "aggregation"],
        description="Selector matching exactly one run metric.",
    )


def _sample_counts() -> JsonObject:
    return _obj(
        {
            "total": _nullable(_uint(), description="Total samples; null when unknown."),
            "attempted": _uint(description="Samples the harness attempted."),
            "scored": _uint(description="Samples successfully scored."),
            "failed": _uint(description="Samples that errored."),
            "skipped": _nullable(_uint(), description="Samples skipped; null when not tracked."),
        },
        ["total", "attempted", "scored", "failed", "skipped"],
        description="Sample accounting for the run.",
    )


def _external_result() -> JsonObject:
    mapping = _obj(
        {
            "metric": _ref("MetricSelector", description="The metric this mapping feeds."),
            "nativeName": _string(min_length=1, description="Name in the external format."),
            "pointer": _string(description="Pointer to the value in the external format."),
        },
        ["metric", "nativeName"],
        description="One external metric mapping.",
    )
    return _obj(
        {
            "format": _string(min_length=1, description="External result format identifier."),
            "role": _string(
                enum=["native_output", "imported_source", "published_reference"],
                description="Role the external result plays.",
            ),
            "uri": _string(pattern=URI_PATTERN, description="Retrieval hint for the artifact."),
            "digest": _ref("Digest", description="Digest over the external result bytes."),
            "mediaType": _string(min_length=1, description="Media type of the external result."),
            "nativeRunId": _string(description="Run id in the external system, when present."),
            "schemaVersion": _string(description="Version of the external format's schema."),
            "metricMappings": _array(
                mapping,
                description="Metric mappings into this run's metrics.",
            ),
        },
        ["format", "role", "uri", "digest", "mediaType"],
        description="An external result artifact imported or referenced by the run.",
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
            "benchmark": _ref("BenchmarkBinding", description="Benchmark under test."),
            "subject": _ref("SubjectBinding", description="Tested subject binding."),
            "harness": _ref("HarnessBinding", description="Harness binding."),
            "method": _ref("MethodBinding", description="Method under test binding."),
            "dataset": _ref("DatasetBinding", description="Dataset snapshot binding."),
            "configuration": _obj(
                {"digest": _ref("Digest", description="Digest over the configuration.")},
                ["digest"],
                description="The evaluation configuration artifact.",
            ),
            "metrics": _array(
                _ref("Metric", description="One metric measurement."),
                description="Measured metrics.",
            ),
            "sampleCounts": _ref("SampleCounts", description="Sample accounting."),
            "externalResults": _array(
                _ref("ExternalResult", description="One external result."),
                description="External results imported or referenced.",
            ),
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
        description="Benchmark run observation: bindings, metrics, sample counts.",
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
            "subject": _ref("SubjectBinding", description="Tested subject binding."),
            "benchmark": _ref("BenchmarkBinding", description="Benchmark binding."),
            "harness": _ref("HarnessBinding", description="Harness binding."),
            "method": _ref("MethodBinding", description="Method binding."),
            "dataset": _ref("DatasetBinding", description="Dataset binding."),
            "configurationDigest": _ref(
                "Digest", description="Digest of the evaluation configuration."
            ),
        },
        ["subject", "benchmark", "harness", "method", "dataset", "configurationDigest"],
        description="Bindings equal to the subject run's bindings.",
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
            "state": _string(
                enum=["evaluated", "inconclusive", "error", "not_evaluated"],
                description="Evaluation state of this decision.",
            ),
            "binding": _ref("DecisionBinding", description="Bindings equal to the subject run."),
            "metric": _ref("MetricSelector", description="The selected metric."),
            "score": _score(nullable=True),
            "baselineScore": _score(
                nullable=True,
            ),
            "delta": _nullable(
                _decimal(), description="Score minus baseline; null when unavailable."
            ),
        },
        ["state", "binding", "metric", "score"],
        description="Benchmark decision: state, binding, selected metric, score.",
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

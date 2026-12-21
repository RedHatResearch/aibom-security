"""Machine-checkable decision semantics embedded in contract artifacts.

The Markdown contracts are the normative prose specification. These structures
are the machine contract: claim predicates, policy parameters, deterministic
outcome rules, evidence requirements, and exact scope definitions. A consumer
resolves the JSON contract by digest and does not need the prose to recompute
an outcome.
"""

from __future__ import annotations

from typing import Any

JsonObject = dict[str, Any]


def _rule(
    rule_id: str,
    when: JsonObject,
    outcome: str | None,
    reasons: list[str],
    *,
    processing: str | None = None,
    kind: str | None = None,
    set_values: JsonObject | None = None,
    notes: str | None = None,
) -> JsonObject:
    rule: JsonObject = {"id": rule_id, "when": when, "reasons": reasons}
    if outcome is not None:
        rule["outcome"] = outcome
    if processing is not None:
        rule["processingStatus"] = processing
    if kind is not None:
        rule["ruleKind"] = kind
    if set_values:
        rule["set"] = set_values
    if notes:
        rule["notes"] = notes
    return rule


def _lineage_claim_parameters() -> JsonObject:
    return {
        "mode": {
            "type": "string",
            "enum": ["identity", "recipe", "correspondence", "descent", "composition"],
            "required": True,
            "note": (
                "epistemic mode of the assessment; replaces the former A1-A4 "
                "claimClass label and MUST be compatible with claim.predicate"
            ),
        },
        "predicateLabel": {"type": "string", "required": False, "displayOnly": True},
        "candidate": {
            "type": {"const": "rep:manifest"},
            "digest": {"required": True},
            "required": True,
        },
        "candidateTensor": {
            "type": {"const": "urn:aibom:rep:tensor-subset"},
            "digest": {"required": True},
            "requiredWhen": "decisive",
        },
        "referenceSet": {
            "type": {"const": "urn:aibom:rep:catalogue-rows"},
            "digest": {"required": True},
            "requiredWhen": "recipe/descent",
        },
        "quantizationRecipe": {
            "role": {"const": "quantization_recipe"},
            "type": {"const": "urn:aibom:rep:quantization-recipe"},
            "digest": {"required": True},
            "requiredWhen": "recipe",
            "note": "must equal the cited run input; the calibration domain must cover it",
        },
        "transformGroup": {
            "role": {"const": "transform_group"},
            "type": {"const": "urn:aibom:rep:transform-group"},
            "digest": {"required": True},
            "requiredWhen": "correspondence",
            "note": "must equal the cited run input; the calibration domain must cover it",
        },
        "evaluationContexts": {
            "type": "array",
            "required": False,
            "sorted": "(type, digest.alg, digest.value, uri)",
        },
        "declared_relation": {
            "scheme": {
                "type": "string",
                "enum": [
                    "spdx@3.0.1",
                    "spdx@3.1-dev",
                    "c2pa@2.5",
                    "hf-card@1",
                    "urn:aibom:transform:1",
                    "urn:aibom:identity:1",
                ],
            },
            "term": {"type": "string", "preserveVerbatim": True},
            "qualifier": {"type": "string", "required": False},
        },
        "declared_depth": {"type": "string", "enum": ["direct", "any", "unknown"]},
        "declared_origin": {"type": "string", "enum": ["explicit", "inferred"]},
        "declared_completeness": {
            "type": "string",
            "enum": ["complete", "incomplete", "unknown"],
        },
    }


def _lineage_claim_constraints() -> list[str]:
    return [
        "identity requires scheme urn:aibom:identity:1 and term canonical_tensor_equality",
        "recipe mode must assess a quantization transformation with a declared recipe",
        "correspondence mode must assess a homology transformation with a declared group",
        "descent mode assesses training-descent transformations (fine-tune, continued "
        "pretraining, adapter)",
        "composition is non-decisive in v1; membership, copying, and unspecified "
        "derivation fit no v1 mode and cannot produce a conforming lineage run",
    ]


CLAIMS: dict[str, list[JsonObject]] = {
    "lineage": [
        {
            "predicate": "urn:aibom:lineage:predicate:identical-content:1",
            "mode": {"enum": ["identity"], "required": True},
            "parameters": _lineage_claim_parameters(),
            "constraints": _lineage_claim_constraints(),
        },
        {
            "predicate": "urn:aibom:lineage:predicate:quantized-from:1",
            "mode": {"enum": ["recipe"], "required": True},
            "parameters": _lineage_claim_parameters(),
            "constraints": _lineage_claim_constraints(),
        },
        {
            "predicate": "urn:aibom:lineage:predicate:descends-from:1",
            "mode": {
                "enum": ["recipe", "correspondence", "descent", "composition"],
                "required": True,
            },
            "parameters": _lineage_claim_parameters(),
            "constraints": _lineage_claim_constraints(),
        },
    ],
    "licence": [
        {
            "predicate": "urn:aibom:claim:licence-permits-derivative:1",
            "localName": "licence_permits_derivative",
            "parameters": {
                "baseRole": {"const": "base"},
                "candidateRole": {"const": "candidate"},
                "derivation": {
                    "required": {"const": True},
                    "relation": {"type": "string", "required": True},
                },
                "acceptedBases": {
                    "type": "array",
                    "items": {"enum": ["declared", "concluded", "normalized"]},
                    "minItems": 1,
                    "uniqueItems": True,
                },
                "acceptedSourceKinds": {
                    "type": "array",
                    "items": {
                        "enum": [
                            "hub-metadata",
                            "licence-file",
                            "spdx-document",
                            "bom",
                            "scan-report",
                        ]
                    },
                    "minItems": 1,
                    "uniqueItems": True,
                },
            },
        },
        {
            "predicate": "urn:aibom:claim:licence-consistent:1",
            "localName": "licence_consistent",
            "parameters": {
                "baseRole": {"const": "base"},
                "candidateRole": {"const": "candidate"},
                "derivation": {
                    "required": {"type": "boolean"},
                    "relation": {"type": "string", "requiredWhen": "required=true"},
                },
                "acceptedBases": {"type": "array", "minItems": 1, "uniqueItems": True},
                "acceptedSourceKinds": {"type": "array", "minItems": 1, "uniqueItems": True},
            },
        },
    ],
    "cve": [
        {
            "predicate": "urn:aibom:predicate:no-known-critical:1",
            "parameters": {
                "severityThreshold": {"const": "critical"},
                "reachableOnly": {"const": False},
                "coverageUnit": {"enum": ["components", "packages", "files", "bytes", "artifacts"]},
            },
        },
        {
            "predicate": "urn:aibom:predicate:no-reachable-high-severity:1",
            "parameters": {
                "severityThreshold": {"const": "high"},
                "reachableOnly": {"const": True},
                "coverageUnit": {"enum": ["components", "packages", "files", "bytes", "artifacts"]},
            },
        },
        {
            "predicate": "urn:aibom:predicate:no-vulnerabilities-at-or-above:1",
            "parameters": {
                "severityThreshold": {"enum": ["low", "medium", "high", "critical"]},
                "reachableOnly": {"type": "boolean"},
                "coverageUnit": {"enum": ["components", "packages", "files", "bytes", "artifacts"]},
            },
        },
    ],
    "mcp": [
        {
            "predicate": "urn:aibom:claim:mcp:no-unrestricted-tool:1",
            "semanticToken": "no_unrestricted_tool",
            "parameters": {"type": "object", "maxProperties": 0},
            "policyRules": {"failOn": "absent", "allowedTools": "exempt", "allowedRules": "exempt"},
        },
        {
            "predicate": "urn:aibom:claim:mcp:no-high-severity-findings:1",
            "semanticToken": "no_high_severity_findings",
            "parameters": {
                "severity": {
                    "enum": ["info", "low", "medium", "high", "critical"],
                    "default": "high",
                }
            },
            "policyRules": {"failOn": "required and equal to effective claim severity"},
        },
        {
            "predicate": "urn:aibom:claim:mcp:only-allowed-tools:1",
            "semanticToken": "only_allowed_tools",
            "parameters": {"type": "object", "maxProperties": 0},
            "policyRules": {
                "allowedTools": "required allowlist",
                "failOn": "absent",
                "allowedRules": "absent",
            },
        },
    ],
    "skills": [
        {
            "predicate": "urn:aibom:skills:predicate:no-denied-permission:1",
            "parameters": {
                "denied": {
                    "type": "array",
                    "required": False,
                    "mustEqual": "policy.parameters.denied",
                }
            },
        },
        {
            "predicate": "urn:aibom:skills:predicate:no-unreviewed-capability:1",
            "parameters": {
                "capabilities": {
                    "type": "array",
                    "required": False,
                    "mustEqual": "policy.parameters.requiredReview.capabilities",
                }
            },
        },
    ],
    "benchmark": [
        {
            "predicate": "urn:aibom:benchmark:predicate:metric_at_least:1",
            "parameters": {"metric": {"type": "MetricSelector", "required": True}},
            "baseline": "absent",
        },
        {
            "predicate": "urn:aibom:benchmark:predicate:metric_at_most:1",
            "parameters": {"metric": {"type": "MetricSelector", "required": True}},
            "baseline": "absent",
        },
        {
            "predicate": "urn:aibom:benchmark:predicate:no_regression_beyond:1",
            "parameters": {"metric": {"type": "MetricSelector", "required": True}},
            "baseline": "required",
        },
    ],
}


POLICY_PARAMETERS: dict[str, JsonObject] = {
    "lineage": {
        "procedure": {
            "enum": [
                "urn:aibom:procedure:calibrated-threshold:1",
                "urn:aibom:procedure:exact-identity:1",
            ],
            "required": True,
            "note": (
                "calibrated-threshold for recipe/correspondence/descent; exact-identity "
                "for identity, for which acceptAt/rejectAt/unit MUST be absent"
            ),
        },
        "acceptAt": {"type": "Decimal", "required": "non-null score or decisive outcome"},
        "rejectAt": {"type": "Decimal", "required": "non-null score or decisive outcome"},
        "unit": {"type": "Token", "required": False, "mustEqual": "score.unit"},
        "constraints": ["rejectAt < acceptAt", "endpoints inclusive", "band is open interval"],
        "crosswalk": {
            "id": "urn:aibom:policy:crosswalk",
            "version": "2026-12-15.1",
            "digest": (
                "JCS over complete policy artifact including id, uri, version, entries, "
                "relationClaims"
            ),
            "rows": (
                "exact (scheme, term, qualifier) lookup; no wildcard; blocked before "
                "equivalence; mode column replaces the former claimClass column"
            ),
            "identity": "no identity rows; the identity path is separate",
            "residual": (
                "membership, copying, and unspecified derivation fit no v1 mode; a "
                "known predicate with an unmapped declared term yields a valid "
                "inconclusive decision with relation_unmapped, not a consumer "
                "unsupported status"
            ),
        },
    },
    "licence": {
        "permissive": {"type": "array", "items": "string", "uniqueItems": True},
        "restrictive": {"type": "array", "items": "string", "uniqueItems": True},
        "allowed": {"type": "array", "items": "string", "uniqueItems": True},
        "denied": {"type": "array", "items": "string", "uniqueItems": True},
        "compatiblePairs": {
            "type": "array",
            "items": {"base": "string", "candidate": "string"},
            "uniqueItems": True,
        },
        "constraints": [
            "permissive and restrictive disjoint",
            "allowed and denied disjoint",
            "empty allowed means no allowlist rule",
            "empty denied means no denylist rule",
            "empty compatiblePairs means no pair rule",
        ],
    },
    "cve": {
        "severityThreshold": {"enum": ["low", "medium", "high", "critical"], "mustEqual": "claim"},
        "reachableOnly": {"type": "boolean", "mustEqual": "claim"},
        "coverageUnit": {"type": "Token", "mustEqual": "claim"},
        "allowedIds": {
            "type": "array",
            "items": {
                "id": "string",
                "justification": "nonempty string",
                "evidence": "optional EvidenceRef[]",
            },
        },
        "ignoredIds": {
            "type": "array",
            "items": {
                "id": "string",
                "justification": "nonempty string",
                "evidence": "required EvidenceRef[]",
            },
        },
        "supplierVex": {"mode": {"const": "ignore"}},
        "maxDatabaseAgeSeconds": {"type": ["uint", "null"]},
        "constraints": [
            "id MUST NOT occur in both allowedIds and ignoredIds",
            "ignoredIds require resolvable policy_exception evidence",
            "exceptions match exact case-sensitive id without alias expansion",
        ],
    },
    "mcp": {
        "ruleset": {"type": "{id,version,digest}", "required": True},
        "failOn": {
            "enum": ["info", "low", "medium", "high", "critical"],
            "required": "no_high_severity_findings",
        },
        "allowedTools": {"type": "array", "items": "string", "uniqueItems": True, "default": []},
        "allowedRules": {"type": "array", "items": "string", "uniqueItems": True, "default": []},
        "minAssessedCoverage": {"type": "Decimal", "range": "(0,1]", "default": "1"},
        "maxObservationAgeSeconds": {"type": "uint", "required": "live_endpoint"},
        "requireCurrentRun": {"type": "boolean", "default": True},
        "allowPartialInventory": {"type": "boolean", "default": False},
        "requireNonEmptyInventory": {"type": "boolean", "default": False},
        "requireExternalReport": {"type": "boolean", "default": False},
        "allowedProtocolVersions": {"type": "array", "items": "string", "required": False},
        "constraints": [
            "members not applicable to selected predicate MUST be absent",
            "allowedRules entries must exist in the pinned ruleset",
            "all outcome-affecting defaults must be materialized",
        ],
    },
    "skills": {
        "allowed": {"type": "array", "items": "string", "uniqueItems": True, "required": True},
        "denied": {"type": "array", "items": "string", "uniqueItems": True, "required": True},
        "requiredReview": {
            "capabilities": {
                "type": "array",
                "items": "string",
                "uniqueItems": True,
                "required": True,
            },
            "allNotAllowed": {"type": "boolean", "required": True},
            "minimumApprovals": {"type": "uint", "minimum": 1, "required": True},
            "acceptedReviewers": {
                "type": "array",
                "items": "URI",
                "uniqueItems": True,
                "required": True,
            },
            "notBefore": {"type": "DateTime", "required": False},
        },
        "minimumCoverage": {"const": "complete", "required": True},
        "requireDeclaredPermissions": {"type": "boolean", "required": True},
        "constraints": [
            "allowed and denied disjoint",
            "malformed policy yields no decisive outcome",
        ],
    },
    "benchmark": {
        "threshold": {"type": "Decimal", "required": True},
        "direction": {"enum": ["higher_is_better", "lower_is_better"], "required": True},
        "unit": {"type": "Token", "required": True},
        "minimumCoverage": {"type": "Decimal", "range": "[0,1]", "required": True},
        "minimumSampleCount": {"type": "uint", "required": True},
        "baseline": {
            "run": "RecordRef",
            "subject": "SubjectBinding",
            "metric": "MetricSelector",
            "value": "Decimal | null",
            "unit": "Token",
            "required": "no_regression_beyond",
        },
        "constraints": [
            "direction must equal selected metric direction",
            "unit must equal selected metric and baseline unit",
            "baseline run MUST be observations[1] and distinct from subject run",
        ],
    },
}


PROCEDURE: dict[str, list[JsonObject]] = {
    "lineage": [
        {
            "step": "identity-branch",
            "rules": [
                _rule(
                    "identity-branch",
                    {"claim.parameters.mode": {"const": "identity"}},
                    None,
                    [],
                    notes=(
                        "the identity mode applies the identity path: predicate "
                        "urn:aibom:lineage:predicate:identical-content:1, declared "
                        "scheme urn:aibom:identity:1 / term canonical_tensor_equality, "
                        "relation identity, transformationClass identity, statistic "
                        "unit canonical_tensor_match with value 1/0/null, procedure "
                        "urn:aibom:procedure:exact-identity:1 with no band parameters "
                        "(acceptAt/rejectAt/unit absent). statistic 1 -> satisfied, "
                        "0 -> contradicted, null -> inconclusive. Crosswalk, "
                        "calibration-domain, and threshold-band rules are not consulted; "
                        "stop after this branch"
                    ),
                ),
            ],
        },
        {
            "step": "mode-gates",
            "rules": [
                _rule(
                    "mode-requirements",
                    {
                        "mode": {
                            "recipe": "quantizationRecipe required and equal to the "
                            "cited run input",
                            "correspondence": "transformGroup required and equal to "
                            "the cited run input",
                            "descent": "referenceSet required, distinct from null and fit",
                            "identity": "reserved declaration only",
                            "composition": "no calibrated decisive method in v1",
                        }
                    },
                    None,
                    ["claim_parameter_mismatch"],
                    kind="procedure",
                ),
                _rule(
                    "residual-routing",
                    {
                        "declared term": (
                            "membership, copying, or unspecified derivation fits no v1 mode"
                        ),
                        "producer": (
                            "cannot emit a conforming lineage run; the decision is "
                            "inconclusive with relation_unmapped or the applicable "
                            "reason, on a run that records cannot_analyse or "
                            "out_of_scope only where a method actually ran or refused"
                        ),
                        "consumer": (
                            "a known predicate with an unmapped declared term is a "
                            "valid inconclusive decision, not an unsupported status; "
                            "unsupported is reserved for unknown semantics"
                        ),
                    },
                    "inconclusive",
                    ["relation_unmapped"],
                    kind="procedure",
                ),
                _rule(
                    "composition-nondecisive",
                    {"mode": "composition"},
                    "inconclusive",
                    ["composite_unassessable"],
                    notes=(
                        "composition is kept as a conforming non-decisive mode in v1; "
                        "it never yields satisfied or contradicted from weights"
                    ),
                ),
            ],
        },
        {
            "step": "resolve",
            "rules": [
                _rule(
                    "run-status",
                    {"run.status": {"in": ["cannot_analyse", "out_of_scope"]}},
                    "inconclusive",
                    ["probe_unavailable", "not_assessable"],
                    notes=(
                        "failure-run shape: result.value carries failure {status equal "
                        "to run.status, attemptedRole, attemptedType, optional locator, "
                        "reason} and statistic {value: null, unit}; no calibration member"
                    ),
                ),
                _rule(
                    "claim-routing",
                    {"crosswalk": "no row, ambiguous, or blocked"},
                    "inconclusive",
                    ["relation_unmapped", "relation_ambiguous", "entailment_block"],
                ),
                _rule(
                    "evidence",
                    {"requiredArtifact": "unresolved or digest mismatch"},
                    "inconclusive",
                    ["evidence_unresolved", "calibration_unresolvable"],
                ),
            ],
        },
        {
            "step": "score-to-outcome",
            "rules": [
                _rule("null-score", {"statistic.value": None}, "inconclusive", ["no_usable_score"]),
                _rule(
                    "calibration",
                    {
                        "calibration.status": {"ne": "valid"},
                        "claim.parameters.mode": {"ne": "identity"},
                    },
                    "inconclusive",
                    ["calibration_missing", "calibration_out_of_domain"],
                    notes=(
                        "a null calibration digest is not recomputed; a decision citing "
                        "a failure run carries the fixed missing calibration object "
                        "{status: missing, nullDistribution: null, fit: null, "
                        "domain: null, digest: null}"
                    ),
                ),
                _rule(
                    "coverage",
                    {"coverage": "examined != total"},
                    "inconclusive",
                    ["coverage_insufficient"],
                ),
                _rule(
                    "accept",
                    {"score": {">=": "policy.acceptAt"}, "mode": "decisive"},
                    "satisfied",
                    [],
                    set_values={"outcome": "satisfied"},
                    notes=(
                        "contradictability attaches to mode + claim parameters + "
                        "entailment rules, not the predicate alone: recipe is "
                        "decisive when the test is exhaustive and calibration gates "
                        "hold; descent is decisive under the entailment cases "
                        "including its limited contradiction cases; correspondence "
                        "is abstain-only in v1; composition is never decisive"
                    ),
                ),
                _rule(
                    "reject",
                    {"score": {"<=": "policy.rejectAt"}, "negativeEntailment": "exhaustive"},
                    "contradicted",
                    [],
                    notes=(
                        "per-mode negative entailment: identity is exhaustive over "
                        "the declared canonical tensor representation; recipe is "
                        "exhaustive over the declared quantization recipe; "
                        "correspondence is never contradicted by a failed homology "
                        "test; descent follows the limited any-depth/wider-row "
                        "contradiction cases; composition is never contradicted "
                        "from weights"
                    ),
                ),
                _rule(
                    "band",
                    {"score": {"between": ["policy.rejectAt", "policy.acceptAt"]}},
                    "inconclusive",
                    ["score_in_abstention_band"],
                ),
            ],
        },
        {
            "step": "consistency",
            "rules": [
                _rule(
                    "stored-outcome",
                    {"decision.outcome": {"ne": "computed outcome"}},
                    "inconclusive",
                    ["score_outcome_inconsistent"],
                    notes="consumer returns invalid",
                ),
                _rule(
                    "readback",
                    {
                        "score/calibration/relation/transformationClass/coverage": (
                            "must equal cited run"
                        )
                    },
                    "inconclusive",
                    ["run_binding_mismatch"],
                    notes="consumer returns invalid",
                ),
            ],
        },
    ],
    "licence": [
        {
            "step": "usability",
            "rules": [
                _rule(
                    "run-status",
                    {"anyRun.status": {"ne": "completed"}},
                    "inconclusive",
                    ["run_not_completed", "out_of_scope"],
                ),
                _rule(
                    "coverage",
                    {"anyRun.coverage": "unit != sources or total null/0 or examined != total"},
                    "inconclusive",
                    ["coverage_incomplete", "no_licence_sources"],
                ),
                _rule(
                    "observation",
                    {"observation.status": {"in": ["not_found", "unparsed", "unreadable"]}},
                    "inconclusive",
                    ["licence_unobserved", "licence_expression_unparsed"],
                ),
                _rule(
                    "accepted-basis",
                    {"basis": "not in claim.acceptedBases"},
                    "inconclusive",
                    ["licence_basis_not_accepted"],
                ),
                _rule(
                    "accepted-kind",
                    {"source.kind": "not in claim.acceptedSourceKinds"},
                    "inconclusive",
                    ["licence_source_kind_not_accepted"],
                ),
                _rule(
                    "agreement",
                    {"perSide.expressions": "not all identical"},
                    "inconclusive",
                    ["licence_source_disagreement"],
                ),
            ],
        },
        {
            "step": "derivation-and-evaluability",
            "rules": [
                _rule(
                    "derivation",
                    {"derivation.required": True, "derivation.status": {"ne": "established"}},
                    "inconclusive",
                    ["derivation_unproven", "derivation_mismatch", "derivation_not_distinct"],
                ),
                _rule(
                    "no-operative-rule",
                    {
                        "predicate": "licence_permits_derivative",
                        "policy": "all rule arrays inoperative",
                    },
                    "inconclusive",
                    ["policy_parameters_missing"],
                ),
                _rule(
                    "missing-pair-policy",
                    {
                        "predicate": "licence_consistent",
                        "expressions": "different",
                        "compatiblePairs": [],
                    },
                    "inconclusive",
                    ["compatibility_policy_missing"],
                ),
                _rule(
                    "unclassified",
                    {"permissive+restrictive": "nonempty", "expression": "outside union"},
                    "inconclusive",
                    ["licence_class_unclassified"],
                ),
            ],
        },
        {
            "step": "violation-count",
            "rules": [
                _rule(
                    "candidate-denied",
                    {"candidate": {"in": "policy.denied"}},
                    "contradicted",
                    ["candidate_denied"],
                ),
                _rule(
                    "candidate-not-allowed",
                    {"policy.allowed": "nonempty", "candidate": {"notIn": "policy.allowed"}},
                    "contradicted",
                    ["candidate_not_allowed"],
                ),
                _rule(
                    "pair-not-compatible",
                    {
                        "policy.compatiblePairs": "nonempty",
                        "pair": {"notIn": "policy.compatiblePairs"},
                    },
                    "contradicted",
                    ["pair_not_compatible"],
                ),
                _rule(
                    "restrictive-to-permissive",
                    {
                        "base": {"in": "policy.restrictive"},
                        "candidate": {"in": "policy.permissive"},
                    },
                    "contradicted",
                    ["restrictive_to_permissive"],
                ),
                _rule("no-violations", {"violations": []}, "satisfied", []),
            ],
        },
    ],
    "cve": [
        {
            "step": "normalize",
            "rules": [
                _rule(
                    "run-status",
                    {"run.status": "cannot_analyse"},
                    "inconclusive",
                    ["run_cannot_analyse"],
                    set_values={"score": None, "counts": 0, "coverageComplete": False},
                ),
                _rule(
                    "out-of-scope",
                    {"run.status": "out_of_scope"},
                    "inconclusive",
                    ["subject_out_of_scope"],
                ),
                _rule(
                    "coverage-unit",
                    {"run.coverage.unit": {"ne": "policy.coverageUnit"}},
                    "inconclusive",
                    ["coverage_unknown"],
                ),
                _rule(
                    "db-age",
                    {"database.age": {">": "policy.maxDatabaseAgeSeconds"}},
                    "inconclusive",
                    ["scanner_db_stale"],
                ),
                _rule(
                    "deduplicate",
                    {"key": ["id", "affected.locator", "affected.version", "source"]},
                    None,
                    [],
                    kind="procedure",
                ),
                _rule(
                    "exceptions",
                    {"order": ["ignoredIds", "allowedIds"]},
                    None,
                    [],
                    kind="procedure",
                ),
            ],
        },
        {
            "step": "classify",
            "rules": [
                _rule(
                    "severity-unknown",
                    {"effectiveSeverity": "unknown"},
                    "inconclusive",
                    ["severity_unknown"],
                ),
                _rule(
                    "below-threshold",
                    {"effectiveSeverity": {"<": "policy.severityThreshold"}},
                    "inconclusive",
                    [],
                ),
                _rule(
                    "unbound",
                    {"binding": "not subject and not digest-bound inventory"},
                    "inconclusive",
                    ["finding_unbound"],
                ),
                _rule(
                    "reachable-only-unknown",
                    {"reachableOnly": True, "reachability": "unknown or missing evidence"},
                    "inconclusive",
                    ["reachability_unknown", "reachability_evidence_missing"],
                ),
                _rule(
                    "violation",
                    {
                        "bound": True,
                        "severity": {">=": "threshold"},
                        "reachableOnly": "false or reachable",
                    },
                    "contradicted",
                    ["policy_violations_present"],
                ),
            ],
        },
        {
            "step": "outcome",
            "rules": [
                _rule(
                    "any-violation",
                    {"violationCount": {">=": 1}},
                    "contradicted",
                    ["policy_violations_present"],
                ),
                _rule(
                    "indeterminate",
                    {"violationCount": 0, "indeterminateFindings": "nonempty"},
                    "inconclusive",
                    [
                        "severity_unknown",
                        "reachability_unknown",
                        "reachability_evidence_missing",
                        "finding_unbound",
                    ],
                ),
                _rule(
                    "incomplete",
                    {"violationCount": 0, "coverageComplete": False},
                    "inconclusive",
                    ["coverage_incomplete", "coverage_unknown"],
                ),
                _rule(
                    "clean",
                    {"violationCount": 0, "indeterminateFindings": [], "coverageComplete": True},
                    "satisfied",
                    ["no_policy_violations", "accepted_risk_present", "ignored_by_policy"],
                ),
            ],
        },
    ],
    "mcp": [
        {
            "step": "applicability",
            "rules": [
                _rule(
                    "cannot-analyse",
                    {"run.status": "cannot_analyse"},
                    "inconclusive",
                    ["run_not_completed"],
                ),
                _rule(
                    "out-of-scope", {"run.status": "out_of_scope"}, "inconclusive", ["not_assessed"]
                ),
                _rule(
                    "ruleset",
                    {"ruleset": "id/version/digest != policy.ruleset"},
                    "inconclusive",
                    ["ruleset_mismatch"],
                ),
                _rule(
                    "withdrawn",
                    {"run.lifecycle.state": "withdrawn"},
                    "inconclusive",
                    ["run_withdrawn"],
                ),
                _rule(
                    "freshness-missing",
                    {"observationMode": "live_endpoint", "maxObservationAgeSeconds": "absent"},
                    "inconclusive",
                    ["freshness_requirement_missing"],
                ),
                _rule(
                    "stale",
                    {"run": "not current or older than maxObservationAgeSeconds"},
                    "inconclusive",
                    ["stale_observation"],
                ),
                _rule(
                    "protocol",
                    {"allowedProtocolVersions": "present and observed not member"},
                    "inconclusive",
                    ["protocol_version_not_allowed"],
                ),
                _rule(
                    "allowed-rule",
                    {"allowedRules": "contains rule absent from ruleset"},
                    "inconclusive",
                    ["allowed_rule_unknown"],
                ),
            ],
        },
        {
            "step": "violations",
            "rules": [
                _rule(
                    "unrestricted",
                    {
                        "predicate": "no_unrestricted_tool",
                        "candidate": "assessed, not allowedTools, no non-exempt restrict finding",
                    },
                    "contradicted",
                    ["unrestricted_tool_present"],
                ),
                _rule(
                    "severity",
                    {
                        "predicate": "no_high_severity_findings",
                        "finding": "severity >= failOn, tool/rule not exempt",
                    },
                    "contradicted",
                    ["finding_at_or_above_fail_on"],
                ),
                _rule(
                    "not-allowed",
                    {"predicate": "only_allowed_tools", "tool": "not in allowedTools"},
                    "contradicted",
                    ["tool_not_allowed"],
                ),
            ],
        },
        {
            "step": "completeness",
            "rules": [
                _rule(
                    "partial",
                    {"enumeration.complete": False, "allowPartialInventory": {"ne": True}},
                    "inconclusive",
                    ["inventory_incomplete"],
                ),
                _rule(
                    "partial-empty",
                    {"enumeration.complete": False, "tools": []},
                    "inconclusive",
                    ["inventory_incomplete"],
                ),
                _rule(
                    "coverage",
                    {"coverage.ratio": {"<": "minAssessedCoverage"}},
                    "inconclusive",
                    ["coverage_insufficient"],
                ),
                _rule(
                    "empty-required",
                    {"tools": [], "enumeration.complete": True, "requireNonEmptyInventory": True},
                    "inconclusive",
                    ["empty_tool_inventory"],
                ),
                _rule(
                    "empty-allowed",
                    {"tools": [], "enumeration.complete": True, "requireNonEmptyInventory": False},
                    "satisfied",
                    ["empty_tool_inventory"],
                ),
                _rule(
                    "no-scope",
                    {"evaluatedTools": 0, "tools": "nonempty"},
                    "satisfied",
                    ["no_tools_in_scope"],
                ),
                _rule(
                    "success",
                    {"violations": []},
                    "satisfied",
                    [
                        "all_tools_restricted",
                        "no_findings_at_or_above_fail_on",
                        "all_tools_allowed",
                    ],
                ),
            ],
        },
    ],
    "skills": [
        {
            "step": "preconditions",
            "rules": [
                _rule(
                    "run",
                    {"run": "unresolved/wrong type/contract/subject/issuer"},
                    "inconclusive",
                    [
                        "run_unresolved",
                        "run_type_unsupported",
                        "run_contract_mismatch",
                        "subject_mismatch",
                    ],
                ),
                _rule(
                    "run-status",
                    {"run.status": {"in": ["cannot_analyse", "out_of_scope"]}},
                    "inconclusive",
                    ["run_unresolved"],
                ),
                _rule(
                    "bundle",
                    {"bundle.digestStatus": {"ne": "verified"}},
                    "inconclusive",
                    ["bundle_digest_mismatch"],
                ),
                _rule(
                    "coverage",
                    {"coverage.complete": {"ne": True}},
                    "inconclusive",
                    ["coverage_incomplete", "coverage_unknown"],
                ),
                _rule(
                    "permissions",
                    {"permissions.state": "unreadable"},
                    "inconclusive",
                    ["permission_source_unreadable"],
                ),
                _rule(
                    "declaration-required",
                    {"permissions.state": "absent", "requireDeclaredPermissions": True},
                    "inconclusive",
                    ["permission_declaration_absent"],
                ),
                _rule(
                    "review",
                    {"review": "unresolved or digest mismatch"},
                    "inconclusive",
                    ["review_unresolved", "review_digest_mismatch"],
                ),
            ],
        },
        {
            "step": "no-denied-permission",
            "rules": [
                _rule(
                    "violations",
                    {"declared ∩ denied": "nonempty"},
                    "contradicted",
                    ["denied_permission_present"],
                ),
                _rule("clean", {"declared ∩ denied": "empty"}, "satisfied", []),
            ],
        },
        {
            "step": "no-unreviewed-capability",
            "rules": [
                _rule(
                    "review-required",
                    {
                        "R": (
                            "(requiredReview.capabilities ∩ C) ∪ "
                            "({c in C | c not in allowed} if allNotAllowed else empty)"
                        )
                    },
                    None,
                    [],
                    kind="procedure",
                ),
                _rule(
                    "unreviewed",
                    {
                        "U": (
                            "R minus capabilities with minimumApprovals distinct accepted reviewers"
                        ),
                        "U.nonempty": True,
                    },
                    "contradicted",
                    ["required_review_missing", "review_rejected"],
                ),
                _rule("reviewed", {"U": "empty"}, "satisfied", []),
            ],
        },
    ],
    "benchmark": [
        {
            "step": "establish",
            "rules": [
                _rule(
                    "subject-run",
                    {"observations[0]": "unresolved"},
                    None,
                    ["run_unresolved"],
                    processing="indeterminate",
                    kind="procedure",
                ),
                _rule(
                    "binding",
                    {"binding": "!= subject run bindings"},
                    None,
                    ["outcome_mismatch"],
                    processing="invalid",
                    kind="procedure",
                ),
                _rule(
                    "cannot-analyse",
                    {"run.status": "cannot_analyse"},
                    "inconclusive",
                    ["run_cannot_analyse"],
                ),
                _rule(
                    "out-of-scope",
                    {"run.status": "out_of_scope"},
                    "inconclusive",
                    ["run_out_of_scope"],
                ),
                _rule(
                    "metric",
                    {"metric": "missing or selector matches != 1"},
                    "inconclusive",
                    ["metric_unavailable", "metric_undefined"],
                ),
                _rule("null", {"metric.value": None}, "inconclusive", ["metric_null"]),
                _rule(
                    "unit",
                    {"metric.unit": {"ne": "policy.unit"}},
                    "inconclusive",
                    ["unit_mismatch"],
                ),
                _rule(
                    "direction",
                    {"metric.direction": {"ne": "policy.direction"}},
                    "inconclusive",
                    ["direction_mismatch"],
                ),
                _rule(
                    "coverage",
                    {
                        "coverage": (
                            "total null/0, examined < minimumSampleCount, "
                            "or ratio < minimumCoverage"
                        )
                    },
                    "inconclusive",
                    ["coverage_below_minimum", "sample_count_below_minimum"],
                ),
            ],
        },
        {
            "step": "baseline",
            "rules": [
                _rule(
                    "baseline",
                    {"baselineRun": "unresolved"},
                    None,
                    ["baseline_unavailable"],
                    processing="indeterminate",
                    kind="procedure",
                    notes="unavailable baseline is not zero or a regression",
                ),
                _rule(
                    "baseline",
                    {"baselineRun": "not completed/incompatible/value mismatch"},
                    "inconclusive",
                    ["baseline_incompatible", "cross_harness_comparison"],
                ),
            ],
        },
        {
            "step": "outcome",
            "rules": [
                _rule(
                    "at-least",
                    {"predicate": "metric_at_least", "score": {">=": "threshold"}},
                    "satisfied",
                    [],
                ),
                _rule(
                    "at-least-fail",
                    {"predicate": "metric_at_least", "score": {"<": "threshold"}},
                    "contradicted",
                    [],
                ),
                _rule(
                    "at-most",
                    {"predicate": "metric_at_most", "score": {"<=": "threshold"}},
                    "satisfied",
                    [],
                ),
                _rule(
                    "at-most-fail",
                    {"predicate": "metric_at_most", "score": {">": "threshold"}},
                    "contradicted",
                    [],
                ),
                _rule(
                    "regression-high",
                    {
                        "predicate": "no_regression_beyond",
                        "direction": "higher_is_better",
                        "score": {">=": "baseline - threshold"},
                    },
                    "satisfied",
                    [],
                ),
                _rule(
                    "regression-high-fail",
                    {
                        "predicate": "no_regression_beyond",
                        "direction": "higher_is_better",
                        "score": {"<": "baseline - threshold"},
                    },
                    "contradicted",
                    [],
                ),
                _rule(
                    "regression-low",
                    {
                        "predicate": "no_regression_beyond",
                        "direction": "lower_is_better",
                        "score": {"<=": "baseline + threshold"},
                    },
                    "satisfied",
                    [],
                ),
                _rule(
                    "regression-low-fail",
                    {
                        "predicate": "no_regression_beyond",
                        "direction": "lower_is_better",
                        "score": {">": "baseline + threshold"},
                    },
                    "contradicted",
                    [],
                ),
            ],
        },
    ],
}


SCOPE_DEFINITIONS: dict[str, JsonObject] = {
    "lineage": {
        "decision": {
            "issuer": "decision.issuer",
            "contract": {
                "id": "contract.id",
                "version": "contract.version",
                "digest": "contract.digest",
            },
            "claim": (
                "claim.predicate and the complete canonical claim.parameters object (mode included)"
            ),
            "policy": {"id": "policy.id", "version": "policy.version", "digest": "policy.digest"},
            "subjects": "sorted subject role/type/digest",
            "relation": "result.value.relation",
            "transformationClass": "result.value.transformationClass",
            "method": "run.method id/version/digest",
            "calibrationDigest": "result.value.calibration.digest",
            "candidateAndReferenceSetDigests": (
                "sorted run input digests for roles candidate and reference_set"
            ),
        },
        "conflict": "decision scope; same issuer only",
        "excluded": [
            "record id",
            "issuedAt",
            "expiresAt",
            "result.value",
            "decision.outcome",
            "lifecycle",
            "tested rep:tensor-subset digest",
        ],
    },
    "licence": {
        "decision": {
            "issuer": "decision.issuer",
            "contract": "id/version/digest",
            "resultType": "type/typeVersion",
            "claim": "predicate and complete parameters",
            "policy": "id/version/digest",
            "subjects": "ordered base and candidate role/type/digest",
        },
        "run": {
            "issuer": "run.issuer",
            "resultType": "type/typeVersion",
            "contract": "id/version/digest when present",
            "subjects": "ordered subject role/type/digest",
            "method": "run.method id/version/digest",
            "tool": "result.value.tool id/version/digest",
            "inputs": "sorted role/type/digest",
            "evidence": "sorted role/digest for selected sources",
        },
        "conflict": "decision scope + method/tool + inputs + effective source-evidence digests",
    },
    "cve": {
        "run": {
            "issuer": "run.issuer",
            "resultType": "type/typeVersion",
            "contract": "id/digest",
            "subjects": "sorted role/type/digest",
            "method": "run.method id/version/digest",
            "inputs": "sorted role/type/digest",
        },
        "decision": {
            "scopeType": "cve-decision-supersession",
            "issuer": "decision.issuer",
            "contract": "id/digest",
            "claim": "predicate/parameters",
            "policy": "id/version/digest/parameters",
            "subjects": "sorted role/type/digest",
        },
        "conflict": {
            "scopeType": "cve-decision-conflict",
            "issuer": "decision.issuer",
            "contract": "id/digest",
            "claim": "predicate/parameters",
            "policy": "id/version/digest",
            "subjects": "sorted role/type/digest",
            "scanner": "id/version/digest",
            "database": "id/snapshot/digest",
            "reachability": "sorted method id/version/digest and evidence digests",
        },
    },
    "mcp": {
        "run": {
            "issuer": "run.issuer",
            "contract": "id/digest",
            "resultType": "type/typeVersion",
            "subject": "role/type/digest",
            "observationMode": "result.value.observationMode",
            "method": "id/version/digest",
            "inputs": "sorted role/type/digest",
        },
        "decision": {
            "issuer": "decision.issuer",
            "contract": "id/digest",
            "claim": "predicate/parameters",
            "policy": "id/digest",
            "subject": "role/type/digest",
        },
        "conflict": {
            "contract": "id/digest",
            "claim": "predicate/parameters",
            "policy": "id/digest",
            "subject": "role/type/digest",
            "rulesetDigest": "result.value.rulesetDigest",
        },
    },
    "skills": {
        "decision": {
            "bundle": "subject digest",
            "predicate": "claim.predicate",
            "claimParameters": "effective claim parameters or {}",
            "contract": "id/version/digest",
            "policy": "id/version/digest",
            "inspection": {
                "resultType": "run.result.type",
                "typeVersion": "run.result.typeVersion",
                "method": "run.method id/version/digest",
                "permissionSourceDigests": "sorted",
            },
            "reviewEvidenceDigests": "sorted digests actually used",
        },
        "conflict": "decision scope plus issuer; same issuer only",
        "excluded": [
            "locators",
            "issuedAt",
            "record ids",
            "coverage readbacks",
            "unrelated evidence",
        ],
    },
    "benchmark": {
        "bindingProjection": {
            "subject": "type/digest",
            "benchmark": "id/version/revision/digest",
            "harness": "id/version/digest",
            "method": "id/version",
            "dataset": "id/revision/split/digest",
            "configurationDigest": "Digest",
        },
        "runSupersession": {
            "scopeType": "urn:aibom:benchmark:run-supersession-scope:1",
            "issuer": "run.issuer",
            "resultType": "type/typeVersion",
            "contract": "run.contract or null",
            "subjects": "sorted role/type/digest",
            "binding": "ScopeBinding",
            "inputs": "sorted role/type/digest",
        },
        "decisionSupersession": {
            "scopeType": "urn:aibom:benchmark:decision-supersession-scope:1",
            "issuer": "decision.issuer",
            "contract": "id/version/digest",
            "claim": "predicate/parameters",
            "policy": "id/version/digest",
            "subjects": "sorted role/type/digest",
            "binding": "ScopeBinding from result.value.binding",
        },
        "decisionConflict": {
            "scopeType": "urn:aibom:benchmark:decision-conflict-scope:1",
            "decision": "DecisionSupersessionScope",
            "subjectRun": "RunSupersessionScope",
            "baselineRun": "RunSupersessionScope | null",
        },
        "excluded": ["record id", "issuedAt", "metric values", "coverage", "outcome", "lifecycle"],
    },
}


CONSISTENCY_RULES: dict[str, list[str]] = {
    "lineage": [
        "decision.result.value.score equals run.result.value.statistic including null",
        "decision.result.value.calibration.digest equals run.result.value.calibration.digest",
        "a decision citing a failure run carries score {value: null, unit: run statistic "
        "unit} and the fixed calibration readback {status: missing, all refs null, "
        "digest: null}",
        "failure runs MUST NOT carry calibration and completed runs MUST NOT carry failure",
        "the three calibration references must be pairwise distinct "
        "(calibration_population_overlap)",
        "decision relation (the assessed mode) and transformationClass equal run values",
        "decision coverage equals cited run coverage",
        "decision and every cited run have the same issuer for decisive outcomes",
        "descent satisfied requires transformation_witness evidence",
        "recipe requires quantizationRecipe equal to the cited run input",
        "correspondence requires transformGroup equal to the cited run input",
        "descent requires referenceSet distinct from the null and fit references",
    ],
    "licence": [
        "run result.value.subjects equals top-level subjects",
        "run result.value.inputs equals run.inputs",
        "run result.value.coverage equals run.coverage",
        "tool equals run.method when tool.id equals method.id",
        "decision violations exactly equal failed rules and score equals their count",
        "inconclusive requires null score; decisive requires non-null score",
    ],
    "cve": [
        "result.value.scanner id/version equal run.method id/version",
        "scanner database digest equals scanner_db input digest",
        "decision subjects equal run subjects",
        "decision.coverage equals run.coverage",
        "score is null for non-completed runs",
        "positive score requires contradicted; zero score does not by itself require satisfied",
    ],
    "mcp": [
        "decision subject equals run subject",
        "decision contract equals run contract",
        "decision.coverage and result.value.coverage equal run.coverage",
        "rulesetDigest equals policy.parameters.ruleset.digest and run ruleset digest",
        "inventoryDigest equals inventory evidence digest",
        "violating arrays and score equal the deterministic procedure",
        "tools sorted by name; findings sorted by (tool, rule)",
    ],
    "skills": [
        "run and decision have exactly one subject and the same digest and issuer",
        "decision.coverage equals run.coverage",
        "run.coverage equals result.value.coverage.files",
        "result.value.bundleDigest equals subject, run bundle, and review bundle digest",
        "decision score is null for inconclusive and non-negative integer otherwise",
        "permissions are sorted exact strings; allowed and denied are disjoint",
    ],
    "benchmark": [
        "decision binding equals subject run bindings",
        "score readback equals selected metric value and unit",
        "baselineScore and delta equal baseline run and direction rule",
        "decision.coverage equals subject run coverage",
        "sampleCounts attempted=scored+failed and total=attempted+skipped",
        "coverage examined=scored and total=sampleCounts.total with unit samples",
    ],
}


def semantics_for(domain: str) -> JsonObject:
    return {
        "claims": CLAIMS[domain],
        "policyParameters": POLICY_PARAMETERS[domain],
        "procedure": PROCEDURE[domain],
        "scopeDefinitions": SCOPE_DEFINITIONS[domain],
        "consistencyRules": CONSISTENCY_RULES[domain],
    }

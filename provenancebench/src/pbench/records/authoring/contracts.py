"""Machine-readable assessment contracts and digest-pinned policy artifacts.

The prose contracts in ``docs/records/contracts/*.md`` remain the normative
source. These JSON artifacts carry the identifiers, result-type bindings,
payload bindings, requirements, decision tables, and scope rules needed to
implement a checker without network access.
"""

from __future__ import annotations

from typing import Any

from pbench.records.authoring.semantics import semantics_for
from pbench.records.canonical import sha256_digest
from pbench.records.model import (
    CONTRACT_IDS,
    DECISION_RESULT_TYPES,
    DECISION_SCHEMA_IDS,
    DOMAIN_NAMES,
    RUN_RESULT_TYPES,
    RUN_SCHEMA_IDS,
    ContractArtifact,
    make_contract_artifact,
)

JsonObject = dict[str, Any]

CONTRACT_MEDIA_TYPE = "application/json"
CONTRACT_VERSION = "1.0"
SCHEMA_VERSION = "1.0"

CONTRACT_TITLES = {
    "lineage": "Lineage assessment contract",
    "licence": "Licence Assessment Contract",
    "cve": "CVE / Vulnerability Assessment Contract",
    "mcp": "MCP Server Assessment Contract",
    "skills": "Skill/package assessment contract",
    "benchmark": "Benchmark Assessment Contract",
}

CONTRACT_SOURCE = {
    "lineage": "docs/records/contracts/lineage.md",
    "licence": "docs/records/contracts/licence.md",
    "cve": "docs/records/contracts/cve.md",
    "mcp": "docs/records/contracts/mcp.md",
    "skills": "docs/records/contracts/skills.md",
    "benchmark": "docs/records/contracts/benchmark.md",
}

SCHEMA_FILENAMES = {
    ("lineage", "run"): "lineage-run.schema.json",
    ("lineage", "decision"): "lineage-decision.schema.json",
    ("licence", "run"): "licence-run.schema.json",
    ("licence", "decision"): "licence-decision.schema.json",
    ("cve", "run"): "cve-run.schema.json",
    ("cve", "decision"): "cve-decision.schema.json",
    ("mcp", "run"): "mcp-run.schema.json",
    ("mcp", "decision"): "mcp-decision.schema.json",
    ("skills", "run"): "skills-run.schema.json",
    ("skills", "decision"): "skills-decision.schema.json",
    ("benchmark", "run"): "benchmark-run.schema.json",
    ("benchmark", "decision"): "benchmark-decision.schema.json",
}

# schema-less operation explicitly permitted by the prose contract
SCHEMA_LESS = {
    "lineage": False,
    "licence": False,
    "cve": True,
    "mcp": False,
    "skills": True,
    "benchmark": False,
}

CONTRACT_REQUIRED_ON_RUN = {
    "lineage": False,
    "licence": False,
    "cve": True,
    "mcp": True,
    "skills": False,
    "benchmark": False,
}


def _schema_binding(
    domain: str, kind: str, schema_digests: dict[str, dict[str, str]]
) -> JsonObject:
    uri = RUN_SCHEMA_IDS[domain] if kind == "run" else DECISION_SCHEMA_IDS[domain]
    return {
        "uri": uri,
        "version": SCHEMA_VERSION,
        "digest": schema_digests[SCHEMA_FILENAMES[(domain, kind)]],
        "file": f"schemas/{SCHEMA_FILENAMES[(domain, kind)]}",
    }


def _contract_requirements(domain: str) -> JsonObject:
    return REQUIREMENTS[domain]


def _decision_table(domain: str) -> list[JsonObject]:
    return DECISION_TABLES[domain]


def _scope(domain: str) -> JsonObject:
    return SCOPES[domain]


def _reason_codes(domain: str) -> JsonObject:
    return REASON_CODES[domain]


def build_contract_document(domain: str, schema_digests: dict[str, dict[str, str]]) -> JsonObject:
    """Build one contract artifact document (without its detached digest)."""
    return {
        "id": CONTRACT_IDS[domain],
        "version": CONTRACT_VERSION,
        "mediaType": CONTRACT_MEDIA_TYPE,
        "domain": domain,
        "title": CONTRACT_TITLES[domain],
        "source": CONTRACT_SOURCE[domain],
        "resultTypes": {
            "run": {"type": RUN_RESULT_TYPES[domain], "typeVersion": CONTRACT_VERSION},
            "decision": {
                "type": DECISION_RESULT_TYPES[domain],
                "typeVersion": CONTRACT_VERSION,
            },
        },
        "schemas": {
            "run": _schema_binding(domain, "run", schema_digests),
            "decision": _schema_binding(domain, "decision", schema_digests),
        },
        "schemaLess": SCHEMA_LESS[domain],
        "contractRequiredOnRun": CONTRACT_REQUIRED_ON_RUN[domain],
        "requirements": _contract_requirements(domain),
        "payloads": {
            "run": {
                "schema": RUN_SCHEMA_IDS[domain],
                "closed": True,
                "description": PAYLOAD_DESCRIPTIONS[domain]["run"],
            },
            "decision": {
                "schema": DECISION_SCHEMA_IDS[domain],
                "closed": True,
                "description": PAYLOAD_DESCRIPTIONS[domain]["decision"],
            },
        },
        "decisionTable": _decision_table(domain),
        "scope": _scope(domain),
        "semantics": semantics_for(domain),
        "reasonCodes": _reason_codes(domain),
        "reasonVocabulary": "open",
        "deterministic": True,
        "extensions": {
            "envelope": "core critical/value rules",
            "payload": PAYLOAD_EXTENSIONS[domain],
        },
    }


def build_contracts(
    schema_digests: dict[str, dict[str, str]],
) -> dict[str, ContractArtifact]:
    """Return domain -> sealed contract artifact."""
    artifacts: dict[str, ContractArtifact] = {}
    for domain in DOMAIN_NAMES:
        document = build_contract_document(domain, schema_digests)
        artifacts[domain] = make_contract_artifact(domain, document)
    return artifacts


def contract_index(artifacts: dict[str, ContractArtifact]) -> JsonObject:
    """Detached exact-byte digests for the contract artifacts.

    The JSON contract is the machine-resolution authority. The Markdown
    document named by ``source`` is the human-readable normative prose; its
    digest is deliberately not pinned.
    """
    return {
        "format": "urn:aibom:contract-index:1",
        "version": "1.0",
        "mediaType": CONTRACT_MEDIA_TYPE,
        "sourceRole": "normative prose; not digest-pinned",
        "digestRole": "exact bytes of the machine-readable JSON contract",
        "contracts": [
            {
                "domain": domain,
                "id": artifacts[domain].id,
                "version": artifacts[domain].version,
                "mediaType": artifacts[domain].media_type,
                "file": f"contracts/{domain}.json",
                "digest": artifacts[domain].digest.to_dict(),
            }
            for domain in DOMAIN_NAMES
        ],
    }


PAYLOAD_EXTENSIONS = {
    "lineage": "no payload extensions; unknown members invalid",
    "licence": "no payload extensions; unknown members invalid",
    "cve": "no payload extensions; unknown members invalid",
    "mcp": "server.capabilities and ruleset method members are open; no general payload extension",
    "skills": "flags, capabilities, limitations and open tokens; no general payload extension",
    "benchmark": "externalResults native mappings only; no general payload extension",
}

PAYLOAD_DESCRIPTIONS = {
    "lineage": {
        "run": (
            "relation, transformationClass, statistic {value,unit}, calibration; "
            "failure runs carry failure {status, attemptedRole, attemptedType, "
            "optional locator, reason} with statistic null and no calibration"
        ),
        "decision": (
            "relation, transformationClass, score readback, calibration readback; "
            "a decision citing a failure run carries score {value: null, unit: run "
            "statistic unit} and the fixed missing calibration readback"
        ),
    },
    "licence": {
        "run": "tool, subjects/inputs/coverage readback, observations",
        "decision": "score, violations, effectiveLicences, derivation",
    },
    "cve": {
        "run": "scanner, findings, score, exclusions, supplierStatements",
        "decision": (
            "procedure, score, evaluated/policy-relevant counts, "
            "indeterminate/excepted findings, coverageComplete"
        ),
    },
    "mcp": {
        "run": (
            "observationMode, server, tools, findings, ruleset, enumeration, "
            "inventoryDigest, snapshot, score, summary"
        ),
        "decision": (
            "predicate, rulesetDigest, evaluated/exempt/violating tools and findings, "
            "suppressedFindings, coverage, score"
        ),
    },
    "skills": {
        "run": (
            "score, bundle, permissions, scripts, entryPoints, flags, findings, "
            "capabilities, coverage, limitations"
        ),
        "decision": (
            "score, bundleDigest, deniedPermissions/reviewedCapabilities/"
            "unreviewedCapabilities, reviews, limitations"
        ),
    },
    "benchmark": {
        "run": (
            "benchmark/subject/harness/method/dataset/configuration bindings, "
            "metrics, sampleCounts, externalResults"
        ),
        "decision": "state, binding, metric selector, score, optional baselineScore/delta",
    },
}


REQUIREMENTS: dict[str, JsonObject] = {
    "lineage": {
        "subjects": {
            "run": ["tested rep:manifest"],
            "decision": ["tested rep:manifest"],
            "decisive": [
                "tested urn:aibom:rep:tensor-subset",
                "candidate urn:aibom:rep:tensor-subset input",
            ],
            "maxTestedManifests": 1,
            "maxTestedTensorSubjects": 1,
        },
        "method": {
            "run": "run.method required; decision readback must equal it",
            "authorization": "trust policy authorizes method id, publisher-defined version, digest",
        },
        "inputs": [
            {
                "role": "candidate",
                "types": ["rep:manifest", "urn:aibom:rep:tensor-subset"],
                "required": True,
            },
            {
                "role": "reference_set",
                "types": ["urn:aibom:rep:catalogue-rows"],
                "required": "recipe/descent",
            },
            {
                "role": "quantization_recipe",
                "types": ["urn:aibom:rep:quantization-recipe"],
                "required": "recipe",
                "note": "must equal claim.parameters.quantizationRecipe",
            },
            {
                "role": "transform_group",
                "types": ["urn:aibom:rep:transform-group"],
                "required": "correspondence",
                "note": "must equal claim.parameters.transformGroup",
            },
            {
                "role": "null",
                "types": ["urn:aibom:rep:null-distribution"],
                "required": "valid calibration",
                "note": (
                    "role, uri, digest, and mediaType equal the decision's calibration "
                    "CalibrationRef; type equals the role-mapped URN "
                    "urn:aibom:rep:null-distribution"
                ),
            },
            {
                "role": "fit",
                "types": ["urn:aibom:rep:calibration-fit"],
                "required": "valid calibration",
                "note": (
                    "role, uri, digest, and mediaType equal the decision's calibration "
                    "CalibrationRef; type equals the role-mapped URN "
                    "urn:aibom:rep:calibration-fit"
                ),
            },
            {
                "role": "calibration_domain",
                "types": ["urn:aibom:rep:calibration-domain"],
                "required": "valid calibration",
                "note": (
                    "role, uri, digest, and mediaType equal the decision's calibration "
                    "CalibrationRef; type equals the role-mapped URN "
                    "urn:aibom:rep:calibration-domain"
                ),
            },
        ],
        "evidence": [
            {"role": "null", "required": "valid calibration"},
            {"role": "fit", "required": "valid calibration"},
            {"role": "calibration_domain", "required": "valid calibration"},
            {"role": "transformation_witness", "required": "descent satisfied"},
        ],
        "claims": {
            "mode": {
                "enum": ["identity", "recipe", "correspondence", "descent", "composition"],
                "location": "claim.parameters.mode",
                "required": True,
                "note": ("claim.id is an optional local identifier that MUST NOT carry the mode"),
            },
            "predicates": [
                {
                    "uri": "urn:aibom:lineage:predicate:identical-content:1",
                    "requires": ["identity"],
                },
                {
                    "uri": "urn:aibom:lineage:predicate:quantized-from:1",
                    "requires": ["recipe"],
                },
                {
                    "uri": "urn:aibom:lineage:predicate:descends-from:1",
                    "permits": ["recipe", "correspondence", "descent", "composition"],
                },
            ],
            "parameters": {
                "mode": (
                    "REQUIRED; one of identity/recipe/correspondence/descent/composition; "
                    "MUST be compatible with claim.predicate"
                ),
                "predicateLabel": (
                    "optional verbatim source label; display only; no decision semantics"
                ),
                "candidate": {
                    "type": "rep:manifest",
                    "digest": "required",
                    "required": True,
                },
                "candidateTensor": {
                    "type": "urn:aibom:rep:tensor-subset",
                    "digest": "required",
                    "required": "decisive",
                },
                "referenceSet": {
                    "type": "urn:aibom:rep:catalogue-rows",
                    "digest": "required",
                    "required": "recipe/descent",
                },
                "quantizationRecipe": ("REQUIRED for recipe; must equal the cited run input"),
                "transformGroup": ("REQUIRED for correspondence; must equal the cited run input"),
                "evaluationContexts": "optional sorted array of input-matched references",
                "declared_relation": {
                    "scheme": [
                        "spdx@3.0.1",
                        "spdx@3.1-dev",
                        "c2pa@2.5",
                        "hf-card@1",
                        "urn:aibom:transform:1",
                        "urn:aibom:identity:1",
                    ],
                    "term": "verbatim string",
                    "qualifier": "optional string",
                },
                "declared_depth": ["direct", "any", "unknown"],
                "declared_origin": ["explicit", "inferred"],
                "declared_completeness": ["complete", "incomplete", "unknown"],
            },
            "identity": {
                "scheme": "urn:aibom:identity:1",
                "term": "canonical_tensor_equality",
                "qualifier": "absent",
                "declared_depth": "any",
                "declared_origin": "explicit",
                "declared_completeness": "complete",
            },
            "residual": (
                "membership, copying, and unspecified derivation fit no v1 mode; a "
                "producer cannot emit a conforming lineage run for them and the "
                "decision is inconclusive with relation_unmapped or the applicable "
                "reason; a known predicate with an unmapped declared term is a valid "
                "inconclusive decision, not a consumer unsupported status"
            ),
        },
        "policy": {
            "id": "urn:aibom:policy:crosswalk",
            "version": "2026-12-15.1",
            "uri": "required policy artifact URI",
            "mediaType": "application/json for the crosswalk-pinned policy",
            "parameters": {
                "procedure": (
                    "urn:aibom:procedure:calibrated-threshold:1 for "
                    "recipe/correspondence/descent; "
                    "urn:aibom:procedure:exact-identity:1 for identity, for which "
                    "acceptAt/rejectAt/unit MUST be absent"
                ),
                "acceptAt": "Decimal",
                "rejectAt": "Decimal",
                "unit": "optional Token equal to score unit",
                "constraint": (
                    "rejectAt < acceptAt; required for non-null score or decisive outcome"
                ),
            },
        },
        "calibration": (
            "valid requires nullDistribution, fit, domain, digest and matching inputs; "
            "identity may be missing; evidence roles are null/fit/calibration_domain; "
            "legacy calibration_null/calibration_fit are superseded and MUST NOT be used"
        ),
        "coverage": "decisive requires examined == total",
        "runDecisionEquality": [
            "decision.result.value.score == run.result.value.statistic",
            "decision.result.value.calibration.digest == run.result.value.calibration.digest",
            "relation (the assessed mode) and transformationClass equal when both carry them",
        ],
        "failureRuns": (
            "cannot_analyse/out_of_scope runs carry result.value.failure {status equal "
            "to run.status, attemptedRole, attemptedType, optional locator, reason} and "
            "statistic {value: null, unit}; they MUST NOT carry calibration; completed "
            "runs MUST NOT carry failure; a decision citing a failure run carries score "
            "{value: null, unit: run statistic unit} and the fixed calibration readback "
            "{status: missing, nullDistribution: null, fit: null, domain: null, "
            "digest: null}"
        ),
        "offline": True,
    },
    "licence": {
        "subjects": {
            "run": ["base model rep:manifest", "candidate model rep:manifest"],
            "decision": ["base model rep:manifest", "candidate model rep:manifest"],
            "exactly": 2,
            "distinctDigests": "required when derivation is required",
        },
        "method": {
            "run": "method and result.value.tool required; same id requires same version/digest",
            "authorization": "trust policy or trusted contract",
        },
        "inputs": [
            {"role": "base", "types": ["rep:manifest"], "required": True},
            {"role": "candidate", "types": ["rep:manifest"], "required": True},
        ],
        "evidence": [
            {"role": "<source.evidenceRole>", "required": "every LicenceSource"},
            {"role": "tool-output", "required": "scanner-produced conclusions"},
            {"role": "claim-source", "required": "claim.source present"},
            {"role": "derivation", "required": "derivation required"},
        ],
        "claims": {
            "predicates": [
                "urn:aibom:claim:licence-permits-derivative:1",
                "urn:aibom:claim:licence-consistent:1",
            ],
            "parameters": {
                "baseRole": "base",
                "candidateRole": "candidate",
                "derivation": {"required": "boolean", "relation": "required when required=true"},
                "acceptedBases": ["declared", "concluded", "normalized"],
                "acceptedSourceKinds": [
                    "hub-metadata",
                    "licence-file",
                    "spdx-document",
                    "bom",
                    "scan-report",
                ],
            },
        },
        "policy": {
            "parameters": {
                "permissive": "[string,...]",
                "restrictive": "[string,...]",
                "allowed": "[string,...]",
                "denied": "[string,...]",
                "compatiblePairs": "[{base,candidate},...]",
            },
            "constraints": (
                "arrays unique; permissive/restrictive disjoint; allowed/denied disjoint"
            ),
        },
        "aggregation": (
            "per side all observed expressions must be identical across cited runs; "
            "coverage sum when all totals known"
        ),
        "coverage": "unit sources; every cited run total non-null, >0 and examined == total",
        "offline": True,
    },
    "cve": {
        "subjects": {
            "run": ["at least one tested subject"],
            "decision": ["exactly the run subjects array"],
            "representations": [
                "rep:raw-bytes",
                "rep:manifest",
                "rep:oci-image-manifest",
                "rep:oci-image-index",
                "rep:sbom",
            ],
        },
        "method": {
            "run": "scanner method; result.value.scanner.id/version must equal run.method",
            "authorization": (
                "scanner implementation digest and database digest authorized by trust policy"
            ),
        },
        "inputs": [
            {"role": "scanner_db", "types": ["scanner-defined"], "required": "completed"},
            {
                "role": "inventory",
                "types": ["SBOM/package inventory/manifest"],
                "required": "composite satisfied",
            },
            {
                "role": "scanner_config",
                "types": ["scanner-defined"],
                "required": "configurationDigest present",
            },
        ],
        "evidence": [
            {"role": "scanner_db", "required": "snapshot"},
            {"role": "inventory", "required": "composite subjects"},
            {"role": "reachability_evidence", "required": "decisive reachability"},
            {"role": "supplier_vex", "required": "supplier statements"},
            {"role": "advisory", "required": "severity/fix/applicability relies on exact advisory"},
            {"role": "external_report", "required": "optional"},
            {"role": "policy_exception", "required": "ignoredIds"},
        ],
        "claims": {
            "predicates": [
                "urn:aibom:predicate:no-known-critical:1",
                "urn:aibom:predicate:no-reachable-high-severity:1",
                "urn:aibom:predicate:no-vulnerabilities-at-or-above:1",
            ],
            "parameters": {
                "severityThreshold": ["low", "medium", "high", "critical"],
                "reachableOnly": "boolean",
                "coverageUnit": ["components", "packages", "files", "bytes", "artifacts"],
            },
        },
        "policy": {
            "parameters": {
                "severityThreshold": "same as claim",
                "reachableOnly": "same as claim",
                "coverageUnit": "same as claim",
                "allowedIds": "[{id,justification,evidence?}]",
                "ignoredIds": "[{id,justification,evidence}]",
                "supplierVex": {"mode": "ignore"},
                "maxDatabaseAgeSeconds": "uint | null",
            }
        },
        "severity": "effective = highest(scanner severity, CVSS-derived); unknown has no rank",
        "deduplication": "(id, affected.locator, affected.version, source)",
        "coverage": (
            "coverageComplete = completed and total == examined and unit == policy coverageUnit"
        ),
        "offline": True,
    },
    "mcp": {
        "subjects": {
            "run": ["exactly one tested mcp-server"],
            "decision": ["exactly the run subject"],
            "representations": [
                "rep:mcp-package",
                "rep:mcp-package-manifest",
                "rep:mcp-endpoint-snapshot",
            ],
        },
        "method": {
            "id": "urn:aibom:method:mcp-audit",
            "version": "publisher-defined",
            "digest": "required",
        },
        "inputs": [
            {"role": "ruleset", "types": ["rep:mcp-ruleset"], "required": True},
            {
                "role": "package",
                "types": ["rep:mcp-package", "rep:mcp-package-manifest"],
                "required": "static_package",
            },
        ],
        "evidence": [
            {"role": "inventory", "required": "completed"},
            {"role": "transcript", "required": "completed live_endpoint"},
            {"role": "external_report", "required": "requireExternalReport"},
            {"role": "package_binding", "required": "optional live_endpoint"},
        ],
        "claims": {
            "predicates": [
                "urn:aibom:claim:mcp:no-unrestricted-tool:1",
                "urn:aibom:claim:mcp:no-high-severity-findings:1",
                "urn:aibom:claim:mcp:only-allowed-tools:1",
            ],
            "semanticTokens": [
                "no_unrestricted_tool",
                "no_high_severity_findings",
                "only_allowed_tools",
            ],
        },
        "policy": {
            "parameters": {
                "ruleset": "{id,version,digest}",
                "failOn": "severity token (predicate dependent)",
                "allowedTools": "[string,...]",
                "allowedRules": "[string,...]",
                "minAssessedCoverage": "Decimal in (0,1]",
                "maxObservationAgeSeconds": "uint",
                "requireCurrentRun": "boolean",
                "allowPartialInventory": "boolean",
                "requireNonEmptyInventory": "boolean",
                "requireExternalReport": "boolean",
                "allowedProtocolVersions": "[string,...]",
            }
        },
        "ordering": {
            "tools": "name ascending UTF-8; unique",
            "findings": "(tool,rule) ascending UTF-8; unique",
            "severity": "info < low < medium < high < critical",
        },
        "observations": "exactly one run; no aggregation",
        "coverage": "unit tools; decision.coverage equals run.coverage",
        "offline": True,
    },
    "skills": {
        "subjects": {
            "run": ["exactly one assessed skill urn:aibom:rep:skill-bundle"],
            "decision": ["exactly the run subject"],
        },
        "method": {"run": "method id/version/digest required", "authorization": "trust policy"},
        "inputs": [{"role": "bundle", "types": ["urn:aibom:rep:skill-bundle"], "required": True}],
        "evidence": [
            {"role": "static-report", "required": "optional"},
            {"role": "capability-review", "required": "no-unreviewed-capability approvals"},
            {"role": "permission-source", "required": "external permission declarations"},
        ],
        "claims": {
            "predicates": [
                "urn:aibom:skills:predicate:no-denied-permission:1",
                "urn:aibom:skills:predicate:no-unreviewed-capability:1",
            ],
            "parameters": {
                "no-denied-permission": {"denied": "optional, must equal policy denied"},
                "no-unreviewed-capability": {
                    "capabilities": "optional, must equal requiredReview.capabilities"
                },
            },
        },
        "policy": {
            "parameters": {
                "allowed": "[string,...]",
                "denied": "[string,...]",
                "requiredReview": {
                    "capabilities": "[string,...]",
                    "allNotAllowed": "boolean",
                    "minimumApprovals": "positive uint",
                    "acceptedReviewers": "[URI,...]",
                    "notBefore": "optional DateTime",
                },
                "minimumCoverage": "complete",
                "requireDeclaredPermissions": "boolean",
            }
        },
        "observations": "exactly one run; multiple runs unsupported",
        "coverage": (
            "core run.coverage equals result.value.coverage.files; complete required for decisive"
        ),
        "offline": True,
    },
    "benchmark": {
        "subjects": {
            "run": ["exactly one tested subject"],
            "decision": ["exactly one tested subject"],
        },
        "method": {
            "run": "run.method and result.value.method/harness readback",
            "authorization": "trust policy",
        },
        "inputs": [
            {
                "role": "benchmark_definition",
                "types": ["rep:benchmark-definition"],
                "required": True,
            },
            {"role": "harness_config", "types": ["rep:eval-config"], "required": True},
            {"role": "dataset", "types": ["rep:dataset-snapshot"], "required": True},
            {"role": "method", "types": ["rep:method-manifest"], "required": True},
            {
                "role": "external_result",
                "types": ["native artifact"],
                "required": "imported_source",
            },
        ],
        "evidence": [{"role": "external_result", "required": "externalResults imported_source"}],
        "claims": {
            "predicates": [
                "urn:aibom:benchmark:predicate:metric_at_least:1",
                "urn:aibom:benchmark:metric_at_most:1",
                "urn:aibom:benchmark:predicate:no_regression_beyond:1",
            ],
            "parameters": {"metric": "{name,slice,aggregation}"},
        },
        "policy": {
            "parameters": {
                "threshold": "Decimal",
                "direction": ["higher_is_better", "lower_is_better"],
                "unit": "Token",
                "minimumCoverage": "Decimal in [0,1]",
                "minimumSampleCount": "uint",
                "baseline": "required for no_regression_beyond",
            }
        },
        "observations": (
            "metric_at_least/at_most: exactly one run; no_regression_beyond: subject then baseline"
        ),
        "coverage": (
            "completed, total > 0, examined >= minimumSampleCount, "
            "examined/total >= minimumCoverage"
        ),
        "uncertainty": "informational only; never changes outcome",
        "offline": True,
    },
}


DECISION_TABLES: dict[str, list[JsonObject]] = {
    "lineage": [
        {
            "when": (
                "mode is identity (identity path; crosswalk, calibration-domain, and "
                "band rules are not consulted)"
            ),
            "outcome": (
                'satisfied when the identity statistic is "1"; contradicted when it is "0"'
            ),
            "reasons": [],
        },
        {
            "when": (
                "mode is recipe and the quantization recipe is absent or does not "
                "equal the cited run input"
            ),
            "outcome": "inconclusive",
            "reasons": ["claim_parameter_mismatch", "evidence_unresolved"],
        },
        {
            "when": (
                "mode is correspondence and the transform group is absent or does "
                "not equal the cited run input"
            ),
            "outcome": "inconclusive",
            "reasons": ["claim_parameter_mismatch", "evidence_unresolved"],
        },
        {
            "when": (
                "mode is descent and the reference set is absent or equals the null "
                "or fit reference"
            ),
            "outcome": "inconclusive",
            "reasons": ["claim_parameter_mismatch", "calibration_population_overlap"],
        },
        {
            "when": "mode is composition",
            "outcome": "inconclusive",
            "reasons": ["composite_unassessable"],
            "notes": (
                "composition is non-decisive in v1; composite and merge claims keep a "
                "conforming representation but never pass or fail from weights"
            ),
        },
        {
            "when": (
                "declared term is membership, copying, or unspecified derivation (fits no v1 mode)"
            ),
            "outcome": "inconclusive",
            "reasons": ["relation_unmapped"],
            "notes": (
                "producer cannot emit a conforming lineage run; a known predicate "
                "with an unmapped declared term is a valid inconclusive decision, "
                "not a consumer unsupported status"
            ),
        },
        {
            "when": "run status cannot_analyse",
            "outcome": "inconclusive",
            "reasons": ["probe_unavailable", "run_unresolved"],
        },
        {
            "when": "run status out_of_scope",
            "outcome": "inconclusive",
            "reasons": ["not_assessable"],
        },
        {
            "when": "relation/crosswalk row missing or blocked",
            "outcome": "inconclusive",
            "reasons": ["relation_unmapped", "relation_ambiguous", "entailment_block"],
        },
        {
            "when": "required evidence or calibration unresolved",
            "outcome": "inconclusive",
            "reasons": ["calibration_unresolvable", "evidence_unresolved"],
        },
        {
            "when": "statistic.value is null",
            "outcome": "inconclusive",
            "reasons": ["no_usable_score"],
        },
        {
            "when": "calibration.status != valid (except identity)",
            "outcome": "inconclusive",
            "reasons": ["calibration_missing", "calibration_out_of_domain"],
        },
        {
            "when": "coverage examined < total",
            "outcome": "inconclusive",
            "reasons": ["coverage_insufficient"],
        },
        {"when": "score >= acceptAt", "outcome": "satisfied", "reasons": []},
        {
            "when": "score <= rejectAt and negative entailment is exhaustive",
            "outcome": "contradicted",
            "reasons": [],
            "notes": (
                "negative entailment is per-mode: exhaustive for identity/recipe, "
                "limited to the wider/any-depth cases for descent, never available "
                "for correspondence or composition"
            ),
        },
        {
            "when": "rejectAt < score < acceptAt",
            "outcome": "inconclusive",
            "reasons": ["score_in_abstention_band"],
        },
        {
            "when": "stored outcome differs from procedure",
            "outcome": "inconclusive",
            "reasons": ["score_outcome_inconsistent"],
            "notes": "consumer treats record invalid; not a new verdict",
        },
    ],
    "licence": [
        {
            "when": "any cited run not completed",
            "outcome": "inconclusive",
            "reasons": ["run_not_completed"],
        },
        {
            "when": "any cited run out_of_scope",
            "outcome": "inconclusive",
            "reasons": ["out_of_scope"],
        },
        {
            "when": "coverage incomplete or no source",
            "outcome": "inconclusive",
            "reasons": ["coverage_incomplete", "no_licence_sources"],
        },
        {
            "when": "side has no accepted observation",
            "outcome": "inconclusive",
            "reasons": [
                "licence_unobserved",
                "licence_expression_unparsed",
                "licence_basis_not_accepted",
                "licence_source_kind_not_accepted",
            ],
        },
        {
            "when": "observed expressions for one side disagree",
            "outcome": "inconclusive",
            "reasons": ["licence_source_disagreement"],
        },
        {
            "when": "derivation required but not established",
            "outcome": "inconclusive",
            "reasons": ["derivation_unproven", "derivation_mismatch", "derivation_not_distinct"],
        },
        {
            "when": "policy underdetermined for effective expressions",
            "outcome": "inconclusive",
            "reasons": [
                "policy_parameters_missing",
                "compatibility_policy_missing",
                "licence_class_unclassified",
            ],
        },
        {"when": "candidate in denied", "outcome": "contradicted", "reasons": ["candidate_denied"]},
        {
            "when": "allowed nonempty and candidate not in allowed",
            "outcome": "contradicted",
            "reasons": ["candidate_not_allowed"],
        },
        {
            "when": "compatiblePairs nonempty and ordered pair absent",
            "outcome": "contradicted",
            "reasons": ["pair_not_compatible"],
        },
        {
            "when": "base restrictive and candidate permissive",
            "outcome": "contradicted",
            "reasons": ["restrictive_to_permissive"],
        },
        {"when": "no policy rule failed", "outcome": "satisfied", "reasons": []},
    ],
    "cve": [
        {
            "when": "run cannot_analyse",
            "outcome": "inconclusive",
            "reasons": ["run_cannot_analyse"],
        },
        {
            "when": "run out_of_scope",
            "outcome": "inconclusive",
            "reasons": ["subject_out_of_scope"],
        },
        {
            "when": "coverage unit differs from policy",
            "outcome": "inconclusive",
            "reasons": ["coverage_unknown"],
        },
        {
            "when": "database older than maxDatabaseAgeSeconds",
            "outcome": "inconclusive",
            "reasons": ["scanner_db_stale"],
        },
        {
            "when": "effective severity unknown",
            "outcome": "inconclusive",
            "reasons": ["severity_unknown"],
        },
        {
            "when": "finding not bound to subject or inventory",
            "outcome": "inconclusive",
            "reasons": ["finding_unbound"],
        },
        {
            "when": "reachableOnly and reachability unknown/missing evidence",
            "outcome": "inconclusive",
            "reasons": ["reachability_unknown", "reachability_evidence_missing"],
        },
        {
            "when": "violation count >= 1",
            "outcome": "contradicted",
            "reasons": ["policy_violations_present"],
        },
        {
            "when": "no violations and indeterminateFindings nonempty",
            "outcome": "inconclusive",
            "reasons": [
                "severity_unknown",
                "reachability_unknown",
                "reachability_evidence_missing",
                "finding_unbound",
            ],
        },
        {
            "when": "no violations and coverage incomplete",
            "outcome": "inconclusive",
            "reasons": ["coverage_incomplete", "coverage_unknown"],
        },
        {
            "when": "no violations and coverage complete",
            "outcome": "satisfied",
            "reasons": ["no_policy_violations", "accepted_risk_present", "ignored_by_policy"],
        },
    ],
    "mcp": [
        {"when": "run cannot_analyse", "outcome": "inconclusive", "reasons": ["run_not_completed"]},
        {"when": "run out_of_scope", "outcome": "inconclusive", "reasons": ["not_assessed"]},
        {
            "when": "ruleset id/version/digest differs from policy",
            "outcome": "inconclusive",
            "reasons": ["ruleset_mismatch"],
        },
        {"when": "run withdrawn", "outcome": "inconclusive", "reasons": ["run_withdrawn"]},
        {
            "when": "live endpoint lacks maxObservationAgeSeconds or run not current",
            "outcome": "inconclusive",
            "reasons": ["freshness_requirement_missing", "stale_observation"],
        },
        {
            "when": "protocol version not allowed or allowedRules unknown",
            "outcome": "inconclusive",
            "reasons": ["protocol_version_not_allowed", "allowed_rule_unknown"],
        },
        {
            "when": (
                "no_unrestricted_tool: an assessed non-exempt tool has no "
                "non-exempt restrict finding"
            ),
            "outcome": "contradicted",
            "reasons": ["unrestricted_tool_present"],
        },
        {
            "when": "no_high_severity_findings: non-exempt finding >= failOn",
            "outcome": "contradicted",
            "reasons": ["finding_at_or_above_fail_on"],
        },
        {
            "when": "only_allowed_tools: enumerated tool outside allowedTools",
            "outcome": "contradicted",
            "reasons": ["tool_not_allowed"],
        },
        {
            "when": "no violation and inventory incomplete",
            "outcome": "inconclusive",
            "reasons": ["inventory_incomplete"],
        },
        {
            "when": "no violation and assessed coverage below minAssessedCoverage",
            "outcome": "inconclusive",
            "reasons": ["coverage_insufficient"],
        },
        {
            "when": "complete empty inventory and requireNonEmptyInventory",
            "outcome": "inconclusive",
            "reasons": ["empty_tool_inventory"],
        },
        {
            "when": "no violations and evidence complete",
            "outcome": "satisfied",
            "reasons": [
                "all_tools_restricted",
                "no_findings_at_or_above_fail_on",
                "all_tools_allowed",
                "no_tools_in_scope",
                "empty_tool_inventory",
            ],
        },
    ],
    "skills": [
        {
            "when": "run unresolved or incompatible",
            "outcome": "inconclusive",
            "reasons": [
                "run_unresolved",
                "run_type_unsupported",
                "run_contract_mismatch",
                "subject_mismatch",
            ],
        },
        {
            "when": "run cannot_analyse or out_of_scope",
            "outcome": "inconclusive",
            "reasons": ["run_unresolved"],
        },
        {
            "when": "bundle digest mismatch",
            "outcome": "inconclusive",
            "reasons": ["bundle_digest_mismatch"],
        },
        {
            "when": "coverage incomplete or unknown",
            "outcome": "inconclusive",
            "reasons": ["coverage_incomplete", "coverage_unknown"],
        },
        {
            "when": "permission source unreadable",
            "outcome": "inconclusive",
            "reasons": ["permission_source_unreadable"],
        },
        {
            "when": "permission declaration absent and required",
            "outcome": "inconclusive",
            "reasons": ["permission_declaration_absent"],
        },
        {
            "when": "review unresolved or digest mismatch",
            "outcome": "inconclusive",
            "reasons": ["review_unresolved", "review_digest_mismatch"],
        },
        {
            "when": "no-denied-permission: declared ∩ denied nonempty",
            "outcome": "contradicted",
            "reasons": ["denied_permission_present"],
        },
        {
            "when": "no-denied-permission: declared ∩ denied empty",
            "outcome": "satisfied",
            "reasons": [],
        },
        {
            "when": "no-unreviewed-capability: review-required capability lacks minimum approvals",
            "outcome": "contradicted",
            "reasons": ["required_review_missing", "review_rejected"],
        },
        {
            "when": "no-unreviewed-capability: all review-required capabilities approved",
            "outcome": "satisfied",
            "reasons": [],
        },
    ],
    "benchmark": [
        {
            "when": "subject run unresolved",
            "outcome": "inconclusive",
            "reasons": ["run_unresolved"],
            "notes": "consumer returns indeterminate for missing run",
        },
        {
            "when": "run cannot_analyse",
            "outcome": "inconclusive",
            "reasons": ["run_cannot_analyse"],
        },
        {"when": "run out_of_scope", "outcome": "inconclusive", "reasons": ["run_out_of_scope"]},
        {
            "when": "metric absent or undefined",
            "outcome": "inconclusive",
            "reasons": ["metric_unavailable", "metric_undefined"],
        },
        {"when": "metric value null", "outcome": "inconclusive", "reasons": ["metric_null"]},
        {
            "when": "metric unit or direction differs from policy",
            "outcome": "inconclusive",
            "reasons": ["unit_mismatch", "direction_mismatch"],
        },
        {
            "when": "coverage below minimumSampleCount or minimumCoverage",
            "outcome": "inconclusive",
            "reasons": ["coverage_below_minimum", "sample_count_below_minimum"],
        },
        {
            "when": "baseline unavailable/incompatible",
            "outcome": "inconclusive",
            "reasons": [
                "baseline_unavailable",
                "baseline_incompatible",
                "cross_harness_comparison",
            ],
        },
        {"when": "metric_at_least and score >= threshold", "outcome": "satisfied", "reasons": []},
        {"when": "metric_at_least and score < threshold", "outcome": "contradicted", "reasons": []},
        {"when": "metric_at_most and score <= threshold", "outcome": "satisfied", "reasons": []},
        {"when": "metric_at_most and score > threshold", "outcome": "contradicted", "reasons": []},
        {
            "when": "no_regression_beyond higher_is_better and score >= baseline - threshold",
            "outcome": "satisfied",
            "reasons": [],
        },
        {
            "when": "no_regression_beyond higher_is_better and score < baseline - threshold",
            "outcome": "contradicted",
            "reasons": [],
        },
        {
            "when": "no_regression_beyond lower_is_better and score <= baseline + threshold",
            "outcome": "satisfied",
            "reasons": [],
        },
        {
            "when": "no_regression_beyond lower_is_better and score > baseline + threshold",
            "outcome": "contradicted",
            "reasons": [],
        },
    ],
}


SCOPES: dict[str, JsonObject] = {
    "lineage": {
        "runSupersession": [
            "issuer",
            "result type/version",
            "contract",
            "subject roles/types/digests",
            "method id/version/digest",
            "input roles/types/digests",
        ],
        "decisionSupersession": [
            "issuer",
            "contract id/version/digest",
            "claim predicate and complete canonical claim.parameters (mode included)",
            "policy id/version/digest",
            "subjects",
            "relation (assessed mode)",
            "transformationClass",
            "method",
            "calibration digest",
            "sorted candidate/reference_set digests",
        ],
        "decisionConflict": "same as decision supersession plus issuer; same issuer only",
        "excluded": [
            "record id",
            "issuedAt",
            "result.value",
            "decision.outcome",
            "lifecycle",
            "tensor-subset digest",
        ],
    },
    "licence": {
        "runSupersession": [
            "issuer",
            "result type/version",
            "contract",
            "subjects",
            "method",
            "tool id/version/digest",
            "input roles/types/digests",
            "evidence role/digest",
        ],
        "decisionSupersession": [
            "issuer",
            "contract",
            "result type/version",
            "claim predicate/parameters",
            "policy id/version/digest",
            "ordered base/candidate subjects",
        ],
        "decisionConflict": [
            "issuer",
            "contract",
            "claim",
            "policy",
            "ordered base/candidate subjects",
            "method and tool identity",
            "inputs",
            "effective source-evidence digests",
        ],
        "excluded": [
            "record id",
            "issuedAt",
            "result.value",
            "decision.outcome",
            "lifecycle",
            "run id",
        ],
    },
    "cve": {
        "runSupersession": [
            "issuer",
            "result type/version",
            "contract id/digest",
            "sorted subjects",
            "method id/version/digest",
            "sorted inputs",
        ],
        "decisionSupersession": [
            "issuer",
            "contract id/digest",
            "claim predicate/parameters",
            "policy id/version/digest/parameters",
            "sorted subjects",
            "literal cve-decision-supersession",
        ],
        "decisionConflict": [
            "issuer",
            "contract",
            "claim",
            "policy",
            "sorted subjects",
            "scanner id/version/digest",
            "database id/snapshot/digest",
            "reachability methods/evidence",
            "literal cve-decision-conflict",
        ],
        "excluded": ["record id", "run id", "issuedAt", "outcome", "score", "lifecycle"],
    },
    "mcp": {
        "runSupersession": [
            "issuer",
            "contract id/digest",
            "result type/version",
            "subject",
            "observationMode",
            "method",
            "sorted inputs",
        ],
        "decisionSupersession": [
            "issuer",
            "contract id/digest",
            "claim predicate/parameters",
            "policy id/digest",
            "subject",
        ],
        "decisionConflict": [
            "contract id/digest",
            "claim",
            "policy id/digest",
            "subject",
            "rulesetDigest",
        ],
        "excluded": [
            "run id",
            "outcome",
            "timestamps",
            "lifecycle",
            "issuer (conflict only)",
            "method (conflict only)",
        ],
    },
    "skills": {
        "runSupersession": [
            "issuer",
            "contract",
            "result type/version",
            "bundle digest",
            "method",
            "permission source digests",
        ],
        "decisionSupersession": [
            "bundle",
            "predicate",
            "claimParameters",
            "contract",
            "policy",
            "inspection resultType/typeVersion/method/permissionSourceDigests",
            "reviewEvidenceDigests",
        ],
        "decisionConflict": "same as decision supersession plus issuer; same issuer only",
        "excluded": ["record id", "issuedAt", "coverage", "unrelated evidence", "locators"],
    },
    "benchmark": {
        "runSupersession": [
            "scopeType urn:aibom:benchmark:run-supersession-scope:1",
            "issuer",
            "resultType",
            "contract",
            "sorted subjects",
            "binding",
            "sorted inputs",
        ],
        "decisionSupersession": [
            "scopeType urn:aibom:benchmark:decision-supersession-scope:1",
            "issuer",
            "contract",
            "claim",
            "policy",
            "sorted subjects",
            "binding",
        ],
        "decisionConflict": [
            "scopeType urn:aibom:benchmark:decision-conflict-scope:1",
            "decision supersession scope",
            "subjectRun supersession scope",
            "baselineRun supersession scope or null",
        ],
        "excluded": ["record id", "issuedAt", "metric values", "coverage", "outcome", "lifecycle"],
    },
}


REASON_CODES: dict[str, JsonObject] = {
    "lineage": {
        "run": [
            "probe_unavailable",
            "tensor_unavailable",
            "candidate_unavailable",
            "not_assessable",
            "coverage_insufficient",
        ],
        "decision": [
            "aggregation_unregistered",
            "calibration_missing",
            "calibration_out_of_domain",
            "calibration_population_overlap",
            "calibration_unresolvable",
            "candidate_unavailable",
            "claim_parameter_mismatch",
            "composite_unassessable",
            "coverage_insufficient",
            "directness_unverifiable",
            "direction_unverifiable",
            "entailment_block",
            "evidence_unresolved",
            "no_usable_score",
            "not_assessable",
            "omitted_hop",
            "out_of_scope",
            "policy_digest_mismatch",
            "policy_version_mismatch",
            "probe_unavailable",
            "relation_ambiguous",
            "relation_inconsistent",
            "relation_unmapped",
            "run_binding_mismatch",
            "run_unresolved",
            "score_in_abstention_band",
            "score_outcome_inconsistent",
            "tensor_unavailable",
            "unbound",
            "unsupported",
        ],
    },
    "licence": {
        "run": [
            "no_licence_sources",
            "coverage_incomplete",
            "target_unreadable",
            "tool_unavailable",
        ],
        "decision": [
            "candidate_denied",
            "candidate_not_allowed",
            "pair_not_compatible",
            "restrictive_to_permissive",
            "run_not_completed",
            "out_of_scope",
            "coverage_incomplete",
            "no_licence_sources",
            "licence_unobserved",
            "licence_expression_unparsed",
            "licence_source_disagreement",
            "licence_basis_not_accepted",
            "licence_source_kind_not_accepted",
            "derivation_unproven",
            "derivation_mismatch",
            "derivation_not_distinct",
            "policy_parameters_missing",
            "compatibility_policy_missing",
            "licence_class_unclassified",
        ],
    },
    "cve": {
        "run": [
            "target_unreadable",
            "inventory_unavailable",
            "inventory_unbound",
            "scanner_db_unavailable",
            "scanner_db_unbound",
            "scanner_identity_unknown",
            "scanner_error",
            "scan_timeout",
            "unsupported_ecosystem",
            "not_software_artifact",
            "parser_limit",
            "reachability_not_evaluated",
            "partial_coverage",
            "coverage_unknown",
        ],
        "decision": [
            "run_cannot_analyse",
            "subject_out_of_scope",
            "scanner_db_stale",
            "coverage_incomplete",
            "coverage_unknown",
            "severity_unknown",
            "reachability_unknown",
            "reachability_evidence_missing",
            "finding_unbound",
            "policy_violations_present",
            "no_policy_violations",
            "accepted_risk_present",
            "ignored_by_policy",
        ],
    },
    "mcp": {
        "run": [
            "endpoint_unreachable",
            "transport_error",
            "authentication_required",
            "handshake_failed",
            "protocol_version_unsupported",
            "tools_capability_absent",
            "not_mcp_server",
            "enumeration_failed",
            "enumeration_incomplete",
            "duplicate_tool_name",
            "descriptor_invalid",
            "descriptor_too_large",
            "descriptor_unavailable",
            "ruleset_unavailable",
            "ruleset_invalid",
            "rule_evaluation_error",
            "external_dependencies_unresolved",
            "unsupported_file_type",
            "transcript_unavailable",
            "timeout",
            "method_error",
            "empty_inventory",
            "not_assessed",
        ],
        "decision": [
            "run_not_completed",
            "not_assessed",
            "ruleset_mismatch",
            "run_withdrawn",
            "stale_observation",
            "freshness_requirement_missing",
            "protocol_version_not_allowed",
            "allowed_rule_unknown",
            "unrestricted_tool_present",
            "finding_at_or_above_fail_on",
            "tool_not_allowed",
            "inventory_incomplete",
            "coverage_insufficient",
            "empty_tool_inventory",
            "no_tools_in_scope",
            "all_tools_restricted",
            "no_findings_at_or_above_fail_on",
            "all_tools_allowed",
        ],
    },
    "skills": {
        "run": [
            "bundle_unavailable",
            "bundle_digest_mismatch",
            "bundle_malformed",
            "unsupported_bundle_format",
            "not_a_skill_bundle",
            "non_regular_file",
            "size_limit_exceeded",
            "file_limit_exceeded",
            "internal_error",
            "permission_source_unreadable",
            "permission_source_unbound",
            "permission_declaration_absent",
            "entry_point_unresolved",
            "coverage_incomplete",
            "coverage_unknown",
        ],
        "decision": [
            "run_unresolved",
            "run_not_current",
            "run_withdrawn",
            "run_type_unsupported",
            "run_contract_mismatch",
            "subject_mismatch",
            "multiple_runs_unsupported",
            "contract_unsupported",
            "schema_unresolved",
            "policy_invalid",
            "policy_unsupported",
            "extension_unsupported",
            "evidence_unresolved",
            "evidence_ambiguous",
            "evidence_withdrawn",
            "external_report_unresolved",
            "review_unresolved",
            "review_digest_mismatch",
            "review_scope_mismatch",
            "required_review_missing",
            "review_rejected",
            "denied_permission_present",
            "decision_conflict",
            "decision_expired",
            "decision_superseded",
            "decision_withdrawn",
        ],
    },
    "benchmark": {
        "run": [
            "target_unavailable",
            "harness_error",
            "dataset_unavailable",
            "method_error",
            "metric_undefined",
            "metric_unavailable",
            "metric_null",
            "partial_coverage",
            "sample_count_below_minimum",
            "parser_limit",
        ],
        "decision": [
            "run_unresolved",
            "run_cannot_analyse",
            "run_out_of_scope",
            "metric_undefined",
            "metric_unavailable",
            "metric_null",
            "unit_mismatch",
            "direction_mismatch",
            "coverage_below_minimum",
            "sample_count_below_minimum",
            "baseline_unavailable",
            "baseline_incompatible",
            "cross_harness_comparison",
            "outcome_mismatch",
        ],
    },
}


# Crosswalk entry tuple: [scheme, term, qualifier|null, mode, depth, direction,
# blocked|null, equivalence]. The mode column replaces the former claimClass
# column. Identity claims keep the reserved urn:aibom:identity:1 declaration and
# never appear here (ADR-0006 decision 3).
CROSSWALK_ENTRIES = [
    [
        "c2pa@2.5",
        "componentOf",
        None,
        "composition",
        "direct",
        "directed",
        "composite_unassessable",
        "unmatched",
    ],
    ["c2pa@2.5", "parentOf", None, "descent", "direct", "directed", None, "wider"],
    ["hf-card@1", "base_model", None, "descent", "unknown", "directed", None, "inexact"],
    ["hf-card@1", "base_model", "adapter", "descent", "direct", "directed", None, "wider"],
    ["hf-card@1", "base_model", "finetune", "descent", "direct", "directed", None, "wider"],
    [
        "hf-card@1",
        "base_model",
        "merge",
        "composition",
        "unknown",
        "directed",
        "composite_unassessable",
        "unmatched",
    ],
    ["hf-card@1", "base_model", "quantized", "recipe", "direct", "directed", None, "equivalent"],
    [
        "spdx@3.0.1",
        "ancestorOf",
        None,
        "descent",
        "any",
        "directed",
        "direction_unverifiable",
        "unmatched",
    ],
    ["spdx@3.0.1", "descendantOf", None, "descent", "any", "directed", None, "equivalent"],
    ["spdx@3.1-dev", "finetunedOn", None, "descent", "direct", "directed", None, "wider"],
    [
        "urn:aibom:transform:1",
        "continued_pretraining",
        None,
        "descent",
        "any",
        "directed",
        None,
        "equivalent",
    ],
    [
        "urn:aibom:transform:1",
        "homology",
        None,
        "correspondence",
        "unknown",
        "symmetric",
        None,
        "equivalent",
    ],
]

# relationClaims maps each mode to the predicates that may assess it, sorted
# [[mode, [predicate, ...]]] with each inner list sorted byte-wise. identity
# names the identity mode but has no crosswalk entries above.
RELATION_CLAIMS = [
    ["composition", ["urn:aibom:lineage:predicate:descends-from:1"]],
    ["correspondence", ["urn:aibom:lineage:predicate:descends-from:1"]],
    ["descent", ["urn:aibom:lineage:predicate:descends-from:1"]],
    ["identity", ["urn:aibom:lineage:predicate:identical-content:1"]],
    [
        "recipe",
        [
            "urn:aibom:lineage:predicate:descends-from:1",
            "urn:aibom:lineage:predicate:quantized-from:1",
        ],
    ],
]


def _policy_document(
    policy_id: str,
    version: str,
    parameters: JsonObject,
    *,
    filename: str,
    extra: JsonObject | None = None,
) -> JsonObject:
    document: JsonObject = {
        "id": policy_id,
        "uri": f"https://example.org/aibom/policies/{filename}",
        "version": version,
        "parameters": parameters,
    }
    if extra:
        document.update(extra)
    return document


def build_policy_documents() -> dict[str, JsonObject]:
    """Return policy filename -> document for all six domains."""
    return {
        "crosswalk-2026-12-15.1.json": {
            "id": "urn:aibom:policy:crosswalk",
            "uri": "https://example.org/aibom/policies/crosswalk-2026-12-15.1.json",
            "version": "2026-12-15.1",
            "entries": CROSSWALK_ENTRIES,
            "relationClaims": RELATION_CLAIMS,
        },
        "identity-policy-1.0.json": {
            "id": "urn:aibom:policy:exact-identity",
            "version": "1.0",
            "parameters": {"procedure": "urn:aibom:procedure:exact-identity:1"},
        },
        "licence-policy-1.0.json": _policy_document(
            "urn:example:policy:licence-gate:1",
            "1.0",
            {
                "permissive": ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"],
                "restrictive": [
                    "CC-BY-NC-4.0",
                    "CC-BY-NC-SA-4.0",
                    "CC-BY-SA-4.0",
                    "GPL-3.0-only",
                    "AGPL-3.0-only",
                ],
                "allowed": ["Apache-2.0", "MIT"],
                "denied": ["GPL-3.0-only", "AGPL-3.0-only"],
                "compatiblePairs": [],
            },
            filename="licence-policy-1.0.json",
        ),
        "cve-policy-1.0.json": _policy_document(
            "urn:example:policy:cve-gate:1",
            "1.0",
            {
                "severityThreshold": "high",
                "reachableOnly": True,
                "coverageUnit": "components",
                "allowedIds": [],
                "ignoredIds": [],
                "supplierVex": {"mode": "ignore"},
                "maxDatabaseAgeSeconds": 604800,
            },
            filename="cve-policy-1.0.json",
        ),
        "mcp-ruleset-2026-12-01.json": {
            "id": "urn:example:ruleset:mcp-baseline",
            "version": "2026-12-01",
            "rules": [
                {"id": "mcp-tool-001", "effect": "restrict", "severity": "low"},
                {"id": "mcp-tool-002", "effect": "restrict", "severity": "high"},
            ],
        },
        "licence-consistent-policy-1.0.json": _policy_document(
            "urn:example:policy:licence-consistent:1",
            "1.0",
            {
                "permissive": [],
                "restrictive": [],
                "allowed": ["Apache-2.0"],
                "denied": [],
                "compatiblePairs": [{"base": "CC-BY-NC-4.0", "candidate": "Apache-2.0"}],
            },
            filename="licence-consistent-policy-1.0.json",
        ),
        "cve-policy-critical-1.0.json": _policy_document(
            "urn:example:policy:cve-critical-gate:1",
            "1.0",
            {
                "severityThreshold": "critical",
                "reachableOnly": False,
                "coverageUnit": "components",
                "allowedIds": [],
                "ignoredIds": [],
                "supplierVex": {"mode": "ignore"},
                "maxDatabaseAgeSeconds": 604800,
            },
            filename="cve-policy-critical-1.0.json",
        ),
        "mcp-policy-1.0.json": _policy_document(
            "urn:aibom:policy:mcp-review:1",
            "1.0",
            {
                "ruleset": {
                    "id": "urn:example:ruleset:mcp-baseline",
                    "version": "2026-12-01",
                    "digest": {},
                },
                "failOn": "high",
                "allowedTools": [],
                "allowedRules": [],
                "minAssessedCoverage": "1",
                "maxObservationAgeSeconds": 86400,
                "requireCurrentRun": True,
                "allowPartialInventory": False,
                "requireNonEmptyInventory": False,
                "requireExternalReport": False,
                "allowedProtocolVersions": ["2025-06-18"],
            },
            filename="mcp-policy-1.0.json",
        ),
        "skills-policy-1.0.json": _policy_document(
            "urn:example:policy:skills:1",
            "1.0",
            {
                "allowed": ["filesystem.read"],
                "denied": ["shell.exec"],
                "requiredReview": {
                    "capabilities": ["network.egress"],
                    "allNotAllowed": True,
                    "minimumApprovals": 1,
                    "acceptedReviewers": ["urn:example:security-review"],
                    "notBefore": "2026-01-01T00:00:00Z",
                },
                "minimumCoverage": "complete",
                "requireDeclaredPermissions": True,
            },
            filename="skills-policy-1.0.json",
        ),
        "benchmark-policy-1.0.json": _policy_document(
            "urn:example:policy:mmlu-accuracy-floor",
            "1.0",
            {
                "threshold": "0.70",
                "direction": "higher_is_better",
                "unit": "fraction",
                "minimumCoverage": "0.995",
                "minimumSampleCount": 10000,
            },
            filename="benchmark-policy-1.0.json",
        ),
    }


def policy_bytes(document: JsonObject) -> bytes:
    """Policies are stored as canonical JSON so URI bytes and JCS digest agree."""
    from pbench.records.canonical import canonical_bytes

    return canonical_bytes(document)


def build_policies() -> dict[str, tuple[bytes, dict[str, str]]]:
    """Return filename -> (exact bytes, core Digest) for policy artifacts."""
    documents = build_policy_documents()
    # The MCP policy pins the ruleset digest, so build the ruleset first.
    ruleset_bytes = policy_bytes(documents["mcp-ruleset-2026-12-01.json"])
    documents["mcp-policy-1.0.json"]["parameters"]["ruleset"]["digest"] = sha256_digest(
        ruleset_bytes
    )
    result: dict[str, tuple[bytes, dict[str, str]]] = {}
    for filename, document in documents.items():
        data = policy_bytes(document)
        result[filename] = (data, sha256_digest(data))
    return result


def policy_index(policies: dict[str, tuple[bytes, dict[str, str]]]) -> JsonObject:
    documents = build_policy_documents()
    return {
        "format": "urn:aibom:policy-index:1",
        "version": "1.0",
        "policies": [
            {
                "id": documents[filename]["id"],
                "version": documents[filename]["version"],
                "uri": documents[filename].get("uri"),
                "file": f"policies/{filename}",
                "digest": digest,
            }
            for filename, (_, digest) in policies.items()
        ],
    }

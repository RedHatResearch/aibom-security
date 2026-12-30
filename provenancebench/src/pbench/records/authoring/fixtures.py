"""Deterministic valid and invalid fixture authoring for all six contracts.

Every record id, schema digest, contract digest, policy digest, observation
reference, and evidence digest is computed from the generated artifacts. The
five lineage cases make the outcome/gate distinction explicit: satisfied/pass,
contradicted/fail, cannot_analyse/inconclusive/hold, in-band inconclusive/hold,
and the identity mode's satisfied/pass. The OMS-root run binds the real
OpenSSF Model Signing fixture model as rep:manifest and rep:oms-root subjects
and asserts no verdict.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pbench.records.canonical import canonical_bytes, seal_record, sha256_digest
from pbench.records.model import (
    DECISION_RESULT_TYPES,
    DECISION_SCHEMA_IDS,
    DOMAIN_NAMES,
    RECORD_MEDIA_TYPE,
    RUN_RESULT_TYPES,
    RUN_SCHEMA_IDS,
    ContractArtifact,
)

JsonObject = dict[str, Any]

ISSUER = "https://example.org/verifier"
POLICY_ISSUER = "https://example.org/policy-service"
RUN_ISSUED_AT = "2026-12-20T09:00:00Z"
DECISION_ISSUED_AT = "2026-12-20T10:00:00Z"
EXPIRES_AT = "2027-12-20T10:00:00Z"

# Real OpenSSF Model Signing fixture sources, digested at authoring time.
# Fall back to the working tree when the package is installed outside the repo.
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
OMS_SOURCES_DIR = PACKAGE_ROOT / "records" / "sources" / "oms"
if not OMS_SOURCES_DIR.is_dir():
    OMS_SOURCES_DIR = Path.cwd() / "provenancebench" / "records" / "sources" / "oms"

# A calibration reference's role fixes its run-input representation type.
CALIBRATION_INPUT_TYPES = {
    "null": "urn:aibom:rep:null-distribution",
    "fit": "urn:aibom:rep:calibration-fit",
    "calibration_domain": "urn:aibom:rep:calibration-domain",
}

_ARTIFACTS: dict[str, bytes] = {}
_ARTIFACT_LABELS: dict[str, str] = {}


@dataclass(frozen=True, slots=True)
class FixtureSet:
    valid: dict[str, JsonObject]
    invalid: dict[str, JsonObject]
    raw_invalid: dict[str, bytes]
    index: JsonObject
    artifacts: dict[str, bytes]
    artifact_index: JsonObject


def reset_artifact_store() -> None:
    """Reset the deterministic fixture artifact store before a build."""
    _ARTIFACTS.clear()
    _ARTIFACT_LABELS.clear()


def register_artifact_bytes(data: bytes, *, label: str | None = None) -> dict[str, str]:
    """Register exact artifact bytes and return their core Digest."""
    digest = sha256_digest(data)
    _ARTIFACTS[digest["value"]] = bytes(data)
    if label is not None:
        _ARTIFACT_LABELS[label] = digest["value"]
    return digest


def canonical_artifact(value: Any, *, label: str | None = None) -> dict[str, str]:
    """Register RFC 8785 bytes for a JSON value and return their digest."""
    return register_artifact_bytes(canonical_bytes(value), label=label)


def fixture_digest(label: str) -> dict[str, str]:
    """Register deterministic fixture bytes for a stable label."""
    return register_artifact_bytes(f"pbench-records:fixture:{label}".encode(), label=label)


def artifact_bytes(identifier: str) -> bytes:
    """Return artifact bytes by label or by ``sha256:<hex>`` digest."""
    hex_value = identifier
    if identifier.startswith("sha256:"):
        hex_value = identifier.split(":", 1)[1]
    elif identifier in _ARTIFACT_LABELS:
        hex_value = _ARTIFACT_LABELS[identifier]
    try:
        return _ARTIFACTS[hex_value]
    except KeyError as exc:
        raise KeyError(f"unknown fixture artifact: {identifier}") from exc


def artifact_store() -> dict[str, bytes]:
    """Return a copy of the generated artifact store (hex digest -> bytes)."""
    return dict(_ARTIFACTS)


def artifact_index() -> JsonObject:
    """Return the digest index for the generated artifact store."""
    return {
        "format": "urn:aibom:fixture-artifact-index:1",
        "version": "1.0",
        "artifacts": [
            {
                "digest": {"alg": "sha256", "value": hex_value},
                "file": f"artifacts/sha256/{hex_value}",
                "bytes": len(_ARTIFACTS[hex_value]),
            }
            for hex_value in sorted(_ARTIFACTS)
        ],
    }


def _subject(
    role: str,
    representation: str,
    digest: dict[str, str],
    *,
    locator: str | None = None,
    media_type: str | None = None,
) -> JsonObject:
    result: JsonObject = {
        "role": role,
        "type": representation,
        "digest": digest,
    }
    if locator is not None:
        result["locator"] = locator
    if media_type is not None:
        result["mediaType"] = media_type
    return result


def _resource(
    role: str,
    representation: str,
    digest: dict[str, str],
    *,
    uri: str | None = None,
    media_type: str | None = None,
) -> JsonObject:
    result: JsonObject = {"role": role, "type": representation, "digest": digest}
    if uri is not None:
        result["uri"] = uri
    if media_type is not None:
        result["mediaType"] = media_type
    return result


def _evidence(
    role: str,
    uri: str,
    digest: dict[str, str],
    media_type: str,
    *,
    record_id: str | None = None,
) -> JsonObject:
    result: JsonObject = {
        "role": role,
        "uri": uri,
        "digest": digest,
        "mediaType": media_type,
    }
    if record_id is not None:
        result["recordId"] = record_id
    return result


def _method(method_id: str, version: str, digest: dict[str, str]) -> JsonObject:
    return {"id": method_id, "version": version, "digest": digest}


def _coverage(examined: int, total: int | None, unit: str) -> JsonObject:
    return {"examined": examined, "total": total, "unit": unit}


def _schema_ref(domain: str, kind: str, schema_digests: dict[str, dict[str, str]]) -> JsonObject:
    from pbench.records.authoring.contracts import SCHEMA_FILENAMES

    uri = RUN_SCHEMA_IDS[domain] if kind == "run" else DECISION_SCHEMA_IDS[domain]
    return {
        "uri": uri,
        "version": "1.0",
        "digest": schema_digests[SCHEMA_FILENAMES[(domain, kind)]],
    }


def _policy_ref(
    filename: str,
    policies: dict[str, tuple[bytes, dict[str, str]]],
    *,
    parameters: JsonObject | None = None,
    media_type: str | None = None,
) -> JsonObject:
    data, digest = policies[filename]
    document = json.loads(data)
    effective = parameters if parameters is not None else document["parameters"]
    ref: JsonObject = {
        "id": document["id"],
        "uri": document["uri"],
        "version": document["version"],
        "digest": digest,
    }
    if media_type is not None:
        ref["mediaType"] = media_type
    ref["parameters"] = copy.deepcopy(effective)
    return ref


def _identity_policy_ref() -> JsonObject:
    """Build the record-level, self-contained identity-mode policy reference.

    The identity policy carries no ``uri``: under the core self-contained
    rule its digest covers the RFC 8785 canonical bytes of exactly
    ``{id, version, parameters}``. The same document is generated into
    ``policies/``; the canonical bytes are registered here so the digest
    resolves offline.
    """
    document: JsonObject = {
        "id": "urn:aibom:policy:exact-identity",
        "version": "1.0",
        "parameters": {"procedure": "urn:aibom:procedure:exact-identity:1"},
    }
    digest = register_artifact_bytes(canonical_bytes(document), label="identity-policy")
    return {
        "id": document["id"],
        "version": document["version"],
        "digest": digest,
        "parameters": copy.deepcopy(document["parameters"]),
    }


def _base_record(
    kind: str,
    subjects: list[JsonObject],
    *,
    issuer: str,
    issued_at: str,
    contract: ContractArtifact | None = None,
    expires_at: str | None = None,
) -> JsonObject:
    record: JsonObject = {
        "envelope": "urn:aibom:assessment-record:1",
        "envelopeVersion": "1.0",
        "kind": kind,
        "issuer": issuer,
        "issuedAt": issued_at,
        "lifecycle": {"state": "active"},
        "subjects": subjects,
    }
    if expires_at is not None:
        record["lifecycle"]["expiresAt"] = expires_at
    if contract is not None:
        record["contract"] = contract.ref().to_dict()
    return record


def _result(
    domain: str,
    kind: str,
    value: JsonObject,
    schema_digests: dict[str, dict[str, str]],
) -> JsonObject:
    result_type = RUN_RESULT_TYPES[domain] if kind == "run" else DECISION_RESULT_TYPES[domain]
    return {
        "type": result_type,
        "typeVersion": "1.0",
        "schema": _schema_ref(domain, kind, schema_digests),
        "value": value,
    }


def _record_ref(run: JsonObject) -> JsonObject:
    return {
        "id": run["id"],
        "uri": f"urn:aibom:record:{run['id']}",
        "mediaType": RECORD_MEDIA_TYPE,
    }


def _seal(record: JsonObject) -> JsonObject:
    return seal_record(record)


def _calibration_ref(
    role: str,
    uri: str,
    digest: dict[str, str],
    media_type: str = "application/json",
) -> JsonObject:
    """Build the closed CalibrationRef profile of the envelope EvidenceRef."""
    return {"role": role, "uri": uri, "digest": digest, "mediaType": media_type}


def _calibration(
    status: str,
    *,
    null: JsonObject | None = None,
    fit: JsonObject | None = None,
    domain: JsonObject | None = None,
) -> JsonObject:
    body: JsonObject = {
        "status": status,
        "nullDistribution": null,
        "fit": fit,
        "domain": domain,
    }
    body["digest"] = canonical_artifact(body, label="calibration")
    return body


def _missing_calibration() -> JsonObject:
    """The closed missing-calibration readback.

    Carried by a completed identity-mode run, whose equality test is not
    calibrated against a null, and by every decision that cites a failure
    run, which carries no calibration of its own.
    """
    return {
        "status": "missing",
        "nullDistribution": None,
        "fit": None,
        "domain": None,
        "digest": None,
    }


def _lineage_case(
    case: str,
    *,
    score: str | None,
    outcome: str,
    run_status: str,
    calibration_status: str,
    coverage: JsonObject,
    run_reasons: list[str],
    decision_reasons: list[str],
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
    declared_term: str = "descendantOf",
) -> tuple[JsonObject, JsonObject]:
    # declared_term overrides the source term only for the residual-routing
    # case (a copying term with no crosswalk row, lineage.md section 2.4).
    if case == "case-5":
        return _lineage_identity_case(
            case,
            contracts=contracts,
            schema_digests=schema_digests,
        )
    manifest = fixture_digest(f"lineage-{case}-manifest")
    tensor = fixture_digest(f"lineage-{case}-tensor")
    candidate_manifest = fixture_digest(f"lineage-{case}-candidate-manifest")
    candidate_tensor = fixture_digest(f"lineage-{case}-candidate-tensor")
    null_ref = _calibration_ref(
        "null",
        f"https://example.org/evidence/null-{case}.json",
        fixture_digest(f"lineage-{case}-null"),
    )
    fit_ref = _calibration_ref(
        "fit",
        f"https://example.org/evidence/fit-{case}.json",
        fixture_digest(f"lineage-{case}-fit"),
    )
    domain_ref = _calibration_ref(
        "calibration_domain",
        f"https://example.org/evidence/domain-{case}.json",
        fixture_digest(f"lineage-{case}-domain"),
        "application/vnd.aibom.calibration-domain+json",
    )
    failure_run = run_status in ("cannot_analyse", "out_of_scope")
    reference_set_digest = fixture_digest(f"lineage-{case}-refs")
    calibration = (
        _missing_calibration()
        if failure_run
        else _calibration(
            calibration_status,
            null=null_ref if calibration_status == "valid" else None,
            fit=fit_ref if calibration_status == "valid" else None,
            domain=domain_ref if calibration_status == "valid" else None,
        )
    )
    subjects = [
        _subject("tested", "rep:manifest", manifest),
        _subject("tested", "urn:aibom:rep:tensor-subset", tensor),
    ]
    inputs = [
        _resource("candidate", "rep:manifest", candidate_manifest),
        _resource("candidate", "urn:aibom:rep:tensor-subset", candidate_tensor),
        _resource("reference_set", "urn:aibom:rep:catalogue-rows", reference_set_digest),
    ]
    if not failure_run and calibration_status == "valid":
        inputs.extend(
            _resource(
                ref["role"],
                CALIBRATION_INPUT_TYPES[ref["role"]],
                ref["digest"],
                uri=ref["uri"],
                media_type=ref["mediaType"],
            )
            for ref in (null_ref, fit_ref, domain_ref)
        )
    run = _base_record(
        "run",
        subjects,
        issuer=ISSUER,
        issued_at=RUN_ISSUED_AT,
        contract=contracts["lineage"],
    )
    run_value: JsonObject = {
        "relation": "descent",
        "transformationClass": "training_descent",
        "referenceSet": {
            "type": "urn:aibom:rep:catalogue-rows",
            "digest": reference_set_digest,
        },
        "statistic": {"value": score, "unit": "log10_lr"},
    }
    if failure_run:
        run_value["failure"] = {
            "status": run_status,
            "attemptedRole": "candidate",
            "attemptedType": "rep:manifest",
            "reason": run_reasons[0] if run_reasons else "probe_unavailable",
        }
    else:
        run_value["calibration"] = calibration
    run["result"] = _result("lineage", "run", run_value, schema_digests)
    run_member: JsonObject = {
        "status": run_status,
        "method": _method(
            "urn:aibom:method:compare", "2.0", fixture_digest(f"lineage-{case}-method")
        ),
        "inputs": inputs,
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:30Z",
        "coverage": coverage,
    }
    if run_reasons:
        run_member["reasons"] = run_reasons
    run["run"] = run_member
    run = _seal(run)

    policy_parameters = {
        "procedure": "urn:aibom:procedure:calibrated-threshold:1",
        "acceptAt": "2",
        "rejectAt": "-2",
        "unit": "log10_lr",
    }
    policy = _policy_ref(
        "crosswalk-2026-12-15.1.json",
        policies,
        parameters=policy_parameters,
        media_type="application/json",
    )
    evidence = []
    if not failure_run and calibration_status == "valid":
        evidence = [
            _evidence(
                ref["role"],
                ref["uri"],
                ref["digest"],
                ref["mediaType"],
            )
            for ref in (null_ref, fit_ref, domain_ref)
        ]
    decision = _base_record(
        "decision",
        subjects,
        issuer=ISSUER,
        issued_at=DECISION_ISSUED_AT,
        contract=contracts["lineage"],
        expires_at=EXPIRES_AT,
    )
    decision["result"] = _result(
        "lineage",
        "decision",
        {
            "relation": "descent",
            "transformationClass": "training_descent",
            "referenceSet": {
                "type": "urn:aibom:rep:catalogue-rows",
                "digest": reference_set_digest,
            },
            "score": {"value": score, "unit": "log10_lr"},
            "calibration": calibration,
        },
        schema_digests,
    )
    decision["claim"] = {
        "id": "claim-2026-12-20-descent",
        "predicate": "urn:aibom:lineage:predicate:descends-from:1",
        "asserter": "https://example.org/publisher",
        "source": _evidence(
            "claim-source",
            "https://example.org/models/candidate/README.md",
            fixture_digest(f"lineage-{case}-claim-source"),
            "text/markdown",
        ),
        "parameters": {
            "mode": "descent",
            "predicateLabel": declared_term,
            "declared_relation": {"scheme": "spdx@3.0.1", "term": declared_term},
            "declared_depth": "any",
            "declared_origin": "explicit",
            "declared_completeness": "complete",
            "candidate": {"type": "rep:manifest", "digest": candidate_manifest},
            "candidateTensor": {
                "type": "urn:aibom:rep:tensor-subset",
                "digest": candidate_tensor,
            },
            "referenceSet": {
                "type": "urn:aibom:rep:catalogue-rows",
                "digest": reference_set_digest,
            },
            "evaluationContexts": [],
        },
    }
    decision["observations"] = [_record_ref(run)]
    decision["policy"] = policy
    decision_member: JsonObject = {"outcome": outcome, "coverage": coverage}
    if decision_reasons:
        decision_member["reasons"] = decision_reasons
    decision["decision"] = decision_member
    if outcome == "satisfied":
        # The descent mode requires a transformation witness for satisfied.
        evidence.append(
            _evidence(
                "transformation_witness",
                "https://example.org/evidence/witness.json",
                fixture_digest(f"lineage-{case}-witness"),
                "application/vnd.aibom.transformation-witness+json",
            )
        )
    if evidence:
        decision["evidence"] = evidence
    decision = _seal(decision)
    return run, decision


def _lineage_identity_case(
    case: str,
    *,
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
) -> tuple[JsonObject, JsonObject]:
    """The identity mode: satisfied on canonical tensor equality.

    The identity mode is never sent to the crosswalk: it uses the reserved
    identity declaration, the canonical_tensor_match statistic, the
    self-contained identity policy, and a missing calibration, because
    equality is not calibrated against a null.
    """
    manifest = fixture_digest(f"lineage-{case}-manifest")
    tensor = fixture_digest(f"lineage-{case}-tensor")
    candidate_manifest = fixture_digest(f"lineage-{case}-candidate-manifest")
    candidate_tensor = fixture_digest(f"lineage-{case}-candidate-tensor")
    calibration = _missing_calibration()
    subjects = [
        _subject("tested", "rep:manifest", manifest),
        _subject("tested", "urn:aibom:rep:tensor-subset", tensor),
    ]
    inputs = [
        _resource("candidate", "rep:manifest", candidate_manifest),
        _resource("candidate", "urn:aibom:rep:tensor-subset", candidate_tensor),
    ]
    coverage = _coverage(224, 224, "tensors")
    run = _base_record(
        "run",
        subjects,
        issuer=ISSUER,
        issued_at=RUN_ISSUED_AT,
        contract=contracts["lineage"],
    )
    run["result"] = _result(
        "lineage",
        "run",
        {
            "relation": "identity",
            "transformationClass": "identity",
            "statistic": {"value": "1", "unit": "canonical_tensor_match"},
            "calibration": calibration,
        },
        schema_digests,
    )
    run["run"] = {
        "status": "completed",
        "method": _method(
            "urn:aibom:method:compare", "2.0", fixture_digest(f"lineage-{case}-method")
        ),
        "inputs": inputs,
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:30Z",
        "coverage": coverage,
    }
    run = _seal(run)

    claim_source = _evidence(
        "claim-source",
        "https://example.org/models/candidate/README.md",
        fixture_digest(f"lineage-{case}-claim-source"),
        "text/markdown",
    )
    decision = _base_record(
        "decision",
        subjects,
        issuer=ISSUER,
        issued_at=DECISION_ISSUED_AT,
        contract=contracts["lineage"],
        expires_at=EXPIRES_AT,
    )
    decision["result"] = _result(
        "lineage",
        "decision",
        {
            "relation": "identity",
            "transformationClass": "identity",
            "score": {"value": "1", "unit": "canonical_tensor_match"},
            "calibration": calibration,
        },
        schema_digests,
    )
    decision["claim"] = {
        "id": "claim-2026-12-20-identity",
        "predicate": "urn:aibom:lineage:predicate:identical-content:1",
        "asserter": "https://example.org/publisher",
        "source": claim_source,
        "parameters": {
            "mode": "identity",
            "predicateLabel": "checksum",
            "declared_relation": {
                "scheme": "urn:aibom:identity:1",
                "term": "canonical_tensor_equality",
            },
            "declared_depth": "any",
            "declared_origin": "explicit",
            "declared_completeness": "complete",
            "candidate": {"type": "rep:manifest", "digest": candidate_manifest},
            "candidateTensor": {
                "type": "urn:aibom:rep:tensor-subset",
                "digest": candidate_tensor,
            },
        },
    }
    decision["observations"] = [_record_ref(run)]
    decision["policy"] = _identity_policy_ref()
    decision["decision"] = {"outcome": "satisfied", "coverage": coverage}
    decision["evidence"] = [claim_source]
    decision = _seal(decision)
    return run, decision


def _oms_root_run(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
) -> JsonObject:
    """A lineage run bound to the real OpenSSF Model Signing fixture model.

    The subject file set is digested at authoring time under both core
    constructions: ``rep:manifest`` (SHA-256 over the RFC 8785 canonical JSON
    of the path-sorted per-file digests) and ``rep:oms-root`` (SHA-256 over
    the concatenated raw file digests in name-sorted order). The Sigstore
    bundle is carried as evidence. The run records a failed candidate probe;
    it asserts no verdict and is cited by no decision.
    """
    model_dir = OMS_SOURCES_DIR / "model"
    bundle_path = OMS_SOURCES_DIR / "bundle" / "model.sig"
    files = [
        ("config.json", model_dir / "config.json"),
        ("weights.bin", model_dir / "weights.bin"),
    ]
    entries = [
        {"path": path, "sha256": sha256_digest(data.read_bytes())["value"]}
        for path, data in sorted(files, key=lambda item: item[0].encode("utf-8"))
    ]
    manifest_bytes = canonical_bytes(entries)
    manifest_digest = register_artifact_bytes(manifest_bytes, label="oms-manifest")
    root_digest = register_artifact_bytes(
        b"".join(bytes.fromhex(entry["sha256"]) for entry in entries), label="oms-root-preimage"
    )
    bundle_bytes = bundle_path.read_bytes()
    bundle_digest = register_artifact_bytes(bundle_bytes, label="oms-bundle")
    subjects = [
        _subject("tested", "rep:manifest", manifest_digest),
        _subject("tested", "rep:oms-root", root_digest),
    ]
    reference_set_digest = fixture_digest("oms-reference-set")
    run = _base_record(
        "run",
        subjects,
        issuer=ISSUER,
        issued_at=RUN_ISSUED_AT,
        contract=contracts["lineage"],
    )
    run["result"] = _result(
        "lineage",
        "run",
        {
            "relation": "descent",
            "transformationClass": "training_descent",
            "referenceSet": {
                "type": "urn:aibom:rep:catalogue-rows",
                "digest": reference_set_digest,
            },
            "statistic": {"value": None, "unit": "log10_lr"},
            "failure": {
                "status": "cannot_analyse",
                "attemptedRole": "candidate",
                "attemptedType": "rep:manifest",
                "reason": "candidate_unavailable",
            },
        },
        schema_digests,
    )
    run["run"] = {
        "status": "cannot_analyse",
        "method": _method("urn:aibom:method:compare", "2.0", fixture_digest("oms-run-method")),
        "reasons": ["candidate_unavailable"],
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:30Z",
    }
    run["evidence"] = [
        _evidence(
            "oms_bundle",
            f"urn:aibom:blob:sha256:{bundle_digest['value']}",
            bundle_digest,
            "application/vnd.dev.sigstore.bundle.v0.3+json",
        )
    ]
    return _seal(run)


def _licence_records(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> tuple[JsonObject, JsonObject]:
    base_digest = fixture_digest("licence-base")
    candidate_digest = fixture_digest("licence-candidate")
    subjects = [
        _subject("base", "rep:manifest", base_digest),
        _subject("candidate", "rep:manifest", candidate_digest),
    ]
    inputs = [
        _resource("base", "rep:manifest", base_digest),
        _resource("candidate", "rep:manifest", candidate_digest),
    ]
    base_source_digest = fixture_digest("licence-base-source")
    candidate_source_digest = fixture_digest("licence-candidate-source")
    observations = [
        {
            "subjectRole": "base",
            "status": "observed",
            "expression": "CC-BY-NC-4.0",
            "basis": "declared",
            "rawExpression": "CC-BY-NC-4.0",
            "source": {
                "kind": "hub-metadata",
                "uri": "https://example.org/api/models/base",
                "digest": base_source_digest,
                "mediaType": "application/json",
                "location": "JSON Pointer /cardData/license",
                "evidenceRole": "base-licence-source",
            },
        },
        {
            "subjectRole": "candidate",
            "status": "observed",
            "expression": "Apache-2.0",
            "basis": "declared",
            "rawExpression": "Apache-2.0",
            "source": {
                "kind": "hub-metadata",
                "uri": "https://example.org/api/models/candidate",
                "digest": candidate_source_digest,
                "mediaType": "application/json",
                "location": "JSON Pointer /cardData/license",
                "evidenceRole": "candidate-licence-source",
            },
        },
    ]
    coverage = _coverage(2, 2, "sources")
    tool = _method("urn:example:tool:hub-licence-reader", "1.0", fixture_digest("licence-tool"))
    run = _base_record(
        "run", subjects, issuer=ISSUER, issued_at=RUN_ISSUED_AT, contract=contracts["licence"]
    )
    run["result"] = _result(
        "licence",
        "run",
        {
            "tool": tool,
            "subjects": subjects,
            "inputs": inputs,
            "observations": observations,
            "coverage": coverage,
        },
        schema_digests,
    )
    run["run"] = {
        "status": "completed",
        "method": tool,
        "inputs": inputs,
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:10Z",
        "coverage": coverage,
    }
    run["evidence"] = [
        _evidence(
            "base-licence-source",
            "https://example.org/api/models/base",
            base_source_digest,
            "application/json",
        ),
        _evidence(
            "candidate-licence-source",
            "https://example.org/api/models/candidate",
            candidate_source_digest,
            "application/json",
        ),
    ]
    run = _seal(run)

    attestation_value = {
        "relation": "descent",
        "base": {"type": "rep:manifest", "digest": base_digest},
        "candidate": {"type": "rep:manifest", "digest": candidate_digest},
        "issuer": "https://example.org/derivation-authority",
        "issuedAt": "2026-12-20T08:00:00Z",
    }
    derivation_evidence = canonical_artifact(
        attestation_value, label="licence-derivation-attestation"
    )
    decision = _base_record(
        "decision",
        subjects,
        issuer=POLICY_ISSUER,
        issued_at=DECISION_ISSUED_AT,
        contract=contracts["licence"],
        expires_at=EXPIRES_AT,
    )
    decision["result"] = _result(
        "licence",
        "decision",
        {
            "score": {"value": 1, "unit": "violations"},
            "violations": [
                {
                    "rule": "restrictive_to_permissive",
                    "base": "CC-BY-NC-4.0",
                    "candidate": "Apache-2.0",
                }
            ],
            "effectiveLicences": {"base": "CC-BY-NC-4.0", "candidate": "Apache-2.0"},
            "derivation": {
                "status": "established",
                "basis": "derivation-attestation",
                "evidence": [derivation_evidence],
            },
        },
        schema_digests,
    )
    decision["claim"] = {
        "id": "licence-claim-1",
        "predicate": "urn:aibom:claim:licence-permits-derivative:1",
        "asserter": "https://example.org/publisher",
        "source": _evidence(
            "claim-source",
            "https://example.org/models/candidate/README.md",
            fixture_digest("licence-claim-source"),
            "text/markdown",
        ),
        "parameters": {
            "baseRole": "base",
            "candidateRole": "candidate",
            "derivation": {"required": True, "relation": "descent"},
            "acceptedBases": ["declared", "normalized"],
            "acceptedSourceKinds": ["hub-metadata", "licence-file", "spdx-document", "bom"],
        },
    }
    decision["observations"] = [_record_ref(run)]
    decision["policy"] = _policy_ref("licence-policy-1.0.json", policies)
    decision["decision"] = {
        "outcome": "contradicted",
        "reasons": ["restrictive_to_permissive"],
        "coverage": coverage,
    }
    decision["evidence"] = [
        _evidence(
            "claim-source",
            "https://example.org/models/candidate/README.md",
            fixture_digest("licence-claim-source"),
            "text/markdown",
        ),
        _evidence(
            "derivation-attestation",
            "https://example.org/attestations/derivation.json",
            derivation_evidence,
            "application/vnd.aibom.derivation-attestation+json",
        ),
    ]
    decision = _seal(decision)
    return run, decision


def _cve_records(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> tuple[JsonObject, JsonObject]:
    subject_digest = fixture_digest("cve-package")
    subjects = [
        _subject(
            "tested",
            "urn:aibom:rep:cve:raw-bytes:1",
            subject_digest,
            locator="pkg:npm/@example/files@1.4.0",
            media_type="application/gzip",
        )
    ]
    scanner_digest = fixture_digest("cve-scanner")
    scanner_id = "urn:example:scanner:grype"
    database_digest = fixture_digest("cve-scanner-db")
    database = {
        "id": "urn:example:scanner-db:osv",
        "snapshot": "2026-12-19",
        "digest": database_digest,
        "retrievedAt": "2026-12-19T00:00:00Z",
    }
    reachability_method = _method(
        "urn:example:method:reachability", "1.0", fixture_digest("cve-reachability-method")
    )
    reachability_evidence_digest = fixture_digest("cve-reachability-evidence")
    reachability_evidence = _evidence(
        "reachability_evidence",
        "https://example.org/evidence/reachability.json",
        reachability_evidence_digest,
        "application/json",
    )
    finding = {
        "id": "CVE-2026-0001",
        "severity": "high",
        "fix": {"state": "fixed", "versions": ["1.4.1"]},
        "source": "OSV",
        "affected": [
            {
                "locator": "pkg:npm/@example/files@1.4.0",
                "version": "1.4.0",
                "digest": subject_digest,
            }
        ],
        "reachability": {
            "state": "reachable",
            "method": reachability_method,
            "evidence": [reachability_evidence],
        },
    }
    coverage = _coverage(1, 1, "components")
    inventory_digest = fixture_digest("cve-inventory-0")
    run = _base_record(
        "run", subjects, issuer=ISSUER, issued_at=RUN_ISSUED_AT, contract=contracts["cve"]
    )
    run["result"] = _result(
        "cve",
        "run",
        {
            "scanner": {"id": scanner_id, "version": "0.80.0", "database": database},
            "findings": [finding],
            "score": {"value": "1", "unit": "findings"},
        },
        schema_digests,
    )
    run["run"] = {
        "status": "completed",
        "method": _method(scanner_id, "0.80.0", scanner_digest),
        "inputs": [
            _resource(
                "scanner_db",
                "urn:aibom:rep:cve:scanner-db-snapshot:1",
                database_digest,
                media_type="application/json",
            ),
            _resource(
                "inventory",
                "urn:aibom:rep:cve:sbom:1",
                inventory_digest,
                media_type="application/json",
            ),
        ],
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:30Z",
        "coverage": coverage,
    }
    run["evidence"] = [
        _evidence(
            "scanner_db",
            "https://example.org/scanner-db/2026-12-19.json",
            database_digest,
            "application/json",
        ),
        reachability_evidence,
    ]
    run = _seal(run)

    decision = _base_record(
        "decision",
        subjects,
        issuer=POLICY_ISSUER,
        issued_at=DECISION_ISSUED_AT,
        contract=contracts["cve"],
        expires_at=EXPIRES_AT,
    )
    decision["result"] = _result(
        "cve",
        "decision",
        {
            "procedure": "urn:aibom:procedure:cve-policy:1",
            "score": {"value": "1", "unit": "policy_violations"},
            "evaluatedFindings": 1,
            "policyRelevantFindings": 1,
            "indeterminateFindings": [],
            "exceptedFindings": [],
            "coverageComplete": True,
        },
        schema_digests,
    )
    decision["claim"] = {
        "id": "cve-claim-1",
        "predicate": "urn:aibom:predicate:no-reachable-high-severity:1",
        "parameters": {
            "severityThreshold": "high",
            "reachableOnly": True,
            "coverageUnit": "components",
        },
    }
    decision["observations"] = [_record_ref(run)]
    decision["policy"] = _policy_ref("cve-policy-1.0.json", policies)
    decision["decision"] = {
        "outcome": "contradicted",
        "reasons": ["policy_violations_present"],
        "coverage": coverage,
    }
    decision = _seal(decision)
    return run, decision


def _cve_revision_records(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> tuple[JsonObject, JsonObject, JsonObject, JsonObject]:
    """Two-revision worked case over one tested image (cve.md section 7).

    The two runs share the scanner, database snapshot, and subject but carry
    different inventory inputs, so they sit in distinct run supersession
    scopes. The decisions share the claim series, so the second supersedes
    the first under the decision supersession scope, which excludes the
    cited run and its inputs. The inventories are canonical JSON documents
    so the i1 finding binds through the digest-bound inventory (section 3.4).
    """
    image_digest = fixture_digest("cve-image")
    subjects = [
        _subject(
            "tested",
            "urn:aibom:rep:cve:oci-image-manifest:1",
            image_digest,
            locator="pkg:oci/example-files@1.4.0",
            media_type="application/vnd.oci.image.manifest.v1+json",
        )
    ]
    scanner_digest = fixture_digest("cve-scanner")
    scanner_id = "urn:example:scanner:grype"
    database_digest = fixture_digest("cve-scanner-db")
    database = {
        "id": "urn:example:scanner-db:osv",
        "snapshot": "2026-12-19",
        "digest": database_digest,
        "retrievedAt": "2026-12-19T00:00:00Z",
    }
    scanner = {"id": scanner_id, "version": "0.80.0", "database": database}
    coverage = _coverage(2, 2, "components")
    scanner_db_evidence = _evidence(
        "scanner_db",
        "https://example.org/scanner-db/2026-12-19.json",
        database_digest,
        "application/json",
    )
    # Inventory I2 replaces util 2.1.0 with the fixed 2.1.1.
    inventory_1 = canonical_artifact(
        {
            "components": [
                {"locator": "pkg:npm/@example/util@2.1.0", "version": "2.1.0"},
                {"locator": "pkg:npm/@example/files@1.4.0", "version": "1.4.0"},
            ]
        },
        label="cve-inventory-1",
    )
    inventory_2 = canonical_artifact(
        {
            "components": [
                {"locator": "pkg:npm/@example/util@2.1.1", "version": "2.1.1"},
                {"locator": "pkg:npm/@example/files@1.4.0", "version": "1.4.0"},
            ]
        },
        label="cve-inventory-2",
    )
    reachability_evidence_i1 = _evidence(
        "reachability_evidence",
        "https://example.org/evidence/reachability-i1.json",
        fixture_digest("cve-reachability-evidence-i1"),
        "application/json",
    )
    finding = {
        "id": "CVE-2026-0002",
        "severity": "high",
        "fix": {"state": "fixed", "versions": ["2.1.1"]},
        "source": "OSV",
        "affected": [{"locator": "pkg:npm/@example/util@2.1.0", "version": "2.1.0"}],
        "reachability": {
            "state": "reachable",
            "method": _method(
                "urn:example:method:reachability", "1.0", fixture_digest("cve-reachability-method")
            ),
            "evidence": [reachability_evidence_i1],
        },
    }

    def _revision_run(
        *,
        inventory: dict[str, str],
        findings: list[JsonObject],
        issued_at: str,
        started_at: str,
        ended_at: str,
        evidence: list[JsonObject],
    ) -> JsonObject:
        run = _base_record(
            "run", subjects, issuer=ISSUER, issued_at=issued_at, contract=contracts["cve"]
        )
        run["result"] = _result(
            "cve",
            "run",
            {
                "scanner": scanner,
                "findings": findings,
                "score": {"value": str(len(findings)), "unit": "findings"},
            },
            schema_digests,
        )
        run["run"] = {
            "status": "completed",
            "method": _method(scanner_id, "0.80.0", scanner_digest),
            "inputs": [
                _resource(
                    "scanner_db",
                    "urn:aibom:rep:cve:scanner-db-snapshot:1",
                    database_digest,
                    media_type="application/json",
                ),
                _resource(
                    "inventory",
                    "urn:aibom:rep:cve:sbom:1",
                    inventory,
                    media_type="application/json",
                ),
            ],
            "startedAt": started_at,
            "endedAt": ended_at,
            "coverage": coverage,
        }
        run["evidence"] = evidence
        return _seal(run)

    def _revision_decision(
        *,
        run: JsonObject,
        issued_at: str,
        outcome: str,
        reasons: list[str],
        violations: int,
        evaluated: int,
        relevant: int,
        supersedes: list[str] | None = None,
    ) -> JsonObject:
        decision = _base_record(
            "decision",
            subjects,
            issuer=POLICY_ISSUER,
            issued_at=issued_at,
            contract=contracts["cve"],
            expires_at=EXPIRES_AT,
        )
        decision["result"] = _result(
            "cve",
            "decision",
            {
                "procedure": "urn:aibom:procedure:cve-policy:1",
                "score": {"value": str(violations), "unit": "policy_violations"},
                "evaluatedFindings": evaluated,
                "policyRelevantFindings": relevant,
                "indeterminateFindings": [],
                "exceptedFindings": [],
                "coverageComplete": True,
            },
            schema_digests,
        )
        decision["claim"] = {
            "id": "cve-claim-image",
            "predicate": "urn:aibom:predicate:no-reachable-high-severity:1",
            "parameters": {
                "severityThreshold": "high",
                "reachableOnly": True,
                "coverageUnit": "components",
            },
        }
        decision["observations"] = [_record_ref(run)]
        decision["policy"] = _policy_ref("cve-policy-1.0.json", policies)
        decision["decision"] = {
            "outcome": outcome,
            "reasons": reasons,
            "coverage": coverage,
        }
        if supersedes is not None:
            decision["lifecycle"]["supersedes"] = supersedes
        return _seal(decision)

    run_i1 = _revision_run(
        inventory=inventory_1,
        findings=[finding],
        issued_at="2026-12-20T10:30:00Z",
        started_at="2026-12-20T10:29:00Z",
        ended_at="2026-12-20T10:29:30Z",
        evidence=[scanner_db_evidence, reachability_evidence_i1],
    )
    decision_i1 = _revision_decision(
        run=run_i1,
        issued_at="2026-12-20T10:45:00Z",
        outcome="contradicted",
        reasons=["policy_violations_present"],
        violations=1,
        evaluated=1,
        relevant=1,
    )
    run_i2 = _revision_run(
        inventory=inventory_2,
        findings=[],
        issued_at="2026-12-20T11:00:00Z",
        started_at="2026-12-20T10:59:00Z",
        ended_at="2026-12-20T10:59:30Z",
        evidence=[scanner_db_evidence],
    )
    decision_i2 = _revision_decision(
        run=run_i2,
        issued_at="2026-12-20T11:15:00Z",
        outcome="satisfied",
        reasons=["no_policy_violations"],
        violations=0,
        evaluated=0,
        relevant=0,
        supersedes=[decision_i1["id"]],
    )
    return run_i1, decision_i1, run_i2, decision_i2


def _mcp_records(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> tuple[JsonObject, JsonObject]:
    package_digest = fixture_digest("mcp-package")
    subject = _subject(
        "tested",
        "rep:mcp-package",
        package_digest,
        locator="pkg:npm/@example/files@1.4.0",
        media_type="application/gzip",
    )
    server = {
        "uri": "pkg:npm/@example/files@1.4.0",
        "protocolVersion": "2025-06-18",
        "implementation": {"name": "example-files", "version": "1.4.0"},
        "transport": "package",
        "capabilities": {"tools": {"listChanged": False}},
    }
    descriptors = [
        {
            "name": "fs_read",
            "description": "Read a file below the configured root.",
            "inputSchema": {"type": "object"},
        },
        {
            "name": "fs_write",
            "description": "Write a caller-selected path.",
            "inputSchema": {"type": "object"},
        },
    ]
    tools = [
        {
            "name": descriptor["name"],
            "descriptorDigest": canonical_artifact(
                descriptor, label=f"mcp-descriptor-{descriptor['name']}"
            ),
            "assessment": "assessed",
        }
        for descriptor in descriptors
    ]
    findings = [
        {
            "tool": "fs_read",
            "rule": "mcp-tool-001",
            "severity": "low",
            "effect": "restrict",
            "message": "Filesystem read is scoped to a configured root.",
        },
        {
            "tool": "fs_write",
            "rule": "mcp-tool-002",
            "severity": "high",
            "effect": "restrict",
            "message": "Filesystem write accepts caller-selected paths.",
        },
    ]
    inventory = {"server": server, "descriptors": descriptors}
    inventory_digest = canonical_artifact(inventory, label="mcp-inventory")
    ruleset_doc = json.loads(policies["mcp-ruleset-2026-12-01.json"][0])
    ruleset_digest = policies["mcp-ruleset-2026-12-01.json"][1]
    ruleset_ref = {
        "id": ruleset_doc["id"],
        "version": ruleset_doc["version"],
        "digest": ruleset_digest,
        "uri": "https://example.org/rulesets/mcp-baseline-2026-12-01.json",
        "mediaType": "application/json",
    }
    coverage = _coverage(2, 2, "tools")
    run = _base_record(
        "run", [subject], issuer=ISSUER, issued_at=RUN_ISSUED_AT, contract=contracts["mcp"]
    )
    run["result"] = _result(
        "mcp",
        "run",
        {
            "observationMode": "static_package",
            "server": server,
            "tools": tools,
            "findings": findings,
            "ruleset": ruleset_ref,
            "enumeration": {"complete": True},
            "inventoryDigest": inventory_digest,
            "score": {"value": "2", "unit": "findings"},
            "summary": {
                "toolsEnumerated": 2,
                "toolsAssessed": 2,
                "unrestrictedTools": 0,
                "findingsTotal": 2,
                "findingsBySeverity": {
                    "info": 0,
                    "low": 1,
                    "medium": 0,
                    "high": 1,
                    "critical": 0,
                },
            },
        },
        schema_digests,
    )
    run["run"] = {
        "status": "completed",
        "method": _method("urn:aibom:method:mcp-audit", "1.2.0", fixture_digest("mcp-method")),
        "inputs": [
            _resource(
                "package",
                "rep:mcp-package",
                package_digest,
                uri="https://registry.example.org/@example/files/-/files-1.4.0.tgz",
                media_type="application/gzip",
            ),
            _resource(
                "ruleset",
                "rep:mcp-ruleset",
                ruleset_digest,
                uri="https://example.org/rulesets/mcp-baseline-2026-12-01.json",
                media_type="application/json",
            ),
        ],
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:30Z",
        "coverage": coverage,
    }
    run["evidence"] = [
        _evidence(
            "inventory",
            "urn:aibom:blob:sha256:" + inventory_digest["value"],
            inventory_digest,
            "application/json",
        )
    ]
    run = _seal(run)

    violating = findings[1]
    decision = _base_record(
        "decision",
        [subject],
        issuer=POLICY_ISSUER,
        issued_at=DECISION_ISSUED_AT,
        contract=contracts["mcp"],
        expires_at=EXPIRES_AT,
    )
    decision["result"] = _result(
        "mcp",
        "decision",
        {
            "predicate": "no_high_severity_findings",
            "rulesetDigest": ruleset_digest,
            "evaluatedTools": 2,
            "exemptTools": 0,
            "notAssessedTools": [],
            "violatingTools": ["fs_write"],
            "violatingFindings": [violating],
            "suppressedFindings": 0,
            "coverage": coverage,
            "score": {"value": "1", "unit": "findings_at_or_above"},
        },
        schema_digests,
    )
    decision["claim"] = {
        "id": "mcp-claim-1",
        "predicate": "urn:aibom:claim:mcp:no-high-severity-findings:1",
        "parameters": {"severity": "high"},
    }
    decision["observations"] = [_record_ref(run)]
    decision["policy"] = _policy_ref("mcp-policy-1.0.json", policies)
    decision["decision"] = {
        "outcome": "contradicted",
        "reasons": ["finding_at_or_above_fail_on"],
        "coverage": coverage,
    }
    decision = _seal(decision)
    return run, decision


def _skills_records(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> tuple[JsonObject, JsonObject]:
    bundle_digest = fixture_digest("skills-bundle")
    subject = _subject(
        "assessed",
        "urn:aibom:rep:skill-bundle",
        bundle_digest,
        locator="https://example.org/skills/release-notes/1.4.0",
        media_type="application/x-tar",
    )
    script_digest = fixture_digest("skills-script")
    coverage_files = _coverage(4, 4, "files")
    detailed_coverage = {
        "files": coverage_files,
        "bytes": _coverage(18342, 18342, "bytes"),
        "entryPoints": _coverage(1, 1, "entry_points"),
        "permissionSources": _coverage(1, 1, "permission_sources"),
        "complete": True,
        "omissions": [],
    }
    run = _base_record(
        "run", [subject], issuer=ISSUER, issued_at=RUN_ISSUED_AT, contract=contracts["skills"]
    )
    run["result"] = _result(
        "skills",
        "run",
        {
            "score": {"value": 1, "unit": "static_findings"},
            "bundle": {
                "digest": bundle_digest,
                "digestStatus": "verified",
                "format": "tar",
                "files": 4,
                "bytes": 18342,
                "entries": 4,
            },
            "permissions": {
                "state": "declared",
                "declared": ["filesystem.read", "network.egress"],
                "sources": [
                    {
                        "kind": "bundle_manifest",
                        "status": "parsed",
                        "path": "skill.json",
                        "digest": fixture_digest("skills-manifest"),
                        "digestStatus": "verified",
                        "mediaType": "application/json",
                        "declarationPath": "/permissions",
                    }
                ],
            },
            "scripts": [
                {
                    "path": "scripts/fetch_notes.py",
                    "digest": script_digest,
                    "language": "python",
                    "entryPoint": True,
                    "capabilities": ["network.egress"],
                    "inspected": True,
                    "reason": None,
                }
            ],
            "entryPoints": [
                {
                    "path": "scripts/fetch_notes.py",
                    "digest": script_digest,
                    "kind": "script",
                    "command": "python scripts/fetch_notes.py",
                    "capabilities": ["network.egress"],
                    "inspected": True,
                    "reason": None,
                }
            ],
            "flags": [
                {
                    "code": "network_client",
                    "capability": "network.egress",
                    "path": "scripts/fetch_notes.py",
                    "message": "The entry point constructs an HTTPS client.",
                }
            ],
            "findings": [
                {
                    "ruleId": "SK-NET-001",
                    "severity": "medium",
                    "message": "The entry point opens HTTPS connections.",
                    "capability": "network.egress",
                    "path": "scripts/fetch_notes.py",
                    "line": 18,
                    "column": 9,
                    "fingerprint": "fetch-notes-https-client",
                }
            ],
            "capabilities": [
                {
                    "id": "filesystem.read",
                    "basis": "permission",
                    "evidencePaths": ["skill.json"],
                },
                {
                    "id": "network.egress",
                    "basis": "script",
                    "evidencePaths": ["scripts/fetch_notes.py"],
                },
            ],
            "coverage": detailed_coverage,
            "limitations": [
                "declarations_not_runtime_permissions",
                "runtime_behavior_not_observed",
                "static_inspection_only",
            ],
        },
        schema_digests,
    )
    run["run"] = {
        "status": "completed",
        "method": _method(
            "urn:example:tool:skill-static", "0.4.2", fixture_digest("skills-method")
        ),
        "inputs": [
            _resource(
                "bundle",
                "urn:aibom:rep:skill-bundle",
                bundle_digest,
                uri="https://example.org/skills/release-notes/1.4.0",
                media_type="application/x-tar",
            )
        ],
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:10Z",
        "coverage": coverage_files,
    }
    run = _seal(run)

    # The skills contract requires the cited run and decision to share an issuer.
    decision = _base_record(
        "decision",
        [subject],
        issuer=ISSUER,
        issued_at=DECISION_ISSUED_AT,
        contract=contracts["skills"],
        expires_at=EXPIRES_AT,
    )
    decision["result"] = _result(
        "skills",
        "decision",
        {
            "score": {"value": 0, "unit": "denied_permissions"},
            "bundleDigest": bundle_digest,
            "deniedPermissions": [],
            "reviewedCapabilities": [],
            "unreviewedCapabilities": [],
            "reviews": [],
            "limitations": ["static_inspection_only"],
        },
        schema_digests,
    )
    decision["claim"] = {
        "id": "skills-claim-1",
        "predicate": "urn:aibom:skills:predicate:no-denied-permission:1",
        "parameters": {"denied": ["shell.exec"]},
    }
    decision["observations"] = [_record_ref(run)]
    decision["policy"] = _policy_ref("skills-policy-1.0.json", policies)
    decision["decision"] = {"outcome": "satisfied", "coverage": coverage_files}
    decision = _seal(decision)
    return run, decision


def _benchmark_records(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> tuple[JsonObject, JsonObject]:
    subject_digest = fixture_digest("benchmark-subject")
    benchmark_digest = fixture_digest("benchmark-definition")
    harness_digest = fixture_digest("benchmark-harness")
    method_digest = fixture_digest("benchmark-method")
    dataset_digest = fixture_digest("benchmark-dataset")
    configuration_digest = fixture_digest("benchmark-configuration")
    subject = _subject(
        "tested",
        "rep:manifest",
        subject_digest,
        locator="https://example.org/models/x@r7",
    )
    benchmark = {
        "id": "urn:example:benchmark:mmlu",
        "version": "1.0",
        "revision": "2026-11-01",
        "digest": benchmark_digest,
    }
    subject_binding = {
        "type": "rep:manifest",
        "digest": subject_digest,
        "revision": "r7",
        "locator": "https://example.org/models/x@r7",
    }
    harness = {
        "id": "urn:example:harness:inspect",
        "version": "0.4.12",
        "revision": "2f1c9a7",
        "digest": harness_digest,
    }
    method = {
        "id": "urn:example:method:mmlu-five-shot-exact-match",
        "version": "1.0",
        "digest": method_digest,
    }
    dataset = {
        "id": "urn:example:dataset:mmlu",
        "revision": "2026-11-01",
        "split": "test",
        "digest": dataset_digest,
    }
    metric_selector = {"name": "accuracy", "slice": "overall", "aggregation": "mean"}
    metric = {
        **metric_selector,
        "value": "0.71",
        "unit": "fraction",
        "direction": "higher_is_better",
        "sampleCount": 14042,
        "uncertainty": {
            "method": "bootstrap_percentile",
            "level": "0.95",
            "lower": "0.701",
            "upper": "0.719",
            "resamples": 1000,
            "seed": "20261220",
        },
    }
    sample_counts = {
        "total": 14042,
        "attempted": 14042,
        "scored": 14042,
        "failed": 0,
        "skipped": 0,
    }
    coverage = _coverage(14042, 14042, "samples")
    run = _base_record(
        "run",
        [subject],
        issuer=ISSUER,
        issued_at=RUN_ISSUED_AT,
        contract=contracts["benchmark"],
    )
    run["result"] = _result(
        "benchmark",
        "run",
        {
            "benchmark": benchmark,
            "subject": subject_binding,
            "harness": harness,
            "method": method,
            "dataset": dataset,
            "configuration": {"digest": configuration_digest},
            "metrics": [
                metric,
                {
                    "name": "answer_rate",
                    "slice": "overall",
                    "aggregation": "mean",
                    "value": "0.998",
                    "unit": "fraction",
                    "direction": "informational",
                    "sampleCount": 14042,
                },
            ],
            "sampleCounts": sample_counts,
        },
        schema_digests,
    )
    run["run"] = {
        "status": "completed",
        "method": _method(harness["id"], harness["version"], harness_digest),
        "inputs": [
            _resource(
                "benchmark_definition",
                "rep:benchmark-definition",
                benchmark_digest,
                media_type="application/json",
            ),
            _resource(
                "harness_config",
                "rep:eval-config",
                configuration_digest,
                media_type="application/json",
            ),
            _resource(
                "dataset",
                "rep:dataset-snapshot",
                dataset_digest,
                media_type="application/json",
            ),
            _resource(
                "method",
                "rep:method-manifest",
                method_digest,
                media_type="application/json",
            ),
        ],
        "startedAt": "2026-12-20T08:59:00Z",
        "endedAt": "2026-12-20T08:59:30Z",
        "coverage": coverage,
    }
    run = _seal(run)

    decision = _base_record(
        "decision",
        [subject],
        issuer=POLICY_ISSUER,
        issued_at=DECISION_ISSUED_AT,
        contract=contracts["benchmark"],
        expires_at=EXPIRES_AT,
    )
    decision["result"] = _result(
        "benchmark",
        "decision",
        {
            "state": "evaluated",
            "binding": {
                "subject": subject_binding,
                "benchmark": benchmark,
                "harness": harness,
                "method": method,
                "dataset": dataset,
                "configurationDigest": configuration_digest,
            },
            "metric": metric_selector,
            "score": {"value": "0.71", "unit": "fraction"},
        },
        schema_digests,
    )
    decision["claim"] = {
        "id": "benchmark-claim-1",
        "predicate": "urn:aibom:benchmark:predicate:metric_at_least:1",
        "parameters": {"metric": metric_selector},
    }
    decision["observations"] = [_record_ref(run)]
    decision["policy"] = _policy_ref("benchmark-policy-1.0.json", policies)
    decision["decision"] = {"outcome": "satisfied", "coverage": coverage}
    decision = _seal(decision)
    return run, decision


def _mutation(
    source: JsonObject,
    name: str,
    domain: str,
    layer: str,
    reason: str,
    description: str,
    mutate,
    *,
    reseal: bool = True,
) -> tuple[str, JsonObject, JsonObject]:
    record = copy.deepcopy(source)
    mutate(record)
    if reseal:
        record.pop("id", None)
        record = _seal(record)
    entry = {
        "name": name,
        "domain": domain,
        "layer": layer,
        "reason": reason,
        "mutation": description,
    }
    return name, record, entry


def build_fixtures(
    contracts: dict[str, ContractArtifact],
    schema_digests: dict[str, dict[str, str]],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> FixtureSet:
    valid: dict[str, JsonObject] = {}
    invalid: dict[str, JsonObject] = {}
    invalid_entries: list[JsonObject] = []
    lineage_cases: list[JsonObject] = []

    case_specs = [
        (
            "case-1",
            "3.1",
            "satisfied",
            "completed",
            "valid",
            _coverage(224, 224, "tensors"),
            [],
            [],
            "pass",
        ),
        (
            "case-2",
            "-3.1",
            "contradicted",
            "completed",
            "valid",
            _coverage(224, 224, "tensors"),
            [],
            [],
            "fail",
        ),
        (
            "case-3",
            None,
            "inconclusive",
            "cannot_analyse",
            "missing",
            _coverage(0, 224, "tensors"),
            ["probe_unavailable"],
            ["probe_unavailable"],
            "hold",
        ),
        (
            "case-4",
            "0",
            "inconclusive",
            "completed",
            "valid",
            _coverage(224, 224, "tensors"),
            [],
            ["score_in_abstention_band"],
            "hold",
        ),
        (
            "case-5",
            "1",
            "satisfied",
            "completed",
            "missing",
            _coverage(224, 224, "tensors"),
            [],
            [],
            "pass",
        ),
        (
            "case-6",
            None,
            "inconclusive",
            "cannot_analyse",
            "missing",
            _coverage(0, 224, "tensors"),
            ["not_assessable"],
            ["relation_unmapped"],
            "hold",
        ),
    ]
    for (
        case,
        score,
        outcome,
        status,
        calibration,
        coverage,
        run_reasons,
        decision_reasons,
        gate,
    ) in case_specs:
        run, decision = _lineage_case(
            case,
            score=score,
            outcome=outcome,
            run_status=status,
            calibration_status=calibration,
            coverage=coverage,
            run_reasons=run_reasons,
            decision_reasons=decision_reasons,
            contracts=contracts,
            schema_digests=schema_digests,
            policies=policies,
            # Residual routing (lineage.md section 2.4): a copying term that
            # resolves to no crosswalk row yields a valid inconclusive
            # decision with relation_unmapped on a refusing run.
            declared_term="copiedTo" if case == "case-6" else "descendantOf",
        )
        valid[f"lineage/cases/{case}-run.json"] = run
        valid[f"lineage/cases/{case}.json"] = decision
        lineage_cases.append(
            {
                "case": case,
                "file": f"valid/lineage/cases/{case}.json",
                "run": f"valid/lineage/cases/{case}-run.json",
                "id": decision["id"],
                "runId": run["id"],
                "outcome": outcome,
                "runStatus": status,
                "gate": gate,
            }
        )

    valid["lineage/oms-root-run.json"] = _oms_root_run(contracts, schema_digests)

    builders = {
        "licence": _licence_records,
        "cve": _cve_records,
        "mcp": _mcp_records,
        "skills": _skills_records,
        "benchmark": _benchmark_records,
    }
    for domain in DOMAIN_NAMES:
        if domain == "lineage":
            continue
        run, decision = builders[domain](contracts, schema_digests, policies)
        valid[f"{domain}/{domain}-run.json"] = run
        valid[f"{domain}/{domain}-decision.json"] = decision

    run_i1, decision_i1, run_i2, decision_i2 = _cve_revision_records(
        contracts, schema_digests, policies
    )
    valid["cve/cve-run-i1.json"] = run_i1
    valid["cve/cve-decision-i1.json"] = decision_i1
    valid["cve/cve-run-i2.json"] = run_i2
    valid["cve/cve-decision-i2.json"] = decision_i2

    lineage_decision = valid["lineage/cases/case-1.json"]
    lineage_case4 = valid["lineage/cases/case-4.json"]
    licence_run = valid["licence/licence-run.json"]
    cve_run = valid["cve/cve-run.json"]
    mcp_decision = valid["mcp/mcp-decision.json"]
    skills_decision = valid["skills/skills-decision.json"]
    benchmark_decision = valid["benchmark/benchmark-decision.json"]
    cve_decision_i2 = valid["cve/cve-decision-i2.json"]

    mutations = [
        _mutation(
            lineage_decision,
            "envelope-unknown-member",
            "lineage",
            "envelope",
            "additionalProperties",
            "adds an unknown top-level member",
            lambda record: record.update({"unexpected": True}),
        ),
        _mutation(
            lineage_decision,
            "lineage-bad-record-id",
            "lineage",
            "id",
            "id_mismatch",
            "replaces the content-addressed id without resealing",
            lambda record: record.update({"id": "sha256:" + "0" * 64}),
            reseal=False,
        ),
        _mutation(
            lineage_case4,
            "lineage-score-outcome-mismatch",
            "lineage",
            "contract",
            "score_outcome_inconsistent",
            "changes an in-band inconclusive decision to satisfied",
            lambda record: record["decision"].update({"outcome": "satisfied"}),
        ),
        _mutation(
            licence_run,
            "licence-duplicate-subject",
            "licence",
            "contract",
            "duplicate_subject",
            "duplicates the base subject entry",
            lambda record: record["subjects"].__setitem__(1, copy.deepcopy(record["subjects"][0])),
        ),
        _mutation(
            cve_run,
            "cve-unknown-payload-member",
            "cve",
            "schema",
            "additionalProperties",
            "adds an unknown member to result.value",
            lambda record: record["result"]["value"].update({"unexpected": True}),
        ),
        _mutation(
            mcp_decision,
            "mcp-readback-mismatch",
            "mcp",
            "contract",
            "readback_mismatch",
            "changes evaluatedTools away from the value derived from the run",
            lambda record: record["result"]["value"].update({"evaluatedTools": 1}),
        ),
        _mutation(
            skills_decision,
            "skills-bundle-digest-mismatch",
            "skills",
            "contract",
            "bundle_digest_mismatch",
            "changes decision bundleDigest away from the subject and run",
            lambda record: record["result"]["value"].update(
                {"bundleDigest": fixture_digest("skills-other-bundle")}
            ),
        ),
        _mutation(
            benchmark_decision,
            "benchmark-score-readback-mismatch",
            "benchmark",
            "contract",
            "score_readback_mismatch",
            "changes the decision score away from the selected metric",
            lambda record: record["result"]["value"].update(
                {"score": {"value": "0.72", "unit": "fraction"}}
            ),
        ),
        _mutation(
            licence_run,
            "envelope-run-with-decision",
            "licence",
            "envelope",
            "kind_member_mismatch",
            "adds a decision member to a run",
            lambda record: record.update({"decision": {"outcome": "satisfied"}}),
        ),
        _mutation(
            cve_decision_i2,
            "cve-supersession-wrong-scope",
            "cve",
            "contract",
            "subject_mismatch",
            "changes the superseding decision's tested subject so its "
            "supersedes link falls outside the superseded decision's scope "
            "(cve.md section 7.2) and is ignored",
            lambda record: record["subjects"][0].update(
                {"digest": fixture_digest("cve-other-image")}
            ),
        ),
    ]
    for name, record, entry in mutations:
        path = f"invalid/{name}.json"
        invalid[path] = record
        invalid_entries.append({**entry, "file": path})

    raw_invalid = {"invalid/parse-duplicate-member.json": b'{"kind":"run","kind":"decision"}\n'}
    invalid_entries.append(
        {
            "name": "parse-duplicate-member",
            "domain": "core",
            "file": "invalid/parse-duplicate-member.json",
            "layer": "parse",
            "reason": "duplicate_member",
            "mutation": "contains a duplicate JSON member name",
        }
    )

    valid_entries = []
    for path, record in valid.items():
        domain = path.split("/", 1)[0]
        valid_entries.append(
            {
                "name": path.rsplit("/", 1)[-1].removesuffix(".json"),
                "domain": domain,
                "kind": record["kind"],
                "id": record["id"],
                "file": f"valid/{path}",
                "resultType": record["result"]["type"],
            }
        )
    valid_entries.sort(key=lambda entry: entry["file"])
    invalid_entries.sort(key=lambda entry: entry["file"])
    lineage_cases.sort(key=lambda entry: entry["case"])

    index = {
        "format": "urn:aibom:fixture-index:1",
        "version": "1.0",
        "valid": valid_entries,
        "invalid": invalid_entries,
        "lineageCases": lineage_cases,
    }
    return FixtureSet(
        valid=valid,
        invalid=invalid,
        raw_invalid=raw_invalid,
        index=index,
        artifacts=artifact_store(),
        artifact_index=artifact_index(),
    )

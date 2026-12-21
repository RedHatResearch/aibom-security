"""Verification of generated artifacts, fixtures, registry, and contract examples."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from pbench.records.authoring.contracts import (
    CONTRACT_IDS,
    CONTRACT_MEDIA_TYPE,
    SCHEMA_FILENAMES,
    build_contracts,
    build_policies,
)
from pbench.records.authoring.fixtures import FixtureSet
from pbench.records.authoring.registry import build_registry
from pbench.records.authoring.schemas import all_schemas
from pbench.records.canonical import (
    CanonicalError,
    content_digest,
    loads,
    normalise_json_bytes,
    sha256_digest,
    verify_record_id,
)
from pbench.records.model import (
    DECISION_RESULT_TYPES,
    DOMAIN_NAMES,
    LINEAGE_MODES,
    LINEAGE_PREDICATE_MODES,
    RUN_RESULT_TYPES,
)

JsonObject = dict[str, Any]


class VerificationError(ValueError):
    """Raised when a generated artifact or fixture fails verification."""


def _schema_errors(schema: JsonObject, value: Any) -> list[str]:
    validator = Draft202012Validator(schema)
    return [
        f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(value), key=lambda item: list(item.absolute_path))
    ]


def _check_local_refs(schema: JsonObject, name: str) -> list[str]:
    """Ensure every $ref is a local JSON Pointer that resolves in this document."""
    errors: list[str] = []

    def resolve(pointer: str) -> Any:
        current: Any = schema
        for part in pointer.removeprefix("#/").split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, dict) or part not in current:
                raise KeyError(pointer)
            current = current[part]
        return current

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            ref = value.get("$ref")
            if isinstance(ref, str):
                if not ref.startswith("#/"):
                    errors.append(f"{name}: external $ref is not offline-resolvable: {ref}")
                else:
                    try:
                        resolve(ref)
                    except KeyError:
                        errors.append(f"{name}: unresolved local $ref: {ref}")
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(schema)
    return errors


def verify_schemas(schemas: dict[str, JsonObject]) -> dict[str, dict[str, str]]:
    """Meta-validate schemas and return filename -> exact-byte digest."""
    errors: list[str] = []
    digests: dict[str, dict[str, str]] = {}
    for name, schema in schemas.items():
        try:
            Draft202012Validator.check_schema(schema)
        except Exception as exc:  # noqa: BLE001 - report every schema failure
            errors.append(f"{name}: meta-validation failed: {exc}")
        errors.extend(_check_local_refs(schema, name))
        digests[name] = sha256_digest(normalise_json_bytes(schema))
    if errors:
        raise VerificationError("\n".join(errors))
    return digests


def _domain_for_result_type(result_type: str) -> str | None:
    for domain in DOMAIN_NAMES:
        if result_type in (RUN_RESULT_TYPES[domain], DECISION_RESULT_TYPES[domain]):
            return domain
    return None


def _kind_for_result_type(result_type: str) -> str | None:
    for domain in DOMAIN_NAMES:
        if result_type == RUN_RESULT_TYPES[domain]:
            return "run"
        if result_type == DECISION_RESULT_TYPES[domain]:
            return "decision"
    return None


def _decimal(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        raise VerificationError(f"invalid Decimal: {value!r}") from exc


def _calibration_digest_ok(calibration: JsonObject) -> bool:
    body = {key: value for key, value in calibration.items() if key != "digest"}
    return calibration.get("digest") == content_digest(body)


def _subjects_key(subjects: list[JsonObject]) -> list[tuple[Any, ...]]:
    return sorted(
        (
            subject["role"],
            subject["type"],
            subject["digest"]["alg"],
            subject["digest"]["value"],
        )
        for subject in subjects
    )


def verify_record_semantics(
    record: JsonObject,
    *,
    records: dict[str, JsonObject],
    schema_digests: dict[str, dict[str, str]],
    contracts: dict[str, Any],
    policies: dict[str, tuple[bytes, dict[str, str]]],
    allow_unknown: bool = False,
) -> list[str]:
    """Check cross-field contract rules for one record.

    Returns error tokens/messages. An unknown result type is reported as
    ``unsupported`` unless ``allow_unknown`` is set, in which case the envelope
    remains readable and no domain semantics are applied.
    """
    errors: list[str] = []
    result = record.get("result", {})
    result_type = result.get("type")
    domain = _domain_for_result_type(result_type)
    expected_kind = _kind_for_result_type(result_type)

    if domain is None:
        if allow_unknown:
            return errors
        return ["unsupported: unknown_result_type"]
    if expected_kind != record.get("kind"):
        errors.append("unsupported: result_type_kind_mismatch")
        return errors
    if result.get("typeVersion") != "1.0":
        errors.append("unsupported: unknown_result_type_version")

    schema = result.get("schema")
    if schema is not None:
        filename = SCHEMA_FILENAMES.get((domain, expected_kind))
        artifact_schema = contracts[domain].document["schemas"][expected_kind]
        if filename is None or schema.get("digest") != schema_digests.get(filename):
            errors.append("invalid: schema_digest_mismatch")
        if (
            schema.get("uri") != artifact_schema["uri"]
            or schema.get("version") != artifact_schema["version"]
        ):
            errors.append("invalid: schema_metadata_mismatch")

    contract_ref = record.get("contract")
    if expected_kind == "decision" and contract_ref is None:
        errors.append("invalid: contract_required")
    if contract_ref is not None:
        artifact = contracts[domain]
        if contract_ref.get("id") != CONTRACT_IDS[domain]:
            errors.append("invalid: contract_id_mismatch")
        if contract_ref.get("version") != "1.0":
            errors.append("invalid: contract_version_mismatch")
        if contract_ref.get("digest") != artifact.digest.to_dict():
            errors.append("invalid: contract_digest_mismatch")
        if contract_ref.get("mediaType") != CONTRACT_MEDIA_TYPE:
            errors.append("invalid: contract_media_type_mismatch")

    subjects = record.get("subjects", [])
    keys = [
        (
            subject["role"],
            subject["type"],
            subject["digest"]["alg"],
            subject["digest"]["value"],
        )
        for subject in subjects
    ]
    if len(keys) != len(set(keys)):
        errors.append("invalid: duplicate_subject")

    if expected_kind == "run":
        errors.extend(_verify_run_common(record, domain))
    else:
        errors.extend(_verify_decision_common(record, domain, records))

    checker = DOMAIN_CHECKERS.get(domain)
    if checker is not None:
        errors.extend(checker(record, records, policies))
    return errors


def _verify_run_common(record: JsonObject, domain: str) -> list[str]:
    errors: list[str] = []
    run = record.get("run", {})
    status = run.get("status")
    if status in ("cannot_analyse", "out_of_scope") and not run.get("reasons"):
        errors.append("invalid: run_reasons_required")
    started = run.get("startedAt")
    ended = run.get("endedAt")
    if started and ended and started > ended:
        errors.append("invalid: run_timestamps_order")
    coverage = run.get("coverage")
    if coverage is not None:
        total = coverage.get("total")
        if total is not None and coverage.get("examined", 0) > total:
            errors.append("invalid: coverage_examined_exceeds_total")
    return errors


def _verify_decision_common(
    record: JsonObject, domain: str, records: dict[str, JsonObject]
) -> list[str]:
    errors: list[str] = []
    observations = record.get("observations", [])
    if not observations:
        errors.append("invalid: observations_required")
    for ref in observations:
        run = records.get(ref.get("id", ""))
        if run is None:
            errors.append("indeterminate: run_unresolved")
            continue
        if run.get("kind") != "run":
            errors.append("invalid: observation_not_run")
        if _subjects_key(run.get("subjects", [])) != _subjects_key(record.get("subjects", [])):
            errors.append("invalid: subject_mismatch")
    decision = record.get("decision", {})
    if decision.get("outcome") == "inconclusive" and not decision.get("reasons"):
        errors.append("invalid: decision_reasons_required")
    return errors


# Modes whose decisive outcomes require a valid calibration; identity is exempt
# because canonical tensor equality is not calibrated against a null.
CALIBRATED_MODES = frozenset({"recipe", "correspondence", "descent"})
# Modes that can never yield a decisive outcome from weights in v1.
NON_DECISIVE_MODES = frozenset({"composition"})
TENSOR_SUBSET_TYPE = "urn:aibom:rep:tensor-subset"
CATALOGUE_ROWS_TYPE = "urn:aibom:rep:catalogue-rows"
MANIFEST_TYPE = "rep:manifest"
CALIBRATION_REF_ROLES = {"nullDistribution": "null", "fit": "fit", "domain": "calibration_domain"}
CALIBRATION_INPUT_TYPES = {
    "null": "urn:aibom:rep:null-distribution",
    "fit": "urn:aibom:rep:calibration-fit",
    "calibration_domain": "urn:aibom:rep:calibration-domain",
}
CALIBRATION_MEMBERS = frozenset({"status", "nullDistribution", "fit", "domain", "digest"})
FAILURE_STATUSES = frozenset({"cannot_analyse", "out_of_scope"})
DECISIVE_OUTCOMES = frozenset({"satisfied", "contradicted"})
EXACT_IDENTITY_PROCEDURE = "urn:aibom:procedure:exact-identity:1"
CALIBRATED_THRESHOLD_PROCEDURE = "urn:aibom:procedure:calibrated-threshold:1"
IDENTITY_STATISTIC_UNIT = "canonical_tensor_match"
IDENTITY_STATISTIC_VALUES = frozenset({"1", "0"})
MISSING_CALIBRATION_READBACK = {
    "status": "missing",
    "nullDistribution": None,
    "fit": None,
    "domain": None,
    "digest": None,
}


def _optional_decimal(value: Any) -> Decimal | None:
    """Parse a decimal string, returning None when absent or non-finite."""
    if not isinstance(value, str):
        return None
    try:
        parsed = _decimal(value)
    except VerificationError:
        return None
    return parsed if parsed.is_finite() else None


def _check_failure_value(failure: JsonObject, status: Any) -> list[str]:
    """Check the closed failure object carried by a failure run."""
    errors: list[str] = []
    required = ("status", "attemptedRole", "attemptedType", "reason")
    allowed = frozenset(required + ("locator",))
    for member in required:
        if not failure.get(member):
            errors.append("invalid: failure_member_missing")
    for member in failure:
        if member not in allowed:
            errors.append("invalid: failure_member_unexpected")
    if failure.get("status") != status:
        errors.append("invalid: failure_status_mismatch")
    return errors


def _check_calibration(calibration: JsonObject, inputs: list[JsonObject]) -> list[str]:
    """Check one calibration object and its role-mapped run inputs."""
    errors: list[str] = []
    present = set(calibration)
    if CALIBRATION_MEMBERS - present:
        errors.append("invalid: calibration_member_missing")
    if present - CALIBRATION_MEMBERS:
        errors.append("invalid: calibration_member_unexpected")
    status = calibration.get("status")
    if status not in ("valid", "missing", "out_of_domain"):
        errors.append("invalid: calibration_status_unknown")
        return errors
    refs: dict[str, JsonObject | None] = {}
    for member, role in CALIBRATION_REF_ROLES.items():
        ref = calibration.get(member)
        if ref is None:
            refs[member] = None
            continue
        if not isinstance(ref, dict):
            refs[member] = None
            errors.append("invalid: calibration_ref_shape")
            continue
        refs[member] = ref
        if set(ref) != {"role", "uri", "digest", "mediaType"}:
            errors.append("invalid: calibration_ref_shape")
        elif ref.get("role") != role:
            errors.append("invalid: calibration_ref_role")
    if status == "missing":
        if any(ref is not None for ref in refs.values()):
            errors.append("invalid: calibration_missing_refs_present")
    else:
        if any(ref is None for ref in refs.values()):
            errors.append("invalid: calibration_ref_missing")
        if calibration.get("digest") is None:
            errors.append("invalid: calibration_digest_required")
    if calibration.get("digest") is not None and not _calibration_digest_ok(calibration):
        errors.append("invalid: calibration_digest_mismatch")
    if status == "valid":
        ref_digests = [
            ref["digest"] for ref in refs.values() if ref is not None and "digest" in ref
        ]
        if len(ref_digests) == len(refs) and all(
            isinstance(digest, dict) for digest in ref_digests
        ):
            keys = [(digest.get("alg"), digest.get("value")) for digest in ref_digests]
            if len(set(keys)) != len(keys):
                errors.append("invalid: calibration_population_overlap")
    for member, role in CALIBRATION_REF_ROLES.items():
        ref = refs[member]
        if ref is None:
            continue
        if not any(
            item.get("role") == role
            and item.get("type") == CALIBRATION_INPUT_TYPES[role]
            and item.get("uri") == ref.get("uri")
            and item.get("digest") == ref.get("digest")
            and item.get("mediaType") == ref.get("mediaType")
            for item in inputs
        ):
            errors.append("invalid: calibration_input_mismatch")
    return errors


def _identity_requirements_met(record: JsonObject, parameters: JsonObject) -> bool:
    """Identity decisive requirements: a tested tensor subject plus candidateTensor."""
    if "candidateTensor" not in parameters:
        return False
    return any(
        subject.get("role") == "tested" and subject.get("type") == TENSOR_SUBSET_TYPE
        for subject in record.get("subjects") or []
    )


PINNED_INPUT_MEMBERS = {
    "quantizationRecipe": ("quantization_recipe", "urn:aibom:rep:quantization-recipe"),
    "transformGroup": ("transform_group", "urn:aibom:rep:transform-group"),
    "referenceSet": ("reference_set", "urn:aibom:rep:catalogue-rows"),
}


def _pinned_inputs_match(value: JsonObject, inputs: list[JsonObject]) -> list[str]:
    """Pinned payload members must equal role/type-matched run inputs."""
    errors: list[str] = []
    for member, (role, rep_type) in PINNED_INPUT_MEMBERS.items():
        pinned = value.get(member)
        if pinned is None:
            continue
        if not isinstance(pinned, dict):
            errors.append("invalid: claim_parameter_mismatch")
            continue
        if not any(
            item.get("role") == role
            and item.get("type") == rep_type
            and item.get("digest") == pinned.get("digest")
            for item in inputs
        ):
            errors.append("invalid: claim_parameter_mismatch")
    return errors


def _mode_requirements(record: JsonObject, mode: str, parameters: JsonObject) -> list[str]:
    """Per-mode claim requirements carried over from the former class rules."""
    errors: list[str] = []
    run_member = record.get("run")
    run_member = run_member if isinstance(run_member, dict) else {}
    run_inputs = run_member.get("inputs")
    run_inputs = run_inputs if isinstance(run_inputs, list) else []
    if mode in ("recipe", "correspondence"):
        pinned = parameters.get("quantizationRecipe" if mode == "recipe" else "transformGroup")
        role = "quantization_recipe" if mode == "recipe" else "transform_group"
        rep_type = (
            "urn:aibom:rep:quantization-recipe"
            if mode == "recipe"
            else "urn:aibom:rep:transform-group"
        )
        if not isinstance(pinned, dict):
            errors.append("invalid: claim_parameter_missing")
        elif (
            pinned.get("role") != role
            or pinned.get("type") != rep_type
            or not isinstance(pinned.get("digest"), dict)
            or not any(
                item.get("role") == role
                and item.get("type") == rep_type
                and item.get("digest") == pinned.get("digest")
                for item in run_inputs
            )
        ):
            errors.append("invalid: claim_parameter_mismatch")
    if mode == "descent":
        reference = parameters.get("referenceSet")
        if not isinstance(reference, dict):
            errors.append("invalid: claim_parameter_missing")
        elif reference.get("type") != CATALOGUE_ROWS_TYPE or not isinstance(
            reference.get("digest"), dict
        ):
            errors.append("invalid: claim_parameter_mismatch")
    return errors


def _verify_lineage(record: JsonObject, records: dict[str, JsonObject], policies: Any) -> list[str]:
    errors: list[str] = []
    value = record["result"]["value"]
    if record["kind"] == "run":
        run_member = record.get("run")
        run_member = run_member if isinstance(run_member, dict) else {}
        status = run_member.get("status")
        statistic = value.get("statistic")
        statistic_ok = isinstance(statistic, dict)
        run_inputs = run_member.get("inputs")
        run_inputs = run_inputs if isinstance(run_inputs, list) else []
        if status not in FAILURE_STATUSES:
            errors.extend(_pinned_inputs_match(value, run_inputs))
        if status in FAILURE_STATUSES:
            if not statistic_ok:
                errors.append("invalid: statistic_required")
            elif statistic.get("value") is not None:
                errors.append("invalid: statistic_not_null")
            failure = value.get("failure")
            if failure is None:
                errors.append("invalid: failure_required")
            elif not isinstance(failure, dict):
                errors.append("invalid: failure_shape")
            else:
                errors.extend(_check_failure_value(failure, status))
            if value.get("calibration") is not None:
                errors.append("invalid: failure_run_calibration_present")
        else:
            if not statistic_ok:
                errors.append("invalid: statistic_required")
            calibration = value.get("calibration")
            if calibration is None:
                errors.append("invalid: calibration_required")
            elif not isinstance(calibration, dict):
                errors.append("invalid: calibration_shape")
            else:
                inputs = run_member.get("inputs")
                inputs = inputs if isinstance(inputs, list) else []
                errors.extend(_check_calibration(calibration, inputs))
            if value.get("failure") is not None:
                errors.append("invalid: completed_run_failure_present")
        return errors

    observations = record.get("observations") or []
    if not observations:
        return errors
    run = records.get(observations[0].get("id", ""))
    if run is None:
        return errors
    run_value = run["result"]["value"]
    run_member = run.get("run")
    run_member = run_member if isinstance(run_member, dict) else {}
    run_status = run_member.get("status")
    statistic = run_value.get("statistic")
    statistic = statistic if isinstance(statistic, dict) else {}
    statistic_value = statistic.get("value")
    run_calibration = run_value.get("calibration")
    run_calibration = run_calibration if isinstance(run_calibration, dict) else {}
    calibration_status = run_calibration.get("status")
    claim = record.get("claim")
    claim = claim if isinstance(claim, dict) else {}
    parameters = claim.get("parameters")
    parameters = parameters if isinstance(parameters, dict) else {}
    mode = parameters.get("mode")
    policy_parameters = record.get("policy", {}).get("parameters")
    policy_parameters = policy_parameters if isinstance(policy_parameters, dict) else {}
    decision_member = record.get("decision")
    decision_member = decision_member if isinstance(decision_member, dict) else {}
    stored_outcome = decision_member.get("outcome")

    if mode is None:
        errors.append("invalid: claim_mode_required")
    elif mode not in LINEAGE_MODES:
        errors.append("invalid: claim_mode_unknown")
    if claim.get("id") in LINEAGE_MODES:
        errors.append("invalid: claim_id_mode_reserved")
    allowed_modes = LINEAGE_PREDICATE_MODES.get(claim.get("predicate"))
    if allowed_modes is None:
        errors.append("invalid: claim_predicate_unsupported")
    elif mode not in allowed_modes:
        errors.append("invalid: claim_parameter_mismatch")
    if mode is not None:
        errors.extend(_mode_requirements(run, mode, parameters))
    for key in (
        "declared_relation",
        "declared_depth",
        "declared_origin",
        "declared_completeness",
        "candidate",
    ):
        if key not in parameters:
            errors.append("invalid: claim_parameter_missing")
    declared = parameters.get("declared_relation")
    if declared is not None and not (
        isinstance(declared, dict) and declared.get("scheme") and declared.get("term")
    ):
        errors.append("invalid: claim_parameter_missing")
    elif isinstance(declared, dict) and set(declared) - {"scheme", "term", "qualifier"}:
        errors.append("invalid: claim_parameter_unexpected")
    for key, expected_type in (
        ("candidate", MANIFEST_TYPE),
        ("candidateTensor", TENSOR_SUBSET_TYPE),
        ("referenceSet", CATALOGUE_ROWS_TYPE),
        ("quantizationRecipe", "urn:aibom:rep:quantization-recipe"),
        ("transformGroup", "urn:aibom:rep:transform-group"),
    ):
        reference = parameters.get(key)
        if reference is None:
            continue
        if (
            not isinstance(reference, dict)
            or reference.get("type") != expected_type
            or not isinstance(reference.get("digest"), dict)
        ):
            errors.append("invalid: claim_parameter_mismatch")
        payload_member = value.get(key)
        if payload_member is not None and payload_member.get("digest") != reference.get("digest"):
            errors.append("invalid: claim_parameter_mismatch")

    if run_status in FAILURE_STATUSES:
        # A failure run carries no calibration: the decision carries the fixed
        # missing-calibration readback and a null-valued score in the run unit.
        if value.get("score") != {"value": None, "unit": statistic.get("unit")}:
            errors.append("invalid: score_readback_mismatch")
        if value.get("calibration") != MISSING_CALIBRATION_READBACK:
            errors.append("invalid: calibration_readback_mismatch")
    else:
        if value.get("score") != run_value.get("statistic"):
            errors.append("invalid: score_readback_mismatch")
        decision_calibration = value.get("calibration")
        decision_calibration = (
            decision_calibration if isinstance(decision_calibration, dict) else {}
        )
        if decision_calibration.get("digest") != run_calibration.get("digest"):
            errors.append("invalid: calibration_digest_mismatch")
    if value.get("relation") != run_value.get("relation"):
        errors.append("invalid: relation_readback_mismatch")
    if value.get("transformationClass") != run_value.get("transformationClass"):
        errors.append("invalid: transformation_class_mismatch")
    for member in PINNED_INPUT_MEMBERS:
        if value.get(member) != run_value.get(member):
            errors.append("invalid: run_binding_mismatch")
    if decision_member.get("coverage") != run_member.get("coverage"):
        errors.append("invalid: coverage_readback_mismatch")

    thresholds: tuple[Decimal, Decimal] | None = None
    if mode == "identity":
        if value.get("relation") != "identity":
            errors.append("invalid: relation_inconsistent")
        if value.get("transformationClass") != "identity":
            errors.append("invalid: identity_transformation_class_mismatch")
        if statistic.get("unit") != IDENTITY_STATISTIC_UNIT:
            errors.append("invalid: identity_unit_mismatch")
        if statistic_value is not None and statistic_value not in IDENTITY_STATISTIC_VALUES:
            errors.append("invalid: identity_statistic_value")
        if policy_parameters.get("procedure") != EXACT_IDENTITY_PROCEDURE:
            errors.append("invalid: policy_procedure_mismatch")
        if set(policy_parameters) != {"procedure"}:
            errors.append("invalid: policy_parameters_mismatch")
    else:
        if policy_parameters.get("procedure") != CALIBRATED_THRESHOLD_PROCEDURE:
            errors.append("invalid: policy_procedure_mismatch")
        need_thresholds = statistic_value is not None or stored_outcome in DECISIVE_OUTCOMES
        accept_raw = policy_parameters.get("acceptAt")
        reject_raw = policy_parameters.get("rejectAt")
        accept = _optional_decimal(accept_raw)
        reject = _optional_decimal(reject_raw)
        if need_thresholds and (accept_raw is None or reject_raw is None):
            errors.append("invalid: policy_threshold_required")
        if (accept_raw is not None and accept is None) or (
            reject_raw is not None and reject is None
        ):
            errors.append("invalid: policy_threshold_invalid")
        if accept is not None and reject is not None:
            if reject >= accept:
                errors.append("invalid: policy_threshold_order")
            else:
                thresholds = (accept, reject)
        if mode in CALIBRATED_MODES:
            decision_score = value.get("score")
            score_unit = decision_score.get("unit") if isinstance(decision_score, dict) else None
            if policy_parameters.get("unit") != score_unit:
                errors.append("invalid: policy_unit_mismatch")

    coverage = run_member.get("coverage") or {}
    total = coverage.get("total")
    coverage_complete = isinstance(total, int) and total > 0 and coverage.get("examined") == total
    if (
        run_status != "completed"
        or statistic_value is None
        or (calibration_status != "valid" and mode != "identity")
        or not coverage_complete
        or mode in NON_DECISIVE_MODES
    ):
        expected = "inconclusive"
        if mode == "composition":
            errors.append("invalid: composite_not_decisive")
    elif mode == "identity":
        expected = "inconclusive"
        if statistic_value in IDENTITY_STATISTIC_VALUES and _identity_requirements_met(
            record, parameters
        ):
            expected = "satisfied" if statistic_value == "1" else "contradicted"
    elif thresholds is None:
        expected = "inconclusive"
    else:
        accept_at, reject_at = thresholds
        score = _optional_decimal(statistic_value)
        if score is None:
            errors.append("invalid: statistic_value_invalid")
            expected = "inconclusive"
        elif score >= accept_at:
            expected = "satisfied"
        elif score <= reject_at:
            expected = "contradicted"
        else:
            expected = "inconclusive"
    # The descent mode requires a resolved transformation_witness evidence
    # reference for a satisfied outcome; a pairwise score alone is not a witness.
    if expected == "satisfied" and mode == "descent":
        witness_roles = {item.get("role") for item in record.get("evidence") or []}
        if "transformation_witness" not in witness_roles:
            errors.append("invalid: transformation_witness_missing")
    if stored_outcome != expected:
        errors.append("invalid: score_outcome_inconsistent")
    return errors


def _verify_licence(record: JsonObject, records: dict[str, JsonObject], policies: Any) -> list[str]:
    errors: list[str] = []
    if record["kind"] == "run":
        value = record["result"]["value"]
        if value.get("subjects") != record.get("subjects"):
            errors.append("invalid: subject_readback_mismatch")
        if value.get("inputs") != record.get("run", {}).get("inputs"):
            errors.append("invalid: inputs_readback_mismatch")
        if value.get("coverage") != record.get("run", {}).get("coverage"):
            errors.append("invalid: coverage_readback_mismatch")
        if value.get("tool") != record.get("run", {}).get("method"):
            errors.append("invalid: tool_method_mismatch")
        evidence = record.get("evidence", [])
        evidence_keys = {(item.get("role"), item["digest"]["value"]) for item in evidence}
        for observation in value.get("observations", []):
            source = observation["source"]
            if (source["evidenceRole"], source["digest"]["value"]) not in evidence_keys:
                errors.append("invalid: licence_source_evidence_missing")
        return errors

    run = records.get(record["observations"][0]["id"])
    if run is None:
        return errors
    if record["decision"].get("coverage") != run["run"].get("coverage"):
        errors.append("invalid: coverage_readback_mismatch")
    expressions: dict[str, str] = {}
    for observation in run["result"]["value"]["observations"]:
        if observation["status"] == "observed":
            expressions[observation["subjectRole"]] = observation["expression"]
    if set(expressions) != {"base", "candidate"}:
        return errors
    params = record["policy"]["parameters"]
    base = expressions["base"]
    candidate = expressions["candidate"]
    violations: list[dict[str, str]] = []
    if candidate in params["denied"]:
        violations.append({"rule": "candidate_denied", "base": base, "candidate": candidate})
    if params["allowed"] and candidate not in params["allowed"]:
        violations.append({"rule": "candidate_not_allowed", "base": base, "candidate": candidate})
    pairs = {(pair["base"], pair["candidate"]) for pair in params["compatiblePairs"]}
    if params["compatiblePairs"] and (base, candidate) not in pairs:
        violations.append({"rule": "pair_not_compatible", "base": base, "candidate": candidate})
    if (
        params["permissive"]
        and params["restrictive"]
        and base in params["restrictive"]
        and candidate in params["permissive"]
    ):
        violations.append(
            {"rule": "restrictive_to_permissive", "base": base, "candidate": candidate}
        )
    value = record["result"]["value"]
    if value.get("violations") != violations:
        errors.append("invalid: violations_readback_mismatch")
    expected_score = len(violations)
    if value.get("score") != {"value": expected_score, "unit": "violations"}:
        errors.append("invalid: score_readback_mismatch")
    expected_outcome = "contradicted" if violations else "satisfied"
    if record["decision"]["outcome"] != expected_outcome:
        errors.append("invalid: score_outcome_inconsistent")
    return errors


def _effective_severity(finding: JsonObject) -> str:
    rank = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    best = finding.get("severity", "unknown")
    best_rank = rank.get(best)
    for cvss in finding.get("cvss", []):
        try:
            score = Decimal(cvss["score"])
        except (InvalidOperation, KeyError):
            continue
        version = cvss.get("version")
        if version in ("3.0", "3.1", "4.0"):
            derived = (
                "none"
                if score == 0
                else "low"
                if score < 4
                else "medium"
                if score < 7
                else "high"
                if score < 9
                else "critical"
            )
        elif version == "2.0":
            derived = "low" if score < 4 else "medium" if score < 7 else "high"
        else:
            continue
        if best_rank is None or rank[derived] > best_rank:
            best, best_rank = derived, rank[derived]
    return best


def _verify_cve(record: JsonObject, records: dict[str, JsonObject], policies: Any) -> list[str]:
    errors: list[str] = []
    if record["kind"] == "run":
        value = record["result"]["value"]
        scanner = value.get("scanner", {})
        method = record["run"].get("method", {})
        if scanner.get("id") != method.get("id") or scanner.get("version") != method.get("version"):
            errors.append("invalid: scanner_method_mismatch")
        database = scanner.get("database")
        if record["run"]["status"] == "completed":
            if database is None:
                errors.append("invalid: scanner_db_required")
            else:
                inputs = record["run"].get("inputs", [])
                if not any(
                    item.get("role") == "scanner_db"
                    and item.get("digest") == database.get("digest")
                    for item in inputs
                ):
                    errors.append("invalid: scanner_db_input_mismatch")
            if value.get("score", {}).get("value") != str(len(value.get("findings", []))):
                errors.append("invalid: score_readback_mismatch")
        return errors

    run = records.get(record["observations"][0]["id"])
    if run is None:
        return errors
    if run["result"]["type"] != RUN_RESULT_TYPES["cve"]:
        errors.append("invalid: run_type_mismatch")
    claim = record.get("claim", {}).get("parameters", {})
    params = record["policy"]["parameters"]
    for key in ("severityThreshold", "reachableOnly", "coverageUnit"):
        if claim.get(key) != params.get(key):
            errors.append("invalid: claim_policy_mismatch")
    run_value = run["result"]["value"]
    findings = run_value.get("findings", [])
    threshold = {"low": 1, "medium": 2, "high": 3, "critical": 4}[params["severityThreshold"]]
    rank = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    violations = 0
    indeterminate: list[JsonObject] = []
    for finding in findings:
        severity = _effective_severity(finding)
        if severity == "unknown":
            indeterminate.append({"id": finding["id"], "reason": "severity_unknown"})
            continue
        if rank[severity] < threshold:
            continue
        if params["reachableOnly"]:
            reachability = finding.get("reachability")
            if reachability is None or reachability.get("state") in ("unknown", "not_applicable"):
                indeterminate.append({"id": finding["id"], "reason": "reachability_unknown"})
                continue
            if reachability.get("state") == "not_reachable":
                continue
        violations += 1
    coverage = run["run"].get("coverage", {})
    coverage_complete = (
        run["run"]["status"] == "completed"
        and coverage.get("total") is not None
        and coverage.get("examined") == coverage.get("total")
        and coverage.get("unit") == params["coverageUnit"]
    )
    value = record["result"]["value"]
    if value.get("evaluatedFindings") != len(findings):
        errors.append("invalid: evaluated_findings_readback_mismatch")
    if value.get("coverageComplete") != coverage_complete:
        errors.append("invalid: coverage_complete_readback_mismatch")
    expected_score = None if run["run"]["status"] != "completed" else str(violations)
    if value.get("score", {}).get("value") != expected_score:
        errors.append("invalid: score_readback_mismatch")
    if violations:
        expected_outcome = "contradicted"
    elif indeterminate or not coverage_complete:
        expected_outcome = "inconclusive"
    else:
        expected_outcome = "satisfied"
    if record["decision"]["outcome"] != expected_outcome:
        errors.append("invalid: score_outcome_inconsistent")
    return errors


def _verify_mcp(record: JsonObject, records: dict[str, JsonObject], policies: Any) -> list[str]:
    errors: list[str] = []
    value = record["result"]["value"]
    if record["kind"] == "run":
        tools = value.get("tools", [])
        names = [tool["name"] for tool in tools]
        if names != sorted(names) or len(names) != len(set(names)):
            errors.append("invalid: tools_order_or_duplicate")
        findings = value.get("findings", [])
        keys = [(finding["tool"], finding["rule"]) for finding in findings]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            errors.append("invalid: findings_order_or_duplicate")
        assessed = {tool["name"] for tool in tools if tool["assessment"] == "assessed"}
        for finding in findings:
            if finding["tool"] not in assessed:
                errors.append("invalid: finding_tool_unassessed")
        summary = value.get("summary", {})
        if summary.get("toolsEnumerated") != len(tools):
            errors.append("invalid: summary_tools_enumerated")
        if summary.get("toolsAssessed") != len(assessed):
            errors.append("invalid: summary_tools_assessed")
        if summary.get("findingsTotal") != len(findings):
            errors.append("invalid: summary_findings_total")
        if value.get("score", {}).get("value") != str(len(findings)):
            errors.append("invalid: score_readback_mismatch")
        coverage = record["run"].get("coverage", {})
        if coverage.get("examined") != len(assessed):
            errors.append("invalid: coverage_readback_mismatch")
        if value.get("enumeration", {}).get("complete"):
            if coverage.get("total") != len(tools):
                errors.append("invalid: coverage_total_mismatch")
        elif coverage.get("total") is not None:
            errors.append("invalid: coverage_total_mismatch")
        ruleset = value.get("ruleset")
        if ruleset is not None and not any(
            item.get("role") == "ruleset" and item.get("digest") == ruleset.get("digest")
            for item in record["run"].get("inputs", [])
        ):
            errors.append("invalid: ruleset_input_mismatch")
        if value.get("inventoryDigest") is not None and not any(
            item.get("role") == "inventory" and item.get("digest") == value.get("inventoryDigest")
            for item in record.get("evidence", [])
        ):
            errors.append("invalid: inventory_evidence_missing")
        return errors

    run = records.get(record["observations"][0]["id"])
    if run is None:
        return errors
    run_value = run["result"]["value"]
    if record["decision"].get("coverage") != run["run"].get("coverage"):
        errors.append("invalid: coverage_readback_mismatch")
    if value.get("coverage") != run["run"].get("coverage"):
        errors.append("invalid: coverage_readback_mismatch")
    params = record["policy"]["parameters"]
    if value.get("rulesetDigest") != params["ruleset"]["digest"]:
        errors.append("invalid: ruleset_digest_mismatch")
    predicate = value.get("predicate")
    if predicate == "no_high_severity_findings":
        fail_on = params["failOn"]
        severity_rank = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
        violating = [
            finding
            for finding in run_value.get("findings", [])
            if severity_rank[finding["severity"]] >= severity_rank[fail_on]
            and finding["tool"] not in params["allowedTools"]
            and finding["rule"] not in params["allowedRules"]
        ]
        expected_outcome = "contradicted" if violating else "satisfied"
        if value.get("violatingFindings") != violating:
            errors.append("invalid: readback_mismatch")
        if value.get("violatingTools") != sorted({finding["tool"] for finding in violating}):
            errors.append("invalid: readback_mismatch")
        expected_score = str(len(violating)) if violating else "0"
        if value.get("score", {}).get("value") != expected_score:
            errors.append("invalid: score_readback_mismatch")
        assessed = [
            tool
            for tool in run_value["tools"]
            if tool["assessment"] == "assessed" and tool["name"] not in params["allowedTools"]
        ]
        if value.get("evaluatedTools") != len(assessed):
            errors.append("invalid: readback_mismatch")
        if record["decision"]["outcome"] != expected_outcome:
            errors.append("invalid: score_outcome_inconsistent")
    return errors


def _verify_skills(record: JsonObject, records: dict[str, JsonObject], policies: Any) -> list[str]:
    errors: list[str] = []
    value = record["result"]["value"]
    if record["kind"] == "run":
        if value.get("bundle", {}).get("digest") != record["subjects"][0]["digest"]:
            errors.append("invalid: bundle_digest_mismatch")
        if value.get("coverage", {}).get("files") != record["run"].get("coverage"):
            errors.append("invalid: coverage_readback_mismatch")
        if value.get("score", {}).get("value") != len(value.get("findings", [])):
            errors.append("invalid: score_readback_mismatch")
        if "static_inspection_only" not in value.get("limitations", []):
            errors.append("invalid: limitation_required")
        declared = value.get("permissions", {}).get("declared", [])
        if declared != sorted(set(declared)):
            errors.append("invalid: permissions_not_sorted_unique")
        return errors

    run = records.get(record["observations"][0]["id"])
    if run is None:
        return errors
    if value.get("bundleDigest") != record["subjects"][0]["digest"]:
        errors.append("invalid: bundle_digest_mismatch")
    if value.get("bundleDigest") != run["result"]["value"]["bundle"]["digest"]:
        errors.append("invalid: bundle_digest_mismatch")
    if record["issuer"] != run["issuer"]:
        errors.append("invalid: run_binding_mismatch")
    if record["decision"].get("coverage") != run["run"].get("coverage"):
        errors.append("invalid: coverage_readback_mismatch")
    predicate = record["claim"]["predicate"]
    params = record["policy"]["parameters"]
    if predicate == "urn:aibom:skills:predicate:no-denied-permission:1":
        declared = set(run["result"]["value"]["permissions"]["declared"])
        denied = set(params["denied"])
        violations = sorted(declared & denied)
        if value.get("deniedPermissions") != violations:
            errors.append("invalid: denied_permissions_readback_mismatch")
        if value.get("score", {}).get("value") != len(violations):
            errors.append("invalid: score_readback_mismatch")
        expected_outcome = "contradicted" if violations else "satisfied"
        if record["decision"]["outcome"] != expected_outcome:
            errors.append("invalid: score_outcome_inconsistent")
    return errors


def _verify_benchmark(
    record: JsonObject, records: dict[str, JsonObject], policies: Any
) -> list[str]:
    errors: list[str] = []
    value = record["result"]["value"]
    if record["kind"] == "run":
        subject_binding = value.get("subject", {})
        if subject_binding.get("digest") != record["subjects"][0]["digest"]:
            errors.append("invalid: subject_binding_mismatch")
        counts = value.get("sampleCounts", {})
        if counts.get("attempted") != counts.get("scored", 0) + counts.get("failed", 0):
            errors.append("invalid: sample_counts_attempted")
        total = counts.get("total")
        if total is not None:
            if (
                counts.get("skipped") is None
                or total != counts.get("attempted", 0) + counts["skipped"]
            ):
                errors.append("invalid: sample_counts_total")
        elif counts.get("skipped") is not None:
            errors.append("invalid: sample_counts_skipped")
        coverage = record["run"].get("coverage", {})
        if coverage.get("examined") != counts.get("scored") or coverage.get("total") != total:
            errors.append("invalid: coverage_readback_mismatch")
        if coverage.get("unit") != "samples":
            errors.append("invalid: coverage_unit_mismatch")
        if record["run"]["status"] == "completed" and not value.get("metrics"):
            errors.append("invalid: metrics_required")
        for metric in value.get("metrics", []):
            if metric.get("sampleCount", 0) > counts.get("scored", 0):
                errors.append("invalid: metric_sample_count")
            if metric.get("value") is not None and metric.get("sampleCount", 0) < 1:
                errors.append("invalid: metric_sample_count")
        return errors

    run = records.get(record["observations"][0]["id"])
    if run is None:
        return errors
    run_value = run["result"]["value"]
    binding = value.get("binding", {})
    for key in ("benchmark", "harness", "method", "dataset"):
        if binding.get(key) != run_value.get(key):
            errors.append("invalid: binding_readback_mismatch")
    if binding.get("subject") != run_value.get("subject"):
        errors.append("invalid: binding_readback_mismatch")
    if binding.get("configurationDigest") != run_value.get("configuration", {}).get("digest"):
        errors.append("invalid: binding_readback_mismatch")
    selector = value.get("metric", {})
    matches = [
        metric
        for metric in run_value.get("metrics", [])
        if all(metric.get(key) == selector.get(key) for key in ("name", "slice", "aggregation"))
    ]
    if len(matches) != 1:
        errors.append("invalid: metric_selection")
        return errors
    metric = matches[0]
    if value.get("score") != {"value": metric["value"], "unit": metric["unit"]}:
        errors.append("invalid: score_readback_mismatch")
    if record["decision"].get("coverage") != run["run"].get("coverage"):
        errors.append("invalid: coverage_readback_mismatch")
    predicate = record["claim"]["predicate"]
    params = record["policy"]["parameters"]
    if (
        metric["value"] is None
        or params["direction"] != metric["direction"]
        or params["unit"] != metric["unit"]
    ):
        expected = "inconclusive"
    else:
        score = _decimal(metric["value"])
        threshold = _decimal(params["threshold"])
        if predicate == "urn:aibom:benchmark:predicate:metric_at_least:1":
            expected = "satisfied" if score >= threshold else "contradicted"
        elif predicate == "urn:aibom:benchmark:predicate:metric_at_most:1":
            expected = "satisfied" if score <= threshold else "contradicted"
        else:
            expected = "inconclusive"
    if record["decision"]["outcome"] != expected:
        errors.append("invalid: score_outcome_inconsistent")
    if value.get("state") == "evaluated" and expected == "inconclusive":
        errors.append("invalid: state_outcome_inconsistent")
    return errors


DOMAIN_CHECKERS = {
    "lineage": _verify_lineage,
    "licence": _verify_licence,
    "cve": _verify_cve,
    "mcp": _verify_mcp,
    "skills": _verify_skills,
    "benchmark": _verify_benchmark,
}


def verify_artifact_store(fixtures: FixtureSet) -> None:
    """Verify the offline artifact store covers every digest a fixture references."""
    errors: list[str] = []
    index = fixtures.artifact_index
    indexed = {item["digest"]["value"]: item for item in index.get("artifacts", [])}
    for hex_value, data in fixtures.artifacts.items():
        if hex_value not in indexed:
            errors.append(f"artifact {hex_value} missing from artifact index")
            continue
        if sha256_digest(data)["value"] != hex_value:
            errors.append(f"artifact {hex_value} bytes do not match its digest")
        if indexed[hex_value]["bytes"] != len(data):
            errors.append(f"artifact {hex_value} length mismatch")
    for hex_value in indexed:
        if hex_value not in fixtures.artifacts:
            errors.append(f"indexed artifact {hex_value} has no bytes")

    required: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            if set(value) == {"alg", "value"} and value.get("alg") == "sha256":
                required.add(value["value"])
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    for record in fixtures.valid.values():
        collect(record)
    missing = sorted(required - set(fixtures.artifacts))
    if missing:
        errors.append("referenced artifacts missing from store: " + ", ".join(missing))
    if errors:
        raise VerificationError("\n".join(errors))


def verify_contract_semantics(contracts: dict[str, Any]) -> None:
    """Every contract artifact must carry the complete machine decision rules."""
    errors: list[str] = []
    for domain, artifact in contracts.items():
        semantics = artifact.document.get("semantics")
        if not isinstance(semantics, dict):
            errors.append(f"{domain}: missing semantics")
            continue
        for key in (
            "claims",
            "policyParameters",
            "procedure",
            "scopeDefinitions",
            "consistencyRules",
        ):
            if not semantics.get(key):
                errors.append(f"{domain}: semantics.{key} is empty")
    if errors:
        raise VerificationError("\n".join(errors))


def verify_registry(
    registry: JsonObject,
    schemas: dict[str, JsonObject],
    schema_digests: dict[str, dict[str, str]],
    contracts: dict[str, Any],
) -> None:
    errors = _schema_errors(schemas["registry.schema.json"], registry)
    if errors:
        raise VerificationError("registry schema:\n" + "\n".join(errors))
    body = {key: value for key, value in registry.items() if key != "id"}
    expected_id = content_digest(body)
    if registry["id"] != f"{expected_id['alg']}:{expected_id['value']}":
        raise VerificationError("registry id does not match its canonical body")
    seen: set[tuple[str, str, str]] = set()
    ordering: list[tuple[Any, ...]] = []
    for entry in registry["entries"]:
        key = (entry["type"], entry["version"], entry["kind"])
        if key in seen:
            raise VerificationError(f"duplicate registry entry: {key}")
        seen.add(key)
        filename = SCHEMA_FILENAMES.get((_domain_for_result_type(entry["type"]), entry["kind"]))
        if filename is None:
            raise VerificationError(f"registry entry has unknown result type: {entry['type']}")
        if entry["schema"]["digest"] != schema_digests[filename]:
            raise VerificationError(f"registry schema digest mismatch for {key}")
        contract_ref = entry["contracts"][0]
        domain = _domain_for_result_type(entry["type"])
        assert domain is not None
        if contract_ref["digest"] != contracts[domain].digest.to_dict():
            raise VerificationError(f"registry contract digest mismatch for {key}")
        major, minor = (int(part) for part in entry["version"].split("."))
        ordering.append((entry["type"].encode(), (major, minor), entry["kind"]))
    if ordering != sorted(ordering):
        raise VerificationError("registry entries are not in canonical order")
    if len(registry["entries"]) != 2 * len(DOMAIN_NAMES):
        raise VerificationError("registry does not cover all six contracts and two kinds")


def verify_fixtures(
    fixtures: FixtureSet,
    schemas: dict[str, JsonObject],
    schema_digests: dict[str, dict[str, str]],
    contracts: dict[str, Any],
    policies: dict[str, tuple[bytes, dict[str, str]]],
) -> None:
    errors: list[str] = []
    all_records = {**fixtures.valid, **fixtures.invalid}
    by_id = {record["id"]: record for record in all_records.values() if "id" in record}

    for path, record in fixtures.valid.items():
        domain = path.split("/", 1)[0]
        if domain == "core":
            continue
        if record.get("id") != _recompute(record):
            errors.append(f"{path}: id mismatch")
        envelope_errors = _schema_errors(schemas["envelope.schema.json"], record)
        if envelope_errors:
            errors.append(f"{path}: envelope: {envelope_errors[0]}")
            continue
        kind = record["kind"]
        result_type = record["result"]["type"]
        domain = _domain_for_result_type(result_type)
        if domain is None:
            errors.append(f"{path}: unknown result type in valid fixture")
            continue
        payload_schema = schemas[f"{domain}-{kind}.schema.json"]
        payload_errors = _schema_errors(payload_schema, record["result"]["value"])
        if payload_errors:
            errors.append(f"{path}: payload: {payload_errors[0]}")
        semantic = verify_record_semantics(
            record,
            records=by_id,
            schema_digests=schema_digests,
            contracts=contracts,
            policies=policies,
        )
        if semantic:
            errors.append(f"{path}: semantic: {'; '.join(semantic)}")

    for entry in fixtures.index["invalid"]:
        path = entry["file"]
        layer = entry["layer"]
        if path in fixtures.raw_invalid:
            try:
                loads(fixtures.raw_invalid[path])
            except CanonicalError:
                continue
            errors.append(f"{path}: expected parse failure")
            continue
        try:
            record = fixtures.invalid[path]
        except KeyError:
            errors.append(f"{path}: invalid fixture missing from authored set")
            continue
        if layer == "id":
            if verify_record_id(record):
                errors.append(f"{path}: expected id failure")
            continue
        if layer == "envelope":
            if not _schema_errors(schemas["envelope.schema.json"], record):
                errors.append(f"{path}: expected envelope failure")
            continue
        if layer == "schema":
            result_type = record["result"]["type"]
            domain = _domain_for_result_type(result_type)
            kind = record["kind"]
            assert domain is not None
            if not _schema_errors(
                schemas[f"{domain}-{kind}.schema.json"], record["result"]["value"]
            ):
                errors.append(f"{path}: expected payload-schema failure")
            continue
        if layer == "contract":
            semantic = verify_record_semantics(
                record,
                records=by_id,
                schema_digests=schema_digests,
                contracts=contracts,
                policies=policies,
            )
            if not semantic:
                errors.append(f"{path}: expected contract-layer failure")
                continue
            reason = entry["reason"]
            if reason != "additionalProperties" and not any(reason in item for item in semantic):
                errors.append(f"{path}: expected reason {reason}, got {'; '.join(semantic)}")
            continue
        errors.append(f"{path}: unknown invalid layer {layer}")

    if errors:
        raise VerificationError("\n".join(errors))


def _recompute(record: JsonObject) -> str:
    body = {key: value for key, value in record.items() if key != "id"}
    digest = content_digest(body)
    return f"{digest['alg']}:{digest['value']}"


CONTRACT_EXAMPLE_FILES = {
    "lineage.md": "lineage",
    "licence.md": "licence",
    "cve.md": "cve",
    "mcp.md": "mcp",
    "skills.md": "skills",
    "benchmark.md": "benchmark",
}


def verify_contract_examples(docs_dir: Path) -> int:
    """Verify every complete record example in docs/records/contracts/*.md.

    Returns the number of verified record examples. Fragments without an
    envelope or id are skipped. Illustrative non-record digests are not
    resolved, but record ids, result types, contract ids, and intra-document
    observation references are checked.
    """
    errors: list[str] = []
    checked = 0
    for filename, domain in CONTRACT_EXAMPLE_FILES.items():
        path = docs_dir / filename
        text = path.read_text(encoding="utf-8")
        records: dict[str, JsonObject] = {}
        pending_refs: list[tuple[str, str]] = []
        for index, match in enumerate(
            re.finditer(r"```json\n(.*?)\n```", text, re.DOTALL), start=1
        ):
            try:
                value = loads(match.group(1))
            except CanonicalError as exc:
                errors.append(f"{filename} block {index}: invalid JSON: {exc}")
                continue
            if not isinstance(value, dict) or "envelope" not in value:
                continue
            if "id" not in value:
                continue
            label = f"{filename} block {index}"
            if value.get("kind") not in ("run", "decision"):
                errors.append(f"{label}: invalid kind")
                continue
            if value.get("envelope") != "urn:aibom:assessment-record:1":
                errors.append(f"{label}: wrong envelope")
            if value.get("id") != _recompute(value):
                errors.append(f"{label}: record id mismatch")
            result_type = value.get("result", {}).get("type")
            expected_types = {
                "run": RUN_RESULT_TYPES[domain],
                "decision": DECISION_RESULT_TYPES[domain],
            }
            if result_type != expected_types[value["kind"]]:
                errors.append(f"{label}: result type {result_type!r} does not match {domain}")
            contract = value.get("contract")
            if value["kind"] == "decision":
                if contract is None:
                    errors.append(f"{label}: decision has no contract")
                elif contract.get("id") != CONTRACT_IDS[domain]:
                    errors.append(f"{label}: wrong contract id")
            if contract is not None and contract.get("version") != "1.0":
                errors.append(f"{label}: contract version is not 1.0")
            for ref in value.get("observations", []):
                pending_refs.append((label, ref["id"]))
            records[value["id"]] = value
            checked += 1
        for label, ref in pending_refs:
            if ref not in records:
                errors.append(f"{label}: observation {ref} does not resolve in this document")
    if errors:
        raise VerificationError("\n".join(errors))
    return checked


def build_all_artifacts() -> dict[str, Any]:
    """Build every generated artifact in memory."""
    from pbench.records.authoring.fixtures import reset_artifact_store

    schemas = all_schemas()
    schema_digests = verify_schemas(schemas)
    reset_artifact_store()
    contracts = build_contracts(schema_digests)
    policies = build_policies()
    registry, registry_bytes = build_registry(schema_digests, contracts)
    from pbench.records.authoring.fixtures import build_fixtures

    fixtures = build_fixtures(contracts, schema_digests, policies)
    from pbench.records.authoring.fixtures import (
        FixtureSet,
        artifact_index,
        artifact_store,
        register_artifact_bytes,
        reset_artifact_store,
    )

    # The fixture builders register fixture evidence as they author it. Add
    # the generated schema/contract/policy bytes so the same store can resolve
    # every reference offline, then refresh the fixture artifact index.
    for schema in schemas.values():
        register_artifact_bytes(normalise_json_bytes(schema))
    for artifact in contracts.values():
        register_artifact_bytes(artifact.body)
    for data, _ in policies.values():
        register_artifact_bytes(data)
    register_artifact_bytes(registry_bytes)
    fixtures = FixtureSet(
        valid=fixtures.valid,
        invalid=fixtures.invalid,
        raw_invalid=fixtures.raw_invalid,
        index=fixtures.index,
        artifacts=artifact_store(),
        artifact_index=artifact_index(),
    )
    return {
        "schemas": schemas,
        "schema_digests": schema_digests,
        "contracts": contracts,
        "policies": policies,
        "registry": registry,
        "registry_bytes": registry_bytes,
        "fixtures": fixtures,
    }


def verify_all(artifacts: dict[str, Any], docs_dir: Path) -> int:
    """Run all generated-artifact checks. Returns contract examples checked."""
    schemas = artifacts["schemas"]
    schema_digests = artifacts["schema_digests"]
    contracts = artifacts["contracts"]
    policies = artifacts["policies"]
    verify_contract_semantics(contracts)
    verify_registry(artifacts["registry"], schemas, schema_digests, contracts)
    verify_fixtures(artifacts["fixtures"], schemas, schema_digests, contracts, policies)
    verify_artifact_store(artifacts["fixtures"])
    return verify_contract_examples(docs_dir)

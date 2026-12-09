#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "jsonschema>=4.23",
#   "rfc8785>=0.1.4",
# ]
# ///
"""Validate the evidence record pack.

Checks the eight record schemas and the vendored CycloneDX 1.6 schema, every
fixture, the invalid fixtures' intended failures, every record id under RFC
8785, the in-toto attestation and DSSE envelope, the CycloneDX attachment
records, the catalogue comparability class, the immutable record kinds, the
edge inverse, the query outputs, the calibration/gallery split, the manifest
authority and rights, the measurement-schema equality and the three gate reads.
Prints a summary and exits non-zero on failure.

Run with: uv run provenancebench/records/check.py
"""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import rfc8785
from jsonschema import Draft7Validator, Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parent

SCHEMA_NAMES = (
    "core",
    "lineage",
    "catalogue-row",
    "edge",
    "query",
    "calibration",
    "manifest",
    "subject",
)

VALID_FIXTURES: dict[str, tuple[str, ...]] = {
    "fixtures/valid/run-licence.json": ("core",),
    "fixtures/valid/decision-licence.json": ("core",),
    "fixtures/valid/catalogue-row.json": ("core", "catalogue-row"),
    "fixtures/valid/subject.json": ("core", "subject"),
    "fixtures/valid/edge.json": ("core", "edge"),
    "fixtures/valid/edge-prior.json": ("core", "edge"),
    "fixtures/valid/edge-derivation.json": ("core", "edge"),
    "fixtures/valid/query.json": ("core", "query"),
    "fixtures/valid/calibration.json": ("core", "calibration"),
    "fixtures/valid/manifest.json": ("core", "manifest"),
    "fixtures/cases/case-1.json": ("core", "lineage"),
    "fixtures/cases/case-2.json": ("core", "lineage"),
    "fixtures/cases/case-3.json": ("core", "lineage"),
    "fixtures/cases/run-1.json": ("core", "lineage"),
    "fixtures/cases/run-2.json": ("core", "lineage"),
    "fixtures/cases/run-3.json": ("core", "lineage"),
    "fixtures/cases/withdrawn-case-1.json": ("core", "lineage"),
}

INVALID_FIXTURES: tuple[tuple[str, str, tuple[str | int, ...], str, str], ...] = (
    (
        "fixtures/invalid/decision-without-issuer.json",
        "core",
        (),
        "required",
        "issuer",
    ),
    (
        "fixtures/invalid/record-with-bad-status.json",
        "core",
        ("status",),
        "enum",
        "unknown",
    ),
    (
        "fixtures/invalid/catalogue-row-without-class.json",
        "catalogue-row",
        ("payload", "value"),
        "required",
        "comparabilityClass",
    ),
    (
        "fixtures/invalid/decision-without-inputs.json",
        "lineage",
        (),
        "required",
        "inputs",
    ),
    (
        "fixtures/invalid/reference-set-wrong-digest.json",
        "lineage",
        ("inputs",),
        "contains",
        "does not contain",
    ),
    (
        "fixtures/invalid/short-sha256.json",
        "core",
        ("subjects", 0, "digest", "sha256"),
        "pattern",
        "does not match",
    ),
    (
        "fixtures/invalid/candidate-role-subject.json",
        "lineage",
        ("subjects", 2, "role"),
        "const",
        "tested",
    ),
    (
        "fixtures/invalid/edge-with-derivative.json",
        "edge",
        ("payload", "value", "relation"),
        "enum",
        "derivative",
    ),
    (
        "fixtures/invalid/query-with-unknown.json",
        "query",
        ("payload", "value", "outputs", "nearest", "status"),
        "enum",
        "UNKNOWN",
    ),
    (
        "fixtures/invalid/calibration-without-null.json",
        "calibration",
        ("payload", "value"),
        "required",
        "nullDistribution",
    ),
    (
        "fixtures/invalid/manifest-without-authority.json",
        "manifest",
        ("payload", "value"),
        "required",
        "authority",
    ),
    (
        "fixtures/invalid/subject-without-copy-digest.json",
        "subject",
        ("payload", "value", "digest"),
        "required",
        "copy1",
    ),
)


RECORD_KINDS: dict[str, tuple[str, str, str]] = {
    "subject": ("fixtures/valid/subject.json", "finding", "urn:aibom:model-copy:1"),
    "measurement": (
        "fixtures/valid/catalogue-row.json",
        "run",
        "urn:aibom:fingerprint-row:1",
    ),
    "edge": ("fixtures/valid/edge.json", "finding", "urn:aibom:edge:1"),
    "query": ("fixtures/valid/query.json", "run", "urn:aibom:catalogue-query:1"),
    "calibration": (
        "fixtures/valid/calibration.json",
        "finding",
        "urn:aibom:calibration:1",
    ),
    "manifest": (
        "fixtures/valid/manifest.json",
        "finding",
        "urn:aibom:generation-manifest:1",
    ),
}

EDGE_RELATIONS = {"base_model", "fine_tuned_from", "member_of"}
INVERSE_RELATIONS = {
    "base_model": "has_base_model",
    "fine_tuned_from": "has_fine_tuned_copy",
    "member_of": "has_member",
}
QUERY_OUTPUTS = ("nearest", "parents", "path", "root", "family")
OUTPUT_STATUSES = {"ok", "absent", "insufficient"}
CONSENT_VALUES = {"granted", "not_granted", "unknown"}
REDISTRIBUTION_VALUES = {"permitted", "prohibited", "unknown"}


def parse_count(value: Any) -> int | None:
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def nested_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        found.update(value)
        for item in value.values():
            found |= nested_keys(item)
    elif isinstance(value, list):
        for item in value:
            found |= nested_keys(item)
    return found


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def seal(record: dict[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "id"}
    return hashlib.sha256(rfc8785.dumps(body)).hexdigest()


def is_record(doc: Any) -> bool:
    return isinstance(doc, dict) and doc.get("v") == "1" and "id" in doc and "kind" in doc


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def gate_read(
    decision: dict[str, Any],
    records: dict[str, dict[str, Any]],
    withdrawn: set[str],
    now: datetime,
) -> tuple[str, str]:
    """Read one decision the way a gate would, without claiming authentication."""
    if decision.get("id") in withdrawn or decision.get("status") == "withdrawn":
        return "hold", "decision_withdrawn"
    if decision.get("status") != "recorded":
        return "hold", f"status_{decision.get('status')}"
    expires = decision.get("expires")
    if expires is not None and parse_timestamp(expires) <= now:
        return "hold", "decision_expired"
    for cited in decision.get("evidence", []):
        cited_record = records.get(cited)
        if cited_record is None:
            return "hold", "evidence_unresolved"
        status = cited_record.get("status")
        if status == "withdrawn":
            return "hold", "evidence_withdrawn"
        if status != "recorded":
            return "hold", f"evidence_{status}"
    outcome = decision.get("outcome")
    if outcome == "satisfied":
        return "pass", "satisfied"
    if outcome == "contradicted":
        return "fail", "contradicted"
    return "hold", "inconclusive"


def main() -> int:
    failures: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    schemas = {name: load(ROOT / "schema" / f"{name}.schema.json") for name in SCHEMA_NAMES}
    for name, schema in schemas.items():
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            failures.append(f"{name} schema is not valid 2020-12: {exc.message}")

    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()
    )
    validators = {
        name: Draft202012Validator(
            schema,
            registry=registry,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )
        for name, schema in schemas.items()
    }

    cdx_schema = load(ROOT / "schema" / "cdx-1.6.schema.json")
    require(
        cdx_schema.get("$id") == "http://cyclonedx.org/schema/bom-1.6.schema.json",
        "cdx schema: $id is not the CycloneDX 1.6 schema id",
    )
    require(
        str(cdx_schema.get("$schema", "")).startswith("http://json-schema.org/draft-07/schema"),
        "cdx schema: dialect is not draft-07",
    )
    try:
        Draft7Validator.check_schema(cdx_schema)
    except SchemaError as exc:
        failures.append(f"cdx schema is not valid draft-07: {exc.message}")
    cdx_validator = Draft7Validator(cdx_schema, format_checker=Draft7Validator.FORMAT_CHECKER)

    mapped = set(VALID_FIXTURES)
    mapped.update(rel for rel, *_ in INVALID_FIXTURES)
    on_disk = {path.relative_to(ROOT).as_posix() for path in (ROOT / "fixtures").rglob("*.json")}
    require(
        mapped == on_disk,
        f"fixture matrix mismatch: {sorted(mapped ^ on_disk)}",
    )

    valid_files = 0
    valid_runs = 0
    fixture_ids = 0
    for rel, profiles in VALID_FIXTURES.items():
        path = ROOT / rel
        doc = load(path)
        valid_files += 1
        fixture_ids += 1
        file_ok = is_record(doc)
        require(file_ok, f"{rel}: not a record")
        if file_ok:
            actual = seal(doc)
            file_ok = actual == doc["id"]
            require(file_ok, f"{rel}: id is {doc['id']}, reseal gives {actual}")
        for profile in profiles:
            valid_runs += 1
            errors = list(validators[profile].iter_errors(doc))
            file_ok = file_ok and not errors
            require(not errors, f"{rel}: invalid against {profile}: {errors[:2]}")
        print(f"{'ok' if file_ok else 'FAIL':4}  {rel}  ({', '.join(profiles)})")

    invalid_files = 0
    for rel, profile, pointer, keyword, token in INVALID_FIXTURES:
        path = ROOT / rel
        doc = load(path)
        invalid_files += 1
        fixture_ids += 1
        id_ok = is_record(doc)
        require(id_ok, f"{rel}: not a record")
        if id_ok:
            actual = seal(doc)
            id_ok = actual == doc["id"]
            require(id_ok, f"{rel}: id is {doc['id']}, reseal gives {actual}")
        errors = list(validators[profile].iter_errors(doc))
        require(bool(errors), f"{rel}: expected {profile} to reject it")
        intended = any(
            list(error.absolute_path) == list(pointer)
            and error.validator == keyword
            and token in error.message
            for error in errors
        )
        require(
            intended,
            f"{rel}: no {keyword} error for {token!r} at {list(pointer)}",
        )
        verdict = "ok" if errors and intended and id_ok else "FAIL"
        print(f"{verdict:4}  {rel}  (expected {keyword} {token!r} at {list(pointer)})")

    catalogue_start = len(failures)
    catalogue = load(ROOT / "fixtures/valid/catalogue-row.json")
    row_value = catalogue["payload"]["value"]
    row_execution = catalogue["execution"]
    row_method = row_execution["method"]
    class_key = {
        "method": {
            "id": row_method["id"],
            "version": row_method["version"],
            "codeDigest": row_method["codeDigest"],
        },
        # The sealed class key carries each reference as its digest wrapper.
        "readPlan": {"digest": row_value["readPlan"]["ref"]["digest"]},
        "numericStackId": row_execution["environment"]["numericStackId"],
        "configDigest": {"digest": row_execution["config"]["digest"]},
        "fpKind": row_value["fpKind"],
        "measurementSchemas": sorted(
            (
                {"tier": item["tier"], "schema": item["schema"]}
                for item in row_value["measurementSchemas"]
            ),
            key=lambda item: (item["tier"], item["schema"]),
        ),
        "calibrationDomain": {"digest": row_value["calibration"]["domain"]["digest"]},
    }
    class_digest = hashlib.sha256(rfc8785.dumps(class_key)).hexdigest()
    require(
        class_digest == row_value.get("comparabilityClass"),
        f"catalogue row: comparabilityClass {row_value.get('comparabilityClass')!r} "
        f"does not recompute to {class_digest}",
    )
    print(
        f"{'ok' if len(failures) == catalogue_start else 'FAIL':4}  "
        "fixtures/valid/catalogue-row.json  (comparability class)"
    )

    records_start = len(failures)
    records_by_kind: dict[str, dict[str, Any]] = {}
    for kind_name, (rel, expected_kind, expected_type) in RECORD_KINDS.items():
        record = load(ROOT / rel)
        require(
            record.get("kind") == expected_kind,
            f"{kind_name}: kind is {record.get('kind')!r}, expected {expected_kind!r}",
        )
        payload_type = record.get("payload", {}).get("type")
        require(
            payload_type == expected_type,
            f"{kind_name}: payload.type is {payload_type!r}, expected {expected_type!r}",
        )
        records_by_kind[kind_name] = record

    pack_records: dict[str, dict[str, Any]] = {}
    for rel in VALID_FIXTURES:
        record = load(ROOT / rel)
        pack_records[record["id"]] = record
    for path in sorted((ROOT / "fixtures/cases").glob("*.json")):
        record = load(path)
        pack_records[record["id"]] = record
    for kind_name in ("subject", "edge", "calibration", "manifest"):
        for cited in records_by_kind[kind_name].get("evidence", []):
            require(
                cited in pack_records,
                f"{kind_name}: evidence {cited[:12]} does not resolve",
            )

    print(
        f"{'ok' if len(failures) == records_start else 'FAIL':4}  "
        f"record kinds  ({', '.join(RECORD_KINDS)})"
    )

    subject_start = len(failures)
    subject_record = records_by_kind["subject"]
    subject_value = subject_record["payload"]["value"]
    subject_copy = next(
        item for item in subject_record["subjects"] if item.get("type") == "urn:aibom:rep:copy1"
    )
    require(
        subject_copy["digest"]["pk1"] == subject_value["digest"]["pk1"]
        and subject_copy["digest"]["ws1"] == subject_value["digest"]["ws1"]
        and subject_copy["digest"]["copy1"] == subject_value["digest"]["copy1"]
        and subject_copy["digest"]["sha256"] == subject_value["modelManifestSha256"],
        "subject: subjects do not bind the payload pk1/ws1/copy1/manifest digests",
    )
    require("family" not in subject_value, "subject: family is stored as a field")
    require(
        isinstance(subject_value.get("locator"), dict)
        and bool(subject_value["locator"].get("repo"))
        and bool(subject_value["locator"].get("revision")),
        "subject: repo/revision locator is missing",
    )
    print(
        f"{'ok' if len(failures) == subject_start else 'FAIL':4}  "
        "subject copy  (pk1/ws1/copy1 + model manifest, repo@revision)"
    )

    edge_start = len(failures)
    edge = records_by_kind["edge"]
    edge_prior = load(ROOT / "fixtures/valid/edge-prior.json")
    edge_value = edge["payload"]["value"]
    relation = edge_value["relation"]
    require(relation in EDGE_RELATIONS, f"edge: relation {relation!r} is not canonical")
    require(relation != "derivative", "edge: derivative must not be a stored relation")
    require("derivative" not in nested_keys(edge_value), "edge: stores a derivative field")
    require("inverse" not in nested_keys(edge_value), "edge: stores a derived inverse")
    source = edge_value["source"]
    target = edge_value["target"]
    require(
        source.get("type") == "urn:aibom:rep:copy1",
        "edge: source is not a model copy",
    )
    expected_target = "urn:aibom:rep:family" if relation == "member_of" else "urn:aibom:rep:copy1"
    require(
        target.get("type") == expected_target,
        f"edge: target type {target.get('type')!r} does not fit {relation}",
    )
    expected_source_digest = {
        "pk1": subject_value["digest"]["pk1"],
        "ws1": subject_value["digest"]["ws1"],
        "copy1": subject_value["digest"]["copy1"],
        "sha256": subject_value["modelManifestSha256"],
    }
    require(
        source.get("digest") == expected_source_digest,
        "edge: source does not bind the subject pk1/ws1/copy1/manifest digests",
    )
    require(
        any(item.get("digest") == source.get("digest") for item in edge["subjects"]),
        "edge: no subject carries the source endpoint digest set",
    )
    require(
        any(item.get("digest") == target.get("digest") for item in edge["subjects"]),
        "edge: no subject carries the target endpoint digest set",
    )
    row_copy1 = next(
        item["digest"]["copy1"]
        for item in catalogue["subjects"]
        if "copy1" in item.get("digest", {})
    )
    row_manifest = next(
        item["digest"]["sha256"] for item in catalogue["subjects"] if item.get("role") == "tested"
    )
    require(
        source["digest"]["copy1"] == row_copy1,
        "edge: source copy1 is not the measured row copy1",
    )
    require(
        source["digest"]["sha256"] == row_manifest,
        "edge: source model manifest is not the measured row manifest",
    )
    require("family1" in target.get("digest", {}), "edge: family node has no family digest")
    require(
        edge_prior["id"] in pack_records and edge.get("supersedes") == [edge_prior["id"]],
        "edge: supersedes is not exactly the prior edge in the pack",
    )
    require(
        edge_prior.get("kind") == "finding"
        and edge_prior.get("payload", {}).get("type") == "urn:aibom:edge:1",
        "edge: superseded record is not an edge finding",
    )
    require(
        edge_prior["payload"]["value"]["relation"] in EDGE_RELATIONS,
        "edge: prior relation is not canonical",
    )
    require("issuer" in edge, "edge: no issuer")
    require(bool(edge.get("evidence")), "edge: no evidence ids")
    for cited in edge["evidence"]:
        require(cited in pack_records, f"edge: evidence {cited[:12]} does not resolve")
    inverse_relation = INVERSE_RELATIONS[relation]
    inverse = {"relation": inverse_relation, "source": target, "target": source}
    require(
        inverse["source"] == target and inverse["target"] == source,
        "edge: inverse does not swap the endpoints",
    )
    require(relation != inverse_relation, "edge: inverse relation is not distinct")
    derivation = load(ROOT / "fixtures/valid/edge-derivation.json")
    derivation_value = derivation["payload"]["value"]
    derivation_relation = derivation_value["relation"]
    require(
        derivation_relation in EDGE_RELATIONS,
        f"edge: derivation relation {derivation_relation!r} is not canonical",
    )
    require(
        derivation_value["source"].get("digest") == expected_source_digest,
        "edge: derivation source is not the subject copy",
    )
    require(
        derivation_value["target"].get("type") == "urn:aibom:rep:copy1",
        "edge: derivation target is not a model copy",
    )
    require(
        any(
            item.get("digest") == derivation_value["target"].get("digest")
            for item in derivation["subjects"]
        ),
        "edge: derivation target is not a subject",
    )
    require(
        "inverse" not in nested_keys(derivation_value)
        and "derivative" not in nested_keys(derivation_value),
        "edge: derivation stores its inverse or a derivative",
    )
    print(
        f"{'ok' if len(failures) == edge_start else 'FAIL':4}  "
        f"edge inverse  ({relation} -> {inverse_relation}, "
        f"{derivation_relation} -> {INVERSE_RELATIONS[derivation_relation]})"
    )

    query_start = len(failures)
    query = records_by_kind["query"]
    calibration = records_by_kind["calibration"]
    manifest = records_by_kind["manifest"]
    query_value = query["payload"]["value"]
    require(
        query_value["comparabilityClass"] == row_value["comparabilityClass"],
        "query: comparability class is not the row class",
    )
    query_subject = next(
        item
        for item in query["subjects"]
        if item.get("type") == "urn:aibom:rep:copy1" and "copy1" in item.get("digest", {})
    )
    require(
        query_subject["digest"]["copy1"] == subject_value["digest"]["copy1"]
        and query_subject["digest"]["sha256"] == subject_value["modelManifestSha256"],
        "query: subject is not the model-copy finding",
    )
    require(
        query_value["calibration"] == calibration["id"],
        "query: calibration does not name the calibration finding",
    )
    require(
        query_value["gallery"]["manifest"] == manifest["id"],
        "query: gallery manifest does not name the generation manifest",
    )
    require(
        query_value["gallery"]["generation"] == manifest["payload"]["value"]["generation"],
        "query: gallery generation differs from the manifest",
    )
    require(
        set(query_value["outputs"]) == set(QUERY_OUTPUTS),
        "query: outputs are not the five separate outputs",
    )
    statuses: list[str] = []
    for output_name in QUERY_OUTPUTS:
        output = query_value["outputs"][output_name]
        status = output.get("status")
        statuses.append(f"{output_name}={status}")
        require(
            status in OUTPUT_STATUSES,
            f"query: {output_name} status {status!r} is not ok/absent/insufficient",
        )
        coverage = output.get("coverage", {})
        examined = parse_count(coverage.get("examined"))
        total = parse_count(coverage.get("total"))
        require(bool(coverage), f"query: {output_name} has no coverage")
        if status == "ok":
            require(bool(output.get("results")), f"query: {output_name} ok without results")
        elif status == "absent":
            require(not output.get("results"), f"query: {output_name} absent with results")
        elif status == "insufficient":
            reasons = output.get("reasons", [])
            require(bool(reasons), f"query: {output_name} insufficient without reasons")
            require(
                any(str(reason).startswith("coverage_") for reason in reasons),
                f"query: {output_name} insufficient does not cite coverage",
            )
            require(
                examined is not None and total is not None and examined < total,
                f"query: {output_name} insufficient with complete coverage",
            )
    require("threshold" not in nested_keys(query_value), "query: retrieval stores a threshold")
    require("UNKNOWN" not in json.dumps(query), "query: stores UNKNOWN")
    print(
        f"{'ok' if len(failures) == query_start else 'FAIL':4}  "
        f"query outputs  ({', '.join(statuses)})"
    )

    calibration_start = len(failures)
    calibration_value = calibration["payload"]["value"]
    row_calibration = row_value["calibration"]
    require(
        calibration_value["comparabilityClass"] == row_value["comparabilityClass"],
        "calibration: class is not the row class",
    )
    require(
        calibration_value["method"] == catalogue["execution"]["method"],
        "calibration: method is not the row method",
    )
    require(
        calibration_value["nullDistribution"] == row_calibration["nullDistribution"],
        "calibration: null distribution is not the row null",
    )
    require(
        calibration_value["nEff"] == row_calibration["nEff"],
        "calibration: nEff is not the row nEff",
    )
    require(
        calibration_value["lrMap"] == row_calibration["lrMap"],
        "calibration: LR map is not the row LR map",
    )
    require(
        calibration_value["abstention"] == row_calibration["abstention"],
        "calibration: abstention is not the row band",
    )
    null_digest = calibration_value["nullDistribution"]["ref"]["digest"]
    background_digest = calibration_value["backgroundDistribution"]["ref"]["digest"]
    gallery_digest = calibration_value["galleryPopulation"]["ref"]["digest"]
    require(background_digest != null_digest, "calibration: background equals null")
    require(
        gallery_digest != null_digest and gallery_digest != background_digest,
        "calibration: gallery population equals null or background",
    )
    calibration_coverage = calibration_value.get("coverage", {})
    calibration_examined = parse_count(calibration_coverage.get("examined"))
    calibration_total = parse_count(calibration_coverage.get("total"))
    require(bool(calibration_coverage), "calibration: no coverage")
    require(
        calibration_examined is not None
        and calibration_total is not None
        and calibration_examined <= calibration_total,
        "calibration: coverage counts are missing or inverted",
    )
    print(
        f"{'ok' if len(failures) == calibration_start else 'FAIL':4}  "
        "calibration/gallery  (null, background and gallery digests distinct)"
    )

    manifest_start = len(failures)
    manifest_value = manifest["payload"]["value"]
    authority = manifest_value.get("authority", {})
    require(bool(authority.get("id")), "manifest: no authority id")
    require(manifest_value.get("generation") == "1", "manifest: fixture is not generation 1")
    require(
        manifest_value.get("previousManifest") is None,
        "manifest: generation 1 has a previous manifest",
    )
    rows = manifest_value["rows"]
    classes = manifest_value["classes"]
    require(len(classes) == 1, "manifest: expected one class in the fixture")
    class_entry = classes[0]
    require(
        class_entry["comparabilityClass"] == row_value["comparabilityClass"],
        "manifest: class does not match the row",
    )
    require(
        class_entry["calibration"] == calibration["id"],
        "manifest: class calibration does not name the calibration finding",
    )
    row_ids = [catalogue["id"]]
    row_set_digest = hashlib.sha256(rfc8785.dumps(sorted(row_ids))).hexdigest()
    require(rows["count"] == str(len(row_ids)), "manifest: row count is not the projection")
    require(
        rows["digest"].get("sha256") == row_set_digest,
        "manifest: rows digest is not the projection digest",
    )
    require(
        class_entry["rowDigest"].get("sha256") == row_set_digest,
        "manifest: class row digest is not the projection digest",
    )
    require(
        sum(int(item["rowCount"]) for item in classes) == int(rows["count"]),
        "manifest: class row counts do not sum to the row count",
    )
    distribution = manifest_value["distribution"]
    require(
        set(distribution) == {"source", "mirror"},
        "manifest: distribution is not one source, one mirror",
    )
    require(
        {distribution["source"]["kind"], distribution["mirror"]["kind"]} == {"hf", "oci"},
        "manifest: distribution is not HF/OCI source and mirror",
    )
    require(
        manifest["subjects"][0]["digest"]["sha256"] == rows["digest"]["sha256"],
        "manifest: subject does not bind the row set",
    )
    require(
        not any(item.get("type") == "urn:aibom:rep:manifest" for item in manifest["subjects"]),
        "manifest: a model-file manifest subject is treated as authority",
    )
    for cited in manifest.get("evidence", []):
        require(cited in pack_records, f"manifest: evidence {cited[:12]} does not resolve")
    print(
        f"{'ok' if len(failures) == manifest_start else 'FAIL':4}  "
        "manifest authority  (1 row, 1 class, HF source + OCI mirror)"
    )

    rights_start = len(failures)
    rights = row_value["rights"]
    licence = rights.get("licence", {})
    expression = licence.get("spdxExpression") if isinstance(licence, dict) else None
    require(isinstance(licence, dict), "rights: licence is not typed")
    require(expression is not None, "rights: no SPDX expression")
    require(rights.get("consent") in CONSENT_VALUES, "rights: consent is not typed")
    require(
        rights.get("redistribution") in REDISTRIBUTION_VALUES,
        "rights: redistribution is not typed",
    )
    require(bool(rights.get("evidenceRefs")), "rights: no rights evidence")
    require(
        rights.get("consent") == "granted",
        "rights: row consent does not permit inclusion",
    )
    require(
        rights.get("redistribution") == "permitted",
        "rights: row redistribution does not permit inclusion",
    )
    require(
        manifest_value.get("rights") == rights,
        "manifest: rights are not the catalogue row rights",
    )
    print(
        f"{'ok' if len(failures) == rights_start else 'FAIL':4}  "
        f"rights  ({expression}, {rights.get('consent')}, "
        f"{rights.get('redistribution')})"
    )

    measurement_start = len(failures)
    measured_schemas = {(item["tier"], item["schema"]) for item in row_value["measurements"]}
    declared_schemas = {(item["tier"], item["schema"]) for item in row_value["measurementSchemas"]}
    require(
        measured_schemas == declared_schemas,
        "catalogue row: measurementSchemas do not match measurement schemas",
    )
    require(
        len(declared_schemas) == len(row_value["measurementSchemas"]),
        "catalogue row: duplicate measurementSchemas",
    )
    for fact in row_value.get("lineageEvidence", []):
        require(
            fact.get("relation") in {"base_model", "fine_tuned_from"},
            "catalogue row: lineageEvidence stores a non-canonical relation",
        )
    row_coverage = catalogue.get("coverage", {})
    row_examined = parse_count(row_coverage.get("examined"))
    row_total = parse_count(row_coverage.get("total"))
    require(bool(row_coverage), "catalogue row: no coverage")
    require(
        row_examined is not None and row_total is not None and row_examined <= row_total,
        "catalogue row: coverage counts are missing or inverted",
    )
    print(
        f"{'ok' if len(failures) == measurement_start else 'FAIL':4}  "
        "measurement schemas  (declared equals derived; row coverage present)"
    )

    attestation_start = len(failures)
    case1 = load(ROOT / "fixtures/cases/case-1.json")
    run1 = load(ROOT / "fixtures/cases/run-1.json")
    statement = load(ROOT / "carrier-attestation.json")
    require(
        statement.get("_type") == "https://in-toto.io/Statement/v1",
        "attestation: _type is not in-toto Statement v1",
    )
    require(
        statement.get("predicateType") == "urn:aibom:lineage:1",
        "attestation: predicateType is not urn:aibom:lineage:1",
    )
    predicate = statement.get("predicate", {})
    require(predicate == case1, "attestation: predicate is not case-1")
    if is_record(predicate):
        actual = seal(predicate)
        require(actual == predicate["id"], "attestation: predicate id does not reseal")
    tested = [
        subject
        for subject in predicate.get("subjects", [])
        if subject.get("role") == "tested" and "sha256" in subject.get("digest", {})
    ]
    require(len(tested) == 1, "attestation: predicate needs one tested sha256 subject")
    manifest = tested[0]["digest"]["sha256"] if tested else None
    if manifest is not None:
        subjects = statement.get("subject", [])
        require(
            any(subject.get("digest", {}).get("sha256") == manifest for subject in subjects),
            "attestation: statement subject does not carry the tested manifest sha256",
        )
    require(
        run1["id"] in case1.get("evidence", []),
        "attestation: case-1 decision does not cite run-1",
    )
    require("issuer" in predicate, "attestation: predicate decision has no issuer")
    print(f"{'ok' if len(failures) == attestation_start else 'FAIL':4}  carrier-attestation.json")

    dsse_start = len(failures)
    dsse = load(ROOT / "carrier-dsse.json")
    require(
        dsse.get("payloadType") == "application/vnd.in-toto+json",
        "dsse: payloadType is not application/vnd.in-toto+json",
    )
    encoded_payload = dsse.get("payload")
    payload_bytes: bytes | None = None
    if not isinstance(encoded_payload, str):
        failures.append("dsse: payload is not base64 text")
    else:
        try:
            payload_bytes = base64.b64decode(encoded_payload, validate=True)
        except ValueError as exc:
            failures.append(f"dsse: payload is not valid base64: {exc}")
    require(
        payload_bytes == (ROOT / "carrier-attestation.json").read_bytes(),
        "dsse: payload is not the carrier-attestation.json bytes",
    )
    signatures = dsse.get("signatures", [])
    require(
        isinstance(signatures, list) and len(signatures) == 1,
        "dsse: expected exactly one signature entry",
    )
    if isinstance(signatures, list) and len(signatures) == 1:
        signature = signatures[0]
        require(
            isinstance(signature, dict)
            and isinstance(signature.get("keyid"), str)
            and bool(signature.get("keyid"))
            and isinstance(signature.get("sig"), str)
            and bool(signature.get("sig")),
            "dsse: signature entry does not carry keyid and sig",
        )
    if payload_bytes is not None:
        try:
            dsse_statement = json.loads(payload_bytes)
        except json.JSONDecodeError as exc:
            failures.append(f"dsse: payload is not JSON: {exc}")
        else:
            require(
                dsse_statement.get("_type") == "https://in-toto.io/Statement/v1",
                "dsse: payload is not an in-toto Statement v1",
            )
            require(
                dsse_statement.get("predicate", {}).get("id") == case1["id"],
                "dsse: predicate is not case-1",
            )
            require(
                manifest is not None
                and any(
                    subject.get("digest", {}).get("sha256") == manifest
                    for subject in dsse_statement.get("subject", [])
                ),
                "dsse: Statement subject does not carry the tested manifest sha256",
            )
    print(
        f"{'ok' if len(failures) == dsse_start else 'FAIL':4}  "
        "carrier-dsse.json  (placeholder signature, not authenticated)"
    )

    cdx_start = len(failures)
    cdx = load(ROOT / "carrier-cdx.json")
    cdx_errors = list(cdx_validator.iter_errors(cdx))
    require(not cdx_errors, f"cdx: fails the CycloneDX 1.6 schema: {cdx_errors[:2]}")
    require(cdx.get("bomFormat") == "CycloneDX", "cdx: bomFormat is not CycloneDX")
    require(cdx.get("specVersion") == "1.6", "cdx: specVersion is not 1.6")
    require(
        cdx.get("$schema") == "http://cyclonedx.org/schema/bom-1.6.schema.json",
        "cdx: $schema is not the CycloneDX 1.6 schema",
    )
    attached: dict[str, dict[str, Any]] = {}
    for evidence in cdx.get("declarations", {}).get("evidence", []):
        data = evidence["data"][0]
        attachment = data["contents"]["attachment"]
        require(
            attachment.get("contentType") == "application/json",
            f"cdx: {evidence['bom-ref']} contentType is not application/json",
        )
        require(
            attachment.get("encoding") == "base64",
            f"cdx: {evidence['bom-ref']} encoding is not base64",
        )
        require(
            evidence.get("propertyName") == "aibom:record",
            f"cdx: {evidence['bom-ref']} propertyName is not aibom:record",
        )
        require(
            "proposed, unregistered" in evidence.get("description", ""),
            f"cdx: {evidence['bom-ref']} description does not mark aibom:record as proposed",
        )
        raw = base64.b64decode(attachment["content"], validate=True)
        record = json.loads(raw)
        require(
            raw == rfc8785.dumps(record),
            f"cdx: {evidence['bom-ref']} attachment is not RFC 8785 canonical JSON",
        )
        require(is_record(record), f"cdx: {evidence['bom-ref']} attachment is not a record")
        if is_record(record):
            actual = seal(record)
            require(actual == record["id"], f"cdx: {evidence['bom-ref']} id does not reseal")
            require(
                evidence["bom-ref"] == f"aibom-evidence-{record['id']}",
                f"cdx: {evidence['bom-ref']} bom-ref does not name its record id",
            )
            errors = list(validators["lineage"].iter_errors(record))
            require(not errors, f"cdx: {evidence['bom-ref']} fails lineage schema: {errors[:2]}")
            attached[record["id"]] = record

    decision = attached.get(case1["id"])
    require(decision == case1, "cdx: case-1 decision is not attached")
    if decision is not None:
        for cited in decision.get("evidence", []):
            require(cited in attached, f"cdx: cited evidence {cited[:12]} is not attached")
        require(
            attached.get(run1["id"]) == run1,
            "cdx: cited run attachment does not match fixtures/cases/run-1.json",
        )
        components = cdx.get("components", [])
        require(bool(components), "cdx: no components")
        if components:
            component = components[0]
            hashes = {item.get("alg"): item.get("content") for item in component.get("hashes", [])}
            require(
                manifest is not None and hashes.get("SHA-256") == manifest,
                "cdx: component SHA-256 does not equal the tested manifest",
            )
            names = {prop.get("name") for item in components for prop in item.get("properties", [])}
            require(
                "model.k8saibom.dev/digest" not in names,
                "cdx: model.k8saibom.dev/digest is an annotation input, not an emitted property",
            )
        claims = cdx.get("declarations", {}).get("claims", [])
        require(bool(claims), "cdx: no declarations.claims")
        if claims:
            claim = claims[0]
            require(
                claim.get("target") == components[0].get("bom-ref") if components else False,
                "cdx: claim target is not the model component",
            )
            require(
                f"aibom-evidence-{case1['id']}" in claim.get("evidence", []),
                "cdx: claim does not point at the case-1 evidence",
            )
            require(
                "verdict" not in claim.get("predicate", "").lower(),
                "cdx: claim predicate asserts the verdict",
            )
            references = claim.get("externalReferences", [])
            require(
                bool(references)
                and references[0].get("url", "").endswith(f"#aibom-evidence-{case1['id']}"),
                "cdx: claim BOM-Link does not resolve to the case-1 evidence",
            )
    print(f"{'ok' if len(failures) == cdx_start else 'FAIL':4}  carrier-cdx.json")

    gate_start = len(failures)
    records: dict[str, dict[str, Any]] = {}
    for path in sorted((ROOT / "fixtures/cases").glob("*.json")):
        record = load(path)
        records[record["id"]] = record
    # Deterministic "now": the latest fixture event, after the withdrawal.
    evaluation_time = max(
        parse_timestamp(record["issuedAt"]) for record in records.values() if "issuedAt" in record
    )
    case2 = load(ROOT / "fixtures/cases/case-2.json")
    case3 = load(ROOT / "fixtures/cases/case-3.json")
    for rel, decision, expected in (
        ("fixtures/cases/case-1.json", case1, "pass"),
        ("fixtures/cases/case-2.json", case2, "fail"),
        ("fixtures/cases/case-3.json", case3, "hold"),
    ):
        verdict, reason = gate_read(decision, records, set(), evaluation_time)
        require(
            verdict == expected,
            f"{rel}: gate read is {verdict} ({reason}), expected {expected}",
        )
        print(f"gate  {rel}: {verdict} ({reason})")

    withdrawal = load(ROOT / "fixtures/cases/withdrawn-case-1.json")
    require(withdrawal.get("status") == "withdrawn", "withdrawal: status is not withdrawn")
    require(
        withdrawal.get("supersedes") == [case1["id"]],
        "withdrawal: supersedes is not exactly the case-1 decision",
    )
    withdrawer = withdrawal.get("issuer")
    authorized = withdrawer == case1.get("issuer") or withdrawer in case1.get("withdrawers", [])
    require(
        authorized,
        "withdrawal: issuer is neither the target issuer nor a target withdrawers URI",
    )
    withdrawn = {case1["id"]} if authorized else set()
    verdict, reason = gate_read(case1, records, withdrawn, evaluation_time)
    require(
        (verdict, reason) == ("hold", "decision_withdrawn"),
        f"withdrawal: gate read is {verdict} ({reason}), expected hold (decision_withdrawn)",
    )
    print(f"gate  fixtures/cases/withdrawn-case-1.json: {verdict} ({reason})")
    print(f"{'ok' if len(failures) == gate_start else 'FAIL':4}  gate reads")

    print(
        f"schemas: {len(schemas)} valid 2020-12 documents, 1 vendored CycloneDX 1.6 draft-07 schema"
    )
    print(f"valid fixtures: {valid_files} files, {valid_runs} schema runs")
    print(f"invalid fixtures: {invalid_files} rejected for the intended reason")
    print(
        f"record ids: {fixture_ids} fixtures resealed, "
        f"{len(attached)} cdx attachments resealed, 1 attestation predicate resealed"
    )
    print("attestation: predicate matches case-1 and subject matches the tested manifest")
    print("dsse: payload equals carrier-attestation.json; placeholder signature, not authenticated")
    print("catalogue row: comparabilityClass recomputes from the class key")
    print(
        "records: 6 immutable kinds (subject, measurement, edge, query, calibration, manifest); "
        "the manifest projects the measured row"
    )
    print("edge: member_of and fine_tuned_from store one direction; inverses are derived")
    print("query: five separate outputs each carry status and coverage; no threshold or UNKNOWN")
    print("calibration: null, background and gallery population are distinct")
    print(
        "manifest: one authority, one HF source and one OCI mirror; typed rights gate row inclusion"
    )
    print("measurement schemas: declared equals the schemas derived from the measurements")
    print(
        "cyclonedx: 1.6 schema valid, attachments canonical, evidence resolves, "
        "component hash matches"
    )
    print(
        "gate: case-1 pass, case-2 fail, case-3 hold; "
        "case-1 withdrawn holds with decision_withdrawn"
    )

    if failures:
        print(f"FAILED: {len(failures)} check(s)")
        for failure in failures:
            print(f"  {failure}")
        return 1

    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

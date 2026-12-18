#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "jsonschema>=4.23",
#   "rfc8785>=0.1.4",
# ]
# ///
"""Validate the evidence record pack.

Checks the core envelope ``urn:aibom:record:2``, every payload profile under
``schema/profiles/``, the six sibling schemas and the vendored CycloneDX 1.6
schema; every fixture; the invalid fixtures' intended
failures; every record id under RFC 8785; the in-toto attestation and DSSE
envelope; the CycloneDX attachment records; the catalogue comparability class;
the immutable record kinds; the edge inverse; the query outputs; the
calibration/gallery split; the manifest authority and rights; the
measurement-schema equality; the docs/records examples that mirror a machine
record; the versioned declared-claim crosswalk; the profile-dispatched gate; and
its in-memory ablations.

Dispatch: ``payload.type`` selects the schema that validates the record. A
profile URI validates the whole record against that profile; a sibling payload
type validates the whole record against its sibling schema; an unknown
``payload.type`` holds ``unregistered_profile`` and never passes.

Gate order: schema, id, policy digest/version, claim/observation, run
resolution, tool agreement, licence score and facts,
score vs run statistic and policy band,
crosswalk/depth/direction, calibration, tensor evidence, run binding, subject
binding, issuer, expiry, currentness, conflict, outcome. A decisive read holds
``unbound`` when no deployed subject digest is supplied. Currentness reads the
snapshot: a withdrawn record withdraws the ids it supersedes, and any sealed,
schema-valid decision of the target's issuer replaces them permanently, expiry
notwithstanding. Two current decisions of one issuer conflict only when both
read decisive, different outcomes on one scope key. A reason never changes the
outcome; its codes are open and carried as written.

Prints a summary and exits non-zero on failure. Run with --print-policy-digest
to print the crosswalk policy digest alone.

Run with: uv run provenancebench/records/check.py
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, NamedTuple

import rfc8785
from jsonschema import Draft7Validator, Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable

ROOT = Path(__file__).resolve().parent

RECORD_VERSION = "urn:aibom:record:2"
CORE_SCHEMA = "core"
LINEAGE_PROFILE = "urn:aibom:lineage:1"
LINEAGE_RUN_PROFILE = "urn:aibom:lineage-run:1"
LICENCE_PROFILE = "urn:aibom:licence:1"
SIBLING_FILES = (
    "calibration",
    "catalogue-row",
    "edge",
    "manifest",
    "query",
    "subject",
)
CDX_ID = "http://cyclonedx.org/schema/bom-1.6.schema.json"

# Every fixture on disk; the matrix is asserted against the tree so a stray file
# is a failure, not a silent pass.
VALID_FIXTURES: tuple[str, ...] = (
    "fixtures/valid/run-licence.json",
    "fixtures/valid/decision-licence.json",
    "fixtures/valid/decision-cve.json",
    "fixtures/valid/decision-mcp.json",
    "fixtures/valid/decision-skills.json",
    "fixtures/valid/decision-benchmark.json",
    "fixtures/valid/catalogue-row.json",
    "fixtures/valid/subject.json",
    "fixtures/valid/subject-oms-root.json",
    "fixtures/valid/edge.json",
    "fixtures/valid/edge-prior.json",
    "fixtures/valid/edge-derivation.json",
    "fixtures/valid/query.json",
    "fixtures/valid/calibration.json",
    "fixtures/valid/manifest.json",
    "fixtures/cases/case-1.json",
    "fixtures/cases/case-2.json",
    "fixtures/cases/case-3.json",
    "fixtures/cases/case-4.json",
    "fixtures/cases/direct-parent-case.json",
    "fixtures/cases/run-1.json",
    "fixtures/cases/run-2.json",
    "fixtures/cases/run-3.json",
    "fixtures/cases/run-4.json",
    "fixtures/cases/run-5.json",
    "fixtures/cases/withdrawn-case-1.json",
)

# (file, schema key, pointer, keyword, token). The schema key names the
# validator that must reject the file for the intended reason.
INVALID_FIXTURES: tuple[tuple[str, str, tuple[str | int, ...], str, str], ...] = (
    (
        "fixtures/invalid/decision-without-issuer.json",
        CORE_SCHEMA,
        (),
        "required",
        "issuer",
    ),
    (
        "fixtures/invalid/record-with-bad-status.json",
        CORE_SCHEMA,
        ("status",),
        "enum",
        "unknown",
    ),
    (
        "fixtures/invalid/catalogue-row-without-class.json",
        "sibling:catalogue-row",
        ("payload", "value"),
        "required",
        "comparabilityClass",
    ),
    (
        "fixtures/invalid/decision-without-inputs.json",
        "profile:lineage",
        (),
        "required",
        "inputs",
    ),
    (
        "fixtures/invalid/reference-set-wrong-digest.json",
        "profile:lineage",
        ("inputs",),
        "contains",
        "does not contain",
    ),
    (
        "fixtures/invalid/short-sha256.json",
        CORE_SCHEMA,
        ("subjects", 0, "digest", "sha256"),
        "pattern",
        "does not match",
    ),
    (
        "fixtures/invalid/candidate-role-subject.json",
        "profile:lineage",
        ("subjects", 2, "role"),
        "const",
        "tested",
    ),
    (
        "fixtures/invalid/edge-with-derivative.json",
        "sibling:edge",
        ("payload", "value", "relation"),
        "enum",
        "derivative",
    ),
    (
        "fixtures/invalid/query-with-unknown.json",
        "sibling:query",
        ("payload", "value", "outputs", "nearest", "status"),
        "enum",
        "UNKNOWN",
    ),
    (
        "fixtures/invalid/calibration-without-null.json",
        "sibling:calibration",
        ("payload", "value"),
        "required",
        "nullDistribution",
    ),
    (
        "fixtures/invalid/manifest-without-authority.json",
        "sibling:manifest",
        ("payload", "value"),
        "required",
        "authority",
    ),
    (
        "fixtures/invalid/subject-payload-wrong-type.json",
        "sibling:subject",
        ("payload", "value", "type"),
        "const",
        "rep:copy",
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
TRANSFORM_CLAIMS = {"A1", "A2", "A3a", "A3b", "A4"}
REP_MANIFEST = "rep:manifest"
REP_PACKAGING = "rep:packaging"
REP_COPY = "rep:copy"
REP_TENSOR_SUBSET = "rep:tensor-subset"
REP_FAMILY = "rep:family"
REP_OMS_ROOT = "rep:oms-root"
REP_CATALOGUE_ROWS = "urn:aibom:rep:catalogue-rows"
CROSSWALK_VERSION = "2026-12-15.1"
POLICY_URI = "provenancebench/records/check.py#CROSSWALK_ROWS"
POLICY_ID = "urn:aibom:policy:crosswalk"


class CrosswalkEntry(NamedTuple):
    """One crosswalk row: the claim a declared term needs, its depth, direction and fit."""

    claim_id: str
    depth: str
    direction: str
    equivalence: str
    note: str
    blocked: str | None = None


# CROSSWALK_ROWS is authoritative: docs/claim-table.md section 7 explains these rows,
# and policy.uri names this table because policy.digest covers it. The crosswalk is our
# private-use reading of each scheme's term, pinned by policy.digest. equivalence is the
# ConceptMap-style fit of the declared term to the assessed claim.
CROSSWALK: dict[tuple[str, str], CrosswalkEntry] = {
    # ancestorOf names `from` as the ancestor, while our record's tested subject is
    # the derived artifact. The orientation is inverse and the record has no from/to
    # slot, so the row is blocked until orientation modeling lands.
    ("spdx@3.0.1", "ancestorOf"): CrosswalkEntry(
        "A3b",
        "any",
        "directed",
        "unmatched",
        "from is the ancestor; inverse orientation, blocked until modeled",
        "direction_unverifiable",
    ),
    ("spdx@3.0.1", "descendantOf"): CrosswalkEntry(
        "A3b", "any", "directed", "equivalent", "from is a descendant; any depth"
    ),
    ("spdx@3.0.1", "copiedTo"): CrosswalkEntry(
        "A4",
        "unknown",
        "directed",
        "unmatched",
        "copying names no transform or proximity",
        "direction_unverifiable",
    ),
    ("spdx@3.0.1", "hasVariant"): CrosswalkEntry(
        "A4",
        "unknown",
        "directed",
        "unmatched",
        "a variant states no transform or proximity",
        "direction_unverifiable",
    ),
    ("spdx@3.0.1", "derivedFrom"): CrosswalkEntry(
        "A4",
        "unknown",
        "directed",
        "unmatched",
        "not an SPDX 3.0.1 RelationshipType; no defined proximity",
    ),
    ("spdx@3.1-dev", "finetunedOn"): CrosswalkEntry(
        "A3b",
        "direct",
        "directed",
        "wider",
        "3.1-dev only; a direct term, so not equivalent to the any-depth A3b claim",
    ),
    ("c2pa@2.5", "parentOf"): CrosswalkEntry(
        "A3b",
        "direct",
        "directed",
        "wider",
        "names the direct parent; the assessed A3b claim is any-depth",
    ),
    ("c2pa@2.5", "componentOf"): CrosswalkEntry(
        "A4",
        "direct",
        "directed",
        "unmatched",
        "component membership is not descent",
        "composite_unassessable",
    ),
    ("hf-card@1", "base_model"): CrosswalkEntry(
        "A3b",
        "unknown",
        "directed",
        "inexact",
        "Hub infers the relation when base_model_relation is absent; "
        "no revision; may be an ancestor",
    ),
    ("urn:aibom:transform:1", "continued_pretraining"): CrosswalkEntry(
        "A3b",
        "any",
        "directed",
        "equivalent",
        "ours: one or more training hops over the named base",
    ),
    ("urn:aibom:transform:1", "homology"): CrosswalkEntry(
        "A3a",
        "unknown",
        "symmetric",
        "equivalent",
        "ours: shared initialization under a declared transform group",
    ),
    ("urn:aibom:transform:1", "memberOf"): CrosswalkEntry(
        "A4",
        "unknown",
        "directed",
        "unmatched",
        "family membership is not lineage",
    ),
}
CROSSWALK_QUALIFIERS: dict[tuple[str, str, str], CrosswalkEntry] = {
    ("hf-card@1", "base_model", "finetune"): CrosswalkEntry(
        "A3b",
        "direct",
        "directed",
        "wider",
        "declared fine-tune; a direct term, not equivalent to the any-depth A3b claim",
    ),
    ("hf-card@1", "base_model", "adapter"): CrosswalkEntry(
        "A3b",
        "direct",
        "directed",
        "wider",
        "adapter weights on the named base; a direct term",
    ),
    ("hf-card@1", "base_model", "quantized"): CrosswalkEntry(
        "A2", "direct", "directed", "equivalent", "declared quantization recipe; A2 decides"
    ),
    ("hf-card@1", "base_model", "merge"): CrosswalkEntry(
        "A4",
        "unknown",
        "directed",
        "unmatched",
        "n-ary: a list of parents; one pair stays composite",
        "composite_unassessable",
    ),
}
CROSSWALK_ROWS: tuple[tuple[str, str, str | None, CrosswalkEntry], ...] = (
    *((scheme, term, None, entry) for (scheme, term), entry in CROSSWALK.items()),
    *(
        (scheme, term, qualifier, entry)
        for (scheme, term, qualifier), entry in CROSSWALK_QUALIFIERS.items()
    ),
)
# The assessed relation must agree with the claim: a score carries no relation of
# its own, so a mismatch would let one claim stand for another. The relation token
# stays open in the schema; this mapping is the gate's compatibility check.
RELATION_CLAIMS: dict[str, set[str]] = {
    "fine_tuned_from": {"A3b"},
    "base_model": {"A3b"},
    "continued_pretraining": {"A3b"},
    "adapter": {"A3b"},
    "quantized_from": {"A2"},
    "identical_copy": {"A1"},
    "homologous_to": {"A3a"},
    "merged_from": {"A4"},
}


def policy_digest() -> str:
    """The crosswalk profile digest: RFC 8785 canonical JSON, then SHA-256."""
    rows = [
        (
            scheme,
            term,
            qualifier,
            entry.claim_id,
            entry.depth,
            entry.direction == "directed",
            entry.direction == "symmetric",
            entry.blocked,
            entry.equivalence,
            entry.note,
        )
        for scheme, term, qualifier, entry in CROSSWALK_ROWS
    ]
    rows.sort(key=lambda row: (row[0], row[1], row[2] or ""))
    profile = {
        "id": POLICY_ID,
        "uri": POLICY_URI,
        "version": CROSSWALK_VERSION,
        "entries": [list(row) for row in rows],
        "relation_claims": sorted(
            [relation, sorted(claim_ids)] for relation, claim_ids in RELATION_CLAIMS.items()
        ),
    }
    return hashlib.sha256(rfc8785.dumps(profile)).hexdigest()


def parse_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def leaf_errors(errors: Any) -> list[ValidationError]:
    """Every error, with the branches a oneOf or anyOf nests flattened in."""
    found: list[ValidationError] = []
    for error in errors:
        found.append(error)
        found.extend(leaf_errors(error.context or ()))
    return found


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
    return (
        isinstance(doc, dict) and doc.get("v") == RECORD_VERSION and "id" in doc and "kind" in doc
    )


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def sha256_values(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        digest = value.get("sha256")
        if isinstance(digest, str):
            found.append(digest)
        for item in value.values():
            found.extend(sha256_values(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(sha256_values(item))
    return found


def sha256_index(records: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    """Map every sha256 a record carries to the records that carry it."""
    index: dict[str, set[str]] = {}
    for record_id, record in records.items():
        for digest in sha256_values(record):
            index.setdefault(digest, set()).add(record_id)
    return index


def digest_set_value(digest_set: Any) -> str | None:
    if isinstance(digest_set, dict) and digest_set:
        return next(iter(digest_set.values()))
    return None


def digest_value(item: dict[str, Any]) -> str:
    """The single digest value of a typed item."""
    return next(iter(item["digest"].values()))


def ref_digest(ref: Any) -> str | None:
    """The sha256 of a core ref. Inputs, calibration refs and subjects are refs."""
    if isinstance(ref, dict):
        return digest_set_value(ref.get("digest"))
    return None


def input_digest(item: dict[str, Any]) -> str | None:
    return ref_digest(item)


def input_items(
    items: list[dict[str, Any]],
    rep_type: str | None = None,
    role: str | None = None,
) -> list[dict[str, Any]]:
    return [
        item
        for item in items
        if (rep_type is None or item.get("type") == rep_type)
        and (role is None or item.get("role") == role)
    ]


def rep_items(
    items: list[dict[str, Any]],
    rep_type: str,
    role: str | None = None,
) -> list[dict[str, Any]]:
    return [
        item
        for item in items
        if item.get("type") == rep_type and (role is None or item.get("role") == role)
    ]


def rep_digest(
    items: list[dict[str, Any]],
    rep_type: str,
    role: str | None = None,
) -> str:
    matches = rep_items(items, rep_type, role)
    return digest_value(matches[0]) if matches else ""


def tested_digests(record: dict[str, Any], representation: str | None = None) -> list[str]:
    """The digests of the representations the record states it tested."""
    return [
        digest_value(subject)
        for subject in record.get("subjects", [])
        if subject.get("role") == "tested"
        and isinstance(subject.get("digest"), dict)
        and (representation is None or subject.get("type") == representation)
    ]


def subject_digests(decision: dict[str, Any]) -> list[str]:
    """The subject digests a gate binds on, for any subject kind.

    A lineage decision binds the manifest it tested, not the tensor subset or the
    copy it read as evidence. Every other profile binds the subjects it names: a
    package decision binds its own package digest.
    """
    if (decision.get("payload") or {}).get("type") == LINEAGE_PROFILE:
        return sorted(tested_digests(decision, REP_MANIFEST))
    return sorted(
        digest_value(subject)
        for subject in decision.get("subjects", [])
        if isinstance(subject.get("digest"), dict)
    )


def licence_facts(record: dict[str, Any]) -> tuple[str, str] | None:
    """The base and candidate licence expressions a licence record states."""
    value = (record.get("payload") or {}).get("value") or {}
    licences = value.get("licences")
    if not isinstance(licences, dict):
        return None
    base = licences.get("base")
    candidate = licences.get("candidate")
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        return None
    base_expression = base.get("expression")
    candidate_expression = candidate.get("expression")
    if isinstance(base_expression, str) and isinstance(candidate_expression, str):
        return base_expression, candidate_expression
    return None


def decimal_value(value: Any) -> Decimal | None:
    if isinstance(value, str):
        try:
            return Decimal(value)
        except InvalidOperation:
            return None
    if isinstance(value, (int, Decimal)) and not isinstance(value, bool):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    return None


def calibration_body(calibration: dict[str, Any]) -> str:
    body = {key: value for key, value in calibration.items() if key != "digest"}
    return hashlib.sha256(rfc8785.dumps(body)).hexdigest()


def decision_calibration_ok(
    decision: dict[str, Any],
    index: dict[str, set[str]],
) -> bool:
    """A valid calibration resolves its null and fit refs and its own content digest."""
    calibration = decision["payload"]["value"].get("calibration", {})
    if calibration.get("status") != "valid":
        return True
    if digest_set_value(calibration.get("digest")) != calibration_body(calibration):
        return False
    inputs = decision.get("inputs", [])
    for field, role in (("nullDistribution", "null"), ("fit", "fit")):
        digest = ref_digest(calibration.get(field))
        if digest is None:
            return False
        if not any(item.get("role") == role and input_digest(item) == digest for item in inputs):
            return False
        if not index.get(digest, set()) - {decision.get("id")}:
            return False
    return True


def calibration_finding_unresolved(
    finding: dict[str, Any],
    index: dict[str, set[str]],
) -> list[str]:
    """Null and gallery refs of a calibration finding that no other record carries.

    The background distribution is derived from the null and gallery populations, so it
    is not required to be a separately carried artifact.
    """
    value = finding["payload"]["value"]
    own_id = finding.get("id")
    unresolved: list[str] = []
    for field in ("nullDistribution", "galleryPopulation"):
        ref = value.get(field)
        if isinstance(ref, dict) and "ref" in ref:
            ref = ref["ref"]
        digest = ref_digest(ref)
        if digest is None or not index.get(digest, set()) - {own_id}:
            unresolved.append(field)
    return unresolved


def lookup_crosswalk(
    scheme: str,
    term: str,
    qualifier: str | None,
) -> CrosswalkEntry | str:
    """Return the crosswalk row, or a hold reason when the term does not resolve."""
    entry = CROSSWALK.get((scheme, term))
    qualified = any(key[:2] == (scheme, term) for key in CROSSWALK_QUALIFIERS)
    if entry is None and not qualified:
        return "relation_unmapped"
    if qualifier is None:
        return entry if entry is not None else "relation_ambiguous"
    return CROSSWALK_QUALIFIERS.get((scheme, term, qualifier), "relation_ambiguous")


def entailment_block(
    claim_id: str,
    depth: str | None,
    entry: CrosswalkEntry,
) -> str | None:
    """The reason the assessed claim cannot carry the declared depth and direction."""
    if claim_id not in TRANSFORM_CLAIMS:
        return "not_assessable"
    if claim_id in {"A1", "A2"}:
        return None
    if claim_id == "A3b":
        if entry.direction != "directed":
            return "direction_unverifiable"
        return None if depth == "any" else "directness_unverifiable"
    if entry.direction != "symmetric":
        return "direction_unverifiable"
    return "directness_unverifiable" if depth == "direct" else None


def decisive_negative(
    claim_id: str,
    depth: str | None,
    entry: CrosswalkEntry,
) -> bool:
    """A negative is decisive for an exhaustive claim, or a wider assessed claim."""
    if claim_id in {"A1", "A2"}:
        return True
    if claim_id != "A3b":
        return False
    return depth == "any" or entry.equivalence == "wider"


def scope_key(decision: dict[str, Any]) -> dict[str, Any]:
    """The one key a gate compares two decisions on."""
    claim = decision.get("claim") or {}
    parameters = claim.get("parameters") or {}
    relation = parameters.get("declared_relation") or {}
    value = (decision.get("payload") or {}).get("value") or {}
    tool = value.get("tool") or {}
    calibration = value.get("calibration") or {}
    policy = decision.get("policy") or {}

    def input_digests(role: str) -> list[str]:
        digests = [
            digest
            for item in decision.get("inputs", [])
            if item.get("role") == role and (digest := input_digest(item)) is not None
        ]
        return sorted(digests)

    return {
        "subject": subject_digests(decision),
        "candidate": input_digests("candidate"),
        "referenceSet": input_digests("reference_set"),
        "assessedRelation": value.get("relation"),
        "claim": {
            "claimId": claim.get("id"),
            "scheme": relation.get("scheme"),
            "term": relation.get("term"),
            "qualifier": relation.get("qualifier"),
            "depth": parameters.get("declared_depth"),
            "origin": parameters.get("declared_origin"),
            "completeness": parameters.get("declared_completeness"),
        },
        "verifier": {"id": decision.get("issuer")},
        "tool": {
            "id": tool.get("id"),
            "version": tool.get("version"),
            "codeDigest": tool.get("codeDigest"),
        },
        "calibration": {"digest": digest_set_value(calibration.get("digest"))},
        "policy": {
            "id": policy.get("id"),
            "version": policy.get("version"),
            "digest": policy.get("digest"),
        },
    }


def trusted_ids(
    records: dict[str, dict[str, Any]],
    validator: RecordValidator,
) -> set[str]:
    """Ids of the sealed, schema-valid decisions in the snapshot."""
    return {
        record_id
        for record_id, record in records.items()
        if record.get("kind") == "decision"
        and seal(record) == record.get("id")
        and validator.check(record, require_profile=True)[0] is None
    }


def lifecycle_links(
    records: dict[str, dict[str, Any]],
    trusted: set[str],
) -> tuple[set[str], set[str]]:
    """The ids the snapshot withdraws, and the ids it replaces.

    A withdrawn decision withdraws the ids it supersedes; any trusted decision
    replaces the ids it supersedes. A link counts only from a decision of the
    target's own issuer. Supersession is permanent: an expired superseder still
    replaces, because expiry is read as its own separate condition.
    """
    withdrawn: set[str] = set()
    superseded: set[str] = set()
    for record_id in trusted:
        record = records[record_id]
        for target_id in record.get("supersedes") or ():
            target = records.get(target_id)
            if target is None or target.get("issuer") != record.get("issuer"):
                continue
            superseded.add(target_id)
            if record.get("status") == "withdrawn":
                withdrawn.add(target_id)
    return withdrawn, superseded


def conflicting_decisions(
    decision: dict[str, Any],
    records: dict[str, dict[str, Any]],
    trusted: set[str],
    withdrawn: set[str],
    superseded: set[str],
) -> list[str]:
    """Other current decisions of the issuer that read one scope differently.

    Only decisive outcomes conflict: two records that judge one scope and both read
    it cannot both stand, so the gate holds whichever of them it is asked to read.
    An inconclusive sibling reads nothing, so it never conflicts, and neither do an
    unsealed or schema-invalid record, a foreign issuer or a superseded record.
    """
    decisive = {"satisfied", "contradicted"}
    outcome = decision.get("outcome")
    if outcome not in decisive:
        return []
    key = scope_key(decision)
    conflicting: list[str] = []
    for record_id in trusted:
        if record_id == decision.get("id") or record_id in withdrawn or record_id in superseded:
            continue
        other = records[record_id]
        if other.get("status") != "recorded" or other.get("issuer") != decision.get("issuer"):
            continue
        if other.get("outcome") not in decisive or other.get("outcome") == outcome:
            continue
        if scope_key(other) == key:
            conflicting.append(record_id)
    return conflicting


def payload_type_consts(node: Any) -> set[str]:
    """Every payload.type const a schema pins, at any depth."""
    found: set[str] = set()
    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict):
            payload = properties.get("payload")
            if isinstance(payload, dict):
                payload_properties = payload.get("properties")
                if isinstance(payload_properties, dict):
                    payload_type = payload_properties.get("type")
                    if isinstance(payload_type, dict):
                        const = payload_type.get("const")
                        if isinstance(const, str):
                            found.add(const)
        for value in node.values():
            found |= payload_type_consts(value)
    elif isinstance(node, list):
        for value in node:
            found |= payload_type_consts(value)
    return found


def schema_paths() -> dict[str, Path]:
    paths: dict[str, Path] = {CORE_SCHEMA: ROOT / "schema" / "core.schema.json"}
    for path in sorted((ROOT / "schema" / "profiles").glob("*.schema.json")):
        paths[f"profile:{path.name.removesuffix('.schema.json')}"] = path
    for name in SIBLING_FILES:
        paths[f"sibling:{name}"] = ROOT / "schema" / f"{name}.schema.json"
    paths["cdx"] = ROOT / "schema" / "cdx-1.6.schema.json"
    return paths


def ref_strings(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            found.append(ref)
        for value in node.values():
            found.extend(ref_strings(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(ref_strings(value))
    return found


class RecordValidator(NamedTuple):
    """The one registry, the validators, and the payload.type dispatch table."""

    core: Draft202012Validator
    schemas: dict[str, Draft202012Validator]
    dispatch: dict[str, str]

    def schema_key(self, record: Any) -> str | None:
        payload = record.get("payload") if isinstance(record, dict) else None
        if not isinstance(payload, dict):
            return None
        return self.dispatch.get(payload.get("type"))

    def check(
        self,
        record: Any,
        require_profile: bool = False,
    ) -> tuple[str | None, list[ValidationError]]:
        """The reason the record is invalid, and its errors.

        A record whose payload.type no schema dispatches is still a core record; the
        gate passes require_profile so the same record holds unregistered_profile there.
        """
        errors = list(self.core.iter_errors(record))
        if errors:
            return "schema_invalid", errors
        key = self.schema_key(record)
        if key is None:
            return ("unregistered_profile", []) if require_profile else (None, [])
        errors = list(self.schemas[key].iter_errors(record))
        return ("schema_invalid", errors) if errors else (None, [])


class GateResult(NamedTuple):
    """One gate read: the verdict, why, and what the gate resolved."""

    verdict: str
    reason: str
    scope: dict[str, Any]
    run: str | None
    examined: int | None
    total: int | None
    reasons: tuple[str, ...]


def coverage_counts(*candidates: Any) -> tuple[int | None, int | None]:
    """The first coverage summary carrying both counts; the run stays authoritative."""
    for candidate in candidates:
        coverage = candidate if isinstance(candidate, dict) else {}
        examined = parse_count(coverage.get("examined"))
        total = parse_count(coverage.get("total"))
        if examined is not None and total is not None:
            return examined, total
    return None, None


def gate_read(
    decision: dict[str, Any],
    records: dict[str, dict[str, Any]],
    now: datetime,
    validator: RecordValidator,
    deployed: str | None = None,
) -> GateResult:
    """Read one decision the way a gate would, without claiming authentication.

    ``records`` is the whole snapshot: the gate reads withdrawals, supersessions
    and conflicts from it, so a caller never supplies them.
    """
    reasons = tuple(decision.get("reasons") or ())

    def stop(
        verdict: str,
        reason: str,
        scope: dict[str, Any] | None = None,
        run: dict[str, Any] | None = None,
        cover: bool = True,
    ) -> GateResult:
        """One result. With ``cover`` false nothing resolved, so coverage is unknown."""
        if cover:
            examined, total = coverage_counts(
                (run or {}).get("coverage"),
                (decision.get("observation") or {}).get("coverage"),
                decision.get("coverage"),
            )
        else:
            examined, total = None, None
        return GateResult(
            verdict,
            reason,
            scope or {},
            (run or {}).get("id"),
            examined,
            total,
            reasons,
        )

    # 1. schema: core, then the dispatched profile or sibling.
    schema_reason, _ = validator.check(decision, require_profile=True)
    if schema_reason is not None:
        return stop("hold", schema_reason)

    # 2. id: the RFC 8785 seal over the body without id.
    if seal(decision) != decision.get("id"):
        return stop("hold", "id_mismatch")

    payload_type = decision["payload"]["type"]
    lineage = payload_type == LINEAGE_PROFILE
    licence = payload_type == LICENCE_PROFILE
    value = decision["payload"]["value"]
    policy = decision["policy"]
    claim = decision["claim"]
    observation = decision["observation"]
    outcome = decision["outcome"]
    claim_id = claim.get("id")
    parameters = claim.get("parameters") or {}
    score_entry = observation.get("score") or {}
    score = decimal_value(score_entry.get("value"))
    unit = score_entry.get("unit")
    scope = scope_key(decision)
    recorded = decision.get("status") == "recorded"
    run: dict[str, Any] | None = None
    entry: CrosswalkEntry | None = None

    if recorded:
        # 3. policy: a lineage decision pins the crosswalk profile.
        if lineage:
            if digest_set_value(policy.get("digest")) != policy_digest():
                return stop("hold", "policy_digest_mismatch", scope)
            if policy.get("version") != CROSSWALK_VERSION:
                return stop("hold", "policy_version_mismatch", scope)

        # 4. claim and observation: a decisive outcome needs a numeric score.
        if lineage and (claim_id not in TRANSFORM_CLAIMS or not parameters):
            return stop("hold", "not_assessable", scope)
        if lineage and outcome in {"satisfied", "contradicted"} and score is None:
            return stop("hold", "not_assessable", scope)

        # 5. run resolution: the observation names the run that produced it; cited
        #    evidence must resolve to a recorded record.
        run_id = observation.get("run")
        if run_id is not None:
            run = records.get(run_id)
            if run is None or not is_record(run):
                return stop("hold", "run_unresolved", scope, cover=False)
            if seal(run) != run.get("id"):
                return stop("hold", "run_id_mismatch", scope, run, cover=False)
            run_status = run.get("status")
            if run_status != "recorded":
                return stop("hold", f"run_{run_status}", scope, run)
            run_schema, _ = validator.check(run, require_profile=True)
            if run_schema is not None:
                return stop("hold", "run_schema_invalid", scope, run)
            if lineage and run["payload"]["type"] != LINEAGE_RUN_PROFILE:
                return stop("hold", "run_unresolved", scope, run, cover=False)
            decision_tool = value.get("tool")
            run_tool = ((run.get("payload") or {}).get("value") or {}).get("tool")
            if (
                isinstance(decision_tool, dict)
                and isinstance(run_tool, dict)
                and run_tool != decision_tool
            ):
                return stop("hold", "tool_mismatch", scope, run)
        elif lineage and outcome in {"satisfied", "contradicted"}:
            return stop("hold", "run_unresolved", scope, cover=False)
        for cited in decision.get("evidence", []):
            cited_record = records.get(cited)
            if cited_record is None:
                return stop("hold", "evidence_unresolved", scope, run)
            cited_status = cited_record.get("status")
            if cited_status == "withdrawn":
                return stop("hold", "evidence_withdrawn", scope, run)
            if cited_status != "recorded":
                return stop("hold", f"evidence_{cited_status}", scope, run)

        if licence:
            # 5b. licence: the score is a violation count and the declared outcome
            #    must follow it. The profile pins score.unit to violations, so the
            #    schema has already held a wrong unit.
            if score is None:
                if outcome != "inconclusive" or "licence_unobserved" not in reasons:
                    return stop("hold", "score_outcome_inconsistent", scope, run)
            elif score == 0:
                if outcome != "satisfied":
                    return stop("hold", "score_outcome_inconsistent", scope, run)
            elif score >= 1 and outcome != "contradicted":
                return stop("hold", "score_outcome_inconsistent", scope, run)
            facts = licence_facts(decision)
            if facts is not None:
                base_licence, candidate_licence = facts
                # Two identical expressions are no derivative use, so the predicate
                # cannot be contradicted on facts alone.
                if (
                    claim.get("predicate") == "licence_permits_derivative"
                    and base_licence == candidate_licence
                    and outcome == "contradicted"
                ):
                    return stop("hold", "licence_not_derivative", scope, run)
                # The sets that make a zero impossible are declared by the pinned
                # policy, never by the gate: a different policy may disagree.
                policy_parameters = policy.get("parameters") or {}
                permissive = policy_parameters.get("permissive")
                restrictive = policy_parameters.get("restrictive")
                if (
                    permissive is not None
                    and restrictive is not None
                    and candidate_licence in permissive
                    and base_licence in restrictive
                    and score == 0
                ):
                    return stop("hold", "licence_facts_inconsistent", scope, run)

        if lineage:
            # 6. the run's statistic is the measurement and policy.parameters the band.
            if run is not None:
                statistic = (run["payload"]["value"] or {}).get("statistic") or {}
                statistic_value = decimal_value(statistic.get("value"))
                if statistic_value != score or statistic.get("unit") != unit:
                    return stop("hold", "run_statistic_mismatch", scope, run)
            accept = decimal_value((policy.get("parameters") or {}).get("acceptAt"))
            reject = decimal_value((policy.get("parameters") or {}).get("rejectAt"))
            band_unit = (policy.get("parameters") or {}).get("unit")
            band_needed = outcome in {"satisfied", "contradicted"} or score is not None
            if band_needed:
                if accept is None or reject is None:
                    return stop("hold", "policy_parameters_missing", scope, run)
                if accept <= reject:
                    return stop("hold", "policy_band_invalid", scope, run)
                if band_unit is not None and unit is not None and band_unit != unit:
                    return stop("hold", "unit_mismatch", scope, run)
                if outcome == "satisfied" and score < accept:
                    return stop("hold", "inconclusive", scope, run)
                if outcome == "contradicted" and score > reject:
                    return stop("hold", "inconclusive", scope, run)
                if outcome == "inconclusive" and reject < score < accept:
                    return stop("hold", "score_in_abstention_band", scope, run)

            # 7. crosswalk, depth and direction: the declared term and the assessed
            #    claim must agree, and the claim must entail the declared depth.
            relation = parameters["declared_relation"]
            resolved = lookup_crosswalk(
                relation["scheme"], relation["term"], relation.get("qualifier")
            )
            if isinstance(resolved, str):
                return stop("hold", resolved, scope, run)
            entry = resolved
            if entry.blocked is not None:
                return stop("hold", entry.blocked, scope, run)
            if entry.equivalence == "inexact":
                return stop("hold", "relation_ambiguous", scope, run)
            if entry.equivalence in {"unmatched", "disjoint"}:
                return stop("hold", "relation_unmapped", scope, run)
            assessed = value.get("relation")
            if assessed is not None and claim_id not in RELATION_CLAIMS.get(assessed, set()):
                return stop("hold", "relation_inconsistent", scope, run)
            if entry.claim_id != claim_id:
                return stop("hold", "relation_inconsistent", scope, run)
            # The row's depth is the depth the cited term implies, so a record that
            # declares another depth contradicts its own term.
            if parameters.get("declared_depth") != entry.depth:
                return stop("hold", "relation_inconsistent", scope, run)

            # 8. calibration: a valid calibration resolves its null and fit refs.
            if not decision_calibration_ok(decision, sha256_index(records)):
                return stop("hold", "calibration_unresolvable", scope, run)

            # 9. tensor evidence: a decisive read carries the tested tensor and the
            #    candidate tensor it compared.
            if outcome in {"satisfied", "contradicted"}:
                if not rep_items(decision["subjects"], REP_TENSOR_SUBSET, role="tested"):
                    return stop("hold", "tensor_unavailable", scope, run)
                if not input_items(decision.get("inputs", []), REP_TENSOR_SUBSET, "candidate"):
                    return stop("hold", "candidate_unavailable", scope, run)

            # 10. run binding: the run must carry the tested representation.
            if run is not None:
                tested = set(tested_digests(decision, REP_MANIFEST))
                carried = {
                    digest_value(subject)
                    for subject in run.get("subjects", [])
                    if isinstance(subject.get("digest"), dict)
                }
                carried.update(
                    digest
                    for item in run.get("inputs", [])
                    if (digest := input_digest(item)) is not None
                )
                if tested and not tested <= carried:
                    return stop("hold", "run_binding_mismatch", scope, run)

        # 11. subject binding: a decisive read binds a deployed subject digest to
        #     one of its own subjects. Without one it is unbound, never passing.
        if outcome in {"satisfied", "contradicted"} and (
            deployed is None or deployed not in subject_digests(decision)
        ):
            return stop("hold", "unbound", scope, run)

        # 12. issuer: one party issued the decision and the run it reads.
        if run is not None and run.get("issuer") != decision.get("issuer"):
            return stop("hold", "issuer_mismatch", scope, run)

    # 13. expiry.
    expires = decision.get("expires")
    if expires is not None and parse_timestamp(expires) <= now:
        return stop("hold", "decision_expired", scope, run)

    # 14. currentness: a withdrawal or supersession link in the snapshot, or a
    #     record that is not a recorded judgment.
    trusted = trusted_ids(records, validator)
    withdrawn_ids, superseded_ids = lifecycle_links(records, trusted)
    if decision.get("status") == "withdrawn" or decision.get("id") in withdrawn_ids:
        return stop("hold", "decision_withdrawn", scope, run)
    if decision.get("id") in superseded_ids:
        return stop("hold", "decision_superseded", scope, run)
    if not recorded:
        return stop("hold", f"status_{decision.get('status')}", scope, run)

    # 15. conflict: two current decisions of one issuer cannot read one scope
    #     differently; an inconclusive sibling reads nothing.
    if conflicting_decisions(decision, records, trusted, withdrawn_ids, superseded_ids):
        return stop("hold", "decision_conflict", scope, run)

    # 16. outcome.
    if not lineage:
        if outcome == "satisfied":
            return stop("pass", "satisfied", scope, run)
        if outcome == "contradicted":
            return stop("fail", "contradicted", scope, run)
        return stop("hold", "inconclusive", scope, run)
    assert entry is not None
    depth = parameters.get("declared_depth")
    if outcome == "satisfied":
        if entry.equivalence == "wider":
            return stop("hold", "directness_unverifiable", scope, run)
        block = entailment_block(claim_id, depth, entry)
        if block is not None:
            return stop("hold", block, scope, run)
        return stop("pass", "satisfied", scope, run)
    if outcome == "contradicted":
        if entry.equivalence == "narrower":
            return stop("hold", "relation_ambiguous", scope, run)
        if decisive_negative(claim_id, depth, entry):
            return stop("fail", "contradicted", scope, run)
        block = entailment_block(claim_id, depth, entry)
        if block is not None:
            return stop("hold", block, scope, run)
        return stop("hold", "not_assessable", scope, run)
    return stop("hold", "inconclusive", scope, run)


def build_validator() -> tuple[dict[str, dict[str, Any]], RecordValidator, Draft7Validator]:
    """Load every schema, put it in one registry, and derive the payload dispatch."""
    documents: dict[str, dict[str, Any]] = {key: load(path) for key, path in schema_paths().items()}
    identifiers: dict[str, str] = {}
    for key, schema in documents.items():
        identifier = schema.get("$id")
        if not isinstance(identifier, str):
            raise SchemaError(f"{key}: no $id")
        if identifier in identifiers:
            raise SchemaError(f"{key}: duplicate $id {identifier}")
        identifiers[identifier] = key
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in documents.values()
    )
    # The vendored CycloneDX schema refs SPDX and JSF files it does not ship; its own
    # draft-07 validator resolves only the definitions the carrier uses.
    unresolved = [
        f"{key}: {ref}"
        for key, schema in documents.items()
        if key != "cdx"
        for ref in ref_strings(schema)
        if not ref.startswith("#")
        and _unresolvable(registry, ref.partition("#")[0] or schema["$id"])
    ]
    if unresolved:
        raise SchemaError(f"unresolved $refs: {unresolved}")
    schemas = {
        key: Draft202012Validator(
            schema,
            registry=registry,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )
        for key, schema in documents.items()
        if key != "cdx"
    }
    dispatch: dict[str, str] = {}
    for key, schema in documents.items():
        if not (key.startswith("profile:") or key.startswith("sibling:")):
            continue
        for uri in sorted(payload_type_consts(schema)):
            if uri in dispatch:
                raise SchemaError(f"{key}: payload.type {uri} is already dispatched")
            dispatch[uri] = key
    for key in documents:
        if key.startswith("profile:") and not any(target == key for target in dispatch.values()):
            raise SchemaError(f"{key}: dispatches no payload.type")
    cdx_validator = Draft7Validator(documents["cdx"], format_checker=Draft7Validator.FORMAT_CHECKER)
    return documents, RecordValidator(schemas[CORE_SCHEMA], schemas, dispatch), cdx_validator


def _unresolvable(registry: Registry, uri: str) -> bool:
    try:
        registry.resolver().lookup(uri)
    except Unresolvable:
        return True
    return False


def main() -> int:
    if "--print-policy-digest" in sys.argv[1:]:
        print(policy_digest())
        return 0
    failures: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    schemas_start = len(failures)
    documents, validator, cdx_validator = build_validator()
    for key, schema in documents.items():
        if key == "cdx":
            continue
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            failures.append(f"{key} schema is not valid 2020-12: {exc.message}")
    cdx_schema = documents["cdx"]
    require(
        cdx_schema.get("$id") == CDX_ID,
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
    profile_uris = {uri for uri, key in validator.dispatch.items() if key.startswith("profile:")}
    sibling_uris = {uri for uri, key in validator.dispatch.items() if key.startswith("sibling:")}
    require(
        len(profile_uris) + len(sibling_uris) == len(validator.dispatch),
        "dispatch: a payload type is dispatched to more than one schema",
    )
    require(
        LINEAGE_PROFILE in profile_uris and LINEAGE_RUN_PROFILE in profile_uris,
        "dispatch: the lineage profile does not cover both lineage payload types",
    )
    require(
        len(sibling_uris) == len(SIBLING_FILES),
        f"dispatch: {len(sibling_uris)} sibling payload types for {len(SIBLING_FILES)} schemas",
    )
    print(
        f"{'ok' if len(failures) == schemas_start else 'FAIL':4}  "
        f"schemas  ({len(documents)} documents, one registry, "
        f"{len(profile_uris)} profile + {len(sibling_uris)} sibling payload types)"
    )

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
    for rel in VALID_FIXTURES:
        doc = load(ROOT / rel)
        valid_files += 1
        fixture_ids += 1
        file_ok = is_record(doc)
        key = validator.schema_key(doc) if file_ok else None
        require(file_ok, f"{rel}: not a record")
        if file_ok:
            actual = seal(doc)
            file_ok = actual == doc["id"]
            require(file_ok, f"{rel}: id is {doc['id']}, reseal gives {actual}")
            valid_runs += 1
            reason, errors = validator.check(doc)
            file_ok = file_ok and reason is None
            require(reason is None, f"{rel}: invalid against {key or '-'}: {errors[:2]}")
        print(f"{'ok' if file_ok else 'FAIL':4}  {rel}  ({key or 'core'})")

    invalid_files = 0
    for rel, key, pointer, keyword, token in INVALID_FIXTURES:
        doc = load(ROOT / rel)
        invalid_files += 1
        fixture_ids += 1
        id_ok = is_record(doc)
        require(id_ok, f"{rel}: not a record")
        if id_ok:
            actual = seal(doc)
            id_ok = actual == doc["id"]
            require(id_ok, f"{rel}: id is {doc['id']}, reseal gives {actual}")
        errors = list(validator.schemas[key].iter_errors(doc))
        require(bool(errors), f"{rel}: expected {key} to reject it")
        intended = any(
            list(error.absolute_path) == list(pointer)
            and error.validator == keyword
            and token in error.message
            for error in leaf_errors(errors)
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
    class_key = {
        # The preimage field stays "method": comparabilityClass is frozen to that
        # spelling, so renaming it would recompute every class digest.
        "method": {
            "id": row_value["tool"]["id"],
            "version": row_value["tool"]["version"],
            "codeDigest": row_value["tool"]["codeDigest"],
        },
        # The sealed class key carries each reference as its digest wrapper.
        "readPlan": {"digest": row_value["readPlan"]["ref"]["digest"]},
        "numericStackId": row_value["environment"]["numericStackId"],
        "configDigest": {"digest": row_value["config"]["digest"]},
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
    subject_copy = next(item for item in subject_record["subjects"] if item.get("type") == REP_COPY)
    require(
        subject_value.get("type") == REP_COPY
        and subject_copy["digest"] == subject_value["digest"]
        and rep_digest(subject_record["subjects"], REP_MANIFEST)
        == subject_value["modelManifestSha256"]
        and bool(rep_items(subject_record["subjects"], REP_PACKAGING))
        and bool(rep_items(subject_record["subjects"], REP_TENSOR_SUBSET)),
        "subject: subjects do not bind the typed packaging/tensor/copy/manifest representations",
    )
    require("family" not in subject_value, "subject: family is stored as a field")
    require(
        isinstance(subject_value.get("locator"), dict)
        and bool(subject_value["locator"].get("repo"))
        and bool(subject_value["locator"].get("revision")),
        "subject: repo/revision locator is missing",
    )
    subject_oms = load(ROOT / "fixtures/valid/subject-oms-root.json")
    oms_root = rep_digest(subject_oms["subjects"], REP_OMS_ROOT)
    oms_manifest = rep_digest(subject_oms["subjects"], REP_MANIFEST)
    require(
        oms_root is not None and oms_manifest is not None and oms_root != oms_manifest,
        "subject: the OMS root and the per-file manifest must be distinct representations",
    )
    print(
        f"{'ok' if len(failures) == subject_start else 'FAIL':4}  "
        "subject copy  (typed packaging/tensor-subset/copy/manifest, repo@revision)"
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
        source.get("type") == REP_COPY,
        "edge: source is not a copy representation",
    )
    expected_target = REP_FAMILY if relation == "member_of" else REP_COPY
    require(
        target.get("type") == expected_target,
        f"edge: target type {target.get('type')!r} does not fit {relation}",
    )
    expected_source_digest = rep_digest(subject_record["subjects"], REP_COPY)
    require(
        digest_value(source) == expected_source_digest,
        "edge: source does not bind the rep:copy subject",
    )
    require(
        any(
            item.get("type") == REP_COPY and item.get("digest") == source.get("digest")
            for item in edge["subjects"]
        ),
        "edge: no subject carries the source representation",
    )
    require(
        any(
            item.get("type") == target.get("type") and item.get("digest") == target.get("digest")
            for item in edge["subjects"]
        ),
        "edge: no subject carries the target representation",
    )
    row_copy = rep_digest(catalogue["subjects"], REP_COPY)
    row_manifest = rep_digest(catalogue["subjects"], REP_MANIFEST, role="tested")
    require(
        digest_value(source) == row_copy,
        "edge: source copy is not the measured row copy",
    )
    require(
        rep_digest(edge["subjects"], REP_MANIFEST) == row_manifest,
        "edge: source model manifest is not the measured row manifest",
    )
    if relation == "member_of":
        require(
            target.get("type") == REP_FAMILY and bool(digest_value(target)),
            "edge: family node has no family digest",
        )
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
        derivation_value["source"].get("type") == REP_COPY
        and derivation_value["source"].get("digest") == source.get("digest"),
        "edge: derivation source is not the subject copy",
    )
    require(
        derivation_value["target"].get("type") == REP_COPY,
        "edge: derivation target is not a model copy",
    )
    require(
        any(
            item.get("type") == REP_COPY
            and item.get("digest") == derivation_value["target"].get("digest")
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
    query_subject = next(item for item in query["subjects"] if item.get("type") == REP_COPY)
    require(
        digest_value(query_subject) == rep_digest(subject_record["subjects"], REP_COPY)
        and rep_digest(query["subjects"], REP_MANIFEST) == subject_value["modelManifestSha256"],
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
        calibration_value["tool"] == row_value["tool"],
        "calibration: tool is not the row tool",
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
    calibration_index = sha256_index(pack_records)
    unresolved = calibration_finding_unresolved(calibration, calibration_index)
    require(
        not unresolved,
        f"calibration: refs do not resolve to another record: {unresolved}",
    )
    broken = copy.deepcopy(calibration)
    broken["payload"]["value"]["galleryPopulation"]["ref"]["digest"]["sha256"] = "9f" * 32
    broken["id"] = seal(broken)
    require(
        calibration_finding_unresolved(broken, calibration_index) == ["galleryPopulation"],
        "calibration: an unresolved gallery ref was accepted",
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
        "calibration/gallery  (null and gallery resolve, background is derived, not carried)"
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
        rep_digest(manifest["subjects"], REP_CATALOGUE_ROWS) == digest_value(rows),
        "manifest: subject does not bind the row set",
    )
    require(
        not rep_items(manifest["subjects"], REP_MANIFEST),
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
        statement.get("predicateType") == LINEAGE_PROFILE,
        f"attestation: predicateType is not {LINEAGE_PROFILE}",
    )
    predicate = statement.get("predicate", {})
    require(predicate == case1, "attestation: predicate is not case-1")
    if is_record(predicate):
        actual = seal(predicate)
        require(actual == predicate["id"], "attestation: predicate id does not reseal")
        predicate_reason, predicate_errors = validator.check(predicate)
        require(
            predicate_reason is None,
            f"attestation: predicate is not a valid {LINEAGE_PROFILE} decision: "
            f"{predicate_errors[:2]}",
        )
    tested = [
        subject
        for subject in predicate.get("subjects", [])
        if subject.get("role") == "tested" and subject.get("type") == REP_MANIFEST
    ]
    require(len(tested) == 1, "attestation: predicate needs one tested rep:manifest subject")
    manifest_digest = digest_value(tested[0]) if tested else None
    if manifest_digest is not None:
        subjects = statement.get("subject", [])
        require(
            any(digest_set_value(subject.get("digest")) == manifest_digest for subject in subjects),
            "attestation: statement subject does not carry the tested manifest digest",
        )
        require(
            all(subject.get("type") == REP_MANIFEST for subject in subjects),
            "attestation: statement subject does not carry the rep:manifest type",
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
                manifest_digest is not None
                and any(
                    digest_set_value(subject.get("digest")) == manifest_digest
                    for subject in dsse_statement.get("subject", [])
                ),
                "dsse: Statement subject does not carry the tested manifest digest",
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
        cdx.get("$schema") == CDX_ID,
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
            record_reason, record_errors = validator.check(record)
            require(
                record_reason is None,
                f"cdx: {evidence['bom-ref']} fails its profile schema: {record_errors[:2]}",
            )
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
                manifest_digest is not None and hashes.get("SHA-256") == manifest_digest,
                "cdx: component SHA-256 does not equal the tested manifest",
            )
            names = {prop.get("name") for item in components for prop in item.get("properties", [])}
            require(
                "model.k8saibom.dev/digest" not in names,
                "cdx: model.k8saibom.dev/digest is an annotation input, not an emitted property",
            )
            representation = {
                prop.get("value")
                for item in components
                for prop in item.get("properties", [])
                if prop.get("name") == "aibom:representation"
            }
            require(
                representation == {REP_MANIFEST},
                "cdx: component does not carry the rep:manifest representation type",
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

    docs_start = len(failures)
    docs_root = ROOT.parent.parent / "docs/records"
    # Every docs example that mirrors a machine record: the docs copy must stay the
    # machine record, so ids and cross-references cannot drift.
    docs_mirrors: dict[str, str] = {
        "case-1.json": "fixtures/cases/case-1.json",
        "case-2.json": "fixtures/cases/case-2.json",
        "case-3.json": "fixtures/cases/case-3.json",
        "run-1.json": "fixtures/cases/run-1.json",
        "run-2.json": "fixtures/cases/run-2.json",
        "run-3.json": "fixtures/cases/run-3.json",
        "catalogue-row.json": "fixtures/valid/catalogue-row.json",
        "edge.json": "fixtures/valid/edge.json",
        "query.json": "fixtures/valid/query.json",
    }
    # A docs example added for a new case mirrors the machine record of the same name;
    # an example with no machine counterpart is a failure.
    machine_by_name = {
        path.name: path.relative_to(ROOT).as_posix()
        for directory in ("fixtures/cases", "fixtures/valid")
        for path in (ROOT / directory).glob("*.json")
    }
    docs_on_disk = {path.name for path in docs_root.glob("*.json")}
    for name in sorted(docs_on_disk - set(docs_mirrors) - {"carrier-attestation.json"}):
        rel = machine_by_name.get(name)
        require(rel is not None, f"docs records: {name} mirrors no machine record")
        if rel is not None:
            docs_mirrors[name] = rel
    require(
        set(docs_mirrors) <= docs_on_disk,
        f"docs records: missing examples: {sorted(set(docs_mirrors) - docs_on_disk)}",
    )
    docs_records = {name: load(docs_root / name) for name in docs_mirrors if name in docs_on_disk}
    docs_ids = {record["id"] for record in docs_records.values()}
    mirrored_ids = {
        load(ROOT / rel)["id"] for name, rel in docs_mirrors.items() if name in docs_records
    }
    for name, rel in docs_mirrors.items():
        if name not in docs_records:
            continue
        record = docs_records[name]
        require(
            record == load(ROOT / rel),
            f"docs records: {name} is not the machine record {rel}",
        )
        reason, errors = validator.check(record)
        require(reason is None, f"docs records: {name} fails its schema: {errors[:2]}")
        require(seal(record) == record["id"], f"docs records: {name} id does not reseal")
        for field in ("evidence", "supersedes"):
            for cited in record.get(field, []):
                require(
                    cited in docs_ids or (cited in pack_records and cited not in mirrored_ids),
                    f"docs records: {name} {field} {cited[:12]} is dangling",
                )
    docs_statement = load(docs_root / "carrier-attestation.json")
    require(
        docs_statement == load(ROOT / "carrier-attestation.json"),
        "docs records: carrier-attestation.json is not the machine statement",
    )
    docs_predicate = docs_statement.get("predicate", {})
    require(
        docs_predicate == docs_records["case-1.json"],
        "docs records: carrier predicate is not docs case-1",
    )
    docs_reason, docs_errors = validator.check(docs_predicate)
    require(
        docs_reason is None,
        f"docs records: carrier predicate fails its profile: {docs_errors[:2]}",
    )
    require(
        seal(docs_predicate) == docs_predicate.get("id"),
        "docs records: carrier predicate id does not reseal",
    )
    print(
        f"{'ok' if len(failures) == docs_start else 'FAIL':4}  "
        f"docs/records  ({len(docs_mirrors)} machine records + carrier predicate)"
    )

    gate_start = len(failures)
    records: dict[str, dict[str, Any]] = {}
    events: list[datetime] = []
    for path in sorted((ROOT / "fixtures/cases").glob("*.json")):
        record = load(path)
        events.append(parse_timestamp(record["issuedAt"]))
        # The snapshot holds current records; the gate derives a withdrawal when
        # the withdrawn record is in the pack, so the baseline reads it absent.
        if record.get("status") != "withdrawn":
            records[record["id"]] = record
    # Deterministic "now": the latest fixture event, after the withdrawal.
    evaluation_time = max(events)
    case2 = load(ROOT / "fixtures/cases/case-2.json")
    case3 = load(ROOT / "fixtures/cases/case-3.json")
    case4 = load(ROOT / "fixtures/cases/case-4.json")
    direct_parent = load(ROOT / "fixtures/cases/direct-parent-case.json")
    tested_manifest = tested_digests(case1, REP_MANIFEST)
    require(len(tested_manifest) == 1, "gate: case-1 needs one tested manifest digest")
    deployed = tested_manifest[0]
    scopes: dict[str, dict[str, Any]] = {}
    gate_reads: dict[str, GateResult] = {}
    for rel, decision, expected, bind in (
        # case-3 holds at its own run, before any binding is read.
        ("fixtures/cases/case-1.json", case1, "pass", deployed),
        ("fixtures/cases/case-2.json", case2, "fail", deployed),
        ("fixtures/cases/case-3.json", case3, "hold", None),
        ("fixtures/cases/case-4.json", case4, "hold", deployed),
    ):
        result = gate_read(decision, records, evaluation_time, validator, bind)
        gate_reads[rel] = result
        scopes[rel] = result.scope
        require(
            result.verdict == expected,
            f"{rel}: gate read is {result.verdict} ({result.reason}), expected {expected}",
        )
        claim = decision["claim"]
        parameters = claim["parameters"]
        relation = parameters["declared_relation"]
        print(
            f"gate  {rel}: {result.verdict} ({result.reason}) "
            f"run={result.run or '-'} coverage="
            f"{result.examined if result.examined is not None else '-'}/"
            f"{result.total if result.total is not None else '-'} "
            f"[{claim['id']} {relation['scheme']} {relation['term']}, "
            f"{parameters['declared_depth']}, {parameters['declared_origin']}]"
        )

    case1_scope = scopes["fixtures/cases/case-1.json"]
    require(
        set(case1_scope)
        == {
            "subject",
            "candidate",
            "referenceSet",
            "assessedRelation",
            "claim",
            "verifier",
            "tool",
            "calibration",
            "policy",
        },
        f"gate: scope key members are {sorted(case1_scope)}",
    )
    require(
        case1_scope["verifier"]["id"] == case1["issuer"],
        "gate: verifier.id is not the record issuer",
    )
    require(
        case1_scope["tool"]["version"] == case1["payload"]["value"]["tool"]["version"],
        "gate: tool.version is not the payload.value.tool version",
    )
    require(
        case1_scope["calibration"]["digest"]
        == case1["payload"]["value"]["calibration"]["digest"]["sha256"],
        "gate: calibration.digest is not the calibration content digest",
    )
    require(
        case1_scope["policy"]["digest"] == case1["policy"]["digest"],
        "gate: policy.digest is not the record policy digest",
    )
    require(
        set(case1_scope["claim"])
        == {"claimId", "scheme", "term", "qualifier", "depth", "origin", "completeness"},
        "gate: claim scope is not the declared claim",
    )
    case1_result = gate_reads["fixtures/cases/case-1.json"]
    run1_coverage = run1.get("coverage", {})
    require(
        case1_result.run == run1["id"],
        "gate: the result does not name the resolved run",
    )
    require(
        (case1_result.examined, case1_result.total)
        == (parse_count(run1_coverage.get("examined")), parse_count(run1_coverage.get("total"))),
        "gate: the result does not carry the run's examined/total",
    )
    require(
        (
            gate_reads["fixtures/cases/case-3.json"].examined,
            gate_reads["fixtures/cases/case-3.json"].total,
        )
        == (0, 224),
        "gate: case-3 does not expose 0/224 coverage",
    )
    require(
        (
            gate_reads["fixtures/cases/case-4.json"].examined,
            gate_reads["fixtures/cases/case-4.json"].total,
        )
        == (224, 224),
        "gate: case-4 does not expose 224/224 coverage",
    )
    tensor_variant = copy.deepcopy(case1)
    tensor_subject = next(
        subject
        for subject in tensor_variant["subjects"]
        if subject.get("type") == REP_TENSOR_SUBSET
    )
    tensor_subject["digest"]["sha256"] = "e" * 64
    require(
        scope_key(tensor_variant) == case1_scope,
        "gate: a different tensor-subset changes the scope key",
    )
    require(
        case1["policy"]["id"] == POLICY_ID
        and case1["policy"]["uri"] == POLICY_URI
        and case1["policy"]["version"] == CROSSWALK_VERSION
        and case1["policy"]["digest"]["sha256"] == policy_digest(),
        "gate: fixture policy profile does not match the crosswalk profile",
    )
    camel_case = copy.deepcopy(case1)
    for term in ("finetunedOn", "baseModel"):
        camel_case["claim"]["parameters"]["declared_relation"]["term"] = term
        camel_case["id"] = seal(camel_case)
        reason, errors = validator.check(camel_case)
        require(
            reason is None,
            f"claim: declared term {term!r} is rejected by the schema: {errors[:2]}",
        )
    require(
        not list(validator.core.iter_errors(case1)),
        "digest: a typed one-key lineage record does not validate",
    )
    catalogue_types = {item.get("type") for item in catalogue["subjects"]}
    require(
        catalogue_types == {REP_PACKAGING, REP_TENSOR_SUBSET, REP_COPY, REP_MANIFEST},
        f"catalogue row: the four typed representations are {sorted(catalogue_types)}",
    )
    require(
        validator.check(catalogue)[0] is None,
        "catalogue row: typed one-key subjects do not validate",
    )
    object_locator = copy.deepcopy(case1)
    object_locator["subjects"][0]["locator"] = {"uri": "https://example.org/x@r7"}
    require(
        validator.check(object_locator)[0] is None,
        "locator: a subject locator object does not validate",
    )
    string_locator = copy.deepcopy(case1)
    string_locator["inputs"][0]["locator"] = "https://example.org/a@r3"
    require(
        validator.check(string_locator)[0] is None,
        "locator: a ref locator string does not validate",
    )
    require(
        {subject.get("type") for subject in case1["subjects"] if subject.get("role") == "tested"}
        == {REP_MANIFEST, REP_TENSOR_SUBSET},
        "lineage: the tested typed representations are not present",
    )

    def resealed(record: dict[str, Any], mutate: Any) -> dict[str, Any]:
        mutated = copy.deepcopy(record)
        mutate(mutated)
        mutated["id"] = seal(mutated)
        return mutated

    def declared(
        record: dict[str, Any],
        scheme: str,
        term: str,
        claim_id: str,
        depth: str,
        qualifier: str | None = None,
    ) -> None:
        relation: dict[str, Any] = {"scheme": scheme, "term": term}
        if qualifier is not None:
            relation["qualifier"] = qualifier
        record["claim"]["id"] = claim_id
        record["claim"]["parameters"]["declared_relation"] = relation
        record["claim"]["parameters"]["declared_depth"] = depth

    def declared_case(*args: Any) -> dict[str, Any]:
        return resealed(case1, lambda record: declared(record, *args))

    def declared_related_case(
        scheme: str,
        term: str,
        claim_id: str,
        depth: str,
        relation: str,
        qualifier: str | None = None,
        completeness: str | None = None,
    ) -> dict[str, Any]:
        def mutate(record: dict[str, Any]) -> None:
            declared(record, scheme, term, claim_id, depth, qualifier)
            record["payload"]["value"]["relation"] = relation
            if completeness is not None:
                record["claim"]["parameters"]["declared_completeness"] = completeness

        return resealed(case1, mutate)

    def related(record: dict[str, Any], relation: str, claim_id: str) -> None:
        record["payload"]["value"]["relation"] = relation
        record["claim"]["id"] = claim_id

    def drop_calibration(record: dict[str, Any]) -> None:
        del record["payload"]["value"]["calibration"]

    def unresolved_null(record: dict[str, Any]) -> None:
        calibration_entry = record["payload"]["value"]["calibration"]
        calibration_entry["nullDistribution"]["digest"]["sha256"] = "9f" * 32
        calibration_entry["digest"]["sha256"] = calibration_body(calibration_entry)

    def stale_policy_digest(record: dict[str, Any]) -> None:
        record["policy"]["digest"]["sha256"] = "9f" * 32

    def stale_policy_version(record: dict[str, Any]) -> None:
        record["policy"]["version"] = "2025-01-01.1"

    def two_key_digest(record: dict[str, Any]) -> None:
        record["subjects"][0]["digest"]["copy1"] = "c" * 64

    def four_key_digest(record: dict[str, Any]) -> None:
        record["subjects"][0]["digest"] = {
            "pk1": "a" * 64,
            "ws1": "b" * 64,
            "copy1": "c" * 64,
            "sha256": "d" * 64,
        }

    def missing_representation_type(record: dict[str, Any]) -> None:
        del record["subjects"][0]["type"]

    def missing_ref_type(record: dict[str, Any]) -> None:
        del record["inputs"][0]["type"]

    def legacy_ws1_key(record: dict[str, Any]) -> None:
        value = next(iter(record["subjects"][0]["digest"].values()))
        record["subjects"][0]["digest"] = {"ws1": value}

    def scored(record: dict[str, Any], value: str) -> None:
        record["observation"]["score"]["value"] = value

    def md5_relabel(record: dict[str, Any]) -> None:
        tested = next(
            subject
            for subject in record["subjects"]
            if subject.get("role") == "tested" and subject.get("type") == REP_MANIFEST
        )
        tested["digest"] = {"md5": tested["digest"]["sha256"]}

    def open_reason(record: dict[str, Any]) -> None:
        record["reasons"] = ["unknown_reason"]

    def other_open_reason(record: dict[str, Any]) -> None:
        record["reasons"] = ["zzz_open_reason"]

    def unregistered_profile(record: dict[str, Any]) -> None:
        record["payload"]["type"] = "urn:example:unregistered:1"

    def expired(record: dict[str, Any]) -> None:
        record["expires"] = "2026-01-01T00:00:00Z"

    def supersede_case1(record: dict[str, Any]) -> None:
        record["supersedes"] = [case1["id"]]

    def conflict_with_case1(record: dict[str, Any]) -> None:
        record["outcome"] = "contradicted"
        record["observation"]["score"]["value"] = "-2.7"

    stale = copy.deepcopy(case1)
    stale["id"] = "0" * 64
    superseder = resealed(case2, supersede_case1)
    conflict = resealed(case1, conflict_with_case1)
    records_with_superseder = {**records, superseder["id"]: superseder}
    records_with_conflict = {**records, conflict["id"]: conflict}
    cve_decision = load(ROOT / "fixtures/valid/decision-cve.json")
    cve_deployed = digest_value(cve_decision["subjects"][0])
    run3 = load(ROOT / "fixtures/cases/run-3.json")
    ablations: list[tuple[str, dict[str, Any], str, str]] = [
        ("calibration removed", resealed(case1, drop_calibration), "hold", "schema_invalid"),
        ("id does not reseal", stale, "hold", "id_mismatch"),
        (
            "stale policy digest",
            resealed(case1, stale_policy_digest),
            "hold",
            "policy_digest_mismatch",
        ),
        (
            "stale policy version",
            resealed(case1, stale_policy_version),
            "hold",
            "policy_version_mismatch",
        ),
        ("case-3 null score", copy.deepcopy(case3), "hold", "run_cannot_analyse"),
        ("two-key digest", resealed(case1, two_key_digest), "hold", "schema_invalid"),
        (
            "legacy four-key subject",
            resealed(case1, four_key_digest),
            "hold",
            "schema_invalid",
        ),
        (
            "missing representation type",
            resealed(case1, missing_representation_type),
            "hold",
            "schema_invalid",
        ),
        (
            "missing candidate ref type",
            resealed(case1, missing_ref_type),
            "hold",
            "schema_invalid",
        ),
        (
            "legacy ws1 key",
            resealed(case1, legacy_ws1_key),
            "hold",
            "schema_invalid",
        ),
        (
            "md5 digest relabel",
            resealed(case1, md5_relabel),
            "hold",
            "schema_invalid",
        ),
        (
            "A3b declares direct on an any-depth row",
            declared_case("spdx@3.0.1", "descendantOf", "A3b", "direct"),
            "hold",
            "relation_inconsistent",
        ),
        (
            "A3b declares unknown on an any-depth row",
            declared_case("spdx@3.0.1", "descendantOf", "A3b", "unknown"),
            "hold",
            "relation_inconsistent",
        ),
        (
            "A3b declares any on a direct row",
            declared_related_case("c2pa@2.5", "parentOf", "A3b", "any", "fine_tuned_from"),
            "hold",
            "relation_inconsistent",
        ),
        (
            "unmapped term",
            declared_case("spdx@3.0.1", "finetunedOn", "A3b", "any"),
            "hold",
            "relation_unmapped",
        ),
        (
            "unmapped qualifier",
            declared_case("hf-card@1", "base_model", "A3b", "unknown", "pruned"),
            "hold",
            "relation_ambiguous",
        ),
        (
            "merge unknown",
            declared_related_case(
                "hf-card@1", "base_model", "A4", "unknown", "merged_from", "merge", "unknown"
            ),
            "hold",
            "composite_unassessable",
        ),
        (
            "merge incomplete",
            declared_related_case(
                "hf-card@1", "base_model", "A4", "unknown", "merged_from", "merge", "incomplete"
            ),
            "hold",
            "composite_unassessable",
        ),
        (
            "merge complete one candidate",
            declared_related_case(
                "hf-card@1", "base_model", "A4", "unknown", "merged_from", "merge", "complete"
            ),
            "hold",
            "composite_unassessable",
        ),
        (
            "composite component",
            declared_case("c2pa@2.5", "componentOf", "A4", "direct"),
            "hold",
            "composite_unassessable",
        ),
        (
            "A2 row with A3b claim",
            declared_case("hf-card@1", "base_model", "A3b", "unknown", "quantized"),
            "hold",
            "relation_inconsistent",
        ),
        (
            "ancestorOf orientation",
            declared_case("spdx@3.0.1", "ancestorOf", "A3b", "any"),
            "hold",
            "direction_unverifiable",
        ),
        (
            "parentOf wider",
            declared_related_case("c2pa@2.5", "parentOf", "A3b", "direct", "fine_tuned_from"),
            "hold",
            "directness_unverifiable",
        ),
        (
            "parentOf negative",
            resealed(
                case2,
                lambda record: declared(record, "c2pa@2.5", "parentOf", "A3b", "direct"),
            ),
            "fail",
            "contradicted",
        ),
        (
            "base_model inexact",
            declared_case("hf-card@1", "base_model", "A3b", "unknown"),
            "hold",
            "relation_ambiguous",
        ),
        (
            "A3b with quantized_from",
            resealed(case1, lambda record: related(record, "quantized_from", "A3b")),
            "hold",
            "relation_inconsistent",
        ),
        (
            "A3b direct negative",
            resealed(
                case2,
                lambda record: declared(record, "spdx@3.0.1", "descendantOf", "A3b", "direct"),
            ),
            "hold",
            "relation_inconsistent",
        ),
        (
            "unresolved null ref",
            resealed(case1, unresolved_null),
            "hold",
            "calibration_unresolvable",
        ),
        (
            "A2 with quantized_from",
            declared_related_case(
                "hf-card@1", "base_model", "A2", "direct", "quantized_from", "quantized"
            ),
            "pass",
            "satisfied",
        ),
        (
            "A2 declares any on a direct row",
            declared_related_case(
                "hf-card@1", "base_model", "A2", "any", "quantized_from", "quantized"
            ),
            "hold",
            "relation_inconsistent",
        ),
        (
            "A3a on a symmetric term",
            declared_related_case(
                "urn:aibom:transform:1", "homology", "A3a", "unknown", "homologous_to"
            ),
            "pass",
            "satisfied",
        ),
    ]
    ablation_total = 0
    for label, ablation, expected_verdict, expected_reason in ablations:
        ablation_total += 1
        result = gate_read(ablation, records, evaluation_time, validator, deployed)
        require(
            (result.verdict, result.reason) == (expected_verdict, expected_reason),
            f"gate ablation {label}: {result.verdict} ({result.reason}), "
            f"expected {expected_verdict} ({expected_reason})",
        )
        print(f"gate  ablation {label}: {result.verdict} ({result.reason})")

    licence_decision = load(ROOT / "fixtures/valid/decision-licence.json")
    licence_run = load(ROOT / "fixtures/valid/run-licence.json")
    licence_pack = {licence_run["id"]: licence_run}
    licence_deployed = digest_value(licence_decision["subjects"][0])
    licence_read = gate_read(
        licence_decision, licence_pack, evaluation_time, validator, licence_deployed
    )
    require(
        (licence_read.verdict, licence_read.reason) == ("fail", "contradicted"),
        f"gate ablation licence decision: {licence_read.verdict} ({licence_read.reason}), "
        "expected fail (contradicted)",
    )
    print(f"gate  ablation licence decision: {licence_read.verdict} ({licence_read.reason})")
    ablation_total += 1

    def laundering(record: dict[str, Any]) -> None:
        record["payload"]["value"]["licences"]["candidate"]["expression"] = "MIT"
        record["observation"]["score"]["value"] = 0
        record["outcome"] = "satisfied"
        record["reasons"] = ["licence_more_permissive_than_base"]

    laundered = gate_read(
        resealed(licence_decision, laundering),
        licence_pack,
        evaluation_time,
        validator,
        licence_deployed,
    )
    require(
        (laundered.verdict, laundered.reason) == ("hold", "licence_facts_inconsistent"),
        f"gate ablation licence laundering: {laundered.verdict} ({laundered.reason}), "
        "expected hold (licence_facts_inconsistent)",
    )
    print(f"gate  ablation licence laundering: {laundered.verdict} ({laundered.reason})")
    ablation_total += 1

    def permissive_over_restrictive(record: dict[str, Any]) -> None:
        record["payload"]["value"]["licences"]["candidate"]["expression"] = "MIT"
        record["reasons"] = ["licence_more_permissive_than_base"]

    declared_rule = gate_read(
        resealed(licence_decision, permissive_over_restrictive),
        licence_pack,
        evaluation_time,
        validator,
        licence_deployed,
    )
    require(
        (declared_rule.verdict, declared_rule.reason) == ("fail", "contradicted"),
        f"gate ablation licence declared rule with violations: {declared_rule.verdict} "
        f"({declared_rule.reason}), expected fail (contradicted)",
    )
    print(
        f"gate  ablation licence declared rule with violations: {declared_rule.verdict} "
        f"({declared_rule.reason})"
    )
    ablation_total += 1

    def identical_licences(record: dict[str, Any]) -> None:
        licences = record["payload"]["value"]["licences"]
        licences["candidate"]["expression"] = licences["base"]["expression"]

    identical = gate_read(
        resealed(licence_decision, identical_licences),
        licence_pack,
        evaluation_time,
        validator,
        licence_deployed,
    )
    require(
        (identical.verdict, identical.reason) == ("hold", "licence_not_derivative"),
        f"gate ablation identical licences contradicted: {identical.verdict} "
        f"({identical.reason}), expected hold (licence_not_derivative)",
    )
    print(
        f"gate  ablation identical licences contradicted: {identical.verdict} ({identical.reason})"
    )
    ablation_total += 1

    def unobserved_licence(record: dict[str, Any]) -> None:
        record["observation"]["score"]["value"] = None
        record["outcome"] = "inconclusive"
        record["reasons"] = ["licence_unobserved"]

    unobserved = gate_read(
        resealed(licence_decision, unobserved_licence),
        licence_pack,
        evaluation_time,
        validator,
        licence_deployed,
    )
    require(
        (unobserved.verdict, unobserved.reason) == ("hold", "inconclusive")
        and "licence_unobserved" in unobserved.reasons,
        f"gate ablation unobserved licence: {unobserved.verdict} ({unobserved.reason}) "
        f"reasons={list(unobserved.reasons)}, expected hold (inconclusive, "
        "licence_unobserved)",
    )
    print(
        f"gate  ablation unobserved licence: {unobserved.verdict} ({unobserved.reason}) "
        f"reasons={list(unobserved.reasons)}"
    )
    ablation_total += 1

    def inconsistent_score(record: dict[str, Any]) -> None:
        record["outcome"] = "satisfied"

    inconsistent = gate_read(
        resealed(licence_decision, inconsistent_score),
        licence_pack,
        evaluation_time,
        validator,
        licence_deployed,
    )
    require(
        (inconsistent.verdict, inconsistent.reason) == ("hold", "score_outcome_inconsistent"),
        f"gate ablation licence score contradicts outcome: {inconsistent.verdict} "
        f"({inconsistent.reason}), expected hold (score_outcome_inconsistent)",
    )
    print(
        f"gate  ablation licence score contradicts outcome: {inconsistent.verdict} "
        f"({inconsistent.reason})"
    )
    ablation_total += 1

    def rescored(
        record: dict[str, Any],
        value: str,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """A decision and a pack whose run carries the same statistic as the score."""
        pack = copy.deepcopy(records)
        run_id = record["observation"]["run"]
        statistics_run = pack[run_id]
        statistics_run["payload"]["value"]["statistic"]["value"] = value
        new_run_id = seal(statistics_run)
        statistics_run["id"] = new_run_id
        del pack[run_id]
        pack[new_run_id] = statistics_run
        mutated = copy.deepcopy(record)
        scored(mutated, value)
        mutated["observation"]["run"] = new_run_id
        mutated["evidence"] = [
            new_run_id if cited == run_id else cited for cited in record.get("evidence", [])
        ]
        mutated["id"] = seal(mutated)
        return mutated, pack

    for label, record, value, expected_verdict, expected_reason in (
        ("case-1 score -5", case1, "-5", "hold", "inconclusive"),
        ("case-2 score 0", case2, "0", "hold", "inconclusive"),
        ("case-2 score 5", case2, "5", "hold", "inconclusive"),
        # The band endpoints are inclusive: a score equal to acceptAt satisfies and a
        # score equal to rejectAt contradicts. The abstention band is the open interval.
        ("case-1 score at acceptAt", case1, "2", "pass", "satisfied"),
        ("case-1 score just below acceptAt", case1, "1.9", "hold", "inconclusive"),
        ("case-2 score at rejectAt", case2, "-2", "fail", "contradicted"),
    ):
        ablation_total += 1
        ablation, pack = rescored(record, value)
        result = gate_read(ablation, pack, evaluation_time, validator, deployed)
        require(
            (result.verdict, result.reason) == (expected_verdict, expected_reason),
            f"gate ablation {label}: {result.verdict} ({result.reason}), "
            f"expected {expected_verdict} ({expected_reason})",
        )
        print(f"gate  ablation {label}: {result.verdict} ({result.reason})")

    def a3a_directed(record: dict[str, Any]) -> None:
        declared(record, "spdx@3.0.1", "descendantOf", "A3a", "any")
        record["payload"]["value"]["relation"] = "homologous_to"

    directed_key = ("spdx@3.0.1", "descendantOf")
    original_entry = CROSSWALK[directed_key]
    CROSSWALK[directed_key] = CrosswalkEntry(
        "A3a",
        "any",
        "directed",
        "equivalent",
        "synthetic directed A3a row for the direction check",
    )
    try:
        synthetic = resealed(case1, a3a_directed)
        synthetic["policy"]["digest"]["sha256"] = policy_digest()
        synthetic["id"] = seal(synthetic)
        result = gate_read(synthetic, records, evaluation_time, validator, deployed)
    finally:
        CROSSWALK[directed_key] = original_entry
    ablation_total += 1
    require(
        (result.verdict, result.reason) == ("hold", "direction_unverifiable"),
        f"gate ablation A3a on a directed term: {result.verdict} ({result.reason}), "
        "expected hold (direction_unverifiable)",
    )
    print(f"gate  ablation A3a on a directed term: {result.verdict} ({result.reason})")

    in_band = gate_read(case4, records, evaluation_time, validator, deployed)
    require(
        in_band.reason == "score_in_abstention_band",
        f"gate ablation case-4 in band: {in_band.verdict} ({in_band.reason}), "
        "expected hold (score_in_abstention_band)",
    )
    print(f"gate  ablation case-4 in band: {in_band.verdict} ({in_band.reason})")
    ablation_total += 1

    # A consumer holding a signed OMS root joins in two hops: the OMS root names a
    # subject record, and that record's manifest digest is the one the decision tests.
    # The lineage profile caps decision subjects at two, so the OMS root is not a
    # third decision subject; the subject record carries it.
    oms_manifest_digest = rep_digest(subject_oms["subjects"], REP_MANIFEST)
    require(
        oms_manifest_digest == rep_digest(case1["subjects"], REP_MANIFEST),
        "subject: the OMS root is not paired with the decision's tested manifest",
    )
    require(
        rep_digest(subject_oms["subjects"], REP_OMS_ROOT)
        != rep_digest(case1["subjects"], REP_MANIFEST),
        "subject: the OMS root equals the per-file manifest digest",
    )
    ablation_total += 1
    print(
        "gate  ablation OMS root two-hop join: ok (subject record pairs root with tested manifest)"
    )

    unbound = gate_read(case1, records, evaluation_time, validator, "0" * 64)
    require(
        (unbound.verdict, unbound.reason) == ("hold", "unbound"),
        f"gate ablation unbound deployed digest: {unbound.verdict} ({unbound.reason}), "
        "expected hold (unbound)",
    )
    print(f"gate  ablation unbound deployed digest: {unbound.verdict} ({unbound.reason})")
    ablation_total += 1

    unbound_missing = gate_read(case1, records, evaluation_time, validator)
    require(
        (unbound_missing.verdict, unbound_missing.reason) == ("hold", "unbound"),
        f"gate ablation no deployed digest: {unbound_missing.verdict} "
        f"({unbound_missing.reason}), expected hold (unbound)",
    )
    print(
        f"gate  ablation no deployed digest: {unbound_missing.verdict} ({unbound_missing.reason})"
    )
    ablation_total += 1

    runless = {
        record_id: record for record_id, record in records.items() if record_id != run1["id"]
    }
    unresolved = gate_read(case1, runless, evaluation_time, validator, deployed)
    require(
        (unresolved.verdict, unresolved.reason, unresolved.examined, unresolved.total)
        == ("hold", "run_unresolved", None, None),
        f"gate ablation unresolved run coverage: {unresolved.verdict} "
        f"({unresolved.reason}) coverage={unresolved.examined}/{unresolved.total}, "
        "expected hold (run_unresolved) coverage=None/None",
    )
    print(
        f"gate  ablation unresolved run coverage: {unresolved.verdict} "
        f"({unresolved.reason}) coverage=unknown"
    )
    ablation_total += 1

    def decision_tool_mismatch(record: dict[str, Any]) -> None:
        record["payload"]["value"]["tool"]["version"] = "9.9"

    tool_mismatch = gate_read(
        resealed(case1, decision_tool_mismatch), records, evaluation_time, validator, deployed
    )
    require(
        (tool_mismatch.verdict, tool_mismatch.reason) == ("hold", "tool_mismatch"),
        f"gate ablation decision tool differs from the run: {tool_mismatch.verdict} "
        f"({tool_mismatch.reason}), expected hold (tool_mismatch)",
    )
    print(
        f"gate  ablation decision tool differs from the run: {tool_mismatch.verdict} "
        f"({tool_mismatch.reason})"
    )
    ablation_total += 1

    conflicted = gate_read(case1, records_with_conflict, evaluation_time, validator, deployed)
    require(
        (conflicted.verdict, conflicted.reason) == ("hold", "decision_conflict"),
        f"gate ablation conflicting current decisions: {conflicted.verdict} "
        f"({conflicted.reason}), expected hold (decision_conflict)",
    )
    print(
        f"gate  ablation conflicting current decisions: {conflicted.verdict} ({conflicted.reason})"
    )
    ablation_total += 1

    unregistered = gate_read(
        resealed(case1, unregistered_profile), records, evaluation_time, validator, deployed
    )
    require(
        (unregistered.verdict, unregistered.reason) == ("hold", "unregistered_profile"),
        f"gate ablation unregistered profile: {unregistered.verdict} "
        f"({unregistered.reason}), expected hold (unregistered_profile)",
    )
    print(f"gate  ablation unregistered profile: {unregistered.verdict} ({unregistered.reason})")
    ablation_total += 1

    carried = gate_read(resealed(case1, open_reason), records, evaluation_time, validator, deployed)
    require(
        (carried.verdict, carried.reason) == ("pass", "satisfied"),
        f"gate ablation unknown reason carried: {carried.verdict} ({carried.reason}), "
        "expected pass (satisfied)",
    )
    require(
        carried.reasons == ("unknown_reason",),
        f"gate ablation unknown reason carried: reasons are {carried.reasons}",
    )
    print(
        f"gate  ablation unknown reason carried: {carried.verdict} ({carried.reason}) "
        f"reasons={list(carried.reasons)}"
    )
    ablation_total += 1

    carried_negative = gate_read(
        resealed(case2, other_open_reason), records, evaluation_time, validator, deployed
    )
    require(
        (carried_negative.verdict, carried_negative.reason) == ("fail", "contradicted"),
        f"gate ablation open reason does not change outcome: {carried_negative.verdict} "
        f"({carried_negative.reason}), expected fail (contradicted)",
    )
    require(
        carried_negative.reasons == ("zzz_open_reason",),
        f"gate ablation open reason does not change outcome: reasons are "
        f"{carried_negative.reasons}",
    )
    print(
        f"gate  ablation open reason does not change outcome: {carried_negative.verdict} "
        f"({carried_negative.reason}) reasons={list(carried_negative.reasons)}"
    )
    ablation_total += 1

    superseded = gate_read(case1, records_with_superseder, evaluation_time, validator, deployed)
    require(
        (superseded.verdict, superseded.reason) == ("hold", "decision_superseded"),
        f"gate ablation superseded is not current: {superseded.verdict} "
        f"({superseded.reason}), expected hold (decision_superseded)",
    )
    print(f"gate  ablation superseded is not current: {superseded.verdict} ({superseded.reason})")
    ablation_total += 1

    expired_read = gate_read(
        resealed(case1, expired), records, evaluation_time, validator, deployed
    )
    require(
        (expired_read.verdict, expired_read.reason) == ("hold", "decision_expired"),
        f"gate ablation expired: {expired_read.verdict} ({expired_read.reason}), "
        "expected hold (decision_expired)",
    )
    print(f"gate  ablation expired: {expired_read.verdict} ({expired_read.reason})")
    ablation_total += 1

    cve_contradicted = resealed(
        cve_decision, lambda record: record.__setitem__("outcome", "contradicted")
    )
    cve_result = gate_read(cve_contradicted, records, evaluation_time, validator, cve_deployed)
    require(
        (cve_result.verdict, cve_result.reason) == ("fail", "contradicted"),
        f"gate ablation cve contradicted: {cve_result.verdict} ({cve_result.reason}), "
        "expected fail (contradicted)",
    )
    print(f"gate  ablation cve contradicted: {cve_result.verdict} ({cve_result.reason})")
    ablation_total += 1

    direct_result = gate_read(direct_parent, records, evaluation_time, validator, deployed)
    require(
        direct_parent["claim"]["id"] == "A3b"
        and direct_parent["claim"]["parameters"]["declared_depth"] == "direct"
        and direct_parent["outcome"] == "satisfied",
        "gate: the direct-parent fixture is not an A3b direct satisfied decision",
    )
    require(
        (direct_result.verdict, direct_result.reason) == ("hold", "directness_unverifiable"),
        f"gate ablation direct parent: {direct_result.verdict} ({direct_result.reason}), "
        "expected hold (directness_unverifiable)",
    )
    print(f"gate  ablation direct parent: {direct_result.verdict} ({direct_result.reason})")
    ablation_total += 1

    def twin_pack(twin: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """The snapshot with one synthetic decision added."""
        return {**records, twin["id"]: twin}

    unsealed = copy.deepcopy(case1)
    conflict_with_case1(unsealed)
    unsealed["id"] = "f" * 64
    unsealed_result = gate_read(case1, twin_pack(unsealed), evaluation_time, validator, deployed)
    require(
        (unsealed_result.verdict, unsealed_result.reason) == ("pass", "satisfied"),
        f"gate ablation unsealed twin ignored: {unsealed_result.verdict} "
        f"({unsealed_result.reason}), expected pass (satisfied)",
    )
    print(
        f"gate  ablation unsealed twin ignored: {unsealed_result.verdict} "
        f"({unsealed_result.reason})"
    )
    ablation_total += 1

    inconclusive_twin = resealed(
        case1, lambda record: record.__setitem__("outcome", "inconclusive")
    )
    inconclusive_result = gate_read(
        case1, twin_pack(inconclusive_twin), evaluation_time, validator, deployed
    )
    require(
        (inconclusive_result.verdict, inconclusive_result.reason) == ("pass", "satisfied"),
        f"gate ablation inconclusive sibling does not conflict: "
        f"{inconclusive_result.verdict} ({inconclusive_result.reason}), "
        "expected pass (satisfied)",
    )
    print(
        f"gate  ablation inconclusive sibling does not conflict: "
        f"{inconclusive_result.verdict} ({inconclusive_result.reason})"
    )
    ablation_total += 1

    def foreign_conflict(record: dict[str, Any]) -> None:
        conflict_with_case1(record)
        record["issuer"] = "urn:example:other"

    foreign_conflict_twin = resealed(case1, foreign_conflict)
    foreign_conflict_result = gate_read(
        case1, twin_pack(foreign_conflict_twin), evaluation_time, validator, deployed
    )
    require(
        (foreign_conflict_result.verdict, foreign_conflict_result.reason) == ("pass", "satisfied"),
        f"gate ablation foreign-issuer twin ignored: {foreign_conflict_result.verdict} "
        f"({foreign_conflict_result.reason}), expected pass (satisfied)",
    )
    print(
        f"gate  ablation foreign-issuer twin ignored: {foreign_conflict_result.verdict} "
        f"({foreign_conflict_result.reason})"
    )
    ablation_total += 1

    def supersede_and_expire(record: dict[str, Any]) -> None:
        record["supersedes"] = [case1["id"]]
        record["expires"] = "2026-01-01T00:00:00Z"

    def supersede_as_foreign(record: dict[str, Any]) -> None:
        record["supersedes"] = [case1["id"]]
        record["issuer"] = "urn:example:other"

    def supersede_without_inputs(record: dict[str, Any]) -> None:
        record["supersedes"] = [case1["id"]]
        del record["inputs"]

    expired_superseder = resealed(case2, supersede_and_expire)
    expired_superseder_result = gate_read(
        case1, twin_pack(expired_superseder), evaluation_time, validator, deployed
    )
    require(
        (expired_superseder_result.verdict, expired_superseder_result.reason)
        == ("hold", "decision_superseded"),
        f"gate ablation expired superseder still supersedes: "
        f"{expired_superseder_result.verdict} ({expired_superseder_result.reason}), "
        "expected hold (decision_superseded)",
    )
    print(
        f"gate  ablation expired superseder still supersedes: "
        f"{expired_superseder_result.verdict} ({expired_superseder_result.reason})"
    )
    ablation_total += 1

    foreign_superseder = resealed(case2, supersede_as_foreign)
    foreign_superseder_result = gate_read(
        case1, twin_pack(foreign_superseder), evaluation_time, validator, deployed
    )
    require(
        (foreign_superseder_result.verdict, foreign_superseder_result.reason)
        == ("pass", "satisfied"),
        f"gate ablation foreign-issuer superseder ignored: "
        f"{foreign_superseder_result.verdict} ({foreign_superseder_result.reason}), "
        "expected pass (satisfied)",
    )
    print(
        f"gate  ablation foreign-issuer superseder ignored: "
        f"{foreign_superseder_result.verdict} ({foreign_superseder_result.reason})"
    )
    ablation_total += 1

    invalid_superseder = resealed(case2, supersede_without_inputs)
    invalid_superseder_result = gate_read(
        case1, twin_pack(invalid_superseder), evaluation_time, validator, deployed
    )
    require(
        (invalid_superseder_result.verdict, invalid_superseder_result.reason)
        == ("pass", "satisfied"),
        f"gate ablation schema-invalid superseder ignored: "
        f"{invalid_superseder_result.verdict} ({invalid_superseder_result.reason}), "
        "expected pass (satisfied)",
    )
    print(
        f"gate  ablation schema-invalid superseder ignored: "
        f"{invalid_superseder_result.verdict} ({invalid_superseder_result.reason})"
    )
    ablation_total += 1

    cve_bound = gate_read(cve_decision, records, evaluation_time, validator, cve_deployed)
    require(
        (cve_bound.verdict, cve_bound.reason) == ("pass", "satisfied"),
        f"gate ablation cve binds its own subject digest: {cve_bound.verdict} "
        f"({cve_bound.reason}), expected pass (satisfied)",
    )
    print(
        f"gate  ablation cve binds its own subject digest: {cve_bound.verdict} ({cve_bound.reason})"
    )
    ablation_total += 1

    cve_foreign = gate_read(cve_decision, records, evaluation_time, validator, "0" * 64)
    require(
        (cve_foreign.verdict, cve_foreign.reason) == ("hold", "unbound"),
        f"gate ablation cve foreign digest unbound: {cve_foreign.verdict} "
        f"({cve_foreign.reason}), expected hold (unbound)",
    )
    print(
        f"gate  ablation cve foreign digest unbound: {cve_foreign.verdict} ({cve_foreign.reason})"
    )
    ablation_total += 1

    cve_other_twin = copy.deepcopy(cve_decision)
    cve_other_twin["outcome"] = "contradicted"
    cve_other_twin["subjects"][0]["digest"]["sha256"] = "b1" * 32
    cve_other_twin["id"] = seal(cve_other_twin)
    cve_other_result = gate_read(
        cve_decision, twin_pack(cve_other_twin), evaluation_time, validator, cve_deployed
    )
    require(
        (cve_other_result.verdict, cve_other_result.reason) == ("pass", "satisfied"),
        f"gate ablation cve other package does not conflict: {cve_other_result.verdict} "
        f"({cve_other_result.reason}), expected pass (satisfied)",
    )
    print(
        f"gate  ablation cve other package does not conflict: {cve_other_result.verdict} "
        f"({cve_other_result.reason})"
    )
    ablation_total += 1

    cve_twin = copy.deepcopy(cve_decision)
    cve_twin["outcome"] = "contradicted"
    cve_twin["id"] = seal(cve_twin)
    cve_conflict = gate_read(
        cve_decision, twin_pack(cve_twin), evaluation_time, validator, cve_deployed
    )
    require(
        (cve_conflict.verdict, cve_conflict.reason) == ("hold", "decision_conflict"),
        f"gate ablation cve same package conflicts: {cve_conflict.verdict} "
        f"({cve_conflict.reason}), expected hold (decision_conflict)",
    )
    print(
        f"gate  ablation cve same package conflicts: {cve_conflict.verdict} ({cve_conflict.reason})"
    )
    ablation_total += 1

    def cve_cites_dead_run(record: dict[str, Any]) -> None:
        record["observation"]["run"] = run3["id"]

    cve_dead = resealed(cve_decision, cve_cites_dead_run)
    cve_dead_result = gate_read(cve_dead, records, evaluation_time, validator, cve_deployed)
    require(
        (cve_dead_result.verdict, cve_dead_result.reason) == ("hold", "run_cannot_analyse"),
        f"gate ablation cve cites a dead run: {cve_dead_result.verdict} "
        f"({cve_dead_result.reason}), expected hold (run_cannot_analyse)",
    )
    print(
        f"gate  ablation cve cites a dead run: {cve_dead_result.verdict} ({cve_dead_result.reason})"
    )
    ablation_total += 1

    withdrawal = load(ROOT / "fixtures/cases/withdrawn-case-1.json")
    require(withdrawal.get("status") == "withdrawn", "withdrawal: status is not withdrawn")
    require(
        withdrawal.get("supersedes") == [case1["id"]],
        "withdrawal: supersedes is not exactly the case-1 decision",
    )
    require(
        withdrawal.get("issuer") == case1.get("issuer"),
        "withdrawal: issuer is not the target issuer",
    )
    withdrawn_result = gate_read(case1, twin_pack(withdrawal), evaluation_time, validator, deployed)
    require(
        (withdrawn_result.verdict, withdrawn_result.reason) == ("hold", "decision_withdrawn"),
        f"gate ablation withdrawal from the snapshot: {withdrawn_result.verdict} "
        f"({withdrawn_result.reason}), expected hold (decision_withdrawn)",
    )
    print(
        f"gate  ablation withdrawal from the snapshot: {withdrawn_result.verdict} "
        f"({withdrawn_result.reason})"
    )
    ablation_total += 1

    foreign_withdrawal = resealed(
        withdrawal, lambda record: record.__setitem__("issuer", "urn:example:other")
    )
    foreign_withdrawal_result = gate_read(
        case1, twin_pack(foreign_withdrawal), evaluation_time, validator, deployed
    )
    require(
        (foreign_withdrawal_result.verdict, foreign_withdrawal_result.reason)
        == ("pass", "satisfied"),
        f"gate ablation foreign-issuer withdrawal ignored: "
        f"{foreign_withdrawal_result.verdict} ({foreign_withdrawal_result.reason}), "
        "expected pass (satisfied)",
    )
    print(
        f"gate  ablation foreign-issuer withdrawal ignored: "
        f"{foreign_withdrawal_result.verdict} ({foreign_withdrawal_result.reason})"
    )
    ablation_total += 1

    print(f"{'ok' if len(failures) == gate_start else 'FAIL':4}  gate reads")

    schema_list = ", ".join(f"{key}={documents[key]['$id']}" for key in sorted(documents))
    print(f"schemas: {len(documents)} documents in one registry ({schema_list})")
    print(
        f"dispatch: {len(profile_uris)} profile payload types and "
        f"{len(sibling_uris)} sibling payload types; "
        "unknown payload.type holds unregistered_profile"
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
    print(
        f"policy: {POLICY_ID} {CROSSWALK_VERSION} {policy_digest()[:12]} "
        f"({len(CROSSWALK_ROWS)} crosswalk rows)"
    )
    print("edge: member_of and fine_tuned_from store one direction; inverses are derived")
    print("query: five separate outputs each carry status and coverage; no threshold or UNKNOWN")
    print(
        "calibration: null and gallery population are distinct and resolving; "
        "the background is derived and not separately carried"
    )
    print(
        "manifest: one authority, one HF source and one OCI mirror; typed rights gate row inclusion"
    )
    print("measurement schemas: declared equals the schemas derived from the measurements")
    print(
        "cyclonedx: 1.6 schema valid, attachments canonical, evidence resolves, "
        "component hash matches"
    )
    for name in ("case-1", "case-2", "case-3", "case-4"):
        result = gate_reads[f"fixtures/cases/{name}.json"]
        run_id = result.run or "unknown"
        coverage = (
            "unknown"
            if result.examined is None or result.total is None
            else f"{result.examined}/{result.total}"
        )
        print(f"gate  readback {name}: {result.verdict} run={run_id} coverage={coverage}")
    print(
        "gate: case-1 pass, case-2 fail, case-3 and case-4 hold; "
        f"{ablation_total} in-memory ablations hold or pass as expected; "
        "a decisive read without a deployed digest holds unbound; "
        "case-1 withdrawn from the snapshot holds with decision_withdrawn"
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

"""Consumer verification tests for all six #78 assessment contracts.

The synthetic tests build small records directly.  The generated-pack tests
exercise the real artifacts emitted by ``pbench-records generate`` so the
consumer, schemas, registry, and contract fixtures stay aligned.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from pbench.records.canonical import (
    canonical_bytes,
    content_digest,
    seal_record,
    sha256_digest,
)
from pbench.records.consumer import TrustPolicy, gate_for, verify
from pbench.records.model import (
    DECISION_RESULT_TYPES,
    DECISION_SCHEMA_IDS,
    ENVELOPE_URI,
    RECORD_MEDIA_TYPE,
    RUN_RESULT_TYPES,
    RUN_SCHEMA_IDS,
)

CLOCK = "2026-12-20T12:00:00Z"
ISSUER = "https://example.org/verifier"
POLICY_ISSUER = "https://example.org/policy-service"
CONTRACT_IDS = {
    "lineage": "urn:aibom:contract:lineage:1",
    "licence": "urn:aibom:contract:licence:1",
    "cve": "urn:aibom:contract:cve:1",
    "mcp": "urn:aibom:contract:mcp:1",
    "skills": "urn:aibom:contract:skills:1",
    "benchmark": "urn:aibom:contract:benchmark:1",
}
RECORDS_ROOT = Path(__file__).resolve().parents[2] / "records"


def digest(label: str) -> dict[str, str]:
    return sha256_digest(label.encode())


def contract_ref(domain: str) -> dict[str, Any]:
    return {
        "id": CONTRACT_IDS[domain],
        "version": "1.0",
        "digest": content_digest(contract_document(domain)),
        "mediaType": "application/json",
    }


def schema_ref(domain: str, kind: str) -> dict[str, Any]:
    return {
        "uri": RUN_SCHEMA_IDS[domain] if kind == "run" else DECISION_SCHEMA_IDS[domain],
        "version": "1.0",
        "digest": content_digest(minimal_schema(domain, kind)),
    }


def contract_document(domain: str) -> dict[str, Any]:
    return {
        "domain": domain,
        "id": CONTRACT_IDS[domain],
        "version": "1.0",
        "mediaType": "application/json",
        "schemaLess": domain in {"cve", "skills"},
        "schemas": {
            "run": {
                "uri": RUN_SCHEMA_IDS[domain],
                "version": "1.0",
                "digest": content_digest(minimal_schema(domain, "run")),
            },
            "decision": {
                "uri": DECISION_SCHEMA_IDS[domain],
                "version": "1.0",
                "digest": content_digest(minimal_schema(domain, "decision")),
            },
        },
    }


def minimal_schema(domain: str, kind: str) -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": RUN_SCHEMA_IDS[domain] if kind == "run" else DECISION_SCHEMA_IDS[domain],
        "type": "object",
    }


def subject(role: str, representation: str, label: str, **extra: Any) -> dict[str, Any]:
    value = {
        "role": role,
        "type": representation,
        "digest": digest(label),
    }
    value.update(extra)
    return value


def resource(role: str, representation: str, label: str, **extra: Any) -> dict[str, Any]:
    value = {"role": role, "type": representation, "digest": digest(label)}
    value.update(extra)
    return value


def method(label: str = "method") -> dict[str, Any]:
    return {"id": "urn:example:method", "version": "1.0", "digest": digest(label)}


def coverage(examined: int, total: int | None, unit: str) -> dict[str, Any]:
    return {"examined": examined, "total": total, "unit": unit}


def base_record(
    domain: str,
    kind: str,
    subjects: list[dict[str, Any]],
    *,
    issuer: str = ISSUER,
    issued_at: str = "2026-12-20T10:00:00Z",
) -> dict[str, Any]:
    result_type = RUN_RESULT_TYPES[domain] if kind == "run" else DECISION_RESULT_TYPES[domain]
    record = {
        "envelope": ENVELOPE_URI,
        "envelopeVersion": "1.0",
        "kind": kind,
        "issuer": issuer,
        "issuedAt": issued_at,
        "lifecycle": {"state": "active", "expiresAt": "2027-12-20T10:00:00Z"},
        "subjects": subjects,
        "contract": contract_ref(domain),
        "result": {
            "type": result_type,
            "typeVersion": "1.0",
            "schema": schema_ref(domain, kind),
            "value": {},
        },
    }
    if kind == "decision":
        record["decision"] = {"outcome": "inconclusive", "reasons": ["placeholder"]}
    return record


class Store(dict):
    def add_bytes(self, data: bytes) -> dict[str, str]:
        ref = sha256_digest(data)
        self[ref["value"]] = data
        return ref

    def add_json(self, value: Any) -> dict[str, str]:
        return self.add_bytes(canonical_bytes(value))

    def add_artifact(self, label: str) -> dict[str, str]:
        data = label.encode()
        ref = sha256_digest(data)
        self[ref["value"]] = data
        return ref


def provision(
    domains: list[str], labels: list[str]
) -> tuple[Store, dict[str, Any], list[dict[str, Any]]]:
    store = Store()
    contracts = {}
    for domain in domains:
        store.add_json(contract_document(domain))
        store.add_json(minimal_schema(domain, "run"))
        store.add_json(minimal_schema(domain, "decision"))
        contracts[domain] = contract_document(domain)
    for label in labels:
        store.add_artifact(label)
    registry_entries = []
    for domain in domains:
        for kind, type_map, _schema_map in (
            ("run", RUN_RESULT_TYPES, RUN_SCHEMA_IDS),
            ("decision", DECISION_RESULT_TYPES, DECISION_SCHEMA_IDS),
        ):
            registry_entries.append(
                {
                    "type": type_map[domain],
                    "version": "1.0",
                    "kind": kind,
                    "status": "active",
                    "schema": schema_ref(domain, kind),
                    "contracts": [contract_ref(domain)],
                }
            )
    registry_entries.sort(key=lambda e: (e["type"], e["version"], e["kind"]))
    registry = {
        "format": "urn:aibom:result-type-registry:1",
        "version": "1.0",
        "revision": 1,
        "entries": registry_entries,
    }
    registry["id"] = (
        "sha256:" + content_digest({k: v for k, v in registry.items() if k != "id"})["value"]
    )
    return store, registry, contracts


def run_ref(run: dict[str, Any]) -> dict[str, Any]:
    return {"id": run["id"], "mediaType": RECORD_MEDIA_TYPE}


def seal(record: dict[str, Any]) -> dict[str, Any]:
    record = copy.deepcopy(record)
    record.pop("id", None)
    return seal_record(record)


def policy(domain: str, parameters: dict[str, Any], *, uri: str | None = None) -> dict[str, Any]:
    value = {
        "id": f"urn:example:policy:{domain}:1",
        "version": "1.0",
        "parameters": parameters,
    }
    if uri is not None:
        value["uri"] = uri
    return {
        **value,
        "digest": content_digest(
            {"id": value["id"], "version": value["version"], "parameters": parameters}
        ),
    }


def verify_record(
    record: dict[str, Any],
    records: list[dict[str, Any]],
    store: Store,
    registry: dict[str, Any],
    expected: Any,
    *,
    trust: TrustPolicy | None = None,
):
    return verify(
        record,
        records,
        store,
        registry,
        trust or TrustPolicy(),
        expected,
        CLOCK,
    )


# ---------------------------------------------------------------------------
# Generated pack integration


def _generated_store() -> dict[str, bytes]:
    store: dict[str, bytes] = {}
    for path in (RECORDS_ROOT / "fixtures" / "artifacts" / "sha256").glob("*"):
        data = path.read_bytes()
        store[path.name] = data
        store[f"sha256:{path.name}"] = data
    for pattern in ("schemas/*.json", "contracts/*.json", "policies/*.json"):
        for path in RECORDS_ROOT.glob(pattern):
            data = path.read_bytes()
            value = sha256_digest(data)["value"]
            store[value] = data
            store[f"sha256:{value}"] = data
    for path in (RECORDS_ROOT / "fixtures" / "valid").rglob("*.json"):
        record = json.loads(path.read_text())
        data = canonical_bytes(record)
        value = sha256_digest(data)["value"]
        store[value] = data
        store[f"sha256:{value}"] = data
    return store


def _generated_records() -> dict[str, dict[str, Any]]:
    records = {}
    for path in (RECORDS_ROOT / "fixtures" / "valid").rglob("*.json"):
        record = json.loads(path.read_text())
        records[record["id"]] = record
    return records


def _generated_registry() -> dict[str, Any]:
    return json.loads((RECORDS_ROOT / "registry" / "index.json").read_text())


def _expected(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"type": item["type"], "digest": item["digest"]} for item in record["subjects"]]


def test_generated_valid_records_accepted_and_cases_gate():
    store = _generated_store()
    records = _generated_records()
    registry = _generated_registry()
    # The fixture store pins the derivation attestation bytes; trust them
    # explicitly rather than treating a digest as self-authenticating.
    trust = TrustPolicy(trusted_derivations=frozenset(f"sha256:{key}" for key in store))
    # A valid same-issuer, same-scope supersession link makes the target
    # record stale (superseded) over the full set; only records that no other
    # valid record supersedes must be accepted.
    superseded = {
        record_id
        for other in records.values()
        for record_id in other.get("lifecycle", {}).get("supersedes", [])
    }
    outcomes: dict[str, tuple[str | None, str]] = {}
    for record in records.values():
        result = verify(
            record,
            records,
            store,
            registry,
            trust,
            _expected(record),
            CLOCK,
        )
        if record["id"] in superseded:
            assert result.status == "stale", (
                record["id"],
                result.status,
                result.reasons,
            )
            assert result.reasons == ("superseded",), (record["id"], result.reasons)
            assert result.outcome is None
            assert result.gate == "hold"
        else:
            assert result.status == "accepted", (
                record["id"],
                result.status,
                result.reasons,
            )
        outcomes[record["id"]] = (result.outcome, result.gate)

    index = json.loads((RECORDS_ROOT / "fixtures" / "index.json").read_text())
    expected_cases = {
        "case-1": ("satisfied", "pass"),
        "case-2": ("contradicted", "fail"),
        "case-3": ("inconclusive", "hold"),
        "case-4": ("inconclusive", "hold"),
        "case-5": ("satisfied", "pass"),
        "case-6": ("inconclusive", "hold"),
    }
    for case in index["lineageCases"]:
        assert outcomes[case["id"]] == expected_cases[case["case"]]
    assert {case["case"] for case in index["lineageCases"]} == set(expected_cases)

    # The two-revision CVE case: the superseded first decision holds while
    # the current second decision gates per its satisfied outcome (cve.md 7.4).
    by_name = {entry["name"]: entry["id"] for entry in index["valid"]}
    assert outcomes[by_name["cve-decision-i1"]] == (None, "hold")
    assert outcomes[by_name["cve-decision-i2"]] == ("satisfied", "pass")


@pytest.mark.parametrize(
    "domain",
    ["lineage", "licence", "cve", "mcp", "skills", "benchmark"],
)
def test_generated_decisions_missing_run_are_indeterminate(domain):
    store = _generated_store()
    records = _generated_records()
    registry = _generated_registry()
    decision = next(
        record
        for record in records.values()
        if record["kind"] == "decision" and domain in record["result"]["type"]
    )
    result = verify(
        decision,
        [decision],
        store,
        registry,
        TrustPolicy(),
        _expected(decision),
        CLOCK,
    )
    assert result.status == "indeterminate"
    assert result.reasons == ("run_unresolved",)
    assert result.outcome is None


@pytest.mark.parametrize(
    "domain",
    ["lineage", "licence", "cve", "mcp", "skills", "benchmark"],
)
def test_generated_decisions_unknown_contract_are_unsupported(domain):
    store = _generated_store()
    records = _generated_records()
    registry = _generated_registry()
    decision = next(
        record
        for record in records.values()
        if record["kind"] == "decision" and domain in record["result"]["type"]
    )
    mutated = copy.deepcopy(decision)
    mutated["contract"]["digest"] = digest("contract-not-in-registry")
    mutated = seal_record({k: v for k, v in mutated.items() if k != "id"})
    result = verify(
        mutated,
        [mutated],
        store,
        registry,
        TrustPolicy(),
        _expected(mutated),
        CLOCK,
    )
    assert result.status == "unsupported"
    assert result.reasons in {
        ("contract_not_registered",),
        ("contract_unavailable",),
    }
    assert result.outcome is None


def test_generated_invalid_records_are_invalid():
    store = _generated_store()
    records = _generated_records()
    registry = _generated_registry()
    trust = TrustPolicy(trusted_derivations=frozenset(f"sha256:{key}" for key in store))
    for path in sorted((RECORDS_ROOT / "fixtures" / "invalid").glob("*.json")):
        raw = path.read_bytes()
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            record = None
        if isinstance(record, dict) and "subjects" in record:
            expected = _expected(record)
            candidate = record
        else:
            expected = {"type": "*", "digest": {"alg": "sha256", "value": "0" * 64}}
            candidate = raw
        result = verify(candidate, records, store, registry, trust, expected, CLOCK)
        assert result.status == "invalid", (path.name, result.status, result.reasons)
        assert result.outcome is None
        assert result.gate == "hold"


# ---------------------------------------------------------------------------
# Core envelope behaviour


def test_unknown_result_type_is_unsupported_not_negative():
    store, registry, _ = provision([], [])
    record = {
        "envelope": ENVELOPE_URI,
        "envelopeVersion": "1.0",
        "kind": "run",
        "issuer": ISSUER,
        "issuedAt": "2026-12-20T09:00:00Z",
        "lifecycle": {"state": "active"},
        "subjects": [subject("tested", "rep:manifest", "s")],
        "result": {"type": "urn:example:unknown:1", "typeVersion": "1.0", "value": {}},
        "run": {"status": "completed", "method": method()},
    }
    record = seal_record(record)
    result = verify_record(
        record,
        [record],
        store,
        registry,
        {"type": "rep:manifest", "digest": record["subjects"][0]["digest"]},
    )
    assert result.status == "unsupported"
    assert result.reasons == ("unknown_result_type",)
    assert result.outcome is None
    assert gate_for(result.status) == "hold"


def test_missing_run_is_indeterminate():
    store, registry, _ = provision(["benchmark"], [])
    run = base_record("benchmark", "run", [subject("tested", "rep:manifest", "m")])
    run["result"]["value"] = {
        "benchmark": {
            "id": "urn:b",
            "version": "1",
            "revision": "r",
            "digest": digest("bd"),
        },
        "subject": {
            "type": "rep:manifest",
            "digest": run["subjects"][0]["digest"],
            "revision": "r",
        },
        "harness": {"id": "urn:h", "version": "1", "digest": digest("h")},
        "method": {"id": "urn:m", "version": "1", "digest": digest("mm")},
        "dataset": {
            "id": "urn:d",
            "revision": "r",
            "split": "test",
            "digest": digest("dd"),
        },
        "configuration": {"digest": digest("cfg")},
        "metrics": [
            {
                "name": "accuracy",
                "slice": "overall",
                "aggregation": "mean",
                "value": "0.8",
                "unit": "fraction",
                "direction": "higher_is_better",
                "sampleCount": 10,
            }
        ],
        "sampleCounts": {
            "total": 10,
            "attempted": 10,
            "scored": 10,
            "failed": 0,
            "skipped": 0,
        },
    }
    run["run"] = {
        "status": "completed",
        "method": method("h"),
        "inputs": [
            resource("benchmark_definition", "rep:benchmark-definition", "bd"),
            resource("harness_config", "rep:eval-config", "cfg"),
            resource("dataset", "rep:dataset-snapshot", "dd"),
            resource("method", "rep:method-manifest", "mm"),
        ],
        "coverage": coverage(10, 10, "samples"),
    }
    run = seal(run)
    decision = base_record("benchmark", "decision", run["subjects"], issuer=POLICY_ISSUER)
    decision["claim"] = {
        "predicate": "urn:aibom:benchmark:predicate:metric_at_least:1",
        "parameters": {"metric": {"name": "accuracy", "slice": "overall", "aggregation": "mean"}},
    }
    decision["observations"] = [run_ref(run)]
    decision["policy"] = policy(
        "benchmark",
        {
            "threshold": "0.7",
            "direction": "higher_is_better",
            "unit": "fraction",
            "minimumCoverage": "0.9",
            "minimumSampleCount": 5,
        },
    )
    decision["result"]["value"] = {
        "state": "evaluated",
        "binding": {
            "subject": run["result"]["value"]["subject"],
            "benchmark": run["result"]["value"]["benchmark"],
            "harness": run["result"]["value"]["harness"],
            "method": run["result"]["value"]["method"],
            "dataset": run["result"]["value"]["dataset"],
            "configurationDigest": run["result"]["value"]["configuration"]["digest"],
        },
        "metric": {"name": "accuracy", "slice": "overall", "aggregation": "mean"},
        "score": {"value": "0.8", "unit": "fraction"},
    }
    decision["decision"] = {"outcome": "satisfied"}
    decision = seal(decision)
    result = verify_record(
        decision,
        [decision],
        store,
        registry,
        {"type": "rep:manifest", "digest": run["subjects"][0]["digest"]},
    )
    assert result.status == "indeterminate"
    assert result.reasons == ("run_unresolved",)


# ---------------------------------------------------------------------------
# Lineage


def lineage_pair(
    *,
    score="3.1",
    outcome="satisfied",
    run_status="completed",
    calibration_status="valid",
    claim_id="claim-1",
):
    store, registry, _ = provision(["lineage"], ["null", "fit", "domain", "witness"])
    manifest = digest("lineage-manifest")
    tensor = digest("lineage-tensor")
    candidate_manifest = digest("lineage-candidate-manifest")
    candidate_tensor = digest("lineage-candidate-tensor")
    null = digest("null")
    fit = digest("fit")
    domain = digest("domain")
    failure_run = run_status != "completed"
    null_ref = {
        "role": "null",
        "uri": "urn:evidence:null",
        "digest": null,
        "mediaType": "application/json",
    }
    fit_ref = {
        "role": "fit",
        "uri": "urn:evidence:fit",
        "digest": fit,
        "mediaType": "application/json",
    }
    domain_ref = {
        "role": "calibration_domain",
        "uri": "urn:evidence:domain",
        "digest": domain,
        "mediaType": "application/json",
    }
    if failure_run or calibration_status != "valid":
        calibration_inputs = []
    else:
        calibration_inputs = [
            {**null_ref, "type": "urn:aibom:rep:null-distribution"},
            {**fit_ref, "type": "urn:aibom:rep:calibration-fit"},
            {**domain_ref, "type": "urn:aibom:rep:calibration-domain"},
        ]
    if failure_run:
        calibration = None
    else:
        calibration = {
            "status": calibration_status,
            "nullDistribution": null_ref if calibration_status == "valid" else None,
            "fit": fit_ref if calibration_status == "valid" else None,
            "domain": domain_ref if calibration_status == "valid" else None,
        }
        calibration["digest"] = content_digest(calibration)
    run = base_record(
        "lineage",
        "run",
        [
            {"role": "tested", "type": "rep:manifest", "digest": manifest},
            {
                "role": "tested",
                "type": "urn:aibom:rep:tensor-subset",
                "digest": tensor,
            },
        ],
    )
    reference_set_value = {
        "type": "urn:aibom:rep:catalogue-rows",
        "digest": digest("refs"),
    }
    if failure_run:
        run["result"]["value"] = {
            "relation": "descent",
            "transformationClass": "training_descent",
            "statistic": {"value": None, "unit": "log10_lr"},
            "referenceSet": reference_set_value,
            "failure": {
                "status": run_status,
                "attemptedRole": "candidate",
                "attemptedType": "rep:manifest",
                "reason": "probe_unavailable",
            },
        }
    else:
        run["result"]["value"] = {
            "relation": "descent",
            "transformationClass": "training_descent",
            "statistic": {"value": score, "unit": "log10_lr"},
            "referenceSet": reference_set_value,
            "calibration": calibration,
        }
    inputs = [
        {"role": "candidate", "type": "rep:manifest", "digest": candidate_manifest},
        {
            "role": "candidate",
            "type": "urn:aibom:rep:tensor-subset",
            "digest": candidate_tensor,
        },
        {
            "role": "reference_set",
            "type": "urn:aibom:rep:catalogue-rows",
            "digest": digest("refs"),
        },
    ]
    inputs += calibration_inputs
    run["run"] = {
        "status": run_status,
        "method": {
            "id": "urn:aibom:method:compare",
            "version": "2.0",
            "digest": digest("compare"),
        },
        "inputs": inputs,
        "coverage": coverage(224, 224, "tensors"),
    }
    if failure_run:
        run["run"]["reasons"] = ["probe_unavailable"]
    run = seal(run)
    decision = base_record("lineage", "decision", run["subjects"])
    if failure_run:
        decision["result"]["value"] = {
            "relation": "descent",
            "transformationClass": "training_descent",
            "score": {"value": None, "unit": "log10_lr"},
            "referenceSet": reference_set_value,
            "calibration": {
                "status": "missing",
                "nullDistribution": None,
                "fit": None,
                "domain": None,
                "digest": None,
            },
        }
    else:
        decision["result"]["value"] = {
            "relation": "descent",
            "transformationClass": "training_descent",
            "score": {"value": score, "unit": "log10_lr"},
            "referenceSet": reference_set_value,
            "calibration": calibration,
        }
    decision["claim"] = {
        "id": claim_id,
        "predicate": "urn:aibom:lineage:predicate:descends-from:1",
        "parameters": {
            "mode": "descent",
            "declared_relation": {"scheme": "spdx@3.0.1", "term": "descendantOf"},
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
                "digest": digest("refs"),
            },
        },
    }
    decision["observations"] = [run_ref(run)]
    crosswalk_document = {
        "id": "urn:aibom:policy:crosswalk",
        "uri": "https://example.org/policies/crosswalk.json",
        "version": "2026-12-15.1",
        "entries": [
            [
                "spdx@3.0.1",
                "descendantOf",
                None,
                "descent",
                "any",
                "directed",
                None,
                "equivalent",
            ],
        ],
        "relationClaims": [["descent", ["urn:aibom:lineage:predicate:descends-from:1"]]],
    }
    decision["policy"] = {
        "id": "urn:aibom:policy:crosswalk",
        "uri": "https://example.org/policies/crosswalk.json",
        "version": "2026-12-15.1",
        "mediaType": "application/json",
        "parameters": {
            "procedure": "urn:aibom:procedure:calibrated-threshold:1",
            "acceptAt": "2",
            "rejectAt": "-2",
            "unit": "log10_lr",
        },
        "digest": sha256_digest(canonical_bytes(crosswalk_document)),
    }
    decision["decision"] = {
        "outcome": outcome,
        "coverage": coverage(224, 224, "tensors"),
    }
    if failure_run:
        decision["decision"]["reasons"] = ["probe_unavailable"]
    elif outcome == "inconclusive":
        decision["decision"]["reasons"] = ["score_in_abstention_band"]
    evidence = []
    if not failure_run and calibration_status == "valid":
        evidence += [null_ref, fit_ref, domain_ref]
    evidence.append(
        {
            "role": "transformation_witness",
            "uri": "urn:evidence:witness",
            "digest": digest("witness"),
            "mediaType": "application/vnd.aibom.transformation-witness+json",
        }
    )
    decision["evidence"] = evidence
    decision = seal(decision)
    policy_bytes = canonical_bytes(crosswalk_document)
    store[decision["policy"]["digest"]["value"]] = policy_bytes
    return store, registry, run, decision, manifest


def test_lineage_satisfied_and_case_reads():
    store, registry, run, decision, manifest = lineage_pair()
    result = verify_record(
        decision,
        [run, decision],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "satisfied",
        "pass",
    )


def test_lineage_contradicted_and_in_band_hold():
    store, registry, run, decision, manifest = lineage_pair(score="-2.7", outcome="contradicted")
    result = verify_record(
        decision,
        [run, decision],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "contradicted",
        "fail",
    )

    store, registry, run, decision, manifest = lineage_pair(score="0", outcome="inconclusive")
    result = verify_record(
        decision,
        [run, decision],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "inconclusive",
        "hold",
    )


def test_lineage_cannot_analyse_is_hold_not_fail():
    store, registry, run, decision, manifest = lineage_pair(
        score=None, outcome="inconclusive", run_status="cannot_analyse"
    )
    result = verify_record(
        decision,
        [run, decision],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "inconclusive",
        "hold",
    )
    assert "probe_unavailable" in result.reasons


def test_lineage_missing_calibration_evidence_is_indeterminate():
    store, registry, run, decision, manifest = lineage_pair()
    del store[digest("null")["value"]]
    result = verify_record(
        decision,
        [run, decision],
        store,
        registry,
        {"type": "rep:manifest", "digest": manifest},
    )
    assert result.status == "indeterminate"
    assert result.outcome is None


# ---------------------------------------------------------------------------
# Licence


def licence_pair(
    *,
    outcome="contradicted",
    derivation_required=True,
    candidate="Apache-2.0",
    base="CC-BY-NC-4.0",
):
    store, registry, _ = provision(["licence"], ["base-source", "candidate-source", "derivation"])
    base_subject = subject("base", "rep:manifest", "licence-base")
    candidate_subject = subject("candidate", "rep:manifest", "licence-candidate")
    run = base_record("licence", "run", [base_subject, candidate_subject])
    base_source = {
        "kind": "hub-metadata",
        "uri": "https://example.org/base",
        "digest": digest("base-source"),
        "mediaType": "application/json",
        "location": "/license",
        "evidenceRole": "base-licence-source",
    }
    candidate_source = {
        "kind": "hub-metadata",
        "uri": "https://example.org/candidate",
        "digest": digest("candidate-source"),
        "mediaType": "application/json",
        "location": "/license",
        "evidenceRole": "candidate-licence-source",
    }
    run["result"]["value"] = {
        "tool": {
            "id": "urn:example:tool",
            "version": "1.0",
            "digest": digest("tool"),
        },
        "subjects": [base_subject, candidate_subject],
        "inputs": [
            {
                "role": "base",
                "type": "rep:manifest",
                "digest": base_subject["digest"],
            },
            {
                "role": "candidate",
                "type": "rep:manifest",
                "digest": candidate_subject["digest"],
            },
        ],
        "observations": [
            {
                "subjectRole": "base",
                "status": "observed",
                "expression": base,
                "basis": "declared",
                "source": base_source,
            },
            {
                "subjectRole": "candidate",
                "status": "observed",
                "expression": candidate,
                "basis": "declared",
                "source": candidate_source,
            },
        ],
        "coverage": coverage(2, 2, "sources"),
    }
    run["run"] = {
        "status": "completed",
        "method": {
            "id": "urn:example:method",
            "version": "1.0",
            "digest": digest("licence-method"),
        },
        "inputs": [
            {
                "role": "base",
                "type": "rep:manifest",
                "digest": base_subject["digest"],
            },
            {
                "role": "candidate",
                "type": "rep:manifest",
                "digest": candidate_subject["digest"],
            },
        ],
        "coverage": coverage(2, 2, "sources"),
    }
    run["evidence"] = [
        {
            "role": "base-licence-source",
            "uri": base_source["uri"],
            "digest": base_source["digest"],
            "mediaType": "application/json",
        },
        {
            "role": "candidate-licence-source",
            "uri": candidate_source["uri"],
            "digest": candidate_source["digest"],
            "mediaType": "application/json",
        },
    ]
    run = seal(run)
    decision = base_record(
        "licence", "decision", [base_subject, candidate_subject], issuer=POLICY_ISSUER
    )
    decision["claim"] = {
        "predicate": "urn:aibom:claim:licence-permits-derivative:1",
        "parameters": {
            "baseRole": "base",
            "candidateRole": "candidate",
            "derivation": {
                "required": derivation_required,
                "relation": "descent",
            },
            "acceptedBases": ["declared"],
            "acceptedSourceKinds": ["hub-metadata"],
        },
    }
    decision["observations"] = [run_ref(run)]
    decision["policy"] = policy(
        "licence",
        {
            "permissive": ["MIT", "Apache-2.0"],
            "restrictive": ["CC-BY-NC-4.0", "GPL-3.0-only"],
            "allowed": [],
            "denied": [],
            "compatiblePairs": [],
        },
    )
    attestation = {
        "relation": "descent",
        "base": {"type": "rep:manifest", "digest": base_subject["digest"]},
        "candidate": {"type": "rep:manifest", "digest": candidate_subject["digest"]},
    }
    derivation_digest = store.add_json(attestation)
    decision["result"]["value"] = {
        "score": {"value": 1, "unit": "violations"},
        "violations": [
            {
                "rule": "restrictive_to_permissive",
                "base": base,
                "candidate": candidate,
            }
        ],
        "effectiveLicences": {"base": base, "candidate": candidate},
        "derivation": {
            "status": "established" if derivation_required else "not_required",
            "basis": "derivation-attestation" if derivation_required else "none",
            "evidence": [derivation_digest] if derivation_required else [],
        },
    }
    decision["decision"] = {
        "outcome": outcome,
        "reasons": ["restrictive_to_permissive"] if outcome == "contradicted" else [],
        "coverage": coverage(2, 2, "sources"),
    }
    decision["evidence"] = [
        {
            "role": "derivation-attestation",
            "uri": "urn:evidence:derivation",
            "digest": derivation_digest,
            "mediaType": "application/vnd.aibom.derivation-attestation+json",
        }
    ]
    decision = seal(decision)
    trust = TrustPolicy(trusted_derivations=frozenset({f"sha256:{derivation_digest['value']}"}))
    expected = [
        {"type": "rep:manifest", "digest": base_subject["digest"]},
        {"type": "rep:manifest", "digest": candidate_subject["digest"]},
    ]
    return store, registry, run, decision, expected, trust


def test_licence_violation_count_and_derivation_attestation():
    store, registry, run, decision, expected, trust = licence_pair()
    result = verify_record(decision, [run, decision], store, registry, expected, trust=trust)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "contradicted",
        "fail",
    )


def test_licence_unproven_derivation_is_inconclusive_not_negative():
    store, registry, run, decision, expected, _ = licence_pair()
    decision["result"]["value"]["derivation"] = {
        "status": "not_established",
        "basis": "none",
        "evidence": [],
    }
    decision["result"]["value"]["score"] = None
    decision["result"]["value"]["violations"] = []
    decision["decision"] = {
        "outcome": "inconclusive",
        "reasons": ["derivation_unproven"],
        "coverage": coverage(2, 2, "sources"),
    }
    decision = seal(decision)
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "inconclusive",
        "hold",
    )


# ---------------------------------------------------------------------------
# CVE


def cve_pair(*, reachable="reachable", outcome="contradicted", severity="high"):
    store, registry, _ = provision(["cve"], ["scanner-db", "reachability"])
    package = subject(
        "tested",
        "urn:aibom:rep:cve:raw-bytes:1",
        "cve-package",
        locator="pkg:npm/example@1.0.0",
        mediaType="application/gzip",
    )
    database = {
        "id": "urn:example:db",
        "snapshot": "2026-12-19",
        "digest": digest("scanner-db"),
        "retrievedAt": "2026-12-19T00:00:00Z",
    }
    reachability = {
        "state": reachable,
        "method": {
            "id": "urn:example:reach",
            "version": "1",
            "digest": digest("reach-method"),
        },
        "evidence": [
            {
                "role": "reachability_evidence",
                "uri": "urn:evidence:reach",
                "digest": digest("reachability"),
                "mediaType": "application/json",
            }
        ],
    }
    finding = {
        "id": "CVE-2026-0001",
        "severity": severity,
        "fix": {"state": "fixed", "versions": ["1.0.1"]},
        "source": "OSV",
        "affected": [
            {
                "locator": "pkg:npm/example@1.0.0",
                "version": "1.0.0",
                "digest": package["digest"],
            }
        ],
        "reachability": reachability,
    }
    run = base_record("cve", "run", [package])
    run["result"]["value"] = {
        "scanner": {
            "id": "urn:example:scanner",
            "version": "1.0",
            "database": database,
        },
        "findings": [finding],
        "score": {"value": "1", "unit": "findings"},
    }
    run["run"] = {
        "status": "completed",
        "method": {
            "id": "urn:example:scanner",
            "version": "1.0",
            "digest": digest("scanner"),
        },
        "inputs": [
            {
                "role": "scanner_db",
                "type": "urn:aibom:rep:cve:scanner-db-snapshot:1",
                "digest": database["digest"],
            }
        ],
        "coverage": coverage(1, 1, "components"),
        "endedAt": "2026-12-20T09:30:00Z",
    }
    run["evidence"] = [
        {
            "role": "scanner_db",
            "uri": "urn:db",
            "digest": database["digest"],
            "mediaType": "application/json",
        },
        {
            "role": "reachability_evidence",
            "uri": "urn:evidence:reach",
            "digest": digest("reachability"),
            "mediaType": "application/json",
        },
    ]
    run = seal(run)
    decision = base_record("cve", "decision", [package], issuer=POLICY_ISSUER)
    decision["claim"] = {
        "predicate": "urn:aibom:predicate:no-reachable-high-severity:1",
        "parameters": {
            "severityThreshold": "high",
            "reachableOnly": True,
            "coverageUnit": "components",
        },
    }
    decision["observations"] = [run_ref(run)]
    decision["policy"] = policy(
        "cve",
        {
            "severityThreshold": "high",
            "reachableOnly": True,
            "coverageUnit": "components",
            "allowedIds": [],
            "ignoredIds": [],
            "supplierVex": {"mode": "ignore"},
            "maxDatabaseAgeSeconds": 604800,
        },
    )
    decision["result"]["value"] = {
        "procedure": "urn:aibom:procedure:cve-policy:1",
        "score": {"value": "1", "unit": "policy_violations"},
        "evaluatedFindings": 1,
        "policyRelevantFindings": 1,
        "indeterminateFindings": [],
        "exceptedFindings": [],
        "coverageComplete": True,
    }
    decision["decision"] = {
        "outcome": outcome,
        "reasons": ["policy_violations_present"] if outcome == "contradicted" else [],
        "coverage": coverage(1, 1, "components"),
    }
    decision = seal(decision)
    return (
        store,
        registry,
        run,
        decision,
        {"type": "urn:aibom:rep:cve:raw-bytes:1", "digest": package["digest"]},
    )


def test_cve_reachable_violation_and_unknown_reachability():
    store, registry, run, decision, expected = cve_pair()
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "contradicted",
        "fail",
    )

    store, registry, run, decision, expected = cve_pair(reachable="unknown", outcome="inconclusive")
    decision["result"]["value"].update(
        {
            "score": {"value": "0", "unit": "policy_violations"},
            "indeterminateFindings": [
                {
                    "id": "CVE-2026-0001",
                    "affected": "pkg:npm/example@1.0.0",
                    "reason": "reachability_unknown",
                }
            ],
            "policyRelevantFindings": 1,
        }
    )
    decision["decision"] = {
        "outcome": "inconclusive",
        "reasons": ["reachability_unknown"],
        "coverage": coverage(1, 1, "components"),
    }
    decision = seal(decision)
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "inconclusive",
        "hold",
    )


def test_cve_stale_database_is_inconclusive():
    store, registry, run, decision, expected = cve_pair()
    run["result"]["value"]["scanner"]["database"]["retrievedAt"] = "2026-12-01T00:00:00Z"
    run = seal(run)
    decision["observations"] = [run_ref(run)]
    decision["result"]["value"].update(
        {
            "score": {"value": "0", "unit": "policy_violations"},
            "evaluatedFindings": 1,
            "policyRelevantFindings": 0,
            "coverageComplete": False,
        }
    )
    decision["decision"] = {
        "outcome": "inconclusive",
        "reasons": ["scanner_db_stale"],
        "coverage": coverage(1, 1, "components"),
    }
    decision = seal(decision)
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome) == ("accepted", "inconclusive")
    assert "scanner_db_stale" in result.reasons


# ---------------------------------------------------------------------------
# MCP


def mcp_pair(*, outcome="contradicted"):
    store, registry, _ = provision(
        ["mcp"], ["ruleset", "inventory", "descriptor-read", "descriptor-write"]
    )
    descriptor_read = {
        "name": "fs_read",
        "description": "read",
        "inputSchema": {"type": "object"},
    }
    descriptor_write = {
        "name": "fs_write",
        "description": "write",
        "inputSchema": {"type": "object"},
    }
    inventory = {"server": None, "descriptors": [descriptor_read, descriptor_write]}
    package = subject(
        "tested",
        "rep:mcp-package",
        "mcp-package",
        locator="pkg:npm/mcp@1",
        mediaType="application/gzip",
    )
    server = {
        "uri": "pkg:npm/mcp@1",
        "protocolVersion": "2025-06-18",
        "implementation": {"name": "mcp", "version": "1"},
        "transport": "package",
    }
    inventory["server"] = server
    inventory_digest = store.add_json(inventory)
    ruleset = {
        "id": "urn:example:ruleset",
        "version": "1",
        "rules": [
            {"id": "r-read", "effect": "restrict", "severity": "low"},
            {"id": "r-write", "effect": "restrict", "severity": "high"},
        ],
    }
    ruleset_digest = store.add_json(ruleset)
    run = base_record("mcp", "run", [package])
    run["result"]["value"] = {
        "observationMode": "static_package",
        "server": server,
        "tools": [
            {
                "name": "fs_read",
                "descriptorDigest": content_digest(descriptor_read),
                "assessment": "assessed",
            },
            {
                "name": "fs_write",
                "descriptorDigest": content_digest(descriptor_write),
                "assessment": "assessed",
            },
        ],
        "findings": [
            {
                "tool": "fs_read",
                "rule": "r-read",
                "severity": "low",
                "effect": "restrict",
            },
            {
                "tool": "fs_write",
                "rule": "r-write",
                "severity": "high",
                "effect": "restrict",
            },
        ],
        "ruleset": {
            "id": "urn:example:ruleset",
            "version": "1",
            "digest": ruleset_digest,
            "mediaType": "application/json",
        },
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
    }
    run["run"] = {
        "status": "completed",
        "method": {
            "id": "urn:aibom:method:mcp-audit",
            "version": "1",
            "digest": digest("mcp-method"),
        },
        "inputs": [
            {
                "role": "package",
                "type": "rep:mcp-package",
                "digest": package["digest"],
                "mediaType": "application/gzip",
            },
            {
                "role": "ruleset",
                "type": "rep:mcp-ruleset",
                "digest": ruleset_digest,
                "mediaType": "application/json",
            },
        ],
        "coverage": coverage(2, 2, "tools"),
        "startedAt": "2026-12-20T09:00:00Z",
        "endedAt": "2026-12-20T09:30:00Z",
    }
    run["evidence"] = [
        {
            "role": "inventory",
            "uri": "urn:inventory",
            "digest": inventory_digest,
            "mediaType": "application/json",
        }
    ]
    run = seal(run)
    decision = base_record("mcp", "decision", [package], issuer=POLICY_ISSUER)
    decision["claim"] = {
        "predicate": "urn:aibom:claim:mcp:no-high-severity-findings:1",
        "parameters": {"severity": "high"},
    }
    decision["observations"] = [run_ref(run)]
    decision["policy"] = policy(
        "mcp",
        {
            "ruleset": {
                "id": "urn:example:ruleset",
                "version": "1",
                "digest": ruleset_digest,
            },
            "failOn": "high",
            "allowedTools": [],
            "allowedRules": [],
            "minAssessedCoverage": "1",
            "requireCurrentRun": True,
            "allowPartialInventory": False,
            "requireNonEmptyInventory": False,
            "requireExternalReport": False,
            "maxObservationAgeSeconds": 86400,
        },
    )
    decision["result"]["value"] = {
        "predicate": "no_high_severity_findings",
        "rulesetDigest": ruleset_digest,
        "evaluatedTools": 2,
        "exemptTools": 0,
        "notAssessedTools": [],
        "violatingTools": ["fs_write"],
        "violatingFindings": [
            {
                "tool": "fs_write",
                "rule": "r-write",
                "severity": "high",
                "effect": "restrict",
            }
        ],
        "suppressedFindings": 0,
        "coverage": coverage(2, 2, "tools"),
        "score": {"value": "1", "unit": "findings_at_or_above"},
    }
    decision["decision"] = {
        "outcome": outcome,
        "reasons": ["finding_at_or_above_fail_on"] if outcome == "contradicted" else [],
        "coverage": coverage(2, 2, "tools"),
    }
    decision = seal(decision)
    return (
        store,
        registry,
        run,
        decision,
        {"type": "rep:mcp-package", "digest": package["digest"]},
    )


def test_mcp_inventory_and_severity_policy():
    store, registry, run, decision, expected = mcp_pair()
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "contradicted",
        "fail",
    )


def test_mcp_missing_inventory_is_indeterminate():
    store, registry, run, decision, expected = mcp_pair()
    inventory_digest = run["result"]["value"]["inventoryDigest"]
    del store[inventory_digest["value"]]
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert result.status == "indeterminate"
    assert result.outcome is None


# ---------------------------------------------------------------------------
# Skills


def skills_pair(*, outcome="satisfied"):
    store, registry, _ = provision(["skills"], ["bundle-file", "script"])
    bundle = subject(
        "assessed",
        "urn:aibom:rep:skill-bundle",
        "skill-bundle",
        mediaType="application/x-tar",
    )
    run = base_record("skills", "run", [bundle])
    permissions = {
        "state": "declared",
        "declared": ["filesystem.read"],
        "sources": [
            {
                "kind": "bundle_manifest",
                "status": "parsed",
                "digest": digest("bundle-file"),
                "digestStatus": "verified",
                "path": "skill.json",
            }
        ],
    }
    run["result"]["value"] = {
        "score": {"value": "0", "unit": "static_findings"},
        "bundle": {
            "digest": bundle["digest"],
            "digestStatus": "verified",
            "format": "tar",
            "files": 1,
            "bytes": 10,
            "entries": 1,
        },
        "permissions": permissions,
        "scripts": [
            {
                "path": "scripts/run.py",
                "digest": digest("script"),
                "language": "python",
                "entryPoint": True,
                "capabilities": ["filesystem.read"],
                "inspected": True,
                "reason": None,
            }
        ],
        "entryPoints": [
            {
                "path": "scripts/run.py",
                "digest": digest("script"),
                "kind": "script",
                "capabilities": ["filesystem.read"],
                "inspected": True,
            }
        ],
        "flags": [],
        "findings": [],
        "capabilities": [{"id": "filesystem.read", "basis": "permission"}],
        "coverage": {
            "files": coverage(1, 1, "files"),
            "bytes": coverage(10, 10, "bytes"),
            "entryPoints": coverage(1, 1, "entry_points"),
            "permissionSources": coverage(1, 1, "permission_sources"),
            "complete": True,
            "omissions": [],
        },
        "limitations": ["static_inspection_only"],
    }
    run["run"] = {
        "status": "completed",
        "method": {
            "id": "urn:example:inspector",
            "version": "1",
            "digest": digest("inspector"),
        },
        "inputs": [
            {
                "role": "bundle",
                "type": "urn:aibom:rep:skill-bundle",
                "digest": bundle["digest"],
            }
        ],
        "coverage": coverage(1, 1, "files"),
    }
    run = seal(run)
    decision = base_record("skills", "decision", [bundle])
    decision["claim"] = {
        "predicate": "urn:aibom:skills:predicate:no-denied-permission:1",
        "parameters": {"denied": ["shell.exec"]},
    }
    decision["observations"] = [run_ref(run)]
    decision["policy"] = policy(
        "skills",
        {
            "allowed": ["filesystem.read"],
            "denied": ["shell.exec"],
            "requiredReview": {
                "capabilities": [],
                "allNotAllowed": False,
                "minimumApprovals": 1,
                "acceptedReviewers": [],
            },
            "minimumCoverage": "complete",
            "requireDeclaredPermissions": True,
        },
    )
    decision["result"]["value"] = {
        "score": {"value": 0, "unit": "denied_permissions"},
        "bundleDigest": bundle["digest"],
        "deniedPermissions": [],
        "limitations": ["static_inspection_only"],
    }
    decision["decision"] = {
        "outcome": outcome,
        "coverage": coverage(1, 1, "files"),
    }
    decision = seal(decision)
    return (
        store,
        registry,
        run,
        decision,
        {"type": "urn:aibom:rep:skill-bundle", "digest": bundle["digest"]},
    )


def test_skills_static_only_permission_decision():
    store, registry, run, decision, expected = skills_pair()
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "satisfied",
        "pass",
    )


def test_skills_incomplete_coverage_is_inconclusive():
    store, registry, run, decision, expected = skills_pair()
    run["result"]["value"]["coverage"]["complete"] = False
    run["result"]["value"]["coverage"]["files"] = coverage(0, 1, "files")
    run["run"]["coverage"] = coverage(0, 1, "files")
    run = seal(run)
    decision["observations"] = [run_ref(run)]
    decision["result"]["value"]["score"] = {
        "value": None,
        "unit": "denied_permissions",
    }
    decision["decision"] = {
        "outcome": "inconclusive",
        "reasons": ["coverage_incomplete"],
        "coverage": coverage(0, 1, "files"),
    }
    decision = seal(decision)
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "inconclusive",
        "hold",
    )


# ---------------------------------------------------------------------------
# Benchmark


def benchmark_pair(*, outcome="satisfied", score="0.80", threshold="0.70"):
    store, registry, _ = provision(["benchmark"], ["bd", "cfg", "dd", "mm"])
    tested = subject("tested", "rep:manifest", "bench-model")
    run = base_record("benchmark", "run", [tested])
    run_value = {
        "benchmark": {
            "id": "urn:b",
            "version": "1",
            "revision": "r1",
            "digest": digest("bd"),
        },
        "subject": {
            "type": "rep:manifest",
            "digest": tested["digest"],
            "revision": "r1",
        },
        "harness": {"id": "urn:h", "version": "1", "digest": digest("h")},
        "method": {"id": "urn:m", "version": "1", "digest": digest("mm")},
        "dataset": {
            "id": "urn:d",
            "revision": "r1",
            "split": "test",
            "digest": digest("dd"),
        },
        "configuration": {"digest": digest("cfg")},
        "metrics": [
            {
                "name": "accuracy",
                "slice": "overall",
                "aggregation": "mean",
                "value": score,
                "unit": "fraction",
                "direction": "higher_is_better",
                "sampleCount": 100,
            }
        ],
        "sampleCounts": {
            "total": 100,
            "attempted": 100,
            "scored": 100,
            "failed": 0,
            "skipped": 0,
        },
    }
    run["result"]["value"] = run_value
    run["run"] = {
        "status": "completed",
        "method": {"id": "urn:h", "version": "1", "digest": digest("h")},
        "inputs": [
            resource("benchmark_definition", "rep:benchmark-definition", "bd"),
            resource("harness_config", "rep:eval-config", "cfg"),
            resource("dataset", "rep:dataset-snapshot", "dd"),
            resource("method", "rep:method-manifest", "mm"),
        ],
        "coverage": coverage(100, 100, "samples"),
    }
    run = seal(run)
    decision = base_record("benchmark", "decision", [tested], issuer=POLICY_ISSUER)
    decision["claim"] = {
        "predicate": "urn:aibom:benchmark:predicate:metric_at_least:1",
        "parameters": {"metric": {"name": "accuracy", "slice": "overall", "aggregation": "mean"}},
    }
    decision["observations"] = [run_ref(run)]
    decision["policy"] = policy(
        "benchmark",
        {
            "threshold": threshold,
            "direction": "higher_is_better",
            "unit": "fraction",
            "minimumCoverage": "0.95",
            "minimumSampleCount": 90,
        },
    )
    decision["result"]["value"] = {
        "state": "evaluated",
        "binding": {
            "subject": run_value["subject"],
            "benchmark": run_value["benchmark"],
            "harness": run_value["harness"],
            "method": run_value["method"],
            "dataset": run_value["dataset"],
            "configurationDigest": run_value["configuration"]["digest"],
        },
        "metric": {"name": "accuracy", "slice": "overall", "aggregation": "mean"},
        "score": {"value": score, "unit": "fraction"},
    }
    decision["decision"] = {
        "outcome": outcome,
        "coverage": coverage(100, 100, "samples"),
    }
    decision = seal(decision)
    return (
        store,
        registry,
        run,
        decision,
        {"type": "rep:manifest", "digest": tested["digest"]},
    )


def test_benchmark_threshold_direction_and_coverage():
    store, registry, run, decision, expected = benchmark_pair()
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "satisfied",
        "pass",
    )


def test_benchmark_below_threshold_is_contradicted():
    store, registry, run, decision, expected = benchmark_pair(
        outcome="contradicted", score="0.69", threshold="0.70"
    )
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "contradicted",
        "fail",
    )


def test_benchmark_missing_metric_is_inconclusive():
    store, registry, run, decision, expected = benchmark_pair()
    run["result"]["value"]["metrics"] = [
        {
            "name": "other_metric",
            "slice": "overall",
            "aggregation": "mean",
            "value": "1.0",
            "unit": "fraction",
            "direction": "higher_is_better",
            "sampleCount": 100,
        }
    ]
    run = seal(run)
    decision["observations"] = [run_ref(run)]
    decision["result"]["value"]["state"] = "not_evaluated"
    decision["result"]["value"]["score"] = {"value": None, "unit": "fraction"}
    decision["decision"] = {
        "outcome": "inconclusive",
        "reasons": ["metric_unavailable"],
        "coverage": coverage(100, 100, "samples"),
    }
    decision = seal(decision)
    result = verify_record(decision, [run, decision], store, registry, expected)
    assert (result.status, result.outcome, result.gate) == (
        "accepted",
        "inconclusive",
        "hold",
    )


def test_gate_never_maps_non_accepted_to_pass_or_fail():
    assert gate_for("unsupported") == "hold"
    assert gate_for("invalid") == "hold"
    assert gate_for("indeterminate") == "hold"
    assert gate_for("accepted", "inconclusive") == "hold"
    assert gate_for("accepted", "satisfied") == "pass"
    assert gate_for("accepted", "contradicted") == "fail"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

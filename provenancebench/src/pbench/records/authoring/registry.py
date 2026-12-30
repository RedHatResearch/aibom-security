"""Registry index generation.

Entries map (kind, result.type, typeVersion) to the generated result schema
and its contract. Ordering follows the core rule: result type UTF-8 bytes,
numeric major/minor version, then kind.
"""

from __future__ import annotations

from typing import Any

from pbench.records.canonical import content_digest, normalise_json_bytes
from pbench.records.model import (
    DECISION_RESULT_TYPES,
    DECISION_SCHEMA_IDS,
    DOMAIN_NAMES,
    REGISTRY_FORMAT,
    REGISTRY_VERSION,
    RUN_RESULT_TYPES,
    RUN_SCHEMA_IDS,
    ContractArtifact,
)

JsonObject = dict[str, Any]

REGISTRY_REVISION = 1
REGISTRY_ISSUED_AT = "2026-12-20T00:00:00Z"


def _version_key(version: str) -> tuple[int, int]:
    major, minor = version.split(".", 1)
    return int(major), int(minor)


def _entry(
    domain: str,
    kind: str,
    schema_digests: dict[str, dict[str, str]],
    contracts: dict[str, ContractArtifact],
) -> JsonObject:
    from pbench.records.authoring.contracts import SCHEMA_FILENAMES

    if kind == "run":
        result_type = RUN_RESULT_TYPES[domain]
        schema_uri = RUN_SCHEMA_IDS[domain]
    else:
        result_type = DECISION_RESULT_TYPES[domain]
        schema_uri = DECISION_SCHEMA_IDS[domain]
    filename = SCHEMA_FILENAMES[(domain, kind)]
    return {
        "type": result_type,
        "version": "1.0",
        "kind": kind,
        "status": "active",
        "schema": {
            "uri": schema_uri,
            "version": "1.0",
            "digest": schema_digests[filename],
        },
        "contracts": [contracts[domain].ref().to_dict()],
    }


def build_registry_document(
    schema_digests: dict[str, dict[str, str]],
    contracts: dict[str, ContractArtifact],
) -> JsonObject:
    entries = [
        _entry(domain, kind, schema_digests, contracts)
        for domain in DOMAIN_NAMES
        for kind in ("run", "decision")
    ]
    entries.sort(
        key=lambda entry: (
            entry["type"].encode("utf-8"),
            _version_key(entry["version"]),
            entry["kind"],
        )
    )
    body: JsonObject = {
        "format": REGISTRY_FORMAT,
        "version": REGISTRY_VERSION,
        "revision": REGISTRY_REVISION,
        "issuedAt": REGISTRY_ISSUED_AT,
        "entries": entries,
    }
    digest = content_digest(body)
    body["id"] = f"{digest['alg']}:{digest['value']}"
    return body


def build_registry(
    schema_digests: dict[str, dict[str, str]],
    contracts: dict[str, ContractArtifact],
) -> tuple[JsonObject, bytes]:
    document = build_registry_document(schema_digests, contracts)
    return document, normalise_json_bytes(document)

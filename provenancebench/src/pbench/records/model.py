"""Shared constants and typed views of assessment-record artifacts.

The generator and verifier are dict-first: JSON Schema is the authority for
closed-object validation. The dataclasses here are convenience views for
consumers that need a stable import surface; they do not add semantics.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from pbench.records.canonical import (
    CanonicalError,
    content_digest,
    loads,
    normalise_json_bytes,
    sha256_digest,
    verify_record_id,
)

ENVELOPE_URI = "urn:aibom:assessment-record:1"
ENVELOPE_VERSION = "1.0"
RECORD_MEDIA_TYPE = "application/vnd.aibom.assessment-record+json"
CONTRACT_MEDIA_TYPE = "application/json"
REGISTRY_FORMAT = "urn:aibom:result-type-registry:1"
REGISTRY_VERSION = "1.0"
REGISTRY_MEDIA_TYPE = "application/vnd.aibom.result-registry+json"
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"

DOMAIN_NAMES = ("lineage", "licence", "cve", "mcp", "skills", "benchmark")

CONTRACT_IDS = {
    "lineage": "urn:aibom:contract:lineage:1",
    "licence": "urn:aibom:contract:licence:1",
    "cve": "urn:aibom:contract:cve:1",
    "mcp": "urn:aibom:contract:mcp:1",
    "skills": "urn:aibom:contract:skills:1",
    "benchmark": "urn:aibom:contract:benchmark:1",
}
CONTRACT_VERSION = "1.0"

RUN_RESULT_TYPES = {
    "lineage": "urn:aibom:result:lineage-run:1",
    "licence": "urn:aibom:result:licence-run:1",
    "cve": "urn:aibom:result:cve-run:1",
    "mcp": "urn:aibom:result:mcp-run:1",
    "skills": "urn:aibom:result:skills-run:1",
    "benchmark": "urn:aibom:result:benchmark-run:1",
}
DECISION_RESULT_TYPES = {
    "lineage": "urn:aibom:result:lineage-decision:1",
    "licence": "urn:aibom:result:licence-decision:1",
    "cve": "urn:aibom:result:cve-decision:1",
    "mcp": "urn:aibom:result:mcp-decision:1",
    "skills": "urn:aibom:result:skills-decision:1",
    "benchmark": "urn:aibom:result:benchmark-decision:1",
}

RUN_SCHEMA_IDS = {
    "lineage": "urn:aibom:schema:lineage-run:1",
    "licence": "https://example.org/schemas/aibom/licence-evidence/v1",
    "cve": "urn:aibom:schema:cve-run:1",
    "mcp": "urn:aibom:schema:mcp-server-observation:1",
    "skills": "urn:aibom:schema:skills-run:1",
    "benchmark": "urn:aibom:schema:benchmark-run:1",
}
DECISION_SCHEMA_IDS = {
    "lineage": "urn:aibom:schema:lineage-decision:1",
    "licence": "https://example.org/schemas/aibom/licence-decision/v1",
    "cve": "urn:aibom:schema:cve-decision:1",
    "mcp": "urn:aibom:schema:mcp-server-decision:1",
    "skills": "urn:aibom:schema:skills-decision:1",
    "benchmark": "urn:aibom:schema:benchmark-decision:1",
}
SCHEMA_VERSION = "1.0"

# ADR-0006: the closed claim-mode vocabulary replaces the A1-A4 claim classes.
LINEAGE_MODES = ("identity", "recipe", "correspondence", "descent", "composition")

# A claim mode MUST be compatible with its predicate: identical-content:1
# requires identity; quantized-from:1 requires recipe; descends-from:1 permits
# every non-identity mode. A violation is invalid (claim_parameter_mismatch).
LINEAGE_PREDICATE_MODES = {
    "urn:aibom:lineage:predicate:identical-content:1": ("identity",),
    "urn:aibom:lineage:predicate:quantized-from:1": ("recipe",),
    "urn:aibom:lineage:predicate:descends-from:1": (
        "recipe",
        "correspondence",
        "descent",
        "composition",
    ),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CanonicalError(message)


@dataclass(frozen=True, slots=True)
class Digest:
    alg: str
    value: str

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Digest:
        return cls(alg=value["alg"], value=value["value"])

    def to_dict(self) -> dict[str, str]:
        return {"alg": self.alg, "value": self.value}


@dataclass(frozen=True, slots=True)
class ContractRef:
    id: str
    version: str
    digest: Digest
    mediaType: str

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ContractRef:
        return cls(
            id=value["id"],
            version=value["version"],
            digest=Digest.from_dict(value["digest"]),
            mediaType=value["mediaType"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "digest": self.digest.to_dict(),
            "mediaType": self.mediaType,
        }


@dataclass(frozen=True, slots=True)
class SchemaRef:
    uri: str
    version: str
    digest: Digest

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SchemaRef:
        return cls(
            uri=value["uri"],
            version=value["version"],
            digest=Digest.from_dict(value["digest"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"uri": self.uri, "version": self.version, "digest": self.digest.to_dict()}


@dataclass(frozen=True, slots=True)
class Subject:
    """A digest-bound artifact a record is about.

    ADR-0006 removed the ``kind`` member: subjects carry role, representation
    type, digest, and optional locator/mediaType. Binding compares
    (role, type, digest).
    """

    role: str
    type: str
    digest: Digest
    locator: str | None = None
    mediaType: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Subject:
        return cls(
            role=value["role"],
            type=value["type"],
            digest=Digest.from_dict(value["digest"]),
            locator=value.get("locator"),
            mediaType=value.get("mediaType"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "role": self.role,
            "type": self.type,
            "digest": self.digest.to_dict(),
        }
        if self.locator is not None:
            result["locator"] = self.locator
        if self.mediaType is not None:
            result["mediaType"] = self.mediaType
        return result


@dataclass(frozen=True, slots=True)
class ResourceRef:
    type: str
    digest: Digest
    role: str | None = None
    uri: str | None = None
    mediaType: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ResourceRef:
        return cls(
            type=value["type"],
            digest=Digest.from_dict(value["digest"]),
            role=value.get("role"),
            uri=value.get("uri"),
            mediaType=value.get("mediaType"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": self.type, "digest": self.digest.to_dict()}
        if self.role is not None:
            result["role"] = self.role
        if self.uri is not None:
            result["uri"] = self.uri
        if self.mediaType is not None:
            result["mediaType"] = self.mediaType
        return result


@dataclass(frozen=True, slots=True)
class RecordRef:
    id: str
    mediaType: str
    uri: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RecordRef:
        return cls(id=value["id"], mediaType=value["mediaType"], uri=value.get("uri"))

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"id": self.id, "mediaType": self.mediaType}
        if self.uri is not None:
            result["uri"] = self.uri
        return result


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    uri: str
    digest: Digest
    mediaType: str
    role: str | None = None
    recordId: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EvidenceRef:
        return cls(
            uri=value["uri"],
            digest=Digest.from_dict(value["digest"]),
            mediaType=value["mediaType"],
            role=value.get("role"),
            recordId=value.get("recordId"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "uri": self.uri,
            "digest": self.digest.to_dict(),
            "mediaType": self.mediaType,
        }
        if self.role is not None:
            result["role"] = self.role
        if self.recordId is not None:
            result["recordId"] = self.recordId
        return result


@dataclass(frozen=True, slots=True)
class Lifecycle:
    state: str
    expiresAt: str | None = None
    supersedes: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Lifecycle:
        return cls(
            state=value["state"],
            expiresAt=value.get("expiresAt"),
            supersedes=tuple(value.get("supersedes", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"state": self.state}
        if self.expiresAt is not None:
            result["expiresAt"] = self.expiresAt
        if self.supersedes:
            result["supersedes"] = list(self.supersedes)
        return result


@dataclass(frozen=True, slots=True)
class Method:
    id: str
    version: str
    digest: Digest
    uri: str | None = None
    mediaType: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Method:
        return cls(
            id=value["id"],
            version=value["version"],
            digest=Digest.from_dict(value["digest"]),
            uri=value.get("uri"),
            mediaType=value.get("mediaType"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "version": self.version,
            "digest": self.digest.to_dict(),
        }
        if self.uri is not None:
            result["uri"] = self.uri
        if self.mediaType is not None:
            result["mediaType"] = self.mediaType
        return result


@dataclass(frozen=True, slots=True)
class Coverage:
    examined: int
    total: int | None
    unit: str

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Coverage:
        return cls(examined=value["examined"], total=value["total"], unit=value["unit"])

    def to_dict(self) -> dict[str, Any]:
        return {"examined": self.examined, "total": self.total, "unit": self.unit}


@dataclass(frozen=True, slots=True)
class Result:
    type: str
    typeVersion: str
    value: dict[str, Any]
    schema: SchemaRef | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Result:
        return cls(
            type=value["type"],
            typeVersion=value["typeVersion"],
            value=dict(value["value"]),
            schema=SchemaRef.from_dict(value["schema"]) if "schema" in value else None,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": self.type,
            "typeVersion": self.typeVersion,
            "value": self.value,
        }
        if self.schema is not None:
            result["schema"] = self.schema.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class Run:
    status: str
    method: Method
    inputs: tuple[ResourceRef, ...] = ()
    startedAt: str | None = None
    endedAt: str | None = None
    coverage: Coverage | None = None
    reasons: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Run:
        return cls(
            status=value["status"],
            method=Method.from_dict(value["method"]),
            inputs=tuple(ResourceRef.from_dict(v) for v in value.get("inputs", ())),
            startedAt=value.get("startedAt"),
            endedAt=value.get("endedAt"),
            coverage=Coverage.from_dict(value["coverage"]) if "coverage" in value else None,
            reasons=tuple(value.get("reasons", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"status": self.status, "method": self.method.to_dict()}
        if self.inputs:
            result["inputs"] = [v.to_dict() for v in self.inputs]
        if self.startedAt is not None:
            result["startedAt"] = self.startedAt
        if self.endedAt is not None:
            result["endedAt"] = self.endedAt
        if self.coverage is not None:
            result["coverage"] = self.coverage.to_dict()
        if self.reasons:
            result["reasons"] = list(self.reasons)
        return result


@dataclass(frozen=True, slots=True)
class Claim:
    predicate: str
    id: str | None = None
    asserter: str | None = None
    parameters: dict[str, Any] | None = None
    source: EvidenceRef | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Claim:
        return cls(
            predicate=value["predicate"],
            id=value.get("id"),
            asserter=value.get("asserter"),
            parameters=dict(value["parameters"]) if "parameters" in value else None,
            source=EvidenceRef.from_dict(value["source"]) if "source" in value else None,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"predicate": self.predicate}
        if self.id is not None:
            result["id"] = self.id
        if self.asserter is not None:
            result["asserter"] = self.asserter
        if self.parameters is not None:
            result["parameters"] = self.parameters
        if self.source is not None:
            result["source"] = self.source.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class Policy:
    id: str
    version: str
    digest: Digest
    parameters: dict[str, Any]
    uri: str | None = None
    mediaType: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Policy:
        return cls(
            id=value["id"],
            version=value["version"],
            digest=Digest.from_dict(value["digest"]),
            parameters=dict(value["parameters"]),
            uri=value.get("uri"),
            mediaType=value.get("mediaType"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "version": self.version,
            "digest": self.digest.to_dict(),
            "parameters": self.parameters,
        }
        if self.uri is not None:
            result["uri"] = self.uri
        if self.mediaType is not None:
            result["mediaType"] = self.mediaType
        return result


@dataclass(frozen=True, slots=True)
class Decision:
    outcome: str
    reasons: tuple[str, ...] = ()
    coverage: Coverage | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Decision:
        return cls(
            outcome=value["outcome"],
            reasons=tuple(value.get("reasons", ())),
            coverage=Coverage.from_dict(value["coverage"]) if "coverage" in value else None,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"outcome": self.outcome}
        if self.reasons:
            result["reasons"] = list(self.reasons)
        if self.coverage is not None:
            result["coverage"] = self.coverage.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class Record(Mapping[str, Any]):
    """Immutable-ish mapping view over a sealed record body."""

    body: dict[str, Any]
    _id: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        carried = self.body.get("id")
        if not isinstance(carried, str):
            raise CanonicalError("record has no id")
        object.__setattr__(self, "_id", carried)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, verify: bool = True) -> Record:
        body = dict(value)
        if verify:
            _require(verify_record_id(body), "record id does not match its canonical body")
        return cls(body=body)

    @classmethod
    def from_bytes(cls, data: bytes | str, *, verify: bool = True) -> Record:
        value = loads(data)
        _require(isinstance(value, dict), "record must be a JSON object")
        return cls.from_dict(value, verify=verify)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.body)

    @property
    def id(self) -> str:
        return self._id

    @property
    def kind(self) -> str:
        return self.body["kind"]

    @property
    def result_type(self) -> str:
        return self.body["result"]["type"]

    @property
    def contract(self) -> ContractRef | None:
        value = self.body.get("contract")
        return ContractRef.from_dict(value) if value is not None else None

    def __getitem__(self, key: str) -> Any:
        return self.body[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.body)

    def __len__(self) -> int:
        return len(self.body)


@dataclass(frozen=True, slots=True)
class ContractArtifact:
    """A generated contract document and its exact-byte identity."""

    domain: str
    id: str
    version: str
    media_type: str
    document: dict[str, Any]
    body: bytes
    digest: Digest

    @classmethod
    def from_bytes(
        cls, data: bytes, *, expected_digest: Mapping[str, str] | None = None
    ) -> ContractArtifact:
        """Load contract bytes and verify their exact-byte digest.

        A contract digest covers the complete contract document bytes. The
        digest therefore cannot be embedded inside those bytes; it travels in
        ``contracts/index.json``, registry contract refs, and record refs.
        """
        document = loads(data)
        _require(isinstance(document, dict), "contract must be a JSON object")
        domain = document.get("domain")
        _require(isinstance(domain, str), "contract has no domain")
        computed = Digest.from_dict(sha256_digest(data))
        if expected_digest is not None:
            _require(
                computed == Digest.from_dict(expected_digest),
                "contract digest does not match its bytes",
            )
        return cls(
            domain=domain,
            id=document["id"],
            version=document["version"],
            media_type=document["mediaType"],
            document=document,
            body=data,
            digest=computed,
        )

    def ref(self) -> ContractRef:
        return ContractRef(
            id=self.id, version=self.version, digest=self.digest, mediaType=self.media_type
        )

    def to_bytes(self) -> bytes:
        return self.body


@dataclass(frozen=True, slots=True)
class RegistryIndex:
    """A generated registry index with its content-addressed id."""

    document: dict[str, Any]
    body: bytes
    id: str

    @classmethod
    def from_bytes(cls, data: bytes) -> RegistryIndex:
        document = loads(data)
        _require(isinstance(document, dict), "registry must be a JSON object")
        carried = document.get("id")
        _require(isinstance(carried, str), "registry has no id")
        computed = content_digest({k: v for k, v in document.items() if k != "id"})
        _require(carried == f"{computed['alg']}:{computed['value']}", "registry id mismatch")
        return cls(document=document, body=data, id=carried)

    def entries(self) -> list[dict[str, Any]]:
        return list(self.document.get("entries", ()))

    def resolve(self, kind: str, result_type: str, version: str) -> dict[str, Any] | None:
        for entry in self.entries():
            if (
                entry.get("kind") == kind
                and entry.get("type") == result_type
                and entry.get("version") == version
            ):
                return entry
        return None

    def to_bytes(self) -> bytes:
        return self.body


def make_contract_artifact(domain: str, document: dict[str, Any]) -> ContractArtifact:
    """Serialize a contract and compute the digest over its complete bytes."""
    body_document = dict(document)
    body_document.pop("digest", None)
    body = normalise_json_bytes(body_document)
    digest = sha256_digest(body)
    return ContractArtifact(
        domain=domain,
        id=body_document["id"],
        version=body_document["version"],
        media_type=body_document["mediaType"],
        document=body_document,
        body=body,
        digest=Digest.from_dict(digest),
    )

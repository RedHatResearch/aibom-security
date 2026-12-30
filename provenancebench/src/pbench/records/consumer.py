"""Offline consumer verification and relying-party gate for assessment records.

The consumer implements the envelope procedure in
``docs/records/assessment-record-v1.md`` and the six accompanying assessment
contracts.  It never dereferences a URI: every artifact must be supplied in the
local record set, artifact store, registry snapshot, or trust policy.

Observation and judgment stay separate.  A ``run`` yields a verified
observation; only a ``decision`` yields an accepted outcome.  Unknown or
missing semantics are never converted into a negative assessment.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from pbench.records import canonical
from pbench.records.model import (
    CONTRACT_IDS,
    DECISION_RESULT_TYPES,
    ENVELOPE_URI,
    ENVELOPE_VERSION,
    RECORD_MEDIA_TYPE,
    RUN_RESULT_TYPES,
    SCHEMA_DIALECT,
    RegistryIndex,
)

STATUSES = (
    "accepted",
    "invalid",
    "unsupported",
    "untrusted",
    "unbound",
    "indeterminate",
    "stale",
    "conflict",
)
OUTCOMES = ("satisfied", "contradicted", "inconclusive")
GATE_ACTIONS = ("pass", "fail", "hold")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_VERSION = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_DECIMAL = re.compile(r"^-?(0|[1-9][0-9]*)(\.[0-9]+)?$")
_TOKEN = re.compile(r"^[a-z][a-z0-9_.-]*$")
_RECORD_ID = re.compile(r"^([a-z0-9]+):([0-9a-f]+)$")
_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")

_RECORD_TOP = {
    "envelope",
    "envelopeVersion",
    "id",
    "kind",
    "issuer",
    "issuedAt",
    "lifecycle",
    "subjects",
    "contract",
    "result",
    "run",
    "claim",
    "observations",
    "policy",
    "decision",
    "evidence",
    "extensions",
}
_RUN_ONLY = {"run"}
_DECISION_ONLY = {"claim", "observations", "policy", "decision"}

DOMAIN_BY_CONTRACT = {value: key for key, value in CONTRACT_IDS.items()}
CONTRACT_BY_RESULT_TYPE = {}
for _domain in CONTRACT_IDS:
    CONTRACT_BY_RESULT_TYPE[RUN_RESULT_TYPES[_domain]] = (_domain, "run")
    CONTRACT_BY_RESULT_TYPE[DECISION_RESULT_TYPES[_domain]] = (_domain, "decision")

# Contract-level requirements that are independent of any one record.
SCHEMA_REQUIRED = {"mcp": True, "benchmark": True}
CONTRACT_REQUIRED_ON_RUN = {"cve": True, "mcp": True}


class ConsumerError(ValueError):
    """Base class for consumer-side failures."""


class _Failure(ConsumerError):
    def __init__(self, status: str, *reasons: str, details: Any = None) -> None:
        super().__init__(", ".join(reasons) or status)
        self.status = status
        self.reasons = tuple(dict.fromkeys(reason for reason in reasons if reason))
        self.details = details


def _fail(status: str, *reasons: str, details: Any = None) -> None:
    raise _Failure(status, *reasons, details=details)


def _require(condition: bool, status: str, *reasons: str, details: Any = None) -> None:
    if not condition:
        _fail(status, *reasons, details=details)


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_uint(value: Any) -> bool:
    return _is_int(value) and 0 <= value <= (1 << 53) - 1


def _is_digest(value: Any) -> bool:
    return (
        _is_mapping(value)
        and set(value) == {"alg", "value"}
        and value.get("alg") == "sha256"
        and isinstance(value.get("value"), str)
        and bool(_HEX64.fullmatch(value["value"]))
    )


def _digest_text(value: Mapping[str, Any]) -> str:
    return f"{value['alg']}:{value['value']}"


def _same_digest(left: Any, right: Any) -> bool:
    return _is_digest(left) and _is_digest(right) and _digest_text(left) == _digest_text(right)


def _is_uri(value: Any) -> bool:
    return isinstance(value, str) and bool(_URI_SCHEME.match(value))


def _is_version(value: Any) -> bool:
    return isinstance(value, str) and bool(_VERSION.fullmatch(value))


def _major(version: str) -> int:
    return int(version.split(".", 1)[0])


def _uri_major(uri: str) -> int | None:
    match = re.search(r"(?::|/v?)(\d+)$", uri)
    return int(match.group(1)) if match else None


def _parse_time(value: Any, *, field_name: str = "time") -> datetime:
    _require(isinstance(value, str) and value, "invalid", f"{field_name}_invalid")
    text = value
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        _fail("invalid", f"{field_name}_invalid")
    _require(parsed.tzinfo is not None, "invalid", f"{field_name}_invalid")
    return parsed.astimezone(UTC)


def _decimal(value: Any, *, field_name: str = "decimal") -> Decimal:
    _require(
        isinstance(value, str) and bool(_DECIMAL.fullmatch(value)),
        "invalid",
        f"{field_name}_invalid",
    )
    try:
        return Decimal(value)
    except InvalidOperation:
        _fail("invalid", f"{field_name}_invalid")
    raise AssertionError("unreachable")


def _canonical(value: Any) -> bytes:
    try:
        return canonical.canonical_bytes(value)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", "canonicalization_failed") from exc


def _seal(record: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return canonical.seal_record(record)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", "record_id_invalid") from exc


def _record_id(record: Mapping[str, Any]) -> str:
    try:
        return canonical.compute_record_id(record)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", "record_id_invalid") from exc


def _deepcopy(value: Any) -> Any:
    return copy.deepcopy(value)


def _sorted_json(values: Iterable[Any]) -> list[Any]:
    unique = {_canonical(value): value for value in values}
    return [unique[key] for key in sorted(unique)]


def _subject_key(subject: Mapping[str, Any]) -> tuple[Any, ...]:
    digest = subject.get("digest") or {}
    return (
        subject.get("role"),
        subject.get("type"),
        digest.get("alg"),
        digest.get("value"),
    )


def _resource_key(ref: Mapping[str, Any]) -> tuple[Any, ...]:
    digest = ref.get("digest") or {}
    return (ref.get("role"), ref.get("type"), digest.get("alg"), digest.get("value"))


def _claim_key(claim: Mapping[str, Any]) -> Any:
    return {
        "predicate": claim.get("predicate"),
        "parameters": claim.get("parameters", {}),
    }


def _policy_key(policy: Mapping[str, Any]) -> Any:
    digest = policy.get("digest") or {}
    return {
        "id": policy.get("id"),
        "version": policy.get("version"),
        "digest": {"alg": digest.get("alg"), "value": digest.get("value")},
    }


def _contract_key(contract: Mapping[str, Any] | None) -> Any:
    if not contract:
        return None
    digest = contract.get("digest") or {}
    return {
        "id": contract.get("id"),
        "version": contract.get("version"),
        "digest": {"alg": digest.get("alg"), "value": digest.get("value")},
    }


@dataclass(frozen=True, slots=True)
class TrustPolicy:
    """Local trust and freshness configuration.

    Empty allowlists mean "no additional restriction".  A must-understand
    deployment should populate them.  Bare records are unauthenticated; the
    offline pack permits them explicitly through ``allow_unauthenticated``.
    """

    allow_unauthenticated: bool = True
    allowed_issuers: Mapping[str, Sequence[str]] | None = None
    trusted_contracts: Mapping[str, Any] | None = None
    allowed_contract_digests: frozenset[str] = frozenset()
    trusted_registries: frozenset[str] = frozenset()
    min_registry_revision: int | None = None
    allowed_policies: Mapping[str, Sequence[str]] | None = None
    allowed_policy_digests: frozenset[str] = frozenset()
    allowed_schema_digests: frozenset[str] = frozenset()
    allowed_methods: Mapping[str, Sequence[str]] | None = None
    allowed_tools: Mapping[str, Sequence[str]] | None = None
    permitted_contractless_runs: bool = True
    allow_historical_runs: bool = False
    allow_withdrawn_result_types: bool = False
    clock_skew_seconds: int = 300
    max_record_age_seconds: int | None = None
    trusted_derivations: frozenset[str] = frozenset()
    strict_reasons: bool = False

    @classmethod
    def from_value(cls, value: TrustPolicy | Mapping[str, Any] | None) -> TrustPolicy:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("trust_policy must be TrustPolicy, mapping, or None")
        known = {field.name for field in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(value) - known
        if unknown:
            raise TypeError(f"unknown trust policy members: {sorted(str(key) for key in unknown)}")
        return cls(**dict(value))


@dataclass(frozen=True, slots=True)
class VerificationResult(Mapping[str, Any]):
    """Consumer processing status, reasons, and (only when accepted) outcome."""

    status: str
    reasons: tuple[str, ...] = ()
    outcome: str | None = None
    record_id: str | None = None
    gate: str = "hold"
    details: Any = None

    @property
    def accepted_outcome(self) -> str | None:
        return self.outcome if self.status == "accepted" else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "outcome": self.accepted_outcome,
            "record_id": self.record_id,
            "gate": self.gate,
            "details": self.details,
        }

    def __getitem__(self, key: str) -> Any:
        if key in {"outcome", "accepted_outcome"}:
            return self.accepted_outcome
        if key == "reasons":
            return self.reasons
        if key in {"status", "record_id", "gate", "details"}:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self):
        return iter(("status", "reasons", "outcome", "record_id", "gate", "details"))

    def __len__(self) -> int:
        return 6


@dataclass(slots=True)
class _Context:
    record_set: list[dict[str, Any]]
    artifact_store: Any
    registry: dict[str, Any] | None
    registry_entry: dict[str, Any] | None
    trust: TrustPolicy
    clock: datetime | None
    expected_subject: Any
    cache: dict[tuple[str, str], Any] = field(default_factory=dict)

    def lookup_record(self, record_id: str) -> dict[str, Any] | None:
        for record in self.record_set:
            if record.get("id") == record_id:
                return record
        return None


@dataclass(slots=True)
class _ResolvedEvidence:
    ref: dict[str, Any]
    data: bytes
    record: dict[str, Any] | None = None


@dataclass(slots=True)
class _ResolvedRun:
    record: dict[str, Any]
    value: dict[str, Any]
    current: bool
    current_reasons: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Input normalization and artifact lookup


def _as_record(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (bytes, bytearray, str)):
        try:
            parsed = canonical.loads(value)
        except canonical.CanonicalError as exc:
            raise _Failure("invalid", "record_parse_failed") from exc
        _require(_is_mapping(parsed), "invalid", "record_not_object")
        return dict(parsed)
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    raise _Failure("invalid", "record_not_object")


def _normalize_record_set(record_set: Any, candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if record_set is None:
        records = []
    elif isinstance(record_set, Mapping) and "kind" in record_set and "id" in record_set:
        records = [_as_record(record_set)]
    elif isinstance(record_set, Mapping):
        for value in record_set.values():
            if isinstance(value, Mapping) and "kind" in value and "id" in value:
                records.append(dict(value))
            elif isinstance(value, (bytes, bytearray, str)):
                try:
                    records.append(_as_record(value))
                except _Failure:
                    continue
    elif isinstance(record_set, (list, tuple, set, frozenset)):
        for value in record_set:
            try:
                records.append(_as_record(value))
            except _Failure:
                continue
    else:
        with suppress(_Failure):
            records.append(_as_record(record_set))
    if not any(item.get("id") == candidate.get("id") for item in records):
        records.append(dict(candidate))
    return records


def _candidate_keys(digest: Mapping[str, Any]) -> list[Any]:
    text = _digest_text(digest)
    return [
        text,
        digest["value"],
        (digest["alg"], digest["value"]),
        ("digest", digest["alg"], digest["value"]),
        {"alg": digest["alg"], "value": digest["value"]},
    ]


def _lookup_bytes(store: Any, digest: Mapping[str, Any]) -> bytes | None:
    """Resolve exact artifact bytes by digest from a local store only."""

    if store is None or not _is_digest(digest):
        return None
    keys = _candidate_keys(digest)
    if isinstance(store, Mapping):
        for key in keys:
            try:
                if key in store:
                    value = store[key]
                    return _coerce_bytes(value)
            except TypeError:
                continue
        # Common nested containers.
        for container_key in ("artifacts", "blobs", "objects", "files"):
            nested = store.get(container_key)
            if isinstance(nested, Mapping):
                found = _lookup_bytes(nested, digest)
                if found is not None:
                    return found
        # A mapping of records keyed by id can satisfy record-body digests.
        for value in store.values():
            if isinstance(value, Mapping) and "id" in value and "kind" in value:
                try:
                    body_digest = canonical.record_body_digest(value)
                except canonical.CanonicalError:
                    continue
                if _same_digest(body_digest, digest):
                    return _canonical(value)
        return None
    for method_name in ("get", "resolve", "get_bytes", "fetch", "open", "read"):
        method = getattr(store, method_name, None)
        if callable(method):
            for argument in (keys[0], keys[1], dict(digest)):
                try:
                    value = method(argument)
                except (KeyError, TypeError, ValueError, OSError):
                    continue
                if value is not None:
                    return _coerce_bytes(value)
    if callable(store):
        for argument in (keys[0], keys[1], dict(digest)):
            try:
                value = store(argument)
            except (KeyError, TypeError, ValueError, OSError):
                continue
            if value is not None:
                return _coerce_bytes(value)
    return None


def _coerce_bytes(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, Mapping):
        return _canonical(value)
    if hasattr(value, "to_bytes"):
        return value.to_bytes()
    if hasattr(value, "body") and isinstance(value.body, bytes):
        return value.body
    return None


def _verify_digest_bytes(data: bytes, digest: Mapping[str, Any], reason: str) -> None:
    _require(_is_digest(digest), "invalid", f"{reason}_digest_invalid")
    computed = canonical.sha256_digest(data)
    _require(_same_digest(computed, digest), "invalid", reason)


def _resolve_registry(value: Any, trust: TrustPolicy) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, RegistryIndex):
        document = dict(value.document)
        computed = canonical.content_digest(
            {key: item for key, item in document.items() if key != "id"}
        )
        _require(
            document.get("id") == f"{computed['alg']}:{computed['value']}",
            "unsupported",
            "registry_id_mismatch",
        )
    elif isinstance(value, (bytes, bytearray, str)):
        try:
            parsed = canonical.loads(value)
        except canonical.CanonicalError as exc:
            raise _Failure("unsupported", "registry_invalid") from exc
        _require(_is_mapping(parsed), "unsupported", "registry_invalid")
        document = dict(parsed)
        carried = document.get("id")
        computed = canonical.content_digest(
            {key: item for key, item in document.items() if key != "id"}
        )
        _require(
            carried == f"{computed['alg']}:{computed['value']}",
            "unsupported",
            "registry_id_mismatch",
        )
    elif isinstance(value, Mapping):
        document = dict(value)
        if "id" in document:
            computed = canonical.content_digest(
                {key: item for key, item in document.items() if key != "id"}
            )
            _require(
                document["id"] == f"{computed['alg']}:{computed['value']}",
                "unsupported",
                "registry_id_mismatch",
            )
    else:
        _fail("unsupported", "registry_invalid")
    assert isinstance(document, dict)

    _require(
        set(document)
        <= {"format", "version", "revision", "id", "issuedAt", "entries", "extensions"},
        "unsupported",
        "registry_invalid",
    )
    _require(
        {"format", "version", "revision", "id", "entries"} <= set(document),
        "unsupported",
        "registry_invalid",
    )
    _require(
        document.get("format") == "urn:aibom:result-type-registry:1",
        "unsupported",
        "registry_invalid",
    )
    _require(_is_version(document.get("version")), "unsupported", "registry_invalid")
    _require(_is_uint(document.get("revision")), "unsupported", "registry_invalid")
    entries = document.get("entries")
    _require(isinstance(entries, list), "unsupported", "registry_invalid")
    assert isinstance(entries, list)
    seen: set[tuple[Any, ...]] = set()
    previous: tuple[Any, ...] | None = None
    for entry in entries:
        _require(_is_mapping(entry), "unsupported", "registry_invalid")
        _require(
            set(entry) <= {"type", "version", "kind", "status", "statusAt", "schema", "contracts"},
            "unsupported",
            "registry_invalid",
        )
        _require(
            isinstance(entry.get("type"), str)
            and _is_version(entry.get("version"))
            and entry.get("kind") in {"run", "decision"}
            and entry.get("status") in {"active", "deprecated", "withdrawn"},
            "unsupported",
            "registry_invalid",
        )
        key = (entry["type"], entry["version"], entry["kind"])
        _require(key not in seen, "unsupported", "registry_invalid")
        seen.add(key)
        sort_key = (
            entry["type"],
            _major(entry["version"]),
            int(entry["version"].split(".")[1]),
            entry["kind"],
        )
        if previous is not None:
            _require(previous <= sort_key, "unsupported", "registry_invalid")
        previous = sort_key
        if entry["status"] != "active":
            _require("statusAt" in entry, "unsupported", "registry_invalid")
        if "schema" in entry:
            _validate_schema_ref(entry["schema"])
        if "contracts" in entry:
            _require(
                isinstance(entry["contracts"], list) and bool(entry["contracts"]),
                "unsupported",
                "registry_invalid",
            )
            for contract_ref in entry["contracts"]:
                _validate_contract_ref(contract_ref)
    extensions = document.get("extensions")
    if extensions is not None:
        _validate_extensions(extensions)
    registry_id = document.get("id")
    if trust.trusted_registries:
        _require(registry_id in trust.trusted_registries, "untrusted", "registry_untrusted")
    if trust.min_registry_revision is not None:
        _require(
            document["revision"] >= trust.min_registry_revision,
            "untrusted",
            "registry_revision_too_old",
        )
    return document


# ---------------------------------------------------------------------------
# Envelope validation


def _validate_extensions(extensions: Any) -> None:
    _require(_is_mapping(extensions), "invalid", "extensions_invalid")
    for uri, extension in extensions.items():
        _require(_is_uri(uri), "invalid", "extension_uri_invalid")
        _require(
            _is_mapping(extension) and set(extension) == {"critical", "value"},
            "invalid",
            "extension_invalid",
        )
        _require(isinstance(extension.get("critical"), bool), "invalid", "extension_invalid")
        if extension["critical"]:
            _fail("unsupported", "unknown_critical_extension")


def _validate_digest_member(value: Any, *, where: str) -> None:
    _require(
        _is_mapping(value)
        and set(value) == {"alg", "value"}
        and isinstance(value.get("alg"), str)
        and isinstance(value.get("value"), str)
        and bool(_HEX64.fullmatch(value["value"])),
        "invalid",
        f"{where}_digest_invalid",
    )
    if value["alg"] != "sha256":
        _fail("unsupported", "unsupported_digest_algorithm")


def _validate_subject(subject: Any) -> None:
    _require(_is_mapping(subject), "invalid", "subject_invalid")
    _require(
        set(subject) <= {"role", "type", "digest", "locator", "mediaType"},
        "invalid",
        "subject_invalid",
    )
    _require(
        isinstance(subject.get("role"), str)
        and bool(_TOKEN.fullmatch(subject["role"]))
        and isinstance(subject.get("type"), str)
        and bool(subject["type"]),
        "invalid",
        "subject_invalid",
    )
    _validate_digest_member(subject.get("digest"), where="subject")
    if "locator" in subject:
        _require(_is_uri(subject["locator"]), "invalid", "subject_locator_invalid")
    if "mediaType" in subject:
        _require(
            isinstance(subject["mediaType"], str) and bool(subject["mediaType"]),
            "invalid",
            "subject_invalid",
        )


def _validate_resource_ref(ref: Any, *, where: str = "resource") -> None:
    _require(_is_mapping(ref), "invalid", f"{where}_invalid")
    _require(
        set(ref) <= {"role", "type", "uri", "digest", "mediaType"}, "invalid", f"{where}_invalid"
    )
    _require(isinstance(ref.get("type"), str) and bool(ref["type"]), "invalid", f"{where}_invalid")
    _validate_digest_member(ref.get("digest"), where=where)
    if "role" in ref:
        _require(
            isinstance(ref["role"], str) and bool(_TOKEN.fullmatch(ref["role"])),
            "invalid",
            f"{where}_invalid",
        )
    if "uri" in ref:
        _require(_is_uri(ref["uri"]), "invalid", f"{where}_uri_invalid")
    if "mediaType" in ref:
        _require(
            isinstance(ref["mediaType"], str) and bool(ref["mediaType"]),
            "invalid",
            f"{where}_invalid",
        )


def _validate_record_ref(ref: Any, *, where: str = "record_ref") -> None:
    _require(_is_mapping(ref), "invalid", f"{where}_invalid")
    _require(set(ref) <= {"id", "uri", "mediaType"}, "invalid", f"{where}_invalid")
    _require(
        isinstance(ref.get("id"), str) and bool(_RECORD_ID.fullmatch(ref["id"])),
        "invalid",
        f"{where}_invalid",
    )
    _require(ref.get("mediaType") == RECORD_MEDIA_TYPE, "invalid", f"{where}_media_type")
    if "uri" in ref:
        _require(_is_uri(ref["uri"]), "invalid", f"{where}_uri_invalid")
        if ref["uri"].startswith("urn:aibom:record:"):
            _require(ref["uri"].endswith(ref["id"]), "invalid", f"{where}_urn_mismatch")


def _validate_evidence_ref(ref: Any, *, where: str = "evidence") -> None:
    _require(_is_mapping(ref), "invalid", f"{where}_invalid")
    _require(
        set(ref) <= {"role", "uri", "digest", "mediaType", "recordId"},
        "invalid",
        f"{where}_invalid",
    )
    _require(_is_uri(ref.get("uri")), "invalid", f"{where}_uri_invalid")
    _validate_digest_member(ref.get("digest"), where=where)
    _require(
        isinstance(ref.get("mediaType"), str) and bool(ref["mediaType"]),
        "invalid",
        f"{where}_invalid",
    )
    if "role" in ref:
        _require(
            isinstance(ref["role"], str) and bool(_TOKEN.fullmatch(ref["role"])),
            "invalid",
            f"{where}_invalid",
        )
    if ref["mediaType"] == RECORD_MEDIA_TYPE:
        _require(
            isinstance(ref.get("recordId"), str) and ref["recordId"] == _digest_text(ref["digest"]),
            "invalid",
            f"{where}_record_id_mismatch",
        )
        if ref["uri"].startswith("urn:aibom:record:"):
            _require(ref["uri"].endswith(ref["recordId"]), "invalid", f"{where}_urn_mismatch")
    else:
        _require("recordId" not in ref, "invalid", f"{where}_record_id_forbidden")


def _validate_coverage(coverage: Any, *, where: str = "coverage") -> None:
    _require(_is_mapping(coverage), "invalid", f"{where}_invalid")
    _require(set(coverage) == {"examined", "total", "unit"}, "invalid", f"{where}_invalid")
    _require(_is_uint(coverage.get("examined")), "invalid", f"{where}_invalid")
    _require(
        coverage.get("total") is None or _is_uint(coverage.get("total")),
        "invalid",
        f"{where}_invalid",
    )
    _require(
        isinstance(coverage.get("unit"), str) and bool(_TOKEN.fullmatch(coverage["unit"])),
        "invalid",
        f"{where}_invalid",
    )
    if coverage["total"] is not None:
        _require(coverage["examined"] <= coverage["total"], "invalid", f"{where}_invalid")


def _validate_method(method: Any) -> None:
    _require(_is_mapping(method), "invalid", "method_invalid")
    _require(
        set(method) <= {"id", "version", "digest", "uri", "mediaType"}, "invalid", "method_invalid"
    )
    _require(_is_uri(method.get("id")), "invalid", "method_invalid")
    _require(
        isinstance(method.get("version"), str) and bool(method["version"]),
        "invalid",
        "method_invalid",
    )
    _validate_digest_member(method.get("digest"), where="method")
    if "uri" in method:
        _require(_is_uri(method["uri"]), "invalid", "method_invalid")
    if "mediaType" in method:
        _require(
            isinstance(method["mediaType"], str) and bool(method["mediaType"]),
            "invalid",
            "method_invalid",
        )


def _validate_contract_ref(contract: Any) -> None:
    _require(_is_mapping(contract), "invalid", "contract_invalid")
    _require(
        set(contract) == {"id", "version", "digest", "mediaType"}, "invalid", "contract_invalid"
    )
    _require(_is_uri(contract.get("id")), "invalid", "contract_invalid")
    _require(_is_version(contract.get("version")), "invalid", "contract_invalid")
    _validate_digest_member(contract.get("digest"), where="contract")
    _require(
        isinstance(contract.get("mediaType"), str) and bool(contract["mediaType"]),
        "invalid",
        "contract_invalid",
    )
    major = _uri_major(contract["id"])
    if major is not None:
        _require(_major(contract["version"]) == major, "invalid", "contract_version_mismatch")


def _validate_schema_ref(schema: Any) -> None:
    _require(_is_mapping(schema), "invalid", "schema_ref_invalid")
    _require(set(schema) == {"uri", "version", "digest"}, "invalid", "schema_ref_invalid")
    _require(_is_uri(schema.get("uri")), "invalid", "schema_ref_invalid")
    _require(_is_version(schema.get("version")), "invalid", "schema_ref_invalid")
    _validate_digest_member(schema.get("digest"), where="schema")
    major = _uri_major(schema["uri"])
    if major is not None:
        _require(_major(schema["version"]) == major, "invalid", "schema_version_mismatch")


def _validate_result(result: Any) -> None:
    _require(_is_mapping(result), "invalid", "result_invalid")
    _require(set(result) <= {"type", "typeVersion", "schema", "value"}, "invalid", "result_invalid")
    _require(_is_uri(result.get("type")), "invalid", "result_type_invalid")
    _require(_is_version(result.get("typeVersion")), "invalid", "result_type_version_invalid")
    major = _uri_major(result["type"])
    if major is not None:
        _require(
            _major(result["typeVersion"]) == major,
            "invalid",
            "result_type_version_mismatch",
        )
    if "schema" in result:
        _validate_schema_ref(result["schema"])
    _require(_is_mapping(result.get("value")), "invalid", "result_value_invalid")


def _validate_lifecycle(lifecycle: Any, issued_at: datetime, record_id: str | None) -> None:
    _require(_is_mapping(lifecycle), "invalid", "lifecycle_invalid")
    _require(set(lifecycle) <= {"state", "expiresAt", "supersedes"}, "invalid", "lifecycle_invalid")
    _require(lifecycle.get("state") in {"active", "withdrawn"}, "invalid", "lifecycle_invalid")
    if "expiresAt" in lifecycle:
        expires = _parse_time(lifecycle["expiresAt"], field_name="expires_at")
        _require(expires > issued_at, "invalid", "expires_before_issued")
    if "supersedes" in lifecycle:
        supersedes = lifecycle["supersedes"]
        _require(
            isinstance(supersedes, list)
            and bool(supersedes)
            and all(isinstance(item, str) and _RECORD_ID.fullmatch(item) for item in supersedes),
            "invalid",
            "supersedes_invalid",
        )
        _require(len(set(supersedes)) == len(supersedes), "invalid", "supersedes_invalid")
        if record_id is not None:
            _require(record_id not in supersedes, "invalid", "supersedes_self")


def _validate_envelope(record: Mapping[str, Any]) -> None:
    _require(_is_mapping(record), "invalid", "record_not_object")
    envelope = record.get("envelope")
    _require(envelope == ENVELOPE_URI, "unsupported", "unknown_envelope")
    assert isinstance(envelope, str)
    version = record.get("envelopeVersion")
    _require(_is_version(version), "invalid", "envelope_version_invalid")
    assert isinstance(version, str)
    _require(_major(version) == _uri_major(envelope), "unsupported", "unknown_envelope_major")
    if _major(version) == 1 and int(version.split(".")[1]) > int(ENVELOPE_VERSION.split(".")[1]):
        _fail("unsupported", "unsupported_envelope_minor")
    _require(set(record) <= _RECORD_TOP, "invalid", "unknown_envelope_member")
    kind = record.get("kind")
    _require(kind in {"run", "decision"}, "invalid", "kind_invalid")
    required = {
        "envelope",
        "envelopeVersion",
        "id",
        "kind",
        "issuer",
        "issuedAt",
        "lifecycle",
        "subjects",
        "result",
    }
    if kind == "run":
        required |= _RUN_ONLY
        _require(not (_DECISION_ONLY & set(record)), "invalid", "decision_member_on_run")
    else:
        required |= _DECISION_ONLY | {"contract"}
        _require("run" not in record, "invalid", "run_member_on_decision")
    _require(required <= set(record), "invalid", "missing_envelope_member")
    _require(_is_uri(record.get("issuer")), "invalid", "issuer_invalid")
    issued_at = _parse_time(record.get("issuedAt"), field_name="issued_at")
    record_id = record.get("id")
    _require(
        isinstance(record_id, str) and bool(_RECORD_ID.fullmatch(record_id)),
        "invalid",
        "record_id_invalid",
    )
    assert isinstance(record_id, str)
    _require(record_id.split(":", 1)[0] == "sha256", "unsupported", "unsupported_digest_algorithm")
    _validate_lifecycle(record.get("lifecycle"), issued_at, record_id)
    subjects = record.get("subjects")
    _require(isinstance(subjects, list) and bool(subjects), "invalid", "subjects_invalid")
    assert isinstance(subjects, list)
    for subject in subjects:
        _validate_subject(subject)
    _require(
        len({_subject_key(subject) for subject in subjects}) == len(subjects),
        "invalid",
        "duplicate_subject",
    )
    if "contract" in record:
        _validate_contract_ref(record["contract"])
    _validate_result(record["result"])
    if "evidence" in record:
        _require(isinstance(record["evidence"], list), "invalid", "evidence_invalid")
        for ref in record["evidence"]:
            _validate_evidence_ref(ref)
    if "extensions" in record:
        _validate_extensions(record["extensions"])
    if kind == "run":
        _validate_run(record["run"])
    else:
        _validate_claim(record["claim"])
        observations = record["observations"]
        _require(
            isinstance(observations, list) and bool(observations),
            "invalid",
            "observations_invalid",
        )
        for ref in observations:
            _validate_record_ref(ref, where="observation")
        _validate_policy_shape(record["policy"])
        decision = record["decision"]
        _require(_is_mapping(decision), "invalid", "decision_invalid")
        _require(set(decision) <= {"outcome", "reasons", "coverage"}, "invalid", "decision_invalid")
        _require(decision.get("outcome") in OUTCOMES, "invalid", "outcome_invalid")
        if "reasons" in decision:
            _require(
                isinstance(decision["reasons"], list)
                and all(
                    isinstance(reason, str) and bool(_TOKEN.fullmatch(reason))
                    for reason in decision["reasons"]
                ),
                "invalid",
                "decision_reasons_invalid",
            )
        if decision["outcome"] == "inconclusive":
            _require(bool(decision.get("reasons")), "invalid", "inconclusive_reasons_required")
        if "coverage" in decision:
            _validate_coverage(decision["coverage"], where="decision_coverage")


def _validate_run(run: Any) -> None:
    _require(_is_mapping(run), "invalid", "run_invalid")
    _require(
        set(run) <= {"status", "method", "inputs", "startedAt", "endedAt", "coverage", "reasons"},
        "invalid",
        "run_invalid",
    )
    _require(
        run.get("status") in {"completed", "cannot_analyse", "out_of_scope"},
        "invalid",
        "run_status_invalid",
    )
    _validate_method(run.get("method"))
    if "inputs" in run:
        _require(isinstance(run["inputs"], list), "invalid", "run_inputs_invalid")
        for ref in run["inputs"]:
            _validate_resource_ref(ref, where="run_input")
    started = ended = None
    if "startedAt" in run:
        started = _parse_time(run["startedAt"], field_name="started_at")
    if "endedAt" in run:
        ended = _parse_time(run["endedAt"], field_name="ended_at")
    if started is not None and ended is not None:
        _require(started <= ended, "invalid", "run_timestamps_invalid")
    if "coverage" in run:
        _validate_coverage(run["coverage"], where="run_coverage")
    if "reasons" in run:
        _require(
            isinstance(run["reasons"], list)
            and all(
                isinstance(reason, str) and bool(_TOKEN.fullmatch(reason))
                for reason in run["reasons"]
            ),
            "invalid",
            "run_reasons_invalid",
        )
    if run["status"] in {"cannot_analyse", "out_of_scope"}:
        _require(bool(run.get("reasons")), "invalid", "run_reasons_required")


def _validate_claim(claim: Any) -> None:
    _require(_is_mapping(claim), "invalid", "claim_invalid")
    _require(
        set(claim) <= {"id", "predicate", "asserter", "parameters", "source"},
        "invalid",
        "claim_invalid",
    )
    _require(_is_uri(claim.get("predicate")), "invalid", "claim_predicate_invalid")
    if "id" in claim:
        _require(isinstance(claim["id"], str) and bool(claim["id"]), "invalid", "claim_invalid")
    if "asserter" in claim:
        _require(_is_uri(claim["asserter"]), "invalid", "claim_invalid")
    if "parameters" in claim:
        _require(_is_mapping(claim["parameters"]), "invalid", "claim_parameters_invalid")
    if "source" in claim:
        _validate_evidence_ref(claim["source"], where="claim_source")


def _validate_policy_shape(policy: Any) -> None:
    _require(_is_mapping(policy), "invalid", "policy_invalid")
    _require(
        set(policy) <= {"id", "uri", "version", "digest", "parameters", "mediaType"},
        "invalid",
        "policy_invalid",
    )
    _require(_is_uri(policy.get("id")), "invalid", "policy_invalid")
    _require(
        isinstance(policy.get("version"), str) and bool(policy["version"]),
        "invalid",
        "policy_invalid",
    )
    _validate_digest_member(policy.get("digest"), where="policy")
    _require(_is_mapping(policy.get("parameters")), "invalid", "policy_parameters_invalid")
    if "uri" in policy:
        _require(_is_uri(policy["uri"]), "invalid", "policy_uri_invalid")
    if "mediaType" in policy:
        _require(
            isinstance(policy["mediaType"], str) and bool(policy["mediaType"]),
            "invalid",
            "policy_invalid",
        )


# ---------------------------------------------------------------------------
# Offline semantic resolution


def _domain_for_record(record: Mapping[str, Any]) -> str | None:
    contract = record.get("contract")
    if contract:
        return DOMAIN_BY_CONTRACT.get(contract.get("id"))
    return CONTRACT_BY_RESULT_TYPE.get(record["result"]["type"], (None, None))[0]


def _registry_lookup(
    registry: Mapping[str, Any], kind: str, result_type: str, version: str
) -> dict[str, Any]:
    entries = registry["entries"]
    exact = [
        entry
        for entry in entries
        if entry["type"] == result_type and entry["version"] == version and entry["kind"] == kind
    ]
    if exact:
        return exact[0]
    same_type = [entry for entry in entries if entry["type"] == result_type]
    if not same_type:
        _fail("unsupported", "unknown_result_type")
    same_version = [entry for entry in same_type if entry["version"] == version]
    if not same_version:
        _fail("unsupported", "unknown_result_type_version")
    _fail("unsupported", "result_type_kind_mismatch")
    raise AssertionError("unreachable")


def _builtin_lookup(kind: str, result_type: str, version: str) -> dict[str, Any]:
    found = CONTRACT_BY_RESULT_TYPE.get(result_type)
    if found is None:
        _fail("unsupported", "unknown_result_type")
    assert found is not None
    domain, registered_kind = found
    if registered_kind != kind:
        _fail("unsupported", "result_type_kind_mismatch")
    if version != "1.0":
        _fail("unsupported", "unknown_result_type_version")
    return {
        "type": result_type,
        "version": version,
        "kind": kind,
        "status": "active",
        "domain": domain,
    }


def _resolve_schema_ref(
    schema_ref: Mapping[str, Any], ctx: _Context, *, where: str
) -> dict[str, Any] | None:
    _validate_schema_ref(schema_ref)
    if ctx.trust.allowed_schema_digests:
        _require(
            _digest_text(schema_ref["digest"]) in ctx.trust.allowed_schema_digests,
            "untrusted",
            "schema_untrusted",
        )
    data = _lookup_bytes(ctx.artifact_store, schema_ref["digest"])
    _require(data is not None, "unsupported", f"{where}_schema_unavailable")
    assert data is not None
    _verify_digest_bytes(data, schema_ref["digest"], f"{where}_schema_digest_mismatch")
    try:
        document = canonical.loads(data)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", f"{where}_schema_invalid") from exc
    _require(_is_mapping(document), "invalid", f"{where}_schema_invalid")
    _require(document.get("$id") == schema_ref["uri"], "invalid", f"{where}_schema_id_mismatch")
    _require(
        document.get("$schema") == SCHEMA_DIALECT,
        "invalid",
        f"{where}_schema_dialect_invalid",
    )
    return document


def _validate_against_schema(value: Any, schema: Mapping[str, Any], *, where: str) -> None:
    try:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError

        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(value), key=lambda error: list(error.path))
    except SchemaError as exc:
        raise _Failure("invalid", f"{where}_schema_invalid") from exc
    if errors:
        raise _Failure(
            "invalid",
            f"{where}_schema_invalid",
            details=[{"path": list(error.path), "message": error.message} for error in errors[:8]],
        )


def _contract_document(
    contract_ref: Mapping[str, Any], ctx: _Context, *, registry_entry: Mapping[str, Any] | None
) -> tuple[str, dict[str, Any] | None]:
    domain = DOMAIN_BY_CONTRACT.get(contract_ref["id"])
    _require(domain is not None, "unsupported", "unknown_contract")
    assert domain is not None
    if contract_ref["version"] != "1.0":
        _fail("unsupported", "unknown_contract_version")
    if ctx.trust.allowed_contract_digests:
        _require(
            _digest_text(contract_ref["digest"]) in ctx.trust.allowed_contract_digests,
            "untrusted",
            "contract_untrusted",
        )
    if ctx.trust.trusted_contracts:
        trusted = ctx.trust.trusted_contracts.get(contract_ref["id"])
        if trusted is not None:
            _require(
                _trusted_contract_matches(trusted, contract_ref),
                "untrusted",
                "contract_untrusted",
            )
    if registry_entry is not None and "contracts" in registry_entry:
        listed = registry_entry["contracts"]
        _require(
            isinstance(listed, list) and bool(listed), "unsupported", "contract_not_registered"
        )
        _require(
            any(
                item.get("id") == contract_ref["id"]
                and item.get("version") == contract_ref["version"]
                and _same_digest(item.get("digest"), contract_ref["digest"])
                and item.get("mediaType") == contract_ref["mediaType"]
                for item in listed
                if _is_mapping(item)
            ),
            "unsupported",
            "contract_not_registered",
        )
    data = _lookup_bytes(ctx.artifact_store, contract_ref["digest"])
    if data is None:
        # A contract compiled into the consumer is usable only when the trust
        # policy pins its exact digest; a registry row alone is not semantics.
        trusted = (ctx.trust.trusted_contracts or {}).get(contract_ref["id"])
        if trusted is not None and _trusted_contract_matches(trusted, contract_ref):
            return domain, None
        _fail("unsupported", "contract_unavailable")
    assert data is not None
    _verify_digest_bytes(data, contract_ref["digest"], "contract_digest_mismatch")
    try:
        document = canonical.loads(data)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", "contract_invalid") from exc
    _require(_is_mapping(document), "invalid", "contract_invalid")
    _require(
        document.get("id") == contract_ref["id"]
        and document.get("version") == contract_ref["version"]
        and document.get("mediaType") == contract_ref["mediaType"],
        "invalid",
        "contract_metadata_mismatch",
    )
    if "domain" in document:
        _require(document["domain"] == domain, "invalid", "contract_domain_mismatch")
    return domain, document


def _trusted_contract_matches(trusted: Any, contract_ref: Mapping[str, Any]) -> bool:
    digest_text = _digest_text(contract_ref["digest"])
    if isinstance(trusted, str):
        return trusted in {digest_text, contract_ref["digest"]["value"]}
    if isinstance(trusted, Mapping):
        if "digest" in trusted:
            return _same_digest(trusted["digest"], contract_ref["digest"])
        version = trusted.get(contract_ref["version"])
        if version is not None:
            return _trusted_contract_matches(version, contract_ref)
        return False
    if isinstance(trusted, (list, tuple, set, frozenset)):
        return any(_trusted_contract_matches(item, contract_ref) for item in trusted)
    return False


def _contract_schema_ref(
    document: Mapping[str, Any] | None, kind: str
) -> tuple[Mapping[str, Any] | None, bool | None]:
    if not document:
        return None, None
    schemas = document.get("schemas")
    schema_less = document.get("schemaLess")
    if isinstance(schemas, Mapping):
        ref = schemas.get(kind)
        if _is_mapping(ref):
            return ref, bool(schema_less) if isinstance(schema_less, bool) else None
    return None, bool(schema_less) if isinstance(schema_less, bool) else None


def _resolve_semantics(
    record: Mapping[str, Any], ctx: _Context, *, expected_domain: str | None = None
) -> tuple[str, dict[str, Any] | None]:
    kind = record["kind"]
    result = record["result"]
    result_type = result["type"]
    version = result["typeVersion"]
    if ctx.registry is not None:
        entry = _registry_lookup(ctx.registry, kind, result_type, version)
    else:
        entry = _builtin_lookup(kind, result_type, version)
    if entry.get("status") == "withdrawn" and not ctx.trust.allow_withdrawn_result_types:
        _fail("unsupported", "result_type_withdrawn")
    domain = entry.get("domain") or CONTRACT_BY_RESULT_TYPE.get(result_type, (None, None))[0]
    _require(domain is not None, "unsupported", "unknown_result_type")
    assert isinstance(domain, str)
    if expected_domain is not None:
        _require(domain == expected_domain, "invalid", "result_type_contract_mismatch")
    contract = record.get("contract")
    if kind == "decision":
        _require(contract is not None, "invalid", "contract_required")
    if contract is not None:
        _require(
            contract["id"] == CONTRACT_IDS[domain],
            "unsupported",
            "contract_result_type_mismatch",
        )
        contract_domain, document = _contract_document(contract, ctx, registry_entry=entry)
        _require(contract_domain == domain, "invalid", "contract_result_type_mismatch")
    else:
        if CONTRACT_REQUIRED_ON_RUN.get(domain):
            _fail("invalid", "contract_required_on_run")
        if not ctx.trust.permitted_contractless_runs:
            _fail("untrusted", "contractless_run_not_permitted")
        document = None

    schema_ref = result.get("schema")
    schema_document: dict[str, Any] | None = None
    contract_schema, schema_less = _contract_schema_ref(document, kind)
    registry_schema = entry.get("schema")
    if registry_schema is not None and contract_schema is not None:
        _require(
            _same_digest(registry_schema.get("digest"), contract_schema.get("digest")),
            "unsupported",
            "schema_resolution_conflict",
        )
    if schema_ref is not None:
        if contract_schema is not None:
            _require(
                _same_digest(schema_ref["digest"], contract_schema.get("digest")),
                "unsupported",
                "schema_not_allowed",
            )
        schema_document = _resolve_schema_ref(schema_ref, ctx, where=kind)
    else:
        selected = registry_schema or contract_schema
        if selected is not None:
            schema_document = _resolve_schema_ref(selected, ctx, where=kind)
        elif schema_less is False or SCHEMA_REQUIRED.get(domain, False):
            _fail("unsupported", "schema_required")
    if schema_document is not None:
        _validate_against_schema(result["value"], schema_document, where=f"{kind}_result")
    return domain, document


# ---------------------------------------------------------------------------
# Trust, policy, evidence, and lifecycle


def _check_issuer(record: Mapping[str, Any], ctx: _Context) -> None:
    if not ctx.trust.allow_unauthenticated:
        _fail("untrusted", "unauthenticated_record")
    allowed = ctx.trust.allowed_issuers
    if allowed:
        kinds = allowed.get(record["issuer"])
        _require(kinds is not None, "untrusted", "issuer_untrusted")
        assert kinds is not None
        _require(
            "*" in kinds or record["kind"] in kinds,
            "untrusted",
            "issuer_not_authorized_for_kind",
        )


def _check_method_trust(method: Mapping[str, Any], trust: TrustPolicy) -> None:
    allowed = trust.allowed_methods
    if not allowed:
        return
    versions = allowed.get(method["id"])
    _require(versions is not None, "untrusted", "method_untrusted")
    assert versions is not None
    digest_text = _digest_text(method["digest"])
    _require(
        "*" in versions
        or method["version"] in versions
        or digest_text in versions
        or method["digest"]["value"] in versions,
        "untrusted",
        "method_untrusted",
    )


def _resolve_policy(policy: Mapping[str, Any], ctx: _Context) -> Any:
    _validate_policy_shape(policy)
    if ctx.trust.allowed_policies:
        versions = ctx.trust.allowed_policies.get(policy["id"])
        _require(versions is not None, "untrusted", "policy_untrusted")
        assert versions is not None
        _require(
            "*" in versions or policy["version"] in versions,
            "untrusted",
            "policy_untrusted",
        )
    if ctx.trust.allowed_policy_digests:
        _require(
            _digest_text(policy["digest"]) in ctx.trust.allowed_policy_digests,
            "untrusted",
            "policy_untrusted",
        )
    if "uri" not in policy:
        computed = canonical.compute_policy_digest(policy)
        _require(_same_digest(computed, policy["digest"]), "invalid", "policy_digest_mismatch")
        return None
    data = _lookup_bytes(ctx.artifact_store, policy["digest"])
    _require(data is not None, "indeterminate", "policy_unavailable")
    assert data is not None
    _verify_digest_bytes(data, policy["digest"], "policy_digest_mismatch")
    return data


def _resolve_evidence_ref(
    ref: Mapping[str, Any], ctx: _Context, *, required: bool = True
) -> _ResolvedEvidence | None:
    _validate_evidence_ref(ref)
    data = _lookup_bytes(ctx.artifact_store, ref["digest"])
    record: dict[str, Any] | None = None
    if data is None and ref["mediaType"] == RECORD_MEDIA_TYPE:
        record = ctx.lookup_record(ref["recordId"])
        if record is not None:
            data = _canonical(record)
    if data is None:
        if required:
            _fail(
                "indeterminate",
                "evidence_unavailable",
                details={"digest": _digest_text(ref["digest"])},
            )
        return None
    if ref["mediaType"] != RECORD_MEDIA_TYPE:
        _verify_digest_bytes(data, ref["digest"], "evidence_digest_mismatch")
    if ref["mediaType"] == RECORD_MEDIA_TYPE:
        try:
            parsed = canonical.loads(data)
        except canonical.CanonicalError as exc:
            raise _Failure("invalid", "evidence_record_invalid") from exc
        _require(_is_mapping(parsed), "invalid", "evidence_record_invalid")
        record = dict(parsed)
        _require(record.get("id") == ref["recordId"], "invalid", "evidence_record_id_mismatch")
        _require(canonical.verify_record_id(record), "invalid", "evidence_record_id_mismatch")
        body_digest = canonical.record_body_digest(record)
        _require(_same_digest(body_digest, ref["digest"]), "invalid", "evidence_record_id_mismatch")
        _require(
            canonical.canonical_bytes(record) == data,
            "invalid",
            "evidence_record_bytes_mismatch",
        )
        _validate_envelope(record)
        # A known embedded record must also satisfy its own result schema.
        if record["result"]["type"] in CONTRACT_BY_RESULT_TYPE:
            _resolve_semantics(record, ctx)
    return _ResolvedEvidence(ref=dict(ref), data=data, record=record)


def _resolve_all_evidence(record: Mapping[str, Any], ctx: _Context) -> dict[str, _ResolvedEvidence]:
    resolved: dict[str, _ResolvedEvidence] = {}
    refs = list(record.get("evidence", []))
    claim = record.get("claim")
    if claim and isinstance(claim.get("source"), Mapping):
        refs.append(claim["source"])
    for ref in refs:
        key = _canonical(ref).decode("utf-8")
        if key in resolved:
            continue
        item = _resolve_evidence_ref(ref, ctx)
        assert item is not None
        resolved[key] = item
    return resolved


def _evidence_by_role(record: Mapping[str, Any], role: str) -> list[Mapping[str, Any]]:
    return [ref for ref in record.get("evidence", []) if ref.get("role") == role]


def _scope_for(
    record: Mapping[str, Any], *, conflict: bool = False, ctx: _Context | None = None
) -> Any:
    """Contract-specific supersession/conflict scope, always type+predicate bound."""

    domain = _domain_for_record(record) or ""
    base: dict[str, Any] = {
        "resultType": {
            "type": record["result"]["type"],
            "typeVersion": record["result"]["typeVersion"],
        },
        "contract": _contract_key(record.get("contract")),
        "subjects": sorted([_subject_key(subject) for subject in record.get("subjects", [])]),
    }
    if record["kind"] == "run":
        run = record["run"]
        base.update(
            {
                "issuer": record["issuer"],
                "method": {
                    "id": run["method"]["id"],
                    "version": run["method"]["version"],
                    "digest": run["method"]["digest"],
                },
                "inputs": sorted([_resource_key(ref) for ref in run.get("inputs", [])]),
            }
        )
        if domain == "benchmark":
            value = record["result"]["value"]
            base["binding"] = _benchmark_scope_binding(value)
            if conflict:
                return {"scopeType": "urn:aibom:benchmark:run-conflict-scope:1", **base}
        elif domain == "mcp":
            value = record["result"]["value"]
            base["observationMode"] = value.get("observationMode")
        elif domain == "cve":
            scanner = record["result"]["value"].get("scanner", {})
            base["scanner"] = {
                "id": scanner.get("id"),
                "version": scanner.get("version"),
                "digest": run["method"]["digest"],
            }
        elif domain == "licence":
            base["evidence"] = sorted(
                [
                    ref.get("role"),
                    (ref.get("digest") or {}).get("alg"),
                    (ref.get("digest") or {}).get("value"),
                ]
                for ref in record.get("evidence", [])
            )
        return base

    claim = record.get("claim", {})
    policy = record.get("policy", {})
    base.update(
        {
            "issuer": record["issuer"],
            "claim": _claim_key(claim),
            "policy": _policy_key(policy),
        }
    )
    if domain == "lineage":
        value = record["result"]["value"]
        scope_run = record
        if record["kind"] == "decision" and ctx is not None:
            observation = (record.get("observations") or [{}])[0]
            scope_run = ctx.lookup_record(observation.get("id", "")) or record
        candidate_digests = sorted(
            _digest_text(ref["digest"])
            for ref in _lineage_inputs(scope_run, "candidate")
            if _is_digest(ref.get("digest"))
        )
        reference_digests = sorted(
            _digest_text(ref["digest"])
            for ref in _lineage_inputs(scope_run, "reference_set")
            if _is_digest(ref.get("digest"))
        )
        scope_method = scope_run.get("run", {}).get("method", {})
        base["subjects"] = [
            subject for subject in base["subjects"] if subject[1] != "urn:aibom:rep:tensor-subset"
        ]
        # The claim key already carries the predicate and the complete
        # parameters (mode, declaration, candidate bindings); the policy
        # scope carries the complete effective parameters.
        base["policy"] = {
            **_policy_key(policy),
            "uri": policy.get("uri"),
            "mediaType": policy.get("mediaType"),
            "parameters": policy.get("parameters", {}),
        }
        base.update(
            {
                "relation": value.get("relation"),
                "transformationClass": value.get("transformationClass"),
                "candidateDigests": candidate_digests,
                "referenceSetDigests": reference_digests,
                "method": {
                    "id": scope_method.get("id"),
                    "version": scope_method.get("version"),
                    "digest": scope_method.get("digest"),
                },
                "calibrationDigest": (value.get("calibration") or {}).get("digest"),
            }
        )
    elif domain == "cve":
        base["scopeDiscriminator"] = (
            "cve-decision-conflict" if conflict else "cve-decision-supersession"
        )
        if conflict:
            scanner, database, reachability = _cve_conflict_details(record, ctx)
            base.update(
                {
                    "scanner": scanner,
                    "database": database,
                    "reachability": reachability,
                }
            )
    elif domain == "mcp":
        if conflict:
            base["rulesetDigest"] = (record["result"]["value"] or {}).get("rulesetDigest")
            base.pop("issuer", None)
    elif domain == "licence":
        run_scopes = []
        for run_record in _decision_runs(record, ctx):
            run_value = run_record["result"]["value"]
            run_scopes.append(
                {
                    "method": run_record["run"]["method"],
                    "tool": run_value.get("tool"),
                    "inputs": sorted(
                        [_resource_key(ref) for ref in run_record["run"].get("inputs", [])]
                    ),
                    "sources": sorted(
                        [
                            observation.get("subjectRole"),
                            (observation.get("source", {}).get("digest") or {}).get("alg"),
                            (observation.get("source", {}).get("digest") or {}).get("value"),
                        ]
                        for observation in run_value.get("observations", [])
                    ),
                }
            )
        base["runs"] = sorted(run_scopes, key=_canonical)
    elif domain == "skills":
        value = record["result"]["value"]
        run_records = _decision_runs(record, ctx)
        methods = []
        permission_sources = []
        for run_record in run_records:
            methods.append(run_record["run"]["method"])
            permission_sources.extend(
                (
                    (source.get("digest") or {}).get("alg"),
                    (source.get("digest") or {}).get("value"),
                )
                for source in run_record["result"]["value"]
                .get("permissions", {})
                .get("sources", [])
            )
        base["inspection"] = {
            "resultType": record["result"]["type"],
            "typeVersion": record["result"]["typeVersion"],
            "methods": sorted(methods, key=_canonical),
            "permissionSourceDigests": sorted(permission_sources),
        }
        base["reviewEvidenceDigests"] = sorted(
            _digest_text(ref["digest"])
            for ref in record.get("evidence", [])
            if ref.get("role") == "capability-review" and _is_digest(ref.get("digest"))
        )
        base["bundle"] = value.get("bundleDigest")
    elif domain == "benchmark":
        binding = (record["result"]["value"] or {}).get("binding", {})
        base["binding"] = _benchmark_scope_binding(binding)
        if conflict:
            base["scopeType"] = "urn:aibom:benchmark:decision-conflict-scope:1"
            run_scopes = [
                _scope_for(run_record, ctx=ctx) for run_record in _decision_runs(record, ctx)
            ]
            base["subjectRun"] = run_scopes[0] if run_scopes else None
            baseline_ref = (
                record.get("policy", {}).get("parameters", {}).get("baseline", {}).get("run")
            )
            baseline_run = (
                ctx.lookup_record(baseline_ref.get("id", "")) if ctx and baseline_ref else None
            )
            base["baselineRun"] = (
                _scope_for(baseline_run, ctx=ctx) if baseline_run is not None else None
            )
    return base


def _decision_runs(record: Mapping[str, Any], ctx: _Context | None) -> list[dict[str, Any]]:
    if ctx is None:
        return []
    runs = []
    for ref in record.get("observations", []):
        run = ctx.lookup_record(ref.get("id", ""))
        if run is not None:
            runs.append(run)
    return runs


def _lineage_inputs(record: Mapping[str, Any], role: str) -> list[Mapping[str, Any]]:
    # Decision-level inputs are not an envelope member; run inputs are the
    # authoritative source.  The caller may attach a private readback only in
    # result.value under an extension, which this contract does not define.
    run = record.get("run")
    if run:
        return [ref for ref in run.get("inputs", []) if ref.get("role") == role]
    return []


def _benchmark_scope_binding(value: Mapping[str, Any]) -> Any:
    if "binding" in value and isinstance(value["binding"], Mapping):
        value = value["binding"]
    subject = value.get("subject", {})
    benchmark = value.get("benchmark", {})
    harness = value.get("harness", {})
    method = value.get("method", {})
    dataset = value.get("dataset", {})
    return {
        "subject": {"type": subject.get("type"), "digest": subject.get("digest")},
        "benchmark": {key: benchmark.get(key) for key in ("id", "version", "revision", "digest")},
        "harness": {key: harness.get(key) for key in ("id", "version", "digest")},
        "method": {"id": method.get("id"), "version": method.get("version")},
        "dataset": {key: dataset.get(key) for key in ("id", "revision", "split", "digest")},
        "configurationDigest": value.get("configurationDigest")
        or value.get("configuration", {}).get("digest"),
    }


def _cve_conflict_details(
    record: Mapping[str, Any], ctx: _Context | None = None
) -> tuple[Any, Any, Any]:
    # The cited run is authoritative for scanner/database/reachability scope.
    run = None
    if ctx is not None:
        observation = (record.get("observations") or [{}])[0]
        run = ctx.lookup_record(observation.get("id", ""))
    if not run:
        return None, None, None
    value = run["result"]["value"]
    scanner_obj = value.get("scanner", {})
    scanner = {
        "id": scanner_obj.get("id"),
        "version": scanner_obj.get("version"),
        "digest": run["run"]["method"]["digest"],
    }
    database = scanner_obj.get("database")
    reachability = []
    for finding in value.get("findings", []):
        item = finding.get("reachability")
        if not item or item.get("state") == "unknown":
            continue
        method = item.get("method", {})
        reachability.append(
            {
                "method": {
                    "id": method.get("id"),
                    "version": method.get("version"),
                    "digest": method.get("digest"),
                },
                "evidence": sorted(
                    _digest_text(ref["digest"])
                    for ref in item.get("evidence", [])
                    if _is_digest(ref.get("digest"))
                ),
            }
        )
    reachability.sort(key=lambda item: _canonical(item))
    return scanner, database, reachability


def _lifecycle_link_valid(
    other: Mapping[str, Any], target: Mapping[str, Any], ctx: _Context
) -> bool:
    if other.get("issuer") != target.get("issuer") or other.get("kind") != target.get("kind"):
        return False
    try:
        _validate_envelope(other)
        _require(canonical.verify_record_id(other), "invalid", "record_id_mismatch")
        _check_issuer(other, ctx)
        domain, _ = _resolve_semantics(other, ctx)
        if _domain_for_record(target) != domain:
            return False
        return _canonical(_scope_for(other, ctx=ctx)) == _canonical(_scope_for(target, ctx=ctx))
    except _Failure:
        return False


def _current_reasons(
    record: Mapping[str, Any], ctx: _Context, *, check_supersession: bool = True
) -> tuple[str, ...]:
    if ctx.clock is None:
        return ("clock_unavailable",)
    now = ctx.clock
    lifecycle = record["lifecycle"]
    if lifecycle["state"] == "withdrawn":
        return ("withdrawn",)
    issued_at = _parse_time(record["issuedAt"], field_name="issued_at")
    skew = ctx.trust.clock_skew_seconds
    if (issued_at - now).total_seconds() > skew:
        return ("issued_in_future",)
    if "expiresAt" in lifecycle:
        expires = _parse_time(lifecycle["expiresAt"], field_name="expires_at")
        if now >= expires:
            return ("expired",)
    if (
        ctx.trust.max_record_age_seconds is not None
        and (now - issued_at).total_seconds() > ctx.trust.max_record_age_seconds
    ):
        return ("record_too_old",)
    if check_supersession:
        for other in ctx.record_set:
            if other.get("id") == record.get("id"):
                continue
            supersedes = other.get("lifecycle", {}).get("supersedes", [])
            if record.get("id") not in supersedes:
                continue
            if _lifecycle_link_valid(other, record, ctx):
                return (
                    "withdrawn" if other["lifecycle"]["state"] == "withdrawn" else "superseded",
                )
    return ()


# ---------------------------------------------------------------------------
# Contract payload helpers


def _reject_unknown(obj: Mapping[str, Any], allowed: set[str], *, reason: str) -> None:
    _require(set(obj) <= allowed, "invalid", reason)


def _required(obj: Mapping[str, Any], names: Sequence[str], *, reason: str) -> None:
    _require(all(name in obj for name in names), "invalid", reason)


def _string_array(value: Any, *, reason: str, nonempty: bool = False) -> list[str]:
    _require(
        isinstance(value, list)
        and (bool(value) or not nonempty)
        and all(isinstance(item, str) and bool(item) for item in value),
        "invalid",
        reason,
    )
    _require(len(set(value)) == len(value), "invalid", reason)
    return list(value)


def _decimal_string(value: Any, *, reason: str) -> Decimal:
    return _decimal(value, field_name=reason)


def _score_value(value: Any, *, reason: str) -> Decimal | None:
    _require(_is_mapping(value) and set(value) == {"value", "unit"}, "invalid", reason)
    if value["value"] is None:
        return None
    return _decimal(value["value"], field_name=reason)


def _decision_reasons(record: Mapping[str, Any]) -> list[str]:
    return list(record["decision"].get("reasons", []))


def _require_reason(
    record: Mapping[str, Any], expected: Sequence[str], *, exact: bool = False
) -> None:
    reasons = _decision_reasons(record)
    if exact:
        _require(reasons == list(expected), "invalid", "decision_reasons_mismatch")
    else:
        _require(
            all(reason in reasons for reason in expected), "invalid", "decision_reasons_missing"
        )


# -- Lineage -----------------------------------------------------------------


LINEAGE_CROSSWALK_VERSION = "2026-12-15.1"
# The closed claim-mode vocabulary and the predicate-to-mode constraint
# (ADR-0006): claim.parameters.mode replaces the removed claimClass label.
LINEAGE_MODES = {"identity", "recipe", "correspondence", "descent", "composition"}
LINEAGE_PREDICATE_MODES = {
    "urn:aibom:lineage:predicate:identical-content:1": {"identity"},
    "urn:aibom:lineage:predicate:quantized-from:1": {"recipe"},
    "urn:aibom:lineage:predicate:descends-from:1": {
        "recipe",
        "correspondence",
        "descent",
        "composition",
    },
}
LINEAGE_CALIBRATION_REF_ROLES = {
    "nullDistribution": "null",
    "fit": "fit",
    "domain": "calibration_domain",
}
LINEAGE_CALIBRATION_INPUT_TYPES = {
    "null": "urn:aibom:rep:null-distribution",
    "fit": "urn:aibom:rep:calibration-fit",
    "calibration_domain": "urn:aibom:rep:calibration-domain",
}


def _lineage_crosswalk(policy: Mapping[str, Any], policy_bytes: Any) -> dict[str, Any]:
    _require(policy["id"] == "urn:aibom:policy:crosswalk", "unsupported", "policy_unsupported")
    _require("uri" in policy, "invalid", "crosswalk_policy_uri_required")
    _require(
        policy.get("mediaType") == "application/json",
        "invalid",
        "crosswalk_policy_media_type_required",
    )
    _require(
        policy["version"] == LINEAGE_CROSSWALK_VERSION,
        "invalid",
        "policy_version_mismatch",
    )
    _require(policy_bytes is not None, "indeterminate", "policy_unavailable")
    try:
        document = canonical.loads(policy_bytes)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", "crosswalk_policy_invalid") from exc
    _require(_is_mapping(document), "invalid", "crosswalk_policy_invalid")
    # The digest covers the exact artifact bytes, and those bytes must be the
    # RFC 8785 canonical serialization of the complete policy artifact.
    _require(
        canonical.canonical_bytes(document) == policy_bytes,
        "invalid",
        "crosswalk_policy_invalid",
    )
    _require(
        set(document) == {"id", "uri", "version", "entries", "relationClaims"},
        "invalid",
        "crosswalk_policy_invalid",
    )
    _require(
        document["id"] == policy["id"]
        and document["version"] == policy["version"]
        and document["uri"] == policy["uri"],
        "invalid",
        "crosswalk_policy_metadata_mismatch",
    )
    entries = document["entries"]
    _require(isinstance(entries, list), "invalid", "crosswalk_policy_invalid")
    parsed: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    previous = None
    for entry in entries:
        _require(isinstance(entry, list) and len(entry) == 8, "invalid", "crosswalk_policy_invalid")
        scheme, term, qualifier, mode, depth, direction, blocked, equivalence = entry
        _require(
            isinstance(scheme, str)
            and isinstance(term, str)
            and (qualifier is None or isinstance(qualifier, str))
            and mode in LINEAGE_MODES
            and depth in {"direct", "any", "unknown"}
            and direction in {"directed", "symmetric"}
            and (blocked is None or isinstance(blocked, str))
            and equivalence
            in {"equivalent", "narrower", "wider", "inexact", "unmatched", "disjoint"},
            "invalid",
            "crosswalk_policy_invalid",
        )
        _require(mode != "identity", "invalid", "crosswalk_policy_has_identity_row")
        key = (scheme, term, qualifier)
        _require(key not in parsed, "invalid", "crosswalk_policy_invalid")
        sort_key = (scheme, term, qualifier or "")
        if previous is not None:
            _require(previous <= sort_key, "invalid", "crosswalk_policy_unsorted")
        previous = sort_key
        parsed[key] = tuple(entry)
    relation_claims_raw = document["relationClaims"]
    _require(isinstance(relation_claims_raw, list), "invalid", "crosswalk_policy_invalid")
    relation_claims: dict[str, set[str]] = {}
    previous_relation = None
    for item in relation_claims_raw:
        _require(
            isinstance(item, list)
            and len(item) == 2
            and isinstance(item[0], str)
            and isinstance(item[1], list),
            "invalid",
            "crosswalk_policy_invalid",
        )
        relation_mode, predicates = item
        _require(
            relation_mode in LINEAGE_MODES
            and all(isinstance(predicate, str) for predicate in predicates),
            "invalid",
            "crosswalk_policy_invalid",
        )
        _require(
            set(predicates) <= set(LINEAGE_PREDICATE_MODES),
            "invalid",
            "crosswalk_policy_invalid",
        )
        previous_predicate = None
        for predicate in predicates:
            if previous_predicate is not None:
                _require(previous_predicate <= predicate, "invalid", "crosswalk_policy_unsorted")
            previous_predicate = predicate
        if previous_relation is not None:
            _require(previous_relation <= relation_mode, "invalid", "crosswalk_policy_unsorted")
        previous_relation = relation_mode
        relation_claims[relation_mode] = set(predicates)
    return {"entries": parsed, "relationClaims": relation_claims, "document": document}


def _lineage_lookup(
    crosswalk: Mapping[str, Any], scheme: str, term: str, qualifier: str | None
) -> tuple[Any, ...] | None:
    entries = crosswalk["entries"]
    key = (scheme, term, qualifier)
    if key in entries:
        return entries[key]
    if qualifier is None and any(k[0] == scheme and k[1] == term for k in entries):
        return None
    return None


def _lineage_calibration(value: Any, *, where: str) -> dict[str, Any]:
    _require(_is_mapping(value), "invalid", f"{where}_calibration_invalid")
    _reject_unknown(
        value,
        {"status", "nullDistribution", "fit", "domain", "digest"},
        reason=f"{where}_calibration_invalid",
    )
    _required(
        value,
        ["status", "nullDistribution", "fit", "domain", "digest"],
        reason=f"{where}_calibration_invalid",
    )
    _require(
        value["status"] in {"valid", "missing", "out_of_domain"},
        "invalid",
        f"{where}_calibration_invalid",
    )
    if value["digest"] is not None:
        _validate_digest_member(value["digest"], where=f"{where}_calibration")
    for name, role in LINEAGE_CALIBRATION_REF_ROLES.items():
        ref = value[name]
        if ref is None:
            continue
        _require(
            _is_mapping(ref) and set(ref) == {"role", "uri", "digest", "mediaType"},
            "invalid",
            f"{where}_calibration_invalid",
        )
        _require(ref["role"] == role, "invalid", f"{where}_calibration_invalid")
        _require(_is_uri(ref["uri"]), "invalid", f"{where}_calibration_invalid")
        _validate_digest_member(ref["digest"], where=f"{where}_calibration")
        _require(
            isinstance(ref["mediaType"], str) and bool(ref["mediaType"]),
            "invalid",
            f"{where}_calibration_invalid",
        )
    if value["status"] in {"valid", "out_of_domain"}:
        _require(
            all(value[name] is not None for name in LINEAGE_CALIBRATION_REF_ROLES),
            "invalid",
            "calibration_references_missing",
        )
        _require(value["digest"] is not None, "invalid", f"{where}_calibration_invalid")
    if value["status"] == "missing":
        _require(
            all(value[name] is None for name in LINEAGE_CALIBRATION_REF_ROLES),
            "invalid",
            f"{where}_calibration_invalid",
        )
    if value["status"] == "valid":
        ref_digests = [
            _digest_text(value[name]["digest"]) for name in LINEAGE_CALIBRATION_REF_ROLES
        ]
        _require(
            len(set(ref_digests)) == len(ref_digests),
            "invalid",
            "calibration_population_overlap",
        )
    return dict(value)


def _verify_calibration_digest(calibration: Mapping[str, Any], *, where: str) -> None:
    if calibration.get("digest") is None:
        # A null digest is not recomputed; only a carried digest is verified.
        return
    body = {key: value for key, value in calibration.items() if key != "digest"}
    computed = canonical.content_digest(body)
    _require(
        _same_digest(computed, calibration["digest"]),
        "invalid",
        f"{where}_calibration_digest_mismatch",
    )


def _resolve_calibration_evidence(
    calibration: Mapping[str, Any], run: Mapping[str, Any], ctx: _Context
) -> None:
    if calibration["status"] != "valid":
        return
    _verify_calibration_digest(calibration, where="run")
    inputs = run["run"].get("inputs", [])
    expected = {
        "null": calibration["nullDistribution"],
        "fit": calibration["fit"],
        "calibration_domain": calibration["domain"],
    }
    for role, ref in expected.items():
        _require(ref is not None, "invalid", "calibration_references_missing")
        role_inputs = [
            item
            for item in inputs
            if item.get("role") == role
            and item.get("type") == LINEAGE_CALIBRATION_INPUT_TYPES[role]
        ]
        _require(bool(role_inputs), "indeterminate", "calibration_unresolvable")
        _require(
            any(_same_digest(item.get("digest"), ref["digest"]) for item in role_inputs),
            "invalid",
            "calibration_digest_mismatch",
        )
        _require(
            any(
                item.get("uri") == ref["uri"] and item.get("mediaType") == ref["mediaType"]
                for item in role_inputs
                if _same_digest(item.get("digest"), ref["digest"])
            ),
            "invalid",
            "run_binding_mismatch",
        )
        data = _lookup_bytes(ctx.artifact_store, ref["digest"])
        _require(data is not None, "indeterminate", "calibration_unresolvable")
        assert data is not None
        _verify_digest_bytes(data, ref["digest"], "calibration_digest_mismatch")


# Mode-required {type, digest} readbacks carried in a run/decision result
# value; each is required exactly when the assessed mode calls for it.
LINEAGE_MODE_BINDINGS = {
    "recipe": ("quantizationRecipe", "urn:aibom:rep:quantization-recipe"),
    "correspondence": ("transformGroup", "urn:aibom:rep:transform-group"),
    "descent": ("referenceSet", "urn:aibom:rep:catalogue-rows"),
}


def _lineage_mode_binding(value: Mapping[str, Any], member: str, rep: str) -> dict[str, Any] | None:
    """Validate one mode-required {type, digest} readback, if present."""
    binding = value.get(member)
    if binding is None:
        return None
    _require(
        _is_mapping(binding)
        and set(binding) == {"type", "digest"}
        and binding["type"] == rep
        and _is_digest(binding["digest"]),
        "invalid",
        "lineage_run_value_invalid",
    )
    return dict(binding)


def _lineage_value_mode_bindings(
    value: Mapping[str, Any],
    allowed: set[str],
    relation: Any,
    *,
    reason: str,
) -> dict[str, dict[str, Any]]:
    """Validate the mode-required readbacks present in a run/decision value."""
    bindings: dict[str, dict[str, Any]] = {}
    for _mode, (member, rep) in LINEAGE_MODE_BINDINGS.items():
        if member in value:
            _require(member in allowed, "invalid", reason)
            binding = _lineage_mode_binding(value, member, rep)
            assert binding is not None
            bindings[member] = binding
    if relation in LINEAGE_MODE_BINDINGS:
        member, _rep = LINEAGE_MODE_BINDINGS[relation]
        _require(member in bindings, "invalid", reason)
    return bindings


def _lineage_run_payload_shape(record: Mapping[str, Any]) -> None:
    """Closed run-payload conditionals shared by run and decision paths."""

    value = record["result"]["value"]
    status = record["run"]["status"]
    if status in {"cannot_analyse", "out_of_scope"}:
        _reject_unknown(
            value,
            {
                "relation",
                "transformationClass",
                "statistic",
                "failure",
                "quantizationRecipe",
                "transformGroup",
                "referenceSet",
            },
            reason="lineage_run_value_invalid",
        )
        _required(
            value,
            ["relation", "transformationClass", "statistic", "failure"],
            reason="lineage_run_value_invalid",
        )
        _require("calibration" not in value, "invalid", "lineage_run_value_invalid")
    else:
        _reject_unknown(
            value,
            {
                "relation",
                "transformationClass",
                "statistic",
                "calibration",
                "quantizationRecipe",
                "transformGroup",
                "referenceSet",
            },
            reason="lineage_run_value_invalid",
        )
        _required(
            value,
            ["relation", "transformationClass", "statistic", "calibration"],
            reason="lineage_run_value_invalid",
        )
        _require("failure" not in value, "invalid", "lineage_run_value_invalid")
    _lineage_value_mode_bindings(
        value,
        {"quantizationRecipe", "transformGroup", "referenceSet"},
        value["relation"],
        reason="lineage_run_value_invalid",
    )
    statistic = value["statistic"]
    _require(
        _is_mapping(statistic) and set(statistic) == {"value", "unit"},
        "invalid",
        "statistic_invalid",
    )
    if status in {"cannot_analyse", "out_of_scope"}:
        failure = value["failure"]
        _require(_is_mapping(failure), "invalid", "lineage_run_value_invalid")
        _reject_unknown(
            failure,
            {"status", "attemptedRole", "attemptedType", "locator", "reason"},
            reason="lineage_run_value_invalid",
        )
        _required(
            failure,
            ["status", "attemptedRole", "attemptedType", "reason"],
            reason="lineage_run_value_invalid",
        )
        _require(failure["status"] == status, "invalid", "lineage_run_value_invalid")
        _require(
            isinstance(failure.get("attemptedRole"), str)
            and bool(_TOKEN.fullmatch(failure["attemptedRole"]))
            and isinstance(failure.get("attemptedType"), str)
            and bool(failure["attemptedType"])
            and isinstance(failure.get("reason"), str)
            and bool(_TOKEN.fullmatch(failure["reason"])),
            "invalid",
            "lineage_run_value_invalid",
        )
        if "locator" in failure:
            _require(_is_uri(failure["locator"]), "invalid", "lineage_run_value_invalid")
        _require(statistic["value"] is None, "invalid", "statistic_invalid")


def _lineage_procedure(
    decision: Mapping[str, Any],
    runs: list[_ResolvedRun],
    ctx: _Context,
    *,
    policy_bytes: Any,
) -> tuple[str, list[str], dict[str, Any]]:
    value = decision["result"]["value"]
    claim = decision["claim"]
    params = claim.get("parameters", {})
    _reject_unknown(
        value,
        {
            "relation",
            "transformationClass",
            "score",
            "calibration",
            "quantizationRecipe",
            "transformGroup",
            "referenceSet",
        },
        reason="lineage_decision_value_invalid",
    )
    _required(
        value,
        ["relation", "transformationClass", "score", "calibration"],
        reason="lineage_decision_value_invalid",
    )
    _lineage_value_mode_bindings(
        value,
        {"quantizationRecipe", "transformGroup", "referenceSet"},
        value["relation"],
        reason="lineage_decision_value_invalid",
    )
    _require(
        isinstance(value["relation"], str)
        and re.fullmatch(r"[a-z][a-z0-9_]*", value["relation"]) is not None,
        "invalid",
        "relation_invalid",
    )
    _require(
        isinstance(value["transformationClass"], str) and bool(value["transformationClass"]),
        "invalid",
        "transformation_class_invalid",
    )
    predicate = claim.get("predicate")
    _require(predicate in LINEAGE_PREDICATE_MODES, "unsupported", "claim_unsupported")
    _require("mode" in params, "invalid", "claim_parameter_mismatch")
    mode = params["mode"]
    # An out-of-set mode is a producer error, not unknown semantics; consumer
    # `unsupported` is reserved for unknown predicates and semantics.
    _require(mode in LINEAGE_MODES, "invalid", "claim_parameter_mismatch")
    _require(
        mode in LINEAGE_PREDICATE_MODES[predicate],
        "invalid",
        "claim_parameter_mismatch",
    )
    if "id" in claim:
        _require(claim["id"] not in LINEAGE_MODES, "invalid", "claim_parameter_mismatch")
    # The assessed relation is the claim's mode; run and decision carry it.
    _require(
        value["relation"] == mode,
        "invalid",
        "relation_inconsistent",
    )
    _reject_unknown(
        params,
        {
            "mode",
            "predicateLabel",
            "declared_relation",
            "declared_depth",
            "declared_origin",
            "declared_completeness",
            "candidate",
            "candidateTensor",
            "referenceSet",
            "quantizationRecipe",
            "transformGroup",
            "evaluationContexts",
        },
        reason="claim_parameters_invalid",
    )
    _required(
        params,
        [
            "declared_relation",
            "declared_depth",
            "declared_origin",
            "declared_completeness",
            "candidate",
        ],
        reason="claim_parameters_invalid",
    )
    if "predicateLabel" in params:
        _require(isinstance(params["predicateLabel"], str), "invalid", "claim_parameters_invalid")
    declared = params["declared_relation"]
    _require(
        _is_mapping(declared)
        and set(declared) <= {"scheme", "term", "qualifier"}
        and isinstance(declared.get("scheme"), str)
        and isinstance(declared.get("term"), str),
        "invalid",
        "declared_relation_invalid",
    )
    if "qualifier" in declared:
        _require(isinstance(declared["qualifier"], str), "invalid", "declared_relation_invalid")
    if declared.get("scheme") == "urn:aibom:identity:1":
        # The reserved identity scheme is permitted only for the identity mode.
        _require(mode == "identity", "invalid", "claim_parameter_mismatch")
    _require(
        params["declared_depth"] in {"direct", "any", "unknown"}
        and params["declared_origin"] in {"explicit", "inferred"}
        and params["declared_completeness"] in {"complete", "incomplete", "unknown"},
        "invalid",
        "claim_parameters_invalid",
    )
    candidate = params["candidate"]
    _require(
        _is_mapping(candidate)
        and candidate.get("type") == "rep:manifest"
        and _is_digest(candidate.get("digest")),
        "invalid",
        "claim_parameters_invalid",
    )
    candidate_tensor = params.get("candidateTensor")
    if candidate_tensor is not None:
        _require(
            _is_mapping(candidate_tensor)
            and candidate_tensor.get("type") == "urn:aibom:rep:tensor-subset"
            and _is_digest(candidate_tensor.get("digest")),
            "invalid",
            "claim_parameters_invalid",
        )
    reference_set = params.get("referenceSet")
    if reference_set is not None:
        _require(
            _is_mapping(reference_set)
            and reference_set.get("type") == "urn:aibom:rep:catalogue-rows"
            and _is_digest(reference_set.get("digest")),
            "invalid",
            "claim_parameters_invalid",
        )
    quantization_recipe = params.get("quantizationRecipe")
    if quantization_recipe is not None:
        _require(
            _is_mapping(quantization_recipe)
            and quantization_recipe.get("type") == "urn:aibom:rep:quantization-recipe"
            and _is_digest(quantization_recipe.get("digest")),
            "invalid",
            "claim_parameters_invalid",
        )
    transform_group = params.get("transformGroup")
    if transform_group is not None:
        _require(
            _is_mapping(transform_group)
            and transform_group.get("type") == "urn:aibom:rep:transform-group"
            and _is_digest(transform_group.get("digest")),
            "invalid",
            "claim_parameters_invalid",
        )
    # Per-mode claim requirements: the mode carries the class-conditional
    # parameters the removed claim-class label used to carry (ADR-0006).
    if mode == "recipe":
        _require(quantization_recipe is not None, "invalid", "claim_parameters_invalid")
    elif mode == "correspondence":
        _require(transform_group is not None, "invalid", "claim_parameters_invalid")
    elif mode == "descent":
        _require(reference_set is not None, "invalid", "claim_parameters_invalid")
    _require(
        decision["result"]["type"] == DECISION_RESULT_TYPES["lineage"],
        "unsupported",
        "unknown_result_type",
    )
    if len(runs) > 1:
        return "inconclusive", ["aggregation_unregistered"], {}

    run = runs[0]
    run_record = run.record
    run_value = run.value
    run_status = run_record["run"]["status"]
    _lineage_run_payload_shape(run_record)
    statistic = run_value["statistic"]
    score = value["score"]
    _require(_is_mapping(score) and set(score) == {"value", "unit"}, "invalid", "score_invalid")
    if statistic["value"] is None:
        _require(score["value"] is None, "invalid", "score_readback_mismatch")
    else:
        _require(
            score["value"] is not None
            and _decimal(score["value"], field_name="score")
            == _decimal(statistic["value"], field_name="statistic"),
            "invalid",
            "score_readback_mismatch",
        )
    _require(score["unit"] == statistic["unit"], "invalid", "score_readback_mismatch")
    run_calibration: dict[str, Any] | None = None
    if run_status in {"cannot_analyse", "out_of_scope"}:
        # A failure run carries no calibration; the decision's readback is the
        # explicit missing-calibration object.
        decision_calibration = _lineage_calibration(value["calibration"], where="decision")
        _require(
            decision_calibration
            == {
                "status": "missing",
                "nullDistribution": None,
                "fit": None,
                "domain": None,
                "digest": None,
            },
            "invalid",
            "calibration_readback_mismatch",
        )
    else:
        run_calibration = _lineage_calibration(run_value["calibration"], where="run")
        decision_calibration = _lineage_calibration(value["calibration"], where="decision")
        _require(
            decision_calibration == run_calibration,
            "invalid",
            "calibration_readback_mismatch",
        )
        _verify_calibration_digest(run_calibration, where="run")
    _require(
        run_value["relation"] == value["relation"]
        and run_value["transformationClass"] == value["transformationClass"],
        "invalid",
        "run_decision_readback_mismatch",
    )
    # The mode-required {type, digest} readbacks match between run and
    # decision, and the run consumed each as the corresponding input.
    for member in ("quantizationRecipe", "transformGroup", "referenceSet"):
        _require(
            run_value.get(member) == value.get(member),
            "invalid",
            "run_decision_readback_mismatch",
        )
        binding = value.get(member)
        if binding is None:
            continue
        input_role = {
            "quantizationRecipe": "quantization_recipe",
            "transformGroup": "transform_group",
            "referenceSet": "reference_set",
        }[member]
        _require(
            any(
                ref.get("role") == input_role
                and ref.get("type") == binding["type"]
                and _same_digest(ref.get("digest"), binding["digest"])
                for ref in run_record["run"].get("inputs", [])
            ),
            "invalid",
            "run_binding_mismatch",
        )
    if "coverage" in decision["decision"]:
        _require(
            decision["decision"]["coverage"] == run_record["run"].get("coverage"),
            "invalid",
            "coverage_readback_mismatch",
        )

    if mode == "identity":
        return _lineage_identity_procedure(decision, run, ctx)

    # Calibrated path: crosswalk resolution, calibration gate, band, entailment.
    crosswalk = _lineage_crosswalk(decision["policy"], policy_bytes)
    qualifier = declared.get("qualifier")
    row = _lineage_lookup(crosswalk, declared["scheme"], declared["term"], qualifier)
    if row is None:
        return "inconclusive", ["relation_unmapped"], {}
    _, _, _, row_mode, row_depth, row_direction, blocked, equivalence = row
    if blocked:
        return "inconclusive", [blocked], {}
    _require(row_mode == mode, "invalid", "relation_inconsistent")
    _require(row_depth == params["declared_depth"], "invalid", "relation_inconsistent")
    if mode == "descent":
        _require(row_direction == "directed", "invalid", "relation_inconsistent")
    if mode == "correspondence":
        _require(row_direction == "symmetric", "invalid", "relation_inconsistent")
    relation_claims = crosswalk["relationClaims"]
    if relation_claims:
        _require(
            mode in relation_claims and predicate in relation_claims[mode],
            "invalid",
            "relation_inconsistent",
        )

    if run_status != "completed":
        reason = (
            "out_of_scope"
            if run_status == "out_of_scope"
            else (run_record["run"].get("reasons") or ["probe_unavailable"])[0]
        )
        return "inconclusive", [reason], {}
    assert run_calibration is not None
    if not run.current:
        return (
            "inconclusive",
            [run.current_reasons[0] if run.current_reasons else "run_not_current"],
            {},
        )
    if statistic["value"] is None:
        return "inconclusive", ["no_usable_score"], {}
    if run_calibration["status"] != "valid":
        reason = (
            "calibration_missing"
            if run_calibration["status"] == "missing"
            else "calibration_out_of_domain"
        )
        return "inconclusive", [reason], {}
    _resolve_calibration_evidence(run_calibration, run_record, ctx)
    if mode == "descent":
        # The declared reference pool must be distinct from the calibration
        # populations it is ranked against (per-mode requirement, ADR-0006).
        population = {
            _digest_text(run_calibration[name]["digest"]) for name in ("nullDistribution", "fit")
        }
        _require(
            _digest_text(reference_set["digest"]) not in population,
            "invalid",
            "calibration_population_overlap",
        )

    policy_params = decision["policy"]["parameters"]
    _reject_unknown(
        policy_params,
        {"procedure", "acceptAt", "rejectAt", "unit"},
        reason="policy_parameters_invalid",
    )
    _require(
        policy_params.get("procedure") == "urn:aibom:procedure:calibrated-threshold:1",
        "invalid",
        "policy_parameters_invalid",
    )
    _required(policy_params, ["acceptAt", "rejectAt"], reason="policy_parameters_invalid")
    accept_at = _decimal(policy_params["acceptAt"], field_name="acceptAt")
    reject_at = _decimal(policy_params["rejectAt"], field_name="rejectAt")
    _require(reject_at < accept_at, "invalid", "policy_band_invalid")
    if mode in {"recipe", "correspondence", "descent"}:
        _required(policy_params, ["unit"], reason="policy_parameters_invalid")
    if "unit" in policy_params:
        _require(policy_params["unit"] == score["unit"], "invalid", "policy_unit_mismatch")
    score_decimal = _decimal(score["value"], field_name="score")
    if score_decimal >= accept_at:
        region = "accept"
    elif score_decimal <= reject_at:
        region = "reject"
    else:
        return "inconclusive", ["score_in_abstention_band"], {}

    if mode == "composition":
        return "inconclusive", ["composite_unassessable"], {}
    if mode == "correspondence":
        # Abstain-only in v1: a passed test never yields satisfied and a
        # failed test is never contradicted; the true transform may lie
        # outside the tested group.
        return "inconclusive", ["entailment_block"], {}
    if region == "accept":
        if equivalence in {"equivalent", "narrower"}:
            candidate_outcome = "satisfied"
        elif equivalence == "wider":
            return "inconclusive", ["directness_unverifiable"], {}
        elif equivalence == "inexact":
            return "inconclusive", ["relation_ambiguous"], {}
        else:
            return "inconclusive", ["relation_unmapped"], {}
    else:
        if mode == "recipe":
            if equivalence not in {"equivalent", "narrower"}:
                return "inconclusive", ["relation_ambiguous"], {}
            candidate_outcome = "contradicted"
        elif mode == "correspondence":
            # Unreachable: handled before region evaluation.
            return "inconclusive", ["entailment_block"], {}
        elif mode == "descent":
            if (
                equivalence == "equivalent"
                and params["declared_depth"] == "any"
                or equivalence == "wider"
            ):
                candidate_outcome = "contradicted"
            elif equivalence == "narrower":
                return "inconclusive", ["relation_ambiguous"], {}
            elif params["declared_depth"] in {"direct", "unknown"}:
                return "inconclusive", ["directness_unverifiable"], {}
            else:
                return "inconclusive", ["relation_unmapped"], {}
        else:  # composition; unreachable, handled above
            return "inconclusive", ["composite_unassessable"], {}

    # A decisive candidate must rest on the exact mode-required input: the
    # claim parameter names the pool, recipe, or group the run consumed.
    mode_inputs: list[tuple[str, str, Any]] = []
    if mode == "recipe":
        mode_inputs.append(
            ("quantization_recipe", "urn:aibom:rep:quantization-recipe", quantization_recipe)
        )
    elif mode == "correspondence":
        mode_inputs.append(("transform_group", "urn:aibom:rep:transform-group", transform_group))
    elif mode == "descent":
        mode_inputs.append(("reference_set", "urn:aibom:rep:catalogue-rows", reference_set))
    for input_role, rep, param in mode_inputs:
        if not any(
            ref.get("role") == input_role
            and ref.get("type") == rep
            and _same_digest(ref.get("digest"), param.get("digest"))
            for ref in run.record["run"].get("inputs", [])
        ):
            return "inconclusive", ["relation_unmapped"], {}
    # Decisive outcomes have additional binding/evidence requirements.
    decisive_requirements = _lineage_decisive_requirements(decision, run, ctx)
    if decisive_requirements:
        return "inconclusive", decisive_requirements, {}
    if candidate_outcome == "satisfied":
        if params["declared_completeness"] == "incomplete":
            return "inconclusive", ["relation_inconsistent"], {}
        if mode == "descent":
            witnesses = _evidence_by_role(decision, "transformation_witness")
            if not witnesses:
                _fail(
                    "indeterminate",
                    "evidence_unavailable",
                    details={"role": "transformation_witness"},
                )
            for witness in witnesses:
                _require(
                    _lookup_bytes(ctx.artifact_store, witness["digest"]) is not None,
                    "indeterminate",
                    "evidence_unavailable",
                )
    return candidate_outcome, [], {}


def _lineage_decisive_requirements(
    decision: Mapping[str, Any], run: _ResolvedRun, ctx: _Context
) -> list[str]:
    reasons: list[str] = []
    params = decision["claim"].get("parameters", {})
    inputs = run.record["run"].get("inputs", [])
    tested_tensor = [
        subject
        for subject in decision["subjects"]
        if subject["role"] == "tested" and subject["type"] == "urn:aibom:rep:tensor-subset"
    ]
    candidate_tensor_inputs = [
        ref
        for ref in inputs
        if ref.get("role") == "candidate" and ref.get("type") == "urn:aibom:rep:tensor-subset"
    ]
    if not tested_tensor or not candidate_tensor_inputs:
        reasons.append("tensor_unavailable")
    candidate = params.get("candidate") or {}
    if not any(
        ref.get("role") == "candidate"
        and ref.get("type") == "rep:manifest"
        and _same_digest(ref.get("digest"), candidate.get("digest"))
        for ref in inputs
    ):
        reasons.append("run_binding_mismatch")
    candidate_tensor = params.get("candidateTensor")
    if candidate_tensor is not None and not any(
        _same_digest(ref.get("digest"), candidate_tensor.get("digest"))
        for ref in candidate_tensor_inputs
    ):
        reasons.append("run_binding_mismatch")
    coverage = run.record["run"].get("coverage")
    if coverage is None:
        reasons.append("coverage_insufficient")
    elif coverage.get("total") is None:
        reasons.append("coverage_unknown")
    elif coverage.get("total") <= 0 or coverage.get("examined") != coverage.get("total"):
        reasons.append("coverage_insufficient")
    return reasons


def _lineage_identity_procedure(
    decision: Mapping[str, Any],
    run: _ResolvedRun,
    ctx: _Context,
) -> tuple[str, list[str], dict[str, Any]]:
    claim = decision["claim"]
    params = claim["parameters"]
    declared = params["declared_relation"]
    _require(
        declared.get("scheme") == "urn:aibom:identity:1"
        and declared.get("term") == "canonical_tensor_equality"
        and "qualifier" not in declared
        and params["declared_depth"] == "any"
        and params["declared_origin"] == "explicit"
        and params["declared_completeness"] == "complete",
        "invalid",
        "identity_path_required",
    )
    value = decision["result"]["value"]
    _require(
        value["relation"] == "identity" and value["transformationClass"] == "identity",
        "invalid",
        "relation_inconsistent",
    )
    policy_params = decision["policy"]["parameters"]
    _require(
        _is_mapping(policy_params) and set(policy_params) == {"procedure"},
        "invalid",
        "policy_parameters_invalid",
    )
    _require(
        policy_params["procedure"] == "urn:aibom:procedure:exact-identity:1",
        "invalid",
        "policy_parameters_invalid",
    )
    statistic = run.value["statistic"]
    _require(statistic["unit"] == "canonical_tensor_match", "invalid", "statistic_unit_invalid")
    if run.record["run"]["status"] != "completed":
        status = run.record["run"]["status"]
        reason = (
            "out_of_scope"
            if status == "out_of_scope"
            else (run.record["run"].get("reasons") or ["probe_unavailable"])[0]
        )
        return "inconclusive", [reason], {}
    if not run.current:
        return (
            "inconclusive",
            [run.current_reasons[0] if run.current_reasons else "run_not_current"],
            {},
        )
    requirements = _lineage_decisive_requirements(decision, run, ctx)
    if statistic["value"] is None:
        return "inconclusive", ["no_usable_score"], {}
    _require(statistic["value"] in {"0", "1"}, "invalid", "identity_statistic_invalid")
    if requirements:
        return "inconclusive", requirements, {}
    return ("satisfied" if statistic["value"] == "1" else "contradicted"), [], {}


# -- Licence -----------------------------------------------------------------

LICENCE_PREDICATES = {
    "urn:aibom:claim:licence-permits-derivative:1": "licence_permits_derivative",
    "urn:aibom:claim:licence-consistent:1": "licence_consistent",
}
LICENCE_SOURCE_KINDS = {"hub-metadata", "licence-file", "spdx-document", "bom", "scan-report"}
LICENCE_BASES = {"declared", "concluded", "normalized"}


def _licence_subjects(record: Mapping[str, Any]) -> None:
    subjects = record["subjects"]
    _require(len(subjects) == 2, "invalid", "licence_subjects_invalid")
    roles = {subject["role"] for subject in subjects}
    _require(roles == {"base", "candidate"}, "invalid", "licence_subjects_invalid")
    for subject in subjects:
        _require(subject["type"] == "rep:manifest", "invalid", "licence_subjects_invalid")


def _licence_run_payload(run: Mapping[str, Any]) -> dict[str, Any]:
    value = run["result"]["value"]
    _reject_unknown(
        value,
        {"tool", "subjects", "inputs", "observations", "attemptedSources", "coverage", "notes"},
        reason="licence_run_value_invalid",
    )
    _required(
        value,
        ["tool", "subjects", "inputs", "observations", "coverage"],
        reason="licence_run_value_invalid",
    )
    if "attemptedSources" in value:
        attempted = value["attemptedSources"]
        _require(isinstance(attempted, list), "invalid", "licence_attempted_sources_invalid")
        for source in attempted:
            _licence_attempted_source(source)
    _require(value["subjects"] == run["subjects"], "invalid", "licence_subject_readback_mismatch")
    _require(
        value["inputs"] == run["run"].get("inputs"), "invalid", "licence_input_readback_mismatch"
    )
    _require(
        value["coverage"] == run["run"].get("coverage"),
        "invalid",
        "licence_coverage_readback_mismatch",
    )
    _require(value["coverage"]["unit"] == "sources", "invalid", "licence_coverage_unit_invalid")
    tool = value["tool"]
    _require(
        _is_mapping(tool) and set(tool) <= {"id", "name", "version", "digest", "uri", "mediaType"},
        "invalid",
        "tool_invalid",
    )
    _required(tool, ["id", "version", "digest"], reason="tool_invalid")
    _validate_digest_member(tool["digest"], where="tool")
    method = run["run"]["method"]
    if tool["id"] == method["id"]:
        _require(
            tool["version"] == method["version"] and _same_digest(tool["digest"], method["digest"]),
            "invalid",
            "tool_method_mismatch",
        )
    observations = value["observations"]
    _require(
        isinstance(observations, list) and bool(observations),
        "invalid",
        "licence_observations_invalid",
    )
    for observation in observations:
        _licence_observation(observation)
        source = observation["source"]
        matching = [
            ref
            for ref in run.get("evidence", [])
            if ref.get("role") == source["evidenceRole"]
            and ref.get("uri") == source["uri"]
            and ref.get("mediaType") == source["mediaType"]
            and _same_digest(ref.get("digest"), source["digest"])
        ]
        _require(bool(matching), "indeterminate", "licence_source_evidence_missing")
    return value


def _licence_attempted_source(source: Any) -> None:
    _require(
        _is_mapping(source)
        and set(source)
        <= {
            "kind",
            "uri",
            "location",
            "reason",
            "mediaType",
            "observedAt",
            "unverifiedDigest",
        },
        "invalid",
        "licence_attempted_sources_invalid",
    )
    _required(
        source,
        ["kind", "uri", "location", "reason"],
        reason="licence_attempted_sources_invalid",
    )
    _require(source["kind"] in LICENCE_SOURCE_KINDS, "invalid", "licence_attempted_sources_invalid")
    _require(_is_uri(source["uri"]), "invalid", "licence_attempted_sources_invalid")
    _require(
        isinstance(source["location"], str) and bool(source["location"]),
        "invalid",
        "licence_attempted_sources_invalid",
    )
    _require(
        isinstance(source["reason"], str) and bool(_TOKEN.fullmatch(source["reason"])),
        "invalid",
        "licence_attempted_sources_invalid",
    )
    if "mediaType" in source:
        _require(
            isinstance(source["mediaType"], str) and bool(source["mediaType"]),
            "invalid",
            "licence_attempted_sources_invalid",
        )
    if "observedAt" in source:
        _parse_time(source["observedAt"], field_name="observed_at")
    if "unverifiedDigest" in source:
        _validate_digest_member(source["unverifiedDigest"], where="licence_attempted_source")


def _licence_observation(observation: Any) -> None:
    _require(_is_mapping(observation), "invalid", "licence_observation_invalid")
    _reject_unknown(
        observation,
        {"subjectRole", "status", "expression", "basis", "rawExpression", "source", "coverage"},
        reason="licence_observation_invalid",
    )
    _required(
        observation,
        ["subjectRole", "status", "expression", "source"],
        reason="licence_observation_invalid",
    )
    _require(
        observation["subjectRole"] in {"base", "candidate"}
        and observation["status"] in {"observed", "not_found", "unparsed", "unreadable"},
        "invalid",
        "licence_observation_invalid",
    )
    source = observation["source"]
    _require(
        _is_mapping(source)
        and set(source)
        <= {"kind", "uri", "digest", "mediaType", "location", "evidenceRole", "observedAt"},
        "invalid",
        "licence_source_invalid",
    )
    _required(
        source,
        ["kind", "uri", "digest", "mediaType", "location", "evidenceRole"],
        reason="licence_source_invalid",
    )
    _require(source["kind"] in LICENCE_SOURCE_KINDS, "invalid", "licence_source_invalid")
    _validate_digest_member(source["digest"], where="licence_source")
    if observation["status"] == "observed":
        _require(
            isinstance(observation["expression"], str) and bool(observation["expression"]),
            "invalid",
            "licence_observation_invalid",
        )
        _require(
            observation.get("basis") in LICENCE_BASES,
            "invalid",
            "licence_observation_invalid",
        )
    else:
        _require(observation["expression"] is None, "invalid", "licence_observation_invalid")
    if observation.get("basis") == "normalized":
        _require(
            isinstance(observation.get("rawExpression"), str),
            "invalid",
            "licence_observation_invalid",
        )
    if "coverage" in observation:
        _validate_coverage(observation["coverage"], where="licence_observation_coverage")


def _licence_policy(decision: Mapping[str, Any]) -> dict[str, Any]:
    params = decision["policy"]["parameters"]
    _reject_unknown(
        params,
        {"permissive", "restrictive", "allowed", "denied", "compatiblePairs"},
        reason="policy_parameters_invalid",
    )
    _required(
        params,
        ["permissive", "restrictive", "allowed", "denied", "compatiblePairs"],
        reason="policy_parameters_invalid",
    )
    for name in ("permissive", "restrictive", "allowed", "denied"):
        _string_array(params[name], reason="policy_parameters_invalid")
    pairs = params["compatiblePairs"]
    _require(isinstance(pairs, list), "invalid", "policy_parameters_invalid")
    seen_pairs = set()
    for pair in pairs:
        _require(
            _is_mapping(pair)
            and set(pair) == {"base", "candidate"}
            and isinstance(pair["base"], str)
            and isinstance(pair["candidate"], str),
            "invalid",
            "policy_parameters_invalid",
        )
        key = (pair["base"], pair["candidate"])
        _require(key not in seen_pairs, "invalid", "policy_parameters_invalid")
        seen_pairs.add(key)
    _require(
        not (set(params["permissive"]) & set(params["restrictive"])),
        "invalid",
        "policy_parameters_invalid",
    )
    _require(
        not (set(params["allowed"]) & set(params["denied"])),
        "invalid",
        "policy_parameters_invalid",
    )
    return params


def _licence_claim(decision: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    predicate = decision["claim"]["predicate"]
    _require(predicate in LICENCE_PREDICATES, "unsupported", "claim_unsupported")
    name = LICENCE_PREDICATES[predicate]
    params = decision["claim"].get("parameters", {})
    _reject_unknown(
        params,
        {"baseRole", "candidateRole", "derivation", "acceptedBases", "acceptedSourceKinds"},
        reason="claim_parameters_invalid",
    )
    _required(
        params,
        ["baseRole", "candidateRole", "derivation", "acceptedBases", "acceptedSourceKinds"],
        reason="claim_parameters_invalid",
    )
    _require(
        params["baseRole"] == "base" and params["candidateRole"] == "candidate",
        "invalid",
        "claim_parameters_invalid",
    )
    derivation = params["derivation"]
    _require(
        _is_mapping(derivation)
        and set(derivation) <= {"required", "relation"}
        and isinstance(derivation.get("required"), bool),
        "invalid",
        "claim_parameters_invalid",
    )
    if derivation["required"]:
        _require(
            isinstance(derivation.get("relation"), str) and bool(derivation["relation"]),
            "invalid",
            "claim_parameters_invalid",
        )
    if name == "licence_permits_derivative":
        _require(derivation["required"] is True, "invalid", "claim_parameters_invalid")
    bases = _string_array(params["acceptedBases"], reason="claim_parameters_invalid", nonempty=True)
    _require(set(bases) <= LICENCE_BASES, "invalid", "claim_parameters_invalid")
    kinds = _string_array(
        params["acceptedSourceKinds"], reason="claim_parameters_invalid", nonempty=True
    )
    _require(set(kinds) <= LICENCE_SOURCE_KINDS, "invalid", "claim_parameters_invalid")
    if "asserter" in decision["claim"]:
        _require("source" in decision["claim"], "invalid", "claim_source_required")
    return name, params


def _licence_derivation(
    decision: Mapping[str, Any], claim_params: Mapping[str, Any], ctx: _Context
) -> tuple[str, str, list[dict[str, str]], list[str]]:
    required = claim_params["derivation"]["required"]
    value = decision["result"]["value"]
    derivation = value.get("derivation")
    _require(
        _is_mapping(derivation)
        and set(derivation) == {"status", "basis", "evidence"}
        and derivation.get("status") in {"not_required", "established", "not_established"}
        and derivation.get("basis") in {"lineage-decision", "derivation-attestation", "none"}
        and isinstance(derivation.get("evidence"), list),
        "invalid",
        "derivation_readback_invalid",
    )
    if not required:
        return "not_required", "none", [], []
    base = next(s for s in decision["subjects"] if s["role"] == "base")
    candidate = next(s for s in decision["subjects"] if s["role"] == "candidate")
    if _same_digest(base["digest"], candidate["digest"]):
        return "not_established", "none", [], ["derivation_not_distinct"]
    relation = claim_params["derivation"]["relation"]
    for ref in _evidence_by_role(decision, "lineage-decision"):
        resolved = _resolve_evidence_ref(ref, ctx)
        assert resolved is not None
        _require(resolved.record is not None, "invalid", "derivation_evidence_invalid")
        evidence_decision = resolved.record
        assert evidence_decision is not None
        _require(
            evidence_decision.get("kind") == "decision"
            and evidence_decision["result"]["type"] == DECISION_RESULT_TYPES["lineage"],
            "invalid",
            "derivation_evidence_invalid",
        )
        nested = _verify_impl(
            evidence_decision,
            ctx.record_set,
            ctx.artifact_store,
            ctx.registry,
            ctx.trust,
            {"type": candidate["type"], "digest": candidate["digest"]},
            ctx.clock,
            check_conflicts=False,
            check_lifecycle=True,
        )
        _require(nested.status == "accepted", "indeterminate", "derivation_unproven")
        _require(nested.outcome == "satisfied", "inconclusive", "derivation_unproven")
        subjects = evidence_decision["subjects"]
        has_candidate = any(
            s["role"] == "tested"
            and s["type"] == candidate["type"]
            and _same_digest(s["digest"], candidate["digest"])
            for s in subjects
        )
        has_base = any(
            s["role"] == "candidate"
            and s["type"] == base["type"]
            and _same_digest(s["digest"], base["digest"])
            for s in evidence_decision.get("run", {}).get("inputs", [])
        ) or any(
            s["role"] == "candidate"
            and s["type"] == base["type"]
            and _same_digest(s["digest"], base["digest"])
            for s in subjects
        )
        assessed_relation = evidence_decision["result"]["value"].get("relation")
        _require(
            has_candidate and has_base and assessed_relation == relation,
            "inconclusive",
            "derivation_mismatch",
        )
        return (
            "established",
            "lineage-decision",
            [dict(ref["digest"])],
            [],
        )
    for ref in _evidence_by_role(decision, "derivation-attestation"):
        resolved = _resolve_evidence_ref(ref, ctx)
        assert resolved is not None
        if _digest_text(ref["digest"]) not in ctx.trust.trusted_derivations:
            continue
        try:
            attestation = canonical.loads(resolved.data)
        except canonical.CanonicalError:
            continue
        if not _is_mapping(attestation):
            continue
        if (
            attestation.get("relation") == relation
            and _attestation_names(attestation.get("base"), base)
            and _attestation_names(attestation.get("candidate"), candidate)
        ):
            return (
                "established",
                "derivation-attestation",
                [dict(ref["digest"])],
                [],
            )
    return "not_established", "none", [], ["derivation_unproven"]


def _attestation_names(value: Any, subject: Mapping[str, Any]) -> bool:
    return (
        _is_mapping(value)
        and value.get("type") == subject["type"]
        and _same_digest(value.get("digest"), subject["digest"])
    )


def _licence_procedure(
    decision: Mapping[str, Any],
    runs: list[_ResolvedRun],
    ctx: _Context,
) -> tuple[str, list[str], dict[str, Any]]:
    _licence_subjects(decision)
    predicate, claim_params = _licence_claim(decision)
    policy_params = _licence_policy(decision)
    value = decision["result"]["value"]
    _reject_unknown(
        value,
        {"score", "violations", "effectiveLicences", "derivation", "notes"},
        reason="licence_decision_value_invalid",
    )
    _required(
        value,
        ["score", "violations", "derivation"],
        reason="licence_decision_value_invalid",
    )
    _require(isinstance(value["violations"], list), "invalid", "licence_decision_value_invalid")
    for run in runs:
        _require(
            run.record["result"]["type"] == RUN_RESULT_TYPES["licence"],
            "invalid",
            "run_type_mismatch",
        )
        _require(
            {_subject_key(s) for s in run.record["subjects"]}
            == {_subject_key(s) for s in decision["subjects"]},
            "invalid",
            "run_binding_mismatch",
        )
        _licence_run_payload(run.record)

    derivation_status, derivation_basis, derivation_evidence, derivation_reasons = (
        _licence_derivation(decision, claim_params, ctx)
    )
    expected_derivation = {
        "status": derivation_status,
        "basis": derivation_basis,
        "evidence": derivation_evidence,
    }
    _require(
        value["derivation"] == expected_derivation,
        "invalid",
        "derivation_readback_mismatch",
    )

    if any(run.record["run"]["status"] != "completed" for run in runs):
        reasons = ["run_not_completed"]
        if any(run.record["run"]["status"] == "out_of_scope" for run in runs):
            reasons.append("out_of_scope")
        _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
        _require(not value["violations"], "invalid", "violations_readback_mismatch")
        return "inconclusive", reasons, {}
    if derivation_reasons:
        _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
        return "inconclusive", derivation_reasons, {}

    expressions: dict[str, set[str]] = {"base": set(), "candidate": set()}
    for run in runs:
        coverage = run.record["run"].get("coverage")
        if (
            coverage is None
            or coverage.get("unit") != "sources"
            or coverage.get("total") is None
            or coverage.get("total") <= 0
            or coverage.get("examined") != coverage.get("total")
        ):
            _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
            return "inconclusive", ["coverage_incomplete"], {}
        for observation in run.value["observations"]:
            if observation["status"] != "observed":
                _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
                reason = (
                    "licence_expression_unparsed"
                    if observation["status"] == "unparsed"
                    else "licence_unobserved"
                )
                return "inconclusive", [reason], {}
            if observation.get("basis") not in claim_params["acceptedBases"]:
                _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
                return "inconclusive", ["licence_basis_not_accepted"], {}
            if observation["source"]["kind"] not in claim_params["acceptedSourceKinds"]:
                _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
                return "inconclusive", ["licence_source_kind_not_accepted"], {}
            expressions[observation["subjectRole"]].add(observation["expression"])
    if any(len(values) != 1 for values in expressions.values()):
        _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
        return "inconclusive", ["licence_source_disagreement"], {}
    base_expression = next(iter(expressions["base"]))
    candidate_expression = next(iter(expressions["candidate"]))
    expected_effective = {"base": base_expression, "candidate": candidate_expression}
    if "effectiveLicences" in value:
        _require(
            value["effectiveLicences"] == expected_effective,
            "invalid",
            "effective_licences_mismatch",
        )

    permissive = set(policy_params["permissive"])
    restrictive = set(policy_params["restrictive"])
    allowed = set(policy_params["allowed"])
    denied = set(policy_params["denied"])
    pairs = {(pair["base"], pair["candidate"]) for pair in policy_params["compatiblePairs"]}
    if predicate == "licence_permits_derivative":
        if not (allowed or denied or pairs or (permissive and restrictive)):
            _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
            return "inconclusive", ["policy_parameters_missing"], {}
    else:
        if base_expression != candidate_expression and not pairs:
            _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
            return "inconclusive", ["compatibility_policy_missing"], {}
    if (
        permissive
        and restrictive
        and base_expression != candidate_expression
        and (
            base_expression not in permissive | restrictive
            or candidate_expression not in permissive | restrictive
        )
    ):
        _require(value["score"] is None, "invalid", "score_outcome_inconsistent")
        return "inconclusive", ["licence_class_unclassified"], {}

    violations: list[dict[str, str]] = []
    if candidate_expression in denied:
        violations.append(
            {"rule": "candidate_denied", "base": base_expression, "candidate": candidate_expression}
        )
    if allowed and candidate_expression not in allowed:
        violations.append(
            {
                "rule": "candidate_not_allowed",
                "base": base_expression,
                "candidate": candidate_expression,
            }
        )
    if pairs and (base_expression, candidate_expression) not in pairs:
        violations.append(
            {
                "rule": "pair_not_compatible",
                "base": base_expression,
                "candidate": candidate_expression,
            }
        )
    if (
        permissive
        and restrictive
        and base_expression in restrictive
        and candidate_expression in permissive
    ):
        violations.append(
            {
                "rule": "restrictive_to_permissive",
                "base": base_expression,
                "candidate": candidate_expression,
            }
        )
    if (
        predicate == "licence_permits_derivative"
        and base_expression == candidate_expression
        and violations
        == [
            {
                "rule": "restrictive_to_permissive",
                "base": base_expression,
                "candidate": candidate_expression,
            }
        ]
    ):
        _fail("invalid", "licence_not_derivative")
    _require(
        value["violations"] == violations,
        "invalid",
        "violations_readback_mismatch",
    )
    score = value["score"]
    _require(
        _is_mapping(score)
        and set(score) == {"value", "unit"}
        and score["unit"] == "violations"
        and _is_uint(score["value"])
        and score["value"] == len(violations),
        "invalid",
        "score_outcome_inconsistent",
    )
    outcome = "satisfied" if not violations else "contradicted"
    if outcome == "contradicted":
        _require(
            set(_decision_reasons(decision)) == {item["rule"] for item in violations},
            "invalid",
            "decision_reasons_mismatch",
        )
    if "coverage" in decision["decision"]:
        if len(runs) == 1:
            expected_coverage = runs[0].record["run"].get("coverage")
        else:
            totals = [run.record["run"]["coverage"].get("total") for run in runs]
            if any(total is None for total in totals):
                _fail("invalid", "coverage_readback_mismatch")
            expected_coverage = {
                "examined": sum(run.record["run"]["coverage"]["examined"] for run in runs),
                "total": sum(totals),
                "unit": "sources",
            }
        _require(
            decision["decision"]["coverage"] == expected_coverage,
            "invalid",
            "coverage_readback_mismatch",
        )
    return outcome, [], {}


# -- CVE ---------------------------------------------------------------------

CVE_PREDICATES = {
    "urn:aibom:predicate:no-known-critical:1": ("critical", False),
    "urn:aibom:predicate:no-reachable-high-severity:1": ("high", True),
    "urn:aibom:predicate:no-vulnerabilities-at-or-above:1": (None, None),
}
SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def _cvss_severity(entry: Any) -> str | None:
    if not _is_mapping(entry):
        return None
    version = entry.get("version")
    score = entry.get("score")
    if version not in {"2.0", "3.0", "3.1", "4.0"}:
        return None
    if not isinstance(score, str) or not _DECIMAL.fullmatch(score):
        return None
    number = Decimal(score)
    if number < 0 or number > 10:
        return None
    if version == "2.0":
        if number <= 3.9:
            return "low"
        if number <= 6.9:
            return "medium"
        return "high"
    if number == 0:
        return "none"
    if number <= 3.9:
        return "low"
    if number <= 6.9:
        return "medium"
    if number <= 8.9:
        return "high"
    return "critical"


def _effective_severity(finding: Mapping[str, Any]) -> str:
    severities: list[str] = []
    scanner = finding.get("severity")
    if scanner in SEVERITY_RANK:
        severities.append(scanner)
    for entry in finding.get("cvss", []):
        derived = _cvss_severity(entry)
        if derived is not None:
            severities.append(derived)
    if not severities:
        return "unknown"
    return max(severities, key=lambda item: SEVERITY_RANK[item])


def _finding_key(finding: Mapping[str, Any]) -> tuple[Any, ...]:
    affected = finding.get("affected", [])
    first = affected[0] if affected else {}
    return (
        finding.get("id"),
        first.get("locator"),
        first.get("version"),
        finding.get("source"),
    )


def _cve_run_payload(run: Mapping[str, Any]) -> dict[str, Any]:
    value = run["result"]["value"]
    _reject_unknown(
        value,
        {"scanner", "findings", "score", "exclusions", "supplierStatements"},
        reason="cve_run_value_invalid",
    )
    _required(value, ["scanner", "findings", "score"], reason="cve_run_value_invalid")
    scanner = value["scanner"]
    _require(
        _is_mapping(scanner)
        and set(scanner) <= {"id", "version", "configurationDigest", "database"},
        "invalid",
        "scanner_invalid",
    )
    _required(scanner, ["id", "version"], reason="scanner_invalid")
    method = run["run"]["method"]
    _require(
        scanner["id"] == method["id"] and scanner["version"] == method["version"],
        "invalid",
        "scanner_method_mismatch",
    )
    if "configurationDigest" in scanner:
        _validate_digest_member(scanner["configurationDigest"], where="scanner_configuration")
    findings = value["findings"]
    _require(isinstance(findings, list), "invalid", "findings_invalid")
    for finding in findings:
        _cve_finding(finding)
    score = value["score"]
    _require(
        _is_mapping(score) and set(score) == {"value", "unit"} and score["unit"] == "findings",
        "invalid",
        "run_score_invalid",
    )
    if run["run"]["status"] == "completed":
        database = scanner.get("database")
        _require(
            _is_mapping(database)
            and set(database) <= {"id", "snapshot", "digest", "createdAt", "retrievedAt", "sources"}
            and isinstance(database.get("id"), str)
            and isinstance(database.get("snapshot"), str)
            and isinstance(database.get("retrievedAt"), str),
            "invalid",
            "scanner_database_invalid",
        )
        _validate_digest_member(database.get("digest"), where="scanner_database")
        _parse_time(database["retrievedAt"], field_name="database_retrieved_at")
        db_inputs = [
            ref
            for ref in run["run"].get("inputs", [])
            if ref.get("role") == "scanner_db"
            and _same_digest(ref.get("digest"), database["digest"])
        ]
        _require(bool(db_inputs), "invalid", "scanner_database_input_mismatch")
        _require(
            score["value"] is not None
            and _DECIMAL.fullmatch(score["value"]) is not None
            and Decimal(score["value"]) == len(findings),
            "invalid",
            "run_score_invalid",
        )
        _require("coverage" in run["run"], "invalid", "run_coverage_required")
        coverage = run["run"]["coverage"]
        if coverage["total"] is None or coverage["examined"] < coverage["total"]:
            _require(
                bool({"partial_coverage", "coverage_unknown"} & set(run["run"].get("reasons", []))),
                "invalid",
                "coverage_reason_missing",
            )
    else:
        _require(score["value"] is None, "invalid", "run_score_invalid")
    if "exclusions" in value:
        _require(isinstance(value["exclusions"], list), "invalid", "exclusions_invalid")
    if "supplierStatements" in value:
        _require(
            isinstance(value["supplierStatements"], list), "invalid", "supplier_statements_invalid"
        )
    return value


def _cve_finding(finding: Any) -> None:
    _require(_is_mapping(finding), "invalid", "finding_invalid")
    _reject_unknown(
        finding,
        {
            "id",
            "severity",
            "scannerSeverity",
            "cvss",
            "fix",
            "source",
            "affected",
            "reachability",
            "references",
        },
        reason="finding_invalid",
    )
    _required(
        finding,
        ["id", "severity", "fix", "source", "affected"],
        reason="finding_invalid",
    )
    _require(
        isinstance(finding["id"], str)
        and finding["severity"] in {"unknown", "none", "low", "medium", "high", "critical"}
        and isinstance(finding["source"], str),
        "invalid",
        "finding_invalid",
    )
    fix = finding["fix"]
    _require(
        _is_mapping(fix)
        and set(fix) <= {"state", "versions", "advisory"}
        and fix.get("state") in {"fixed", "not_fixed", "wont_fix", "unknown", "not_applicable"}
        and isinstance(fix.get("versions"), list),
        "invalid",
        "finding_fix_invalid",
    )
    affected = finding["affected"]
    _require(isinstance(affected, list) and bool(affected), "invalid", "finding_affected_invalid")
    for item in affected:
        _require(
            _is_mapping(item)
            and set(item) <= {"locator", "version", "digest"}
            and isinstance(item.get("locator"), str)
            and isinstance(item.get("version"), str),
            "invalid",
            "finding_affected_invalid",
        )
        if "digest" in item:
            _validate_digest_member(item["digest"], where="affected")
    if "cvss" in finding:
        _require(isinstance(finding["cvss"], list), "invalid", "finding_cvss_invalid")
    if "references" in finding:
        _require(isinstance(finding["references"], list), "invalid", "finding_references_invalid")
        for ref in finding["references"]:
            _validate_evidence_ref(ref, where="finding_reference")
    if "reachability" in finding:
        reachability = finding["reachability"]
        _require(
            _is_mapping(reachability)
            and set(reachability) <= {"state", "scannerReported", "reason", "method", "evidence"}
            and reachability.get("state")
            in {"reachable", "not_reachable", "unknown", "not_applicable"},
            "invalid",
            "reachability_invalid",
        )
        if reachability["state"] == "not_applicable":
            _require(
                isinstance(reachability.get("reason"), str) and bool(reachability["reason"]),
                "invalid",
                "reachability_invalid",
            )
        if reachability["state"] != "unknown":
            _validate_method(reachability.get("method"))
            _require(
                isinstance(reachability.get("evidence"), list) and bool(reachability["evidence"]),
                "invalid",
                "reachability_invalid",
            )
            for ref in reachability["evidence"]:
                _validate_evidence_ref(ref, where="reachability_evidence")


def _cve_claim(decision: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    predicate = decision["claim"]["predicate"]
    _require(predicate in CVE_PREDICATES, "unsupported", "claim_unsupported")
    params = decision["claim"].get("parameters", {})
    _reject_unknown(
        params,
        {"severityThreshold", "reachableOnly", "coverageUnit"},
        reason="claim_parameters_invalid",
    )
    _required(
        params,
        ["severityThreshold", "reachableOnly", "coverageUnit"],
        reason="claim_parameters_invalid",
    )
    _require(
        params["severityThreshold"] in {"low", "medium", "high", "critical"}
        and isinstance(params["reachableOnly"], bool)
        and isinstance(params["coverageUnit"], str)
        and bool(params["coverageUnit"]),
        "invalid",
        "claim_parameters_invalid",
    )
    fixed_threshold, fixed_reachable = CVE_PREDICATES[predicate]
    if fixed_threshold is not None:
        _require(
            params["severityThreshold"] == fixed_threshold
            and params["reachableOnly"] is fixed_reachable,
            "invalid",
            "claim_parameters_invalid",
        )
    return predicate, params


def _cve_policy(decision: Mapping[str, Any], claim_params: Mapping[str, Any]) -> dict[str, Any]:
    params = decision["policy"]["parameters"]
    _reject_unknown(
        params,
        {
            "severityThreshold",
            "reachableOnly",
            "coverageUnit",
            "allowedIds",
            "ignoredIds",
            "supplierVex",
            "maxDatabaseAgeSeconds",
        },
        reason="policy_parameters_invalid",
    )
    _required(
        params,
        [
            "severityThreshold",
            "reachableOnly",
            "coverageUnit",
            "allowedIds",
            "ignoredIds",
            "supplierVex",
            "maxDatabaseAgeSeconds",
        ],
        reason="policy_parameters_invalid",
    )
    for key in ("severityThreshold", "reachableOnly", "coverageUnit"):
        _require(
            params[key] == claim_params[key],
            "invalid",
            "policy_claim_mismatch",
        )
    _require(
        _is_mapping(params["supplierVex"]) and params["supplierVex"] == {"mode": "ignore"},
        "invalid",
        "policy_parameters_invalid",
    )
    _require(
        params["maxDatabaseAgeSeconds"] is None or _is_uint(params["maxDatabaseAgeSeconds"]),
        "invalid",
        "policy_parameters_invalid",
    )
    allowed = _cve_exceptions(params["allowedIds"], ignored=False)
    ignored = _cve_exceptions(params["ignoredIds"], ignored=True)
    _require(
        not ({item["id"] for item in allowed} & {item["id"] for item in ignored}),
        "invalid",
        "policy_parameters_invalid",
    )
    return params


def _cve_exceptions(value: Any, *, ignored: bool) -> list[dict[str, Any]]:
    _require(isinstance(value, list), "invalid", "policy_exception_invalid")
    result = []
    seen = set()
    for item in value:
        _require(
            _is_mapping(item)
            and set(item) <= {"id", "justification", "evidence"}
            and isinstance(item.get("id"), str)
            and isinstance(item.get("justification"), str)
            and bool(item["justification"]),
            "invalid",
            "policy_exception_invalid",
        )
        _require(item["id"] not in seen, "invalid", "policy_exception_invalid")
        seen.add(item["id"])
        if "evidence" in item:
            _require(isinstance(item["evidence"], list), "invalid", "policy_exception_invalid")
            for ref in item["evidence"]:
                _validate_evidence_ref(ref, where="policy_exception")
        if ignored:
            _require(
                bool(item.get("evidence")),
                "invalid",
                "policy_exception_evidence_required",
            )
        result.append(dict(item))
    return result


def _finding_bound(finding: Mapping[str, Any], run: Mapping[str, Any], ctx: _Context) -> bool:
    subjects = run["subjects"]
    inventory_inputs = [
        ref for ref in run["run"].get("inputs", []) if ref.get("role") == "inventory"
    ]
    inventory_entries: list[Mapping[str, Any]] = []
    for ref in inventory_inputs:
        data = _lookup_bytes(ctx.artifact_store, ref["digest"])
        if data is None:
            continue
        try:
            document = canonical.loads(data)
        except canonical.CanonicalError:
            continue
        inventory_entries.extend(_iter_inventory_entries(document))
    for affected in finding["affected"]:
        for subject in subjects:
            if (
                "digest" in affected
                and affected.get("locator") == subject.get("locator")
                and _same_digest(affected["digest"], subject["digest"])
            ):
                return True
        for entry in inventory_entries:
            if (
                affected.get("locator") == entry.get("locator")
                and affected.get("version") == entry.get("version")
                and (
                    "digest" not in affected
                    or _same_digest(affected.get("digest"), entry.get("digest"))
                )
            ):
                return True
    return False


def _iter_inventory_entries(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        if "locator" in value and "version" in value:
            yield value
        for child in value.values():
            yield from _iter_inventory_entries(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_inventory_entries(child)


def _reachability_effective(finding: Mapping[str, Any], ctx: _Context) -> tuple[str, str | None]:
    reachability = finding.get("reachability")
    if not reachability or reachability.get("state") == "unknown":
        return "unknown", "reachability_unknown"
    state = reachability["state"]
    method = reachability.get("method")
    evidence = reachability.get("evidence", [])
    if not method or not evidence:
        return "unknown", "reachability_evidence_missing"
    for ref in evidence:
        if _lookup_bytes(ctx.artifact_store, ref["digest"]) is None:
            return "unknown", "reachability_evidence_missing"
    return state, None


def _cve_procedure(
    decision: Mapping[str, Any],
    runs: list[_ResolvedRun],
    ctx: _Context,
) -> tuple[str, list[str], dict[str, Any]]:
    _require(len(runs) == 1, "invalid", "multiple_runs_unsupported")
    run = runs[0]
    _require(
        run.record["result"]["type"] == RUN_RESULT_TYPES["cve"],
        "invalid",
        "run_type_mismatch",
    )
    _require(
        {_subject_key(s) for s in run.record["subjects"]}
        == {_subject_key(s) for s in decision["subjects"]},
        "invalid",
        "run_binding_mismatch",
    )
    run_value = _cve_run_payload(run.record)
    predicate, claim_params = _cve_claim(decision)
    policy_params = _cve_policy(decision, claim_params)
    value = decision["result"]["value"]
    _reject_unknown(
        value,
        {
            "procedure",
            "score",
            "evaluatedFindings",
            "policyRelevantFindings",
            "indeterminateFindings",
            "exceptedFindings",
            "coverageComplete",
        },
        reason="cve_decision_value_invalid",
    )
    _required(
        value,
        [
            "procedure",
            "score",
            "evaluatedFindings",
            "policyRelevantFindings",
            "indeterminateFindings",
            "exceptedFindings",
            "coverageComplete",
        ],
        reason="cve_decision_value_invalid",
    )
    _require(
        value["procedure"] == "urn:aibom:procedure:cve-policy:1",
        "invalid",
        "procedure_invalid",
    )
    _require(
        _is_mapping(value["score"])
        and set(value["score"]) == {"value", "unit"}
        and value["score"]["unit"] == "policy_violations",
        "invalid",
        "decision_score_invalid",
    )
    if "coverage" in decision["decision"]:
        _require(
            decision["decision"]["coverage"] == run.record["run"].get("coverage"),
            "invalid",
            "coverage_readback_mismatch",
        )
    if decision["issuedAt"] < run.record["run"].get("endedAt", decision["issuedAt"]):
        _fail("invalid", "decision_before_run_end")

    run_status = run.record["run"]["status"]
    if run_status != "completed":
        expected = {
            "outcome": "inconclusive",
            "reasons": [
                "subject_out_of_scope" if run_status == "out_of_scope" else "run_cannot_analyse"
            ],
            "score": None,
            "evaluated": 0,
            "relevant": 0,
            "indeterminate": [],
            "excepted": [],
            "coverageComplete": False,
        }
        _check_cve_readback(decision, expected)
        return "inconclusive", expected["reasons"], {}

    coverage = run.record["run"]["coverage"]
    if coverage["unit"] != policy_params["coverageUnit"]:
        expected = _cve_inconclusive_readback("coverage_unknown", coverage_complete=False)
        expected["evaluated"] = len(run_value["findings"])
        _check_cve_readback(decision, expected)
        return "inconclusive", ["coverage_unknown"], {}
    database = run_value["scanner"]["database"]
    max_age = policy_params["maxDatabaseAgeSeconds"]
    if max_age is not None:
        retrieved = _parse_time(database["retrievedAt"], field_name="database_retrieved_at")
        issued = _parse_time(decision["issuedAt"], field_name="issued_at")
        if (issued - retrieved).total_seconds() > max_age or (
            retrieved - issued
        ).total_seconds() > ctx.trust.clock_skew_seconds:
            expected = _cve_inconclusive_readback("scanner_db_stale", coverage_complete=False)
            expected["evaluated"] = len(run_value["findings"])
            _check_cve_readback(decision, expected)
            return "inconclusive", ["scanner_db_stale"], {}

    # Evidence-backed exceptions are effective only when their evidence resolves.
    ineffective_ignored: list[dict[str, Any]] = []
    effective_ignored: list[dict[str, Any]] = []
    for exception in policy_params["ignoredIds"]:
        resolved = all(
            _lookup_bytes(ctx.artifact_store, ref["digest"]) is not None
            for ref in exception.get("evidence", [])
        )
        if resolved:
            effective_ignored.append(exception)
        else:
            ineffective_ignored.append(exception)
    ignored = {item["id"]: item for item in effective_ignored}
    allowed = {item["id"]: item for item in policy_params["allowedIds"]}

    deduplicated: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for finding in run_value["findings"]:
        deduplicated.setdefault(_finding_key(finding), finding)
    threshold = SEVERITY_RANK[claim_params["severityThreshold"]]
    reachable_only = claim_params["reachableOnly"]
    violations = 0
    relevant_count = 0
    indeterminate: list[dict[str, Any]] = []
    excepted: list[dict[str, Any]] = []
    for finding in deduplicated.values():
        finding_id = finding["id"]
        if finding_id in ignored:
            excepted.append(
                {
                    "id": finding_id,
                    **(
                        {"affected": finding["affected"][0]["locator"]}
                        if finding["affected"]
                        else {}
                    ),
                    "mode": "ignored",
                    "justification": ignored[finding_id]["justification"],
                }
            )
            continue
        if finding_id in allowed:
            excepted.append(
                {
                    "id": finding_id,
                    **(
                        {"affected": finding["affected"][0]["locator"]}
                        if finding["affected"]
                        else {}
                    ),
                    "mode": "allowed",
                    "justification": allowed[finding_id]["justification"],
                }
            )
            continue
        severity = _effective_severity(finding)
        if severity == "unknown":
            indeterminate.append(
                {
                    "id": finding_id,
                    **(
                        {"affected": finding["affected"][0]["locator"]}
                        if finding["affected"]
                        else {}
                    ),
                    "reason": "severity_unknown",
                }
            )
            continue
        if SEVERITY_RANK[severity] < threshold:
            continue
        relevant_count += 1
        if not _finding_bound(finding, run.record, ctx):
            indeterminate.append(
                {
                    "id": finding_id,
                    **(
                        {"affected": finding["affected"][0]["locator"]}
                        if finding["affected"]
                        else {}
                    ),
                    "reason": "finding_unbound",
                }
            )
            continue
        if not reachable_only:
            violations += 1
            continue
        state, reason = _reachability_effective(finding, ctx)
        if state == "reachable":
            violations += 1
        elif state in {"not_reachable", "not_applicable"}:
            continue
        else:
            indeterminate.append(
                {
                    "id": finding_id,
                    **(
                        {"affected": finding["affected"][0]["locator"]}
                        if finding["affected"]
                        else {}
                    ),
                    "reason": reason or "reachability_unknown",
                }
            )

    coverage_complete = (
        run_status == "completed"
        and coverage.get("total") is not None
        and coverage.get("examined") == coverage.get("total")
        and coverage.get("unit") == policy_params["coverageUnit"]
    )
    if violations:
        outcome = "contradicted"
        reasons = ["policy_violations_present"]
    elif ineffective_ignored:
        outcome = "inconclusive"
        reasons = ["policy_exception_evidence_missing"]
    elif indeterminate:
        outcome = "inconclusive"
        reasons = list(dict.fromkeys(item["reason"] for item in indeterminate))
    elif not coverage_complete:
        outcome = "inconclusive"
        reasons = [
            "coverage_incomplete"
            if coverage.get("total") is not None
            and coverage.get("examined") != coverage.get("total")
            else "coverage_unknown"
        ]
    else:
        outcome = "satisfied"
        reasons = ["no_policy_violations"]
        if any(item["mode"] == "allowed" for item in excepted):
            reasons.append("accepted_risk_present")
        if any(item["mode"] == "ignored" for item in excepted):
            reasons.append("ignored_by_policy")
    expected = {
        "outcome": outcome,
        "reasons": reasons,
        "score": str(violations),
        "evaluated": len(deduplicated),
        "relevant": relevant_count,
        "indeterminate": indeterminate,
        "excepted": excepted,
        "coverageComplete": coverage_complete,
    }
    _check_cve_readback(decision, expected)
    return outcome, reasons, {}


def _cve_inconclusive_readback(
    reason: str, *, coverage_complete: bool, score: str | None = "0"
) -> dict[str, Any]:
    return {
        "outcome": "inconclusive",
        "reasons": [reason],
        "score": score,
        "evaluated": 0,
        "relevant": 0,
        "indeterminate": [],
        "excepted": [],
        "coverageComplete": coverage_complete,
    }


def _check_cve_readback(decision: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    value = decision["result"]["value"]
    score = value["score"]
    if expected["score"] is None:
        _require(score["value"] is None, "invalid", "score_outcome_inconsistent")
    else:
        _require(
            score["value"] is not None and Decimal(score["value"]) == Decimal(expected["score"]),
            "invalid",
            "score_outcome_inconsistent",
        )
    _require(
        value["evaluatedFindings"] == expected["evaluated"],
        "invalid",
        "evaluated_findings_mismatch",
    )
    _require(
        value["policyRelevantFindings"] == expected["relevant"],
        "invalid",
        "policy_relevant_findings_mismatch",
    )
    _require(
        value["indeterminateFindings"] == expected["indeterminate"],
        "invalid",
        "indeterminate_findings_mismatch",
    )
    _require(
        value["exceptedFindings"] == expected["excepted"],
        "invalid",
        "excepted_findings_mismatch",
    )
    _require(
        value["coverageComplete"] is expected["coverageComplete"],
        "invalid",
        "coverage_complete_mismatch",
    )
    _require(
        decision["decision"]["outcome"] == expected["outcome"],
        "invalid",
        "outcome_mismatch",
    )
    if expected["outcome"] == "inconclusive":
        _require(
            all(reason in _decision_reasons(decision) for reason in expected["reasons"]),
            "invalid",
            "decision_reasons_missing",
        )


# -- MCP ---------------------------------------------------------------------

MCP_PREDICATES = {
    "urn:aibom:claim:mcp:no-unrestricted-tool:1": "no_unrestricted_tool",
    "urn:aibom:claim:mcp:no-high-severity-findings:1": "no_high_severity_findings",
    "urn:aibom:claim:mcp:only-allowed-tools:1": "only_allowed_tools",
}
MCP_SEVERITY = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def _mcp_subject(record: Mapping[str, Any]) -> dict[str, Any]:
    subjects = record["subjects"]
    _require(len(subjects) == 1, "invalid", "mcp_subject_invalid")
    subject = subjects[0]
    _require(
        subject["role"] == "tested"
        and subject["type"]
        in {
            "rep:mcp-package",
            "rep:mcp-package-manifest",
            "rep:mcp-endpoint-snapshot",
            "rep:mcp-endpoint-attempt",
        },
        "invalid",
        "mcp_subject_invalid",
    )
    if subject["type"] == "rep:mcp-package":
        _require("mediaType" in subject, "invalid", "mcp_subject_media_type_required")
    if subject["type"] in {"rep:mcp-endpoint-snapshot", "rep:mcp-endpoint-attempt"}:
        _require("locator" in subject, "invalid", "mcp_subject_locator_required")
    return subject


def _mcp_ruleset(run: Mapping[str, Any], ctx: _Context) -> dict[str, Any] | None:
    value = run["result"]["value"]
    ruleset_ref = value.get("ruleset")
    if ruleset_ref is None:
        # Section 4.6: a failed attempt that did not obtain ruleset bytes MUST
        # omit it; only a completed run requires the ruleset.
        _require(run["run"]["status"] != "completed", "invalid", "ruleset_required")
        return None
    _require(
        _is_mapping(ruleset_ref)
        and set(ruleset_ref) <= {"id", "version", "digest", "uri", "mediaType"}
        and ruleset_ref.get("mediaType") == "application/json",
        "invalid",
        "ruleset_ref_invalid",
    )
    _required(ruleset_ref, ["id", "version", "digest", "mediaType"], reason="ruleset_ref_invalid")
    _validate_digest_member(ruleset_ref["digest"], where="ruleset")
    inputs = [
        ref
        for ref in run["run"].get("inputs", [])
        if ref.get("role") == "ruleset"
        and ref.get("type") == "rep:mcp-ruleset"
        and ref.get("mediaType") == "application/json"
        and _same_digest(ref.get("digest"), ruleset_ref["digest"])
    ]
    _require(bool(inputs), "invalid", "ruleset_input_mismatch")
    data = _lookup_bytes(ctx.artifact_store, ruleset_ref["digest"])
    _require(data is not None, "indeterminate", "ruleset_unavailable")
    assert data is not None
    _verify_digest_bytes(data, ruleset_ref["digest"], "ruleset_digest_mismatch")
    try:
        ruleset = canonical.loads(data)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", "ruleset_invalid") from exc
    _require(
        _is_mapping(ruleset)
        and isinstance(ruleset.get("id"), str)
        and isinstance(ruleset.get("version"), str)
        and isinstance(ruleset.get("rules"), list),
        "invalid",
        "ruleset_invalid",
    )
    _require(
        ruleset["id"] == ruleset_ref["id"] and ruleset["version"] == ruleset_ref["version"],
        "invalid",
        "ruleset_metadata_mismatch",
    )
    rules: dict[str, Mapping[str, Any]] = {}
    for rule in ruleset["rules"]:
        _require(
            _is_mapping(rule)
            and isinstance(rule.get("id"), str)
            and rule.get("effect") in {"restrict", "observe"}
            and rule.get("severity") in MCP_SEVERITY,
            "invalid",
            "ruleset_invalid",
        )
        _require(rule["id"] not in rules, "invalid", "ruleset_invalid")
        rules[rule["id"]] = rule
    return {"document": ruleset, "rules": rules, "ref": ruleset_ref}


def _mcp_run_payload(run: Mapping[str, Any], ctx: _Context) -> dict[str, Any]:
    subject = _mcp_subject(run)
    value = run["result"]["value"]
    _reject_unknown(
        value,
        {
            "observationMode",
            "server",
            "tools",
            "findings",
            "ruleset",
            "enumeration",
            "inventoryDigest",
            "snapshot",
            "attempt",
            "score",
            "summary",
        },
        reason="mcp_run_value_invalid",
    )
    _required(
        value,
        ["observationMode", "server", "tools", "findings", "enumeration", "score", "summary"],
        reason="mcp_run_value_invalid",
    )
    _require(
        value["observationMode"] in {"static_package", "live_endpoint"},
        "invalid",
        "observation_mode_invalid",
    )
    _require(
        ("snapshot" in value) + ("attempt" in value) <= 1,
        "invalid",
        "attempt_snapshot_exclusive",
    )
    server = value["server"]
    _require(
        _is_mapping(server)
        and set(server) <= {"uri", "protocolVersion", "implementation", "transport", "capabilities"}
        and _is_uri(server.get("uri"))
        and isinstance(server.get("transport"), str),
        "invalid",
        "server_invalid",
    )
    _required(server, ["uri", "protocolVersion", "transport"], reason="server_invalid")
    tools = value["tools"]
    findings = value["findings"]
    _require(
        isinstance(tools, list) and isinstance(findings, list), "invalid", "mcp_inventory_invalid"
    )
    tool_names = [tool.get("name") for tool in tools if _is_mapping(tool)]
    _require(
        tool_names == sorted(tool_names) and len(set(tool_names)) == len(tool_names),
        "invalid",
        "tools_unsorted",
    )
    assessed: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        _require(
            _is_mapping(tool)
            and set(tool) <= {"name", "descriptorDigest", "assessment", "notAssessedReason"}
            and isinstance(tool.get("name"), str)
            and tool.get("assessment") in {"assessed", "not_assessed"},
            "invalid",
            "tool_invalid",
        )
        if tool["assessment"] == "assessed":
            _validate_digest_member(tool.get("descriptorDigest"), where="descriptor")
            assessed[tool["name"]] = tool
        else:
            _require(
                isinstance(tool.get("notAssessedReason"), str) and bool(tool["notAssessedReason"]),
                "invalid",
                "tool_not_assessed_reason_required",
            )
            _require("descriptorDigest" not in tool, "invalid", "tool_descriptor_forbidden")
    finding_keys = []
    for finding in findings:
        _require(
            _is_mapping(finding)
            and set(finding) <= {"tool", "rule", "severity", "effect", "message"},
            "invalid",
            "finding_invalid",
        )
        _required(finding, ["tool", "rule", "severity", "effect"], reason="finding_invalid")
        _require(
            finding["severity"] in MCP_SEVERITY and finding["effect"] in {"restrict", "observe"},
            "invalid",
            "finding_invalid",
        )
        _require(finding["tool"] in assessed, "invalid", "finding_tool_invalid")
        finding_keys.append((finding["tool"], finding["rule"]))
    _require(
        finding_keys == sorted(finding_keys) and len(set(finding_keys)) == len(finding_keys),
        "invalid",
        "findings_unsorted",
    )
    ruleset = _mcp_ruleset(run, ctx)
    if ruleset is not None:
        for finding in findings:
            rule = ruleset["rules"].get(finding["rule"])
            _require(rule is not None, "invalid", "finding_rule_unknown")
            _require(
                finding["severity"] == rule["severity"] and finding["effect"] == rule["effect"],
                "invalid",
                "finding_rule_mismatch",
            )
    summary = value["summary"]
    _require(
        _is_mapping(summary)
        and set(summary)
        == {
            "toolsEnumerated",
            "toolsAssessed",
            "unrestrictedTools",
            "findingsTotal",
            "findingsBySeverity",
        },
        "invalid",
        "summary_invalid",
    )
    expected_summary = {
        "toolsEnumerated": len(tools),
        "toolsAssessed": len(assessed),
        "unrestrictedTools": sum(
            1
            for tool in assessed.values()
            if not any(
                finding["tool"] == tool["name"] and finding["effect"] == "restrict"
                for finding in findings
            )
        ),
        "findingsTotal": len(findings),
        "findingsBySeverity": {
            severity: sum(1 for finding in findings if finding["severity"] == severity)
            for severity in ("info", "low", "medium", "high", "critical")
        },
    }
    _require(summary == expected_summary, "invalid", "summary_mismatch")
    enumeration = value["enumeration"]
    _require(
        _is_mapping(enumeration)
        and set(enumeration) <= {"complete", "reason"}
        and isinstance(enumeration.get("complete"), bool),
        "invalid",
        "enumeration_invalid",
    )
    if not enumeration["complete"]:
        _require(
            isinstance(enumeration.get("reason"), str) and bool(enumeration["reason"]),
            "invalid",
            "enumeration_reason_required",
        )
    score = value["score"]
    _require(
        _is_mapping(score) and set(score) == {"value", "unit"} and score["unit"] == "findings",
        "invalid",
        "run_score_invalid",
    )
    status = run["run"]["status"]
    if status == "completed":
        _require(
            score["value"] is not None and Decimal(score["value"]) == len(findings),
            "invalid",
            "run_score_invalid",
        )
        _require("attempt" not in value, "invalid", "attempt_invalid")
        _require("inventoryDigest" in value, "invalid", "inventory_digest_required")
        _validate_digest_member(value["inventoryDigest"], where="inventory")
        expected_coverage = {
            "examined": len(assessed),
            "total": len(tools) if enumeration["complete"] else None,
            "unit": "tools",
        }
        _require(
            run["run"].get("coverage") == expected_coverage,
            "invalid",
            "run_coverage_mismatch",
        )
        _mcp_inventory_evidence(run, value, tools, assessed, ctx)
    else:
        _require(not tools and not findings, "invalid", "noncompleted_run_has_observations")
        _require(
            all(
                summary[key] == 0
                for key in (
                    "toolsEnumerated",
                    "toolsAssessed",
                    "unrestrictedTools",
                    "findingsTotal",
                )
            )
            and all(count == 0 for count in summary["findingsBySeverity"].values()),
            "invalid",
            "noncompleted_summary_invalid",
        )
        _require(score["value"] is None, "invalid", "run_score_invalid")
        _require(
            "inventoryDigest" not in value and "snapshot" not in value,
            "invalid",
            "noncompleted_inventory_forbidden",
        )
        if "attempt" in value:
            attempt = value["attempt"]
            _require(
                _is_mapping(attempt)
                and set(attempt)
                == {"endpoint", "transport", "attemptedAt", "method", "failureReason"},
                "invalid",
                "attempt_invalid",
            )
            _require(
                _is_uri(attempt["endpoint"])
                and isinstance(attempt["transport"], str)
                and bool(_TOKEN.fullmatch(attempt["transport"]))
                and isinstance(attempt["method"], str)
                and bool(_TOKEN.fullmatch(attempt["method"]))
                and isinstance(attempt["failureReason"], str)
                and bool(_TOKEN.fullmatch(attempt["failureReason"])),
                "invalid",
                "attempt_invalid",
            )
            _parse_time(attempt["attemptedAt"], field_name="attempted_at")
            _require(
                attempt["endpoint"] == server["uri"] == subject.get("locator")
                and attempt["transport"] == server["transport"]
                and attempt["failureReason"] == run["run"].get("reasons", [None])[0],
                "invalid",
                "attempt_binding_mismatch",
            )
        _require(enumeration["complete"] is False, "invalid", "noncompleted_enumeration_invalid")
        _require(
            run["run"].get("coverage") == {"examined": 0, "total": None, "unit": "tools"},
            "invalid",
            "noncompleted_coverage_invalid",
        )
    if value["observationMode"] == "static_package":
        _require(
            subject["type"] in {"rep:mcp-package", "rep:mcp-package-manifest"}
            and server["transport"] == "package",
            "invalid",
            "observation_subject_mismatch",
        )
        package_inputs = [
            ref
            for ref in run["run"].get("inputs", [])
            if ref.get("role") == "package"
            and ref.get("type") == subject["type"]
            and _same_digest(ref.get("digest"), subject["digest"])
        ]
        _require(bool(package_inputs), "invalid", "package_input_missing")
        _require(
            "snapshot" not in value and "attempt" not in value,
            "invalid",
            "static_snapshot_forbidden",
        )
    else:
        expected_type = (
            {"rep:mcp-endpoint-snapshot"} if status == "completed" else {"rep:mcp-endpoint-attempt"}
        )
        _require(
            subject["type"] in expected_type,
            "invalid",
            "observation_subject_mismatch",
        )
        _require(
            not any(ref.get("role") == "package" for ref in run["run"].get("inputs", [])),
            "invalid",
            "live_package_input_forbidden",
        )
        if status != "completed":
            _require("attempt" in value, "invalid", "attempt_required")
            _require("snapshot" not in value, "invalid", "noncompleted_inventory_forbidden")
            return {
                "value": value,
                "ruleset": ruleset,
                "tools": tools,
                "findings": findings,
                "summary": summary,
            }
        snapshot = value.get("snapshot")
        _require(
            _is_mapping(snapshot)
            and set(snapshot)
            == {"endpoint", "transport", "observedAt", "inventoryDigest", "transcriptDigest"},
            "invalid",
            "snapshot_invalid",
        )
        _require(
            snapshot["endpoint"] == server["uri"] == subject.get("locator")
            and snapshot["transport"] == server["transport"]
            and _same_digest(snapshot["inventoryDigest"], value.get("inventoryDigest"))
            if status == "completed"
            else True,
            "invalid",
            "snapshot_binding_mismatch",
        )
        if status == "completed":
            _validate_digest_member(snapshot["transcriptDigest"], where="transcript")
            computed_snapshot = canonical.content_digest(snapshot)
            _require(
                _same_digest(computed_snapshot, subject["digest"]),
                "invalid",
                "snapshot_subject_mismatch",
            )
            transcripts = [
                ref
                for ref in run.get("evidence", [])
                if ref.get("role") == "transcript"
                and _same_digest(ref.get("digest"), snapshot["transcriptDigest"])
            ]
            _require(bool(transcripts), "indeterminate", "transcript_unavailable")
    return {
        "value": value,
        "ruleset": ruleset,
        "tools": tools,
        "findings": findings,
        "summary": summary,
    }


def _mcp_inventory_evidence(
    run: Mapping[str, Any],
    value: Mapping[str, Any],
    tools: list[Mapping[str, Any]],
    assessed: Mapping[str, Mapping[str, Any]],
    ctx: _Context,
) -> None:
    refs = [
        ref
        for ref in run.get("evidence", [])
        if ref.get("role") == "inventory"
        and ref.get("mediaType") == "application/json"
        and _same_digest(ref.get("digest"), value["inventoryDigest"])
    ]
    _require(bool(refs), "indeterminate", "inventory_evidence_missing")
    data = _lookup_bytes(ctx.artifact_store, value["inventoryDigest"])
    _require(data is not None, "indeterminate", "inventory_evidence_missing")
    assert data is not None
    _verify_digest_bytes(data, value["inventoryDigest"], "inventory_digest_mismatch")
    try:
        inventory = canonical.loads(data)
    except canonical.CanonicalError as exc:
        raise _Failure("invalid", "inventory_invalid") from exc
    _require(
        _is_mapping(inventory) and set(inventory) == {"server", "descriptors"},
        "invalid",
        "inventory_invalid",
    )
    _require(inventory["server"] == value["server"], "invalid", "inventory_server_mismatch")
    descriptors = inventory["descriptors"]
    _require(
        isinstance(descriptors, list) and len(descriptors) == len(tools),
        "invalid",
        "inventory_descriptors_mismatch",
    )
    for tool, descriptor in zip(tools, descriptors, strict=True):
        if tool["assessment"] == "assessed":
            _require(_is_mapping(descriptor), "invalid", "descriptor_invalid")
            _require(descriptor.get("name") == tool["name"], "invalid", "descriptor_name_mismatch")
            digest = canonical.content_digest(descriptor)
            _require(
                _same_digest(digest, tool["descriptorDigest"]),
                "invalid",
                "descriptor_digest_mismatch",
            )
        elif descriptor is not None:
            _require(_is_mapping(descriptor), "invalid", "descriptor_invalid")
            if "descriptorDigest" in tool:
                _require(
                    _same_digest(canonical.content_digest(descriptor), tool["descriptorDigest"]),
                    "invalid",
                    "descriptor_digest_mismatch",
                )


def _mcp_policy(
    decision: Mapping[str, Any], predicate: str, ruleset: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    params = decision["policy"]["parameters"]
    _reject_unknown(
        params,
        {
            "ruleset",
            "failOn",
            "allowedTools",
            "allowedRules",
            "minAssessedCoverage",
            "maxObservationAgeSeconds",
            "requireCurrentRun",
            "allowPartialInventory",
            "requireNonEmptyInventory",
            "requireExternalReport",
            "allowedProtocolVersions",
        },
        reason="policy_parameters_invalid",
    )
    _required(params, ["ruleset"], reason="policy_parameters_invalid")
    ruleset_param = params["ruleset"]
    _require(
        _is_mapping(ruleset_param)
        and set(ruleset_param) == {"id", "version", "digest"}
        and _is_uri(ruleset_param.get("id"))
        and isinstance(ruleset_param.get("version"), str)
        and bool(ruleset_param["version"]),
        "invalid",
        "policy_parameters_invalid",
    )
    _validate_digest_member(ruleset_param.get("digest"), where="policy_ruleset")
    if predicate == "no_high_severity_findings":
        _require(params.get("failOn") in MCP_SEVERITY, "invalid", "policy_parameters_invalid")
        claim_severity = decision["claim"].get("parameters", {}).get("severity", "high")
        _require(
            params["failOn"] == claim_severity,
            "invalid",
            "policy_claim_mismatch",
        )
    else:
        _require("failOn" not in params, "invalid", "policy_parameters_invalid")
    if predicate == "only_allowed_tools":
        _require("allowedRules" not in params, "invalid", "policy_parameters_invalid")
        _require("allowedTools" in params, "invalid", "policy_parameters_invalid")
    allowed_tools = _string_array(
        params.get("allowedTools", []), reason="policy_parameters_invalid"
    )
    allowed_rules = _string_array(
        params.get("allowedRules", []), reason="policy_parameters_invalid"
    )
    _require(
        len(set(allowed_tools)) == len(allowed_tools)
        and len(set(allowed_rules)) == len(allowed_rules),
        "invalid",
        "policy_parameters_invalid",
    )
    min_coverage = _decimal(
        params.get("minAssessedCoverage", "1"), field_name="minAssessedCoverage"
    )
    _require(0 < min_coverage <= 1, "invalid", "policy_parameters_invalid")
    if "maxObservationAgeSeconds" in params:
        _require(
            _is_uint(params["maxObservationAgeSeconds"]),
            "invalid",
            "policy_parameters_invalid",
        )
    for name in (
        "requireCurrentRun",
        "allowPartialInventory",
        "requireNonEmptyInventory",
        "requireExternalReport",
    ):
        if name in params:
            _require(isinstance(params[name], bool), "invalid", "policy_parameters_invalid")
    if "allowedProtocolVersions" in params:
        _string_array(params["allowedProtocolVersions"], reason="policy_parameters_invalid")
    return params


def _mcp_not_assessed(payload: Mapping[str, Any]) -> list[str]:
    return sorted(tool["name"] for tool in payload["tools"] if tool["assessment"] == "not_assessed")


def _mcp_procedure(
    decision: Mapping[str, Any],
    runs: list[_ResolvedRun],
    ctx: _Context,
) -> tuple[str, list[str], dict[str, Any]]:
    _require(len(runs) == 1, "invalid", "multiple_runs_unsupported")
    run = runs[0]
    _require(
        run.record["result"]["type"] == RUN_RESULT_TYPES["mcp"],
        "invalid",
        "run_type_mismatch",
    )
    _require(
        _subject_key(run.record["subjects"][0]) == _subject_key(decision["subjects"][0]),
        "invalid",
        "run_binding_mismatch",
    )
    if decision.get("contract") and run.record.get("contract"):
        _require(
            _contract_key(decision["contract"]) == _contract_key(run.record["contract"]),
            "invalid",
            "run_contract_mismatch",
        )
    payload = _mcp_run_payload(run.record, ctx)
    value = decision["result"]["value"]
    predicate_uri = decision["claim"]["predicate"]
    _require(predicate_uri in MCP_PREDICATES, "unsupported", "claim_unsupported")
    predicate = MCP_PREDICATES[predicate_uri]
    claim_params = decision["claim"].get("parameters", {})
    if predicate == "no_high_severity_findings":
        _reject_unknown(claim_params, {"severity"}, reason="claim_parameters_invalid")
        _require(
            claim_params.get("severity", "high") in MCP_SEVERITY,
            "invalid",
            "claim_parameters_invalid",
        )
    else:
        _require(claim_params in ({}, None), "invalid", "claim_parameters_invalid")
    params = _mcp_policy(decision, predicate)
    _reject_unknown(
        value,
        {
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
        },
        reason="mcp_decision_value_invalid",
    )
    _required(
        value,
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
        reason="mcp_decision_value_invalid",
    )
    _require(value["predicate"] == predicate, "invalid", "predicate_readback_mismatch")
    _require(
        _same_digest(value["rulesetDigest"], params["ruleset"]["digest"]),
        "invalid",
        "ruleset_digest_readback_mismatch",
    )
    _require(
        value["coverage"] == run.record["run"].get("coverage")
        and decision["decision"].get("coverage") == run.record["run"].get("coverage"),
        "invalid",
        "coverage_readback_mismatch",
    )
    expected_score_unit = {
        "no_unrestricted_tool": "unrestricted_tools",
        "no_high_severity_findings": "findings_at_or_above",
        "only_allowed_tools": "disallowed_tools",
    }[predicate]
    _require(
        _is_mapping(value["score"])
        and set(value["score"]) == {"value", "unit"}
        and value["score"]["unit"] == expected_score_unit,
        "invalid",
        "decision_score_invalid",
    )
    _require(
        value["notAssessedTools"]
        == sorted(
            tool["name"] for tool in payload["tools"] if tool["assessment"] == "not_assessed"
        ),
        "invalid",
        "not_assessed_tools_mismatch",
    )
    if decision["issuedAt"] < run.record["run"].get("endedAt", decision["issuedAt"]):
        _fail("invalid", "decision_before_run_end")

    status = run.record["run"]["status"]
    if status != "completed":
        reasons = (
            ["run_not_completed"] if status == "cannot_analyse" else ["not_assessed"]
        ) + list(dict.fromkeys(run.record["run"].get("reasons", [])))
        expected = _mcp_inconclusive_readback(
            value,
            reasons,
            score_unit=expected_score_unit,
            not_assessed_tools=_mcp_not_assessed(payload),
        )
        _check_mcp_readback(decision, expected)
        return "inconclusive", reasons, {}
    if (
        payload["value"]["ruleset"]["id"] != params["ruleset"]["id"]
        or payload["value"]["ruleset"]["version"] != params["ruleset"]["version"]
        or not _same_digest(payload["value"]["ruleset"]["digest"], params["ruleset"]["digest"])
    ):
        expected = _mcp_inconclusive_readback(
            value,
            ["ruleset_mismatch"],
            score_unit=expected_score_unit,
            not_assessed_tools=_mcp_not_assessed(payload),
        )
        _check_mcp_readback(decision, expected)
        return "inconclusive", ["ruleset_mismatch"], {}

    run_current_reasons = _current_reasons(run.record, ctx)
    run_current = not run_current_reasons
    if run.record["lifecycle"]["state"] == "withdrawn":
        expected = _mcp_inconclusive_readback(
            value,
            ["run_withdrawn"],
            score_unit=expected_score_unit,
            not_assessed_tools=_mcp_not_assessed(payload),
        )
        _check_mcp_readback(decision, expected)
        return "inconclusive", ["run_withdrawn"], {}
    mode = payload["value"]["observationMode"]
    if mode == "live_endpoint":
        if "maxObservationAgeSeconds" not in params:
            expected = _mcp_inconclusive_readback(
                value,
                ["freshness_requirement_missing"],
                score_unit=expected_score_unit,
                not_assessed_tools=_mcp_not_assessed(payload),
            )
            _check_mcp_readback(decision, expected)
            return "inconclusive", ["freshness_requirement_missing"], {}
        if not run_current:
            expected = _mcp_inconclusive_readback(
                value,
                ["stale_observation"],
                score_unit=expected_score_unit,
                not_assessed_tools=_mcp_not_assessed(payload),
            )
            _check_mcp_readback(decision, expected)
            return "inconclusive", ["stale_observation"], {}
    elif params.get("requireCurrentRun", True) and not run_current:
        expected = _mcp_inconclusive_readback(
            value,
            ["stale_observation"],
            score_unit=expected_score_unit,
            not_assessed_tools=_mcp_not_assessed(payload),
        )
        _check_mcp_readback(decision, expected)
        return "inconclusive", ["stale_observation"], {}
    if "maxObservationAgeSeconds" in params:
        ended = _parse_time(run.record["run"]["endedAt"], field_name="ended_at")
        issued = _parse_time(decision["issuedAt"], field_name="issued_at")
        if (issued - ended).total_seconds() > params["maxObservationAgeSeconds"]:
            expected = _mcp_inconclusive_readback(
                value,
                ["stale_observation"],
                score_unit=expected_score_unit,
                not_assessed_tools=_mcp_not_assessed(payload),
            )
            _check_mcp_readback(decision, expected)
            return "inconclusive", ["stale_observation"], {}
    protocol_versions = params.get("allowedProtocolVersions")
    if protocol_versions is not None and (
        payload["value"]["server"].get("protocolVersion") not in protocol_versions
    ):
        expected = _mcp_inconclusive_readback(
            value,
            ["protocol_version_not_allowed"],
            score_unit=expected_score_unit,
            not_assessed_tools=_mcp_not_assessed(payload),
        )
        _check_mcp_readback(decision, expected)
        return "inconclusive", ["protocol_version_not_allowed"], {}
    allowed_rules = set(params.get("allowedRules", []))
    unknown_allowed_rules = allowed_rules - set(payload["ruleset"]["rules"])
    if unknown_allowed_rules:
        expected = _mcp_inconclusive_readback(
            value,
            ["allowed_rule_unknown"],
            score_unit=expected_score_unit,
            not_assessed_tools=_mcp_not_assessed(payload),
        )
        _check_mcp_readback(decision, expected)
        return "inconclusive", ["allowed_rule_unknown"], {}

    allowed_tools = set(params.get("allowedTools", []))
    tools = payload["tools"]
    findings = payload["findings"]
    assessed = [tool for tool in tools if tool["assessment"] == "assessed"]
    not_assessed = sorted(tool["name"] for tool in tools if tool["assessment"] == "not_assessed")
    exempt_tools = sum(1 for tool in tools if tool["name"] in allowed_tools)
    suppressed = 0
    violating_tools: list[str] = []
    violating_findings: list[Mapping[str, Any]] = []
    evaluated_tools = 0
    reasons: list[str] = []
    if predicate == "no_unrestricted_tool":
        candidates = [tool for tool in assessed if tool["name"] not in allowed_tools]
        evaluated_tools = len(candidates)
        for tool in candidates:
            restricted = any(
                finding["tool"] == tool["name"]
                and finding["effect"] == "restrict"
                and finding["rule"] not in allowed_rules
                for finding in findings
            )
            if not restricted:
                violating_tools.append(tool["name"])
        suppressed = sum(
            1
            for finding in findings
            if finding["tool"] in allowed_tools or finding["rule"] in allowed_rules
        )
        if violating_tools:
            outcome = "contradicted"
            reasons = ["unrestricted_tool_present"]
        else:
            outcome = ""
    elif predicate == "no_high_severity_findings":
        fail_on = MCP_SEVERITY[params["failOn"]]
        evaluated_tools = sum(1 for tool in assessed if tool["name"] not in allowed_tools)
        for finding in findings:
            if (
                MCP_SEVERITY[finding["severity"]] >= fail_on
                and finding["tool"] not in allowed_tools
                and finding["rule"] not in allowed_rules
            ):
                violating_findings.append(finding)
        violating_tools = sorted({finding["tool"] for finding in violating_findings})
        suppressed = sum(
            1
            for finding in findings
            if finding["tool"] in allowed_tools or finding["rule"] in allowed_rules
        )
        if violating_findings:
            outcome = "contradicted"
            reasons = ["finding_at_or_above_fail_on"]
        else:
            outcome = ""
    else:
        violating_tools = sorted(
            tool["name"] for tool in tools if tool["name"] not in allowed_tools
        )
        evaluated_tools = len(tools)
        exempt_tools = 0
        suppressed = 0
        if violating_tools:
            outcome = "contradicted"
            reasons = ["tool_not_allowed"]
        else:
            outcome = ""

    if outcome == "contradicted":
        score_value = str(
            len(violating_tools)
            if predicate != "no_high_severity_findings"
            else len(violating_findings)
        )
    else:
        score_value = "0"
        if (
            not payload["value"]["enumeration"]["complete"]
            and not params.get("allowPartialInventory", False)
            or not payload["value"]["enumeration"]["complete"]
            and not tools
        ):
            outcome = "inconclusive"
            reasons = ["inventory_incomplete"]
        else:
            coverage = run.record["run"]["coverage"]
            total = coverage.get("total")
            if (
                total is not None
                and total > 0
                and Decimal(coverage["examined"])
                < _decimal(
                    params.get("minAssessedCoverage", "1"),
                    field_name="minAssessedCoverage",
                )
                * Decimal(total)
            ):
                outcome = "inconclusive"
                reasons = ["coverage_insufficient"]
            if not outcome:
                if not tools and payload["value"]["enumeration"]["complete"]:
                    if params.get("requireNonEmptyInventory", False):
                        outcome = "inconclusive"
                    else:
                        outcome = "satisfied"
                    reasons = ["empty_tool_inventory"]
                elif evaluated_tools == 0 and tools:
                    outcome = "satisfied"
                    reasons = ["no_tools_in_scope"]
                else:
                    outcome = "satisfied"
                    reasons = [
                        {
                            "no_unrestricted_tool": "all_tools_restricted",
                            "no_high_severity_findings": "no_findings_at_or_above_fail_on",
                            "only_allowed_tools": "all_tools_allowed",
                        }[predicate]
                    ]
    expected = {
        "outcome": outcome,
        "reasons": reasons,
        "predicate": predicate,
        "rulesetDigest": params["ruleset"]["digest"],
        "evaluatedTools": evaluated_tools
        if outcome != "inconclusive" or reasons != ["inventory_incomplete"]
        else evaluated_tools,
        "exemptTools": 0
        if outcome == "inconclusive" and reasons in (["run_not_completed"], ["not_assessed"])
        else exempt_tools,
        "notAssessedTools": not_assessed,
        "violatingTools": sorted(violating_tools),
        "violatingFindings": violating_findings,
        "suppressedFindings": suppressed,
        "coverage": run.record["run"].get("coverage"),
        "score": {"value": score_value, "unit": expected_score_unit},
    }
    _check_mcp_readback(decision, expected)
    return outcome, reasons, {}


def _mcp_inconclusive_readback(
    value: Mapping[str, Any],
    reasons: list[str],
    *,
    score_unit: str,
    not_assessed_tools: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "outcome": "inconclusive",
        "reasons": reasons,
        "predicate": value.get("predicate"),
        "rulesetDigest": value.get("rulesetDigest"),
        "evaluatedTools": 0,
        "exemptTools": 0,
        "notAssessedTools": list(not_assessed_tools),
        "violatingTools": [],
        "violatingFindings": [],
        "suppressedFindings": 0,
        "coverage": value.get("coverage"),
        "score": {"value": None, "unit": score_unit},
    }


def _check_mcp_readback(decision: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    value = decision["result"]["value"]
    for key in (
        "predicate",
        "rulesetDigest",
        "evaluatedTools",
        "exemptTools",
        "notAssessedTools",
        "violatingTools",
        "violatingFindings",
        "suppressedFindings",
        "coverage",
    ):
        if key == "rulesetDigest":
            _require(
                _same_digest(value[key], expected[key]),
                "invalid",
                "ruleset_digest_readback_mismatch",
            )
        else:
            _require(value[key] == expected[key], "invalid", f"{key}_readback_mismatch")
    score = value["score"]
    if expected["score"]["value"] is None:
        _require(score["value"] is None, "invalid", "score_outcome_inconsistent")
    else:
        _require(
            score["value"] is not None
            and Decimal(score["value"]) == Decimal(expected["score"]["value"]),
            "invalid",
            "score_outcome_inconsistent",
        )
    _require(
        decision["decision"]["outcome"] == expected["outcome"],
        "invalid",
        "outcome_mismatch",
    )
    if expected["outcome"] == "inconclusive":
        _require(
            _decision_reasons(decision) == expected["reasons"],
            "invalid",
            "decision_reasons_mismatch",
        )


# -- Skills ------------------------------------------------------------------

SKILLS_PREDICATES = {
    "urn:aibom:skills:predicate:no-denied-permission:1": "no_denied_permission",
    "urn:aibom:skills:predicate:no-unreviewed-capability:1": "no_unreviewed_capability",
}


def _skills_subject(record: Mapping[str, Any]) -> dict[str, Any]:
    _require(len(record["subjects"]) == 1, "invalid", "skills_subject_invalid")
    subject = record["subjects"][0]
    _require(
        subject["role"] == "assessed" and subject["type"] == "urn:aibom:rep:skill-bundle",
        "invalid",
        "skills_subject_invalid",
    )
    return subject


def _skills_run_payload(run: Mapping[str, Any]) -> dict[str, Any]:
    subject = _skills_subject(run)
    value = run["result"]["value"]
    _required(
        value,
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
        reason="skills_run_value_invalid",
    )
    _require(
        "static_inspection_only" in value["limitations"],
        "invalid",
        "static_limitation_missing",
    )
    bundle = value["bundle"]
    _require(
        _is_mapping(bundle)
        and set(bundle)
        <= {"digest", "digestStatus", "observedDigest", "format", "files", "bytes", "entries"}
        and _same_digest(bundle.get("digest"), subject["digest"])
        and bundle.get("digestStatus") in {"verified", "unverified", "mismatch"},
        "invalid",
        "bundle_invalid",
    )
    _required(
        bundle,
        ["digest", "digestStatus", "format", "files", "bytes", "entries"],
        reason="bundle_invalid",
    )
    if bundle["digestStatus"] == "mismatch":
        _validate_digest_member(bundle.get("observedDigest"), where="observed_bundle")
    permissions = value["permissions"]
    _require(
        _is_mapping(permissions)
        and set(permissions) == {"state", "declared", "sources"}
        and permissions.get("state") in {"declared", "empty", "absent", "unreadable"}
        and isinstance(permissions.get("declared"), list)
        and isinstance(permissions.get("sources"), list),
        "invalid",
        "permissions_invalid",
    )
    _require(
        permissions["declared"] == sorted(set(permissions["declared"])),
        "invalid",
        "permissions_invalid",
    )
    internal_sources = 0
    for source in permissions["sources"]:
        _require(
            _is_mapping(source)
            and set(source)
            <= {
                "kind",
                "status",
                "digest",
                "digestStatus",
                "path",
                "uri",
                "mediaType",
                "declarationPath",
                "reason",
            }
            and source.get("kind")
            in {"bundle_manifest", "skill_metadata", "package_metadata", "external_report", "other"}
            and source.get("status") in {"parsed", "empty", "not_present", "unreadable"},
            "invalid",
            "permission_source_invalid",
        )
        if source["kind"] in {"bundle_manifest", "skill_metadata", "package_metadata"}:
            internal_sources += 1
            _require(
                isinstance(source.get("path"), str) and bool(source["path"]),
                "invalid",
                "permission_source_invalid",
            )
        if source["kind"] == "external_report":
            _require(_is_uri(source.get("uri")), "invalid", "permission_source_invalid")
        if source["status"] in {"parsed", "empty"}:
            _validate_digest_member(source.get("digest"), where="permission_source")
            _require(
                source.get("digestStatus") in {"verified", "unverified"},
                "invalid",
                "permission_source_invalid",
            )
        elif source["status"] == "not_present":
            # No source bytes exist: digest and digestStatus MUST be absent.
            _require(
                "digest" not in source and "digestStatus" not in source,
                "invalid",
                "permission_source_invalid",
            )
        else:  # unreadable
            _require(
                isinstance(source.get("reason"), str) and bool(source["reason"]),
                "invalid",
                "permission_source_invalid",
            )
            if "digest" in source:
                # Complete bytes were obtained but could not be parsed.
                _validate_digest_member(source["digest"], where="permission_source")
                _require(
                    source.get("digestStatus") == "unverified",
                    "invalid",
                    "permission_source_invalid",
                )
            else:
                _require("digestStatus" not in source, "invalid", "permission_source_invalid")
    _require(internal_sources >= 1, "invalid", "permission_source_required")
    derived_state = _skills_permission_state(permissions["sources"], permissions["declared"])
    _require(derived_state == permissions["state"], "invalid", "permission_state_mismatch")
    for script in value["scripts"]:
        _require(
            _is_mapping(script)
            and set(script)
            <= {"path", "digest", "language", "entryPoint", "capabilities", "inspected", "reason"}
            and isinstance(script.get("path"), str)
            and isinstance(script.get("language"), str)
            and isinstance(script.get("entryPoint"), bool)
            and isinstance(script.get("capabilities"), list)
            and isinstance(script.get("inspected"), bool),
            "invalid",
            "script_invalid",
        )
        _validate_digest_member(script.get("digest"), where="script")
        if not script["inspected"]:
            _require(
                isinstance(script.get("reason"), str) and bool(script["reason"]),
                "invalid",
                "script_invalid",
            )
    for entry in value["entryPoints"]:
        _require(
            _is_mapping(entry)
            and set(entry)
            <= {"path", "digest", "kind", "capabilities", "inspected", "command", "reason"}
            and isinstance(entry.get("path"), str)
            and entry.get("kind") in {"script", "manifest_command", "binary", "other"}
            and isinstance(entry.get("capabilities"), list)
            and isinstance(entry.get("inspected"), bool),
            "invalid",
            "entry_point_invalid",
        )
        if "digest" in entry:
            _validate_digest_member(entry["digest"], where="entry_point")
        if not entry["inspected"]:
            _require(
                isinstance(entry.get("reason"), str) and bool(entry["reason"]),
                "invalid",
                "entry_point_invalid",
            )
    coverage = value["coverage"]
    _require(
        _is_mapping(coverage)
        and set(coverage)
        == {"files", "bytes", "entryPoints", "permissionSources", "complete", "omissions"}
        and isinstance(coverage.get("complete"), bool)
        and isinstance(coverage.get("omissions"), list),
        "invalid",
        "skills_coverage_invalid",
    )
    for name in ("files", "bytes", "entryPoints", "permissionSources"):
        _validate_coverage(coverage[name], where=f"skills_{name}_coverage")
    _require(
        run["run"].get("coverage") == coverage["files"],
        "invalid",
        "coverage_readback_mismatch",
    )
    expected_complete = (
        all(
            coverage[name]["total"] is not None
            and coverage[name]["examined"] == coverage[name]["total"]
            for name in ("files", "bytes", "entryPoints", "permissionSources")
        )
        and not coverage["omissions"]
        and all(script["inspected"] for script in value["scripts"])
        and all(entry["inspected"] for entry in value["entryPoints"])
        and permissions["state"] != "unreadable"
        and bundle["digestStatus"] == "verified"
    )
    _require(
        coverage["complete"] is expected_complete,
        "invalid",
        "coverage_complete_mismatch",
    )
    score = value["score"]
    _require(
        _is_mapping(score)
        and set(score) == {"value", "unit"}
        and score["unit"] == "static_findings",
        "invalid",
        "run_score_invalid",
    )
    if run["run"]["status"] == "completed":
        _require(
            bundle["digestStatus"] == "verified"
            and all(bundle[name] is not None for name in ("files", "bytes", "entries")),
            "invalid",
            "bundle_not_verified",
        )
        _require(
            score["value"] is not None and Decimal(score["value"]) == len(value["findings"]),
            "invalid",
            "run_score_invalid",
        )
    else:
        _require(score["value"] is None, "invalid", "run_score_invalid")
    bundle_inputs = [
        ref
        for ref in run["run"].get("inputs", [])
        if ref.get("role") == "bundle"
        and ref.get("type") == subject["type"]
        and _same_digest(ref.get("digest"), subject["digest"])
    ]
    _require(len(bundle_inputs) == 1, "invalid", "bundle_input_invalid")
    return value


def _skills_permission_state(sources: list[Mapping[str, Any]], declared: list[str]) -> str:
    if any(source["status"] == "unreadable" for source in sources):
        return "unreadable"
    if declared:
        return "declared"
    if any(source["status"] in {"parsed", "empty"} for source in sources):
        return "empty"
    if all(source["status"] == "not_present" for source in sources):
        return "absent"
    return "unreadable"


def _skills_policy(decision: Mapping[str, Any], predicate: str) -> dict[str, Any]:
    params = decision["policy"]["parameters"]
    _reject_unknown(
        params,
        {
            "allowed",
            "denied",
            "requiredReview",
            "minimumCoverage",
            "requireDeclaredPermissions",
        },
        reason="policy_parameters_invalid",
    )
    _required(
        params,
        ["allowed", "denied", "requiredReview", "minimumCoverage", "requireDeclaredPermissions"],
        reason="policy_parameters_invalid",
    )
    allowed = _string_array(params["allowed"], reason="policy_parameters_invalid")
    denied = _string_array(params["denied"], reason="policy_parameters_invalid")
    _require(not (set(allowed) & set(denied)), "invalid", "policy_parameters_invalid")
    review = params["requiredReview"]
    _require(
        _is_mapping(review)
        and set(review)
        <= {"capabilities", "allNotAllowed", "minimumApprovals", "acceptedReviewers", "notBefore"}
        and isinstance(review.get("allNotAllowed"), bool)
        and _is_uint(review.get("minimumApprovals"))
        and review["minimumApprovals"] > 0
        and isinstance(review.get("acceptedReviewers"), list),
        "invalid",
        "policy_parameters_invalid",
    )
    capabilities = _string_array(review.get("capabilities"), reason="policy_parameters_invalid")
    _require(len(set(capabilities)) == len(capabilities), "invalid", "policy_parameters_invalid")
    _require(
        all(isinstance(item, str) and item for item in review["acceptedReviewers"])
        and len(set(review["acceptedReviewers"])) == len(review["acceptedReviewers"]),
        "invalid",
        "policy_parameters_invalid",
    )
    if "notBefore" in review:
        _parse_time(review["notBefore"], field_name="not_before")
    _require(
        params["minimumCoverage"] == "complete",
        "unsupported",
        "policy_unsupported",
    )
    _require(
        isinstance(params["requireDeclaredPermissions"], bool),
        "invalid",
        "policy_parameters_invalid",
    )
    if predicate == "no_denied_permission":
        claim_denied = decision["claim"].get("parameters", {}).get("denied")
        if claim_denied is not None:
            _require(claim_denied == denied, "invalid", "policy_claim_mismatch")
    else:
        claim_capabilities = decision["claim"].get("parameters", {}).get("capabilities")
        if claim_capabilities is not None:
            _require(
                claim_capabilities == capabilities,
                "invalid",
                "policy_claim_mismatch",
            )
    return params


def _skills_observed_capabilities(value: Mapping[str, Any]) -> set[str]:
    capabilities = set(value["permissions"]["declared"])
    for item in value["capabilities"]:
        if _is_mapping(item) and isinstance(item.get("id"), str):
            capabilities.add(item["id"])
    for collection_name in ("scripts", "entryPoints", "flags", "findings"):
        for item in value[collection_name]:
            if not _is_mapping(item):
                continue
            if collection_name in {"scripts", "entryPoints"}:
                capabilities.update(
                    cap for cap in item.get("capabilities", []) if isinstance(cap, str)
                )
            elif isinstance(item.get("capability"), str):
                capabilities.add(item["capability"])
    return capabilities


def _skills_reviews(
    decision: Mapping[str, Any], ctx: _Context
) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    reviews: list[dict[str, Any]] = []
    approvals: set[tuple[str, str]] = set()
    for ref in _evidence_by_role(decision, "capability-review"):
        _require(
            ref.get("mediaType") == "application/vnd.aibom.skill-review+json",
            "invalid",
            "review_media_type_invalid",
        )
        resolved = _resolve_evidence_ref(ref, ctx)
        assert resolved is not None
        try:
            document = canonical.loads(resolved.data)
        except canonical.CanonicalError as exc:
            raise _Failure("invalid", "review_invalid") from exc
        _require(
            _is_mapping(document)
            and set(document) <= {"reviewer", "reviewedAt", "bundleDigest", "reviews"}
            and _is_uri(document.get("reviewer"))
            and isinstance(document.get("reviews"), list),
            "invalid",
            "review_invalid",
        )
        _parse_time(document.get("reviewedAt"), field_name="reviewed_at")
        _validate_digest_member(document.get("bundleDigest"), where="review_bundle")
        for item in document["reviews"]:
            _require(
                _is_mapping(item)
                and set(item) <= {"capability", "disposition", "comment"}
                and isinstance(item.get("capability"), str)
                and item.get("disposition") in {"approved", "rejected"},
                "invalid",
                "review_invalid",
            )
            reviews.append(
                {
                    "capability": item["capability"],
                    "evidenceRef": dict(ref),
                    "reviewer": document["reviewer"],
                    "disposition": item["disposition"],
                    "reviewedAt": document["reviewedAt"],
                    "bundleDigest": document["bundleDigest"],
                }
            )
            if item["disposition"] == "approved":
                approvals.add((item["capability"], document["reviewer"]))
    return reviews, approvals


def _skills_procedure(
    decision: Mapping[str, Any],
    runs: list[_ResolvedRun],
    ctx: _Context,
) -> tuple[str, list[str], dict[str, Any]]:
    subject = _skills_subject(decision)
    predicate_uri = decision["claim"]["predicate"]
    _require(predicate_uri in SKILLS_PREDICATES, "unsupported", "claim_unsupported")
    predicate = SKILLS_PREDICATES[predicate_uri]
    if len(runs) > 1:
        return "inconclusive", ["multiple_runs_unsupported"], {}
    run = runs[0]
    _require(
        run.record["result"]["type"] == RUN_RESULT_TYPES["skills"],
        "invalid",
        "run_type_mismatch",
    )
    _require(
        run.record["issuer"] == decision["issuer"]
        and _subject_key(run.record["subjects"][0]) == _subject_key(subject),
        "invalid",
        "run_binding_mismatch",
    )
    if run.record.get("contract") is not None:
        _require(
            _contract_key(run.record["contract"]) == _contract_key(decision.get("contract")),
            "invalid",
            "run_contract_mismatch",
        )
    run_value = _skills_run_payload(run.record)
    params = _skills_policy(decision, predicate)
    value = decision["result"]["value"]
    _required(
        value,
        ["score", "bundleDigest"],
        reason="skills_decision_value_invalid",
    )
    _require(
        _same_digest(value["bundleDigest"], subject["digest"]),
        "invalid",
        "bundle_digest_readback_mismatch",
    )
    _require(
        decision["decision"].get("coverage") == run.record["run"].get("coverage"),
        "invalid",
        "coverage_readback_mismatch",
    )
    score_unit = (
        "denied_permissions" if predicate == "no_denied_permission" else "unreviewed_capabilities"
    )
    _require(
        _is_mapping(value["score"])
        and set(value["score"]) == {"value", "unit"}
        and value["score"]["unit"] == score_unit,
        "invalid",
        "decision_score_invalid",
    )

    def inconclusive(reason: str, **extra: Any) -> tuple[str, list[str], dict[str, Any]]:
        expected = {
            "score": {"value": None, "unit": score_unit},
            "bundleDigest": subject["digest"],
            "deniedPermissions": [],
            "reviewedCapabilities": [],
            "unreviewedCapabilities": [],
            "reviews": [],
        }
        expected.update(extra)
        _check_skills_readback(
            decision,
            expected,
            require_reviews=predicate == "no_unreviewed_capability",
        )
        return "inconclusive", [reason], {}

    if run.record["run"]["status"] != "completed":
        reasons = list(dict.fromkeys(run.record["run"].get("reasons", [])))
        return inconclusive(reasons[0] if reasons else "run_not_completed")
    if run.record["lifecycle"]["state"] == "withdrawn":
        return inconclusive("run_withdrawn")
    if not run.current:
        return inconclusive("run_not_current")
    if run_value["bundle"]["digestStatus"] != "verified":
        return inconclusive("bundle_digest_mismatch")
    if not run_value["coverage"]["complete"]:
        return inconclusive("coverage_incomplete")
    permissions = run_value["permissions"]
    if permissions["state"] == "unreadable":
        return inconclusive("permission_source_unreadable")
    if permissions["state"] == "absent" and params["requireDeclaredPermissions"]:
        return inconclusive("permission_declaration_absent")

    if predicate == "no_denied_permission":
        denied = set(params["denied"])
        violations = sorted(set(permissions["declared"]) & denied)
        expected_value = {
            "score": {"value": len(violations), "unit": score_unit},
            "bundleDigest": subject["digest"],
            "deniedPermissions": violations,
        }
        _check_skills_readback(decision, expected_value, require_reviews=False)
        outcome = "contradicted" if violations else "satisfied"
        if outcome == "contradicted":
            _require(
                "denied_permission_present" in _decision_reasons(decision),
                "invalid",
                "decision_reasons_missing",
            )
        return outcome, [], {}

    reviews, approvals = _skills_reviews(decision, ctx)
    expected_reviews = sorted(
        [
            {
                "capability": item["capability"],
                "evidenceRef": item["evidenceRef"],
                "reviewer": item["reviewer"],
                "disposition": item["disposition"],
                "reviewedAt": item["reviewedAt"],
            }
            for item in reviews
        ],
        key=lambda item: (
            item["capability"],
            item["reviewer"],
            item["evidenceRef"]["digest"]["value"],
        ),
    )
    _require(
        value.get("reviews") == expected_reviews,
        "invalid",
        "review_readback_mismatch",
    )
    required_review = params["requiredReview"]
    accepted_reviewers = set(required_review["acceptedReviewers"])
    not_before = (
        _parse_time(required_review["notBefore"], field_name="not_before")
        if "notBefore" in required_review
        else None
    )
    issued = _parse_time(decision["issuedAt"], field_name="issued_at")
    valid_approvals: dict[str, set[str]] = {}
    for item in reviews:
        if item["disposition"] != "approved":
            continue
        if item["reviewer"] not in accepted_reviewers:
            continue
        if not _same_digest(item["bundleDigest"], subject["digest"]):
            continue
        reviewed_at = _parse_time(item["reviewedAt"], field_name="reviewed_at")
        if reviewed_at > issued or (not_before is not None and reviewed_at < not_before):
            continue
        valid_approvals.setdefault(item["capability"], set()).add(item["reviewer"])
    observed = _skills_observed_capabilities(run_value)
    required_set = (set(required_review["capabilities"]) & observed) | (
        {cap for cap in observed if cap not in set(params["allowed"])}
        if required_review["allNotAllowed"]
        else set()
    )
    reviewed_capabilities = sorted(
        cap
        for cap in required_set
        if len(valid_approvals.get(cap, set())) >= required_review["minimumApprovals"]
    )
    unreviewed = sorted(required_set - set(reviewed_capabilities))
    expected_value = {
        "score": {"value": len(unreviewed), "unit": score_unit},
        "bundleDigest": subject["digest"],
        "reviewedCapabilities": reviewed_capabilities,
        "unreviewedCapabilities": unreviewed,
        "reviews": expected_reviews,
    }
    _check_skills_readback(decision, expected_value, require_reviews=True)
    outcome = "contradicted" if unreviewed else "satisfied"
    if outcome == "contradicted":
        reasons = _decision_reasons(decision)
        _require(
            "required_review_missing" in reasons or "review_rejected" in reasons,
            "invalid",
            "decision_reasons_missing",
        )
    return outcome, [], {}


def _check_skills_readback(
    decision: Mapping[str, Any], expected: Mapping[str, Any], *, require_reviews: bool
) -> None:
    value = decision["result"]["value"]
    _require(
        _same_digest(value["bundleDigest"], expected["bundleDigest"]),
        "invalid",
        "bundle_digest_readback_mismatch",
    )
    score = value["score"]
    if expected["score"]["value"] is None:
        _require(score["value"] is None, "invalid", "score_outcome_inconsistent")
    else:
        _require(
            score["value"] is not None
            and Decimal(score["value"]) == Decimal(expected["score"]["value"]),
            "invalid",
            "score_outcome_inconsistent",
        )
    _require(score["unit"] == expected["score"]["unit"], "invalid", "score_unit_mismatch")
    for key in ("deniedPermissions", "reviewedCapabilities", "unreviewedCapabilities"):
        if key in expected:
            _require(
                value.get(key, []) == expected[key],
                "invalid",
                f"{key}_readback_mismatch",
            )
    if require_reviews:
        _require(
            value.get("reviews", []) == expected["reviews"],
            "invalid",
            "review_readback_mismatch",
        )


# -- Benchmark ---------------------------------------------------------------

BENCHMARK_PREDICATES = {
    "urn:aibom:benchmark:predicate:metric_at_least:1": "metric_at_least",
    "urn:aibom:benchmark:predicate:metric_at_most:1": "metric_at_most",
    "urn:aibom:benchmark:predicate:no_regression_beyond:1": "no_regression_beyond",
}


def _benchmark_metric_selector(value: Any, *, reason: str) -> dict[str, Any]:
    _require(
        _is_mapping(value)
        and set(value) == {"name", "slice", "aggregation"}
        and isinstance(value.get("name"), str)
        and isinstance(value.get("slice"), str)
        and bool(value["slice"])
        and isinstance(value.get("aggregation"), str),
        "invalid",
        reason,
    )
    return dict(value)


def _benchmark_subject(record: Mapping[str, Any]) -> dict[str, Any]:
    tested = [subject for subject in record["subjects"] if subject["role"] == "tested"]
    _require(len(tested) == 1, "invalid", "benchmark_subject_invalid")
    return tested[0]


def _benchmark_run_payload(run: Mapping[str, Any]) -> dict[str, Any]:
    subject = _benchmark_subject(run)
    value = run["result"]["value"]
    _reject_unknown(
        value,
        {
            "benchmark",
            "subject",
            "harness",
            "method",
            "dataset",
            "configuration",
            "metrics",
            "sampleCounts",
            "externalResults",
        },
        reason="benchmark_run_value_invalid",
    )
    _required(
        value,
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
        reason="benchmark_run_value_invalid",
    )
    _require(
        value["subject"].get("type") == subject["type"]
        and _same_digest(value["subject"].get("digest"), subject["digest"]),
        "invalid",
        "subject_readback_mismatch",
    )
    if value["subject"].get("revision") is not None:
        _require(
            isinstance(value["subject"]["revision"], str) and bool(value["subject"]["revision"]),
            "invalid",
            "subject_readback_mismatch",
        )
    if "locator" in value["subject"] and "locator" in subject:
        _require(
            value["subject"]["locator"] == subject["locator"],
            "invalid",
            "subject_readback_mismatch",
        )
    harness = value["harness"]
    method = run["run"]["method"]
    _require(
        _is_mapping(harness)
        and set(harness) <= {"id", "version", "revision", "digest"}
        and harness.get("id") == method["id"]
        and harness.get("version") == method["version"]
        and _same_digest(harness.get("digest"), method["digest"]),
        "invalid",
        "harness_method_mismatch",
    )
    method_binding = value["method"]
    _require(
        _is_mapping(method_binding)
        and set(method_binding) == {"id", "version", "digest"}
        and _is_uri(method_binding["id"])
        and isinstance(method_binding["version"], str)
        and bool(method_binding["version"]),
        "invalid",
        "method_binding_invalid",
    )
    _validate_digest_member(method_binding["digest"], where="method_binding")
    for name in ("benchmark", "dataset"):
        binding = value[name]
        _require(_is_mapping(binding), "invalid", f"{name}_binding_invalid")
        _validate_digest_member(binding.get("digest"), where=name)
    _required(
        value["benchmark"],
        ["id", "version", "revision", "digest"],
        reason="benchmark_binding_invalid",
    )
    _required(
        value["dataset"],
        ["id", "revision", "split", "digest"],
        reason="dataset_binding_invalid",
    )
    _require(
        _is_mapping(value["configuration"]) and set(value["configuration"]) == {"digest"},
        "invalid",
        "configuration_binding_invalid",
    )
    _validate_digest_member(value["configuration"]["digest"], where="configuration")
    expected_inputs = {
        "benchmark_definition": value["benchmark"]["digest"],
        "harness_config": value["configuration"]["digest"],
        "dataset": value["dataset"]["digest"],
        "method": value["method"]["digest"],
    }
    for role, digest in expected_inputs.items():
        _require(
            any(
                ref.get("role") == role and _same_digest(ref.get("digest"), digest)
                for ref in run["run"].get("inputs", [])
            ),
            "invalid",
            f"{role}_input_missing",
        )
    metrics = value["metrics"]
    _require(isinstance(metrics, list), "invalid", "metrics_invalid")
    if run["run"]["status"] == "completed":
        _require(bool(metrics), "invalid", "metrics_required")
    seen_metrics = set()
    for metric in metrics:
        _benchmark_metric(metric)
        key = (metric["name"], metric["slice"], metric["aggregation"])
        _require(key not in seen_metrics, "invalid", "duplicate_metric")
        seen_metrics.add(key)
    counts = value["sampleCounts"]
    _require(
        _is_mapping(counts)
        and set(counts) == {"total", "attempted", "scored", "failed", "skipped"},
        "invalid",
        "sample_counts_invalid",
    )
    _require(
        (counts["total"] is None or _is_uint(counts["total"]))
        and _is_uint(counts["attempted"])
        and _is_uint(counts["scored"])
        and _is_uint(counts["failed"])
        and (counts["skipped"] is None or _is_uint(counts["skipped"])),
        "invalid",
        "sample_counts_invalid",
    )
    _require(
        counts["attempted"] == counts["scored"] + counts["failed"],
        "invalid",
        "sample_counts_invalid",
    )
    if counts["total"] is not None:
        _require(
            counts["skipped"] is not None
            and counts["total"] == counts["attempted"] + counts["skipped"],
            "invalid",
            "sample_counts_invalid",
        )
    else:
        _require(counts["skipped"] is None, "invalid", "sample_counts_invalid")
    _require(
        run["run"].get("coverage")
        == {
            "examined": counts["scored"],
            "total": counts["total"],
            "unit": "samples",
        },
        "invalid",
        "coverage_readback_mismatch",
    )
    for metric in metrics:
        _require(
            metric["sampleCount"] <= counts["scored"],
            "invalid",
            "metric_sample_count_invalid",
        )
        if metric["value"] is not None:
            _require(metric["sampleCount"] >= 1, "invalid", "metric_sample_count_invalid")
    if "externalResults" in value:
        _require(isinstance(value["externalResults"], list), "invalid", "external_results_invalid")
        for external in value["externalResults"]:
            _require(
                _is_mapping(external)
                and set(external)
                <= {
                    "format",
                    "role",
                    "uri",
                    "digest",
                    "mediaType",
                    "nativeRunId",
                    "schemaVersion",
                    "metricMappings",
                }
                and external.get("role")
                in {"native_output", "imported_source", "published_reference"},
                "invalid",
                "external_result_invalid",
            )
            _validate_digest_member(external.get("digest"), where="external_result")
            if external["role"] == "imported_source":
                _require(
                    any(
                        ref.get("role") == "external_result"
                        and _same_digest(ref.get("digest"), external["digest"])
                        for ref in run["run"].get("inputs", [])
                    ),
                    "invalid",
                    "external_result_input_missing",
                )
    return value


def _benchmark_metric(metric: Any) -> None:
    _require(
        _is_mapping(metric)
        and set(metric)
        <= {
            "name",
            "slice",
            "aggregation",
            "value",
            "unit",
            "direction",
            "sampleCount",
            "uncertainty",
        }
        and isinstance(metric.get("name"), str)
        and isinstance(metric.get("slice"), str)
        and bool(metric["slice"])
        and isinstance(metric.get("aggregation"), str)
        and isinstance(metric.get("unit"), str)
        and metric.get("direction") in {"higher_is_better", "lower_is_better", "informational"}
        and _is_uint(metric.get("sampleCount")),
        "invalid",
        "metric_invalid",
    )
    if metric["value"] is not None:
        _decimal(metric["value"], field_name="metric_value")
    if "uncertainty" in metric:
        uncertainty = metric["uncertainty"]
        _require(
            _is_mapping(uncertainty)
            and set(uncertainty)
            <= {"method", "level", "lower", "upper", "standardError", "resamples", "seed"}
            and isinstance(uncertainty.get("method"), str),
            "invalid",
            "uncertainty_invalid",
        )
        if "lower" in uncertainty or "upper" in uncertainty:
            _require(
                "lower" in uncertainty and "upper" in uncertainty and "level" in uncertainty,
                "invalid",
                "uncertainty_invalid",
            )
            lower = _decimal(uncertainty["lower"], field_name="uncertainty_lower")
            upper = _decimal(uncertainty["upper"], field_name="uncertainty_upper")
            level = _decimal(uncertainty["level"], field_name="uncertainty_level")
            _require(0 < level < 1, "invalid", "uncertainty_invalid")
            if metric["value"] is not None:
                _require(
                    lower <= _decimal(metric["value"], field_name="metric_value") <= upper,
                    "invalid",
                    "uncertainty_invalid",
                )
        if "standardError" in uncertainty:
            _require(
                _decimal(uncertainty["standardError"], field_name="standard_error") >= 0,
                "invalid",
                "uncertainty_invalid",
            )


def _benchmark_policy(decision: Mapping[str, Any], predicate: str) -> dict[str, Any]:
    params = decision["policy"]["parameters"]
    _reject_unknown(
        params,
        {"threshold", "direction", "unit", "minimumCoverage", "minimumSampleCount", "baseline"},
        reason="policy_parameters_invalid",
    )
    _required(
        params,
        ["threshold", "direction", "unit", "minimumCoverage", "minimumSampleCount"],
        reason="policy_parameters_invalid",
    )
    threshold = _decimal(params["threshold"], field_name="threshold")
    _require(
        params["direction"] in {"higher_is_better", "lower_is_better"}
        and isinstance(params["unit"], str)
        and bool(params["unit"]),
        "invalid",
        "policy_parameters_invalid",
    )
    minimum_coverage = _decimal(params["minimumCoverage"], field_name="minimumCoverage")
    _require(0 <= minimum_coverage <= 1, "invalid", "policy_parameters_invalid")
    _require(
        _is_uint(params["minimumSampleCount"]),
        "invalid",
        "policy_parameters_invalid",
    )
    if predicate == "no_regression_beyond":
        _require(threshold >= 0, "invalid", "policy_parameters_invalid")
        baseline = params.get("baseline")
        _require(
            _is_mapping(baseline)
            and set(baseline) == {"run", "subject", "metric", "value", "unit"},
            "invalid",
            "baseline_invalid",
        )
        _validate_record_ref(baseline["run"], where="baseline_run")
        _benchmark_metric_selector(baseline["metric"], reason="baseline_metric_invalid")
        if baseline["value"] is not None:
            _decimal(baseline["value"], field_name="baseline_value")
        _require(
            isinstance(baseline["unit"], str) and bool(baseline["unit"]),
            "invalid",
            "baseline_invalid",
        )
    else:
        _require("baseline" not in params, "invalid", "policy_parameters_invalid")
    _benchmark_metric_selector(
        decision["claim"].get("parameters", {}).get("metric"),
        reason="claim_parameters_invalid",
    )
    _require(
        set(decision["claim"].get("parameters", {})) == {"metric"},
        "invalid",
        "claim_parameters_invalid",
    )
    return params


def _find_metric(
    run_value: Mapping[str, Any], selector: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    return [
        metric
        for metric in run_value["metrics"]
        if (metric["name"], metric["slice"], metric["aggregation"])
        == (selector["name"], selector["slice"], selector["aggregation"])
    ]


def _benchmark_subject_binding(subject: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a subject binding: an absent and a null revision are equivalent."""

    binding = dict(subject)
    if binding.get("revision") is None:
        binding.pop("revision", None)
    return binding


def _benchmark_compatible(subject: Mapping[str, Any], baseline: Mapping[str, Any]) -> bool:
    for key in ("benchmark", "dataset", "harness", "method", "configuration"):
        if subject[key] != baseline[key]:
            return False
    return True


def _benchmark_procedure(
    decision: Mapping[str, Any],
    runs: list[_ResolvedRun],
    ctx: _Context,
) -> tuple[str, list[str], dict[str, Any]]:
    predicate_uri = decision["claim"]["predicate"]
    _require(predicate_uri in BENCHMARK_PREDICATES, "unsupported", "claim_unsupported")
    predicate = BENCHMARK_PREDICATES[predicate_uri]
    params = _benchmark_policy(decision, predicate)
    selector = decision["claim"]["parameters"]["metric"]
    expected_run_count = 2 if predicate == "no_regression_beyond" else 1
    _require(
        len(runs) == expected_run_count,
        "invalid",
        "observation_count_invalid",
    )
    subject_run = runs[0]
    _require(
        subject_run.record["result"]["type"] == RUN_RESULT_TYPES["benchmark"],
        "invalid",
        "run_type_mismatch",
    )
    _benchmark_subject(subject_run.record)
    run_value = _benchmark_run_payload(subject_run.record)
    value = decision["result"]["value"]
    _reject_unknown(
        value,
        {"state", "binding", "metric", "score", "baselineScore", "delta"},
        reason="benchmark_decision_value_invalid",
    )
    _required(
        value,
        ["state", "binding", "metric", "score"],
        reason="benchmark_decision_value_invalid",
    )
    _require(
        value["state"] in {"evaluated", "inconclusive", "error", "not_evaluated"},
        "invalid",
        "decision_state_invalid",
    )
    _require(
        value["metric"] == selector,
        "invalid",
        "metric_readback_mismatch",
    )
    binding = value["binding"]
    _require(
        _is_mapping(binding)
        and set(binding)
        == {"subject", "benchmark", "harness", "method", "dataset", "configurationDigest"},
        "invalid",
        "binding_readback_invalid",
    )
    expected_binding = {
        "subject": _benchmark_subject_binding(run_value["subject"]),
        "benchmark": run_value["benchmark"],
        "harness": run_value["harness"],
        "method": run_value["method"],
        "dataset": run_value["dataset"],
        "configurationDigest": run_value["configuration"]["digest"],
    }
    _require(
        binding == {**expected_binding, "subject": _benchmark_subject_binding(binding["subject"])},
        "invalid",
        "binding_readback_mismatch",
    )
    if "coverage" in decision["decision"]:
        _require(
            decision["decision"]["coverage"] == subject_run.record["run"].get("coverage"),
            "invalid",
            "coverage_readback_mismatch",
        )
    if predicate == "no_regression_beyond":
        _required(value, ["baselineScore", "delta"], reason="baseline_readback_required")
    else:
        _require(
            "baselineScore" not in value and "delta" not in value,
            "invalid",
            "baseline_readback_forbidden",
        )

    def finish(
        outcome: str,
        state: str,
        reasons: list[str],
        *,
        metric: Mapping[str, Any] | None,
        baseline_metric: Mapping[str, Any] | None = None,
    ) -> tuple[str, list[str], dict[str, Any]]:
        score = {
            "value": metric["value"] if metric is not None else None,
            "unit": metric["unit"] if metric is not None else params["unit"],
        }
        _require(
            value["score"] == score,
            "invalid",
            "score_readback_mismatch",
        )
        expected: dict[str, Any] = {
            "state": state,
            "binding": expected_binding,
            "metric": selector,
            "score": score,
        }
        if predicate == "no_regression_beyond":
            baseline_score = {
                "value": baseline_metric["value"] if baseline_metric is not None else None,
                "unit": baseline_metric["unit"]
                if baseline_metric is not None
                else params["baseline"]["unit"],
            }
            if (
                metric is None
                or baseline_metric is None
                or metric["value"] is None
                or baseline_metric["value"] is None
            ):
                delta = None
            else:
                score_decimal = _decimal(metric["value"], field_name="score")
                baseline_decimal = _decimal(baseline_metric["value"], field_name="baseline")
                delta_value = (
                    score_decimal - baseline_decimal
                    if params["direction"] == "higher_is_better"
                    else baseline_decimal - score_decimal
                )
                delta = format(delta_value, "f")
            expected["baselineScore"] = baseline_score
            expected["delta"] = delta
            _require(
                value["baselineScore"] == baseline_score,
                "invalid",
                "baseline_score_readback_mismatch",
            )
            if delta is None:
                _require(value["delta"] is None, "invalid", "delta_readback_mismatch")
            else:
                _require(
                    value["delta"] is not None and Decimal(value["delta"]) == Decimal(delta),
                    "invalid",
                    "delta_readback_mismatch",
                )
        _require(value["state"] == state, "invalid", "decision_state_mismatch")
        if outcome == "inconclusive":
            _require(bool(_decision_reasons(decision)), "invalid", "inconclusive_reasons_required")
            _require(
                all(reason in _decision_reasons(decision) for reason in reasons),
                "invalid",
                "decision_reasons_missing",
            )
        return outcome, reasons, {}

    if subject_run.record["run"]["status"] != "completed":
        status = subject_run.record["run"]["status"]
        return finish(
            "inconclusive",
            "error" if status == "cannot_analyse" else "not_evaluated",
            ["run_cannot_analyse" if status == "cannot_analyse" else "run_out_of_scope"],
            metric=None,
        )
    metrics = _find_metric(run_value, selector)
    _require(len(metrics) <= 1, "invalid", "duplicate_metric_selector")
    if not metrics:
        return finish("inconclusive", "not_evaluated", ["metric_unavailable"], metric=None)
    metric = metrics[0]
    if metric["value"] is None:
        return finish("inconclusive", "inconclusive", ["metric_unavailable"], metric=metric)
    if metric["unit"] != params["unit"]:
        return finish("inconclusive", "inconclusive", ["unit_mismatch"], metric=metric)
    if metric["direction"] == "informational" or metric["direction"] != params["direction"]:
        return finish("inconclusive", "inconclusive", ["direction_mismatch"], metric=metric)
    coverage = subject_run.record["run"]["coverage"]
    if coverage["total"] is None or coverage["total"] <= 0:
        return finish("inconclusive", "inconclusive", ["coverage_below_minimum"], metric=metric)
    if coverage["examined"] < params["minimumSampleCount"]:
        return finish("inconclusive", "inconclusive", ["sample_count_below_minimum"], metric=metric)
    if Decimal(coverage["examined"]) < _decimal(
        params["minimumCoverage"], field_name="minimumCoverage"
    ) * Decimal(coverage["total"]):
        return finish("inconclusive", "inconclusive", ["coverage_below_minimum"], metric=metric)

    baseline_metric = None
    if predicate == "no_regression_beyond":
        baseline_ref = params["baseline"]["run"]
        baseline_run = next(
            (run for run in runs[1:] if run.record["id"] == baseline_ref["id"]), None
        )
        _require(baseline_run is not None, "indeterminate", "baseline_unavailable")
        assert baseline_run is not None
        _require(
            baseline_run.record["id"] != subject_run.record["id"],
            "invalid",
            "baseline_run_invalid",
        )
        _require(
            baseline_run.record["result"]["type"] == RUN_RESULT_TYPES["benchmark"],
            "invalid",
            "baseline_run_type_invalid",
        )
        baseline_value = _benchmark_run_payload(baseline_run.record)
        if baseline_run.record["run"]["status"] != "completed":
            status = baseline_run.record["run"]["status"]
            return finish(
                "inconclusive",
                "error" if status == "cannot_analyse" else "not_evaluated",
                ["baseline_unavailable"],
                metric=metric,
            )
        baseline_selector = params["baseline"]["metric"]
        baseline_metrics = _find_metric(baseline_value, baseline_selector)
        _require(len(baseline_metrics) <= 1, "invalid", "duplicate_baseline_metric")
        if not baseline_metrics:
            return finish(
                "inconclusive", "inconclusive", ["baseline_metric_unavailable"], metric=metric
            )
        baseline_metric = baseline_metrics[0]
        if not _benchmark_compatible(run_value, baseline_value) or (
            baseline_metric["unit"] != metric["unit"]
            or baseline_metric["direction"] != metric["direction"]
        ):
            return finish(
                "inconclusive",
                "inconclusive",
                ["baseline_incompatible"],
                metric=metric,
                baseline_metric=baseline_metric,
            )
        baseline_coverage = baseline_run.record["run"]["coverage"]
        if (
            baseline_coverage["total"] is None
            or baseline_coverage["total"] <= 0
            or baseline_coverage["examined"] < params["minimumSampleCount"]
            or Decimal(baseline_coverage["examined"])
            < _decimal(params["minimumCoverage"], field_name="minimumCoverage")
            * Decimal(baseline_coverage["total"])
        ):
            return finish(
                "inconclusive",
                "inconclusive",
                ["baseline_coverage_insufficient"],
                metric=metric,
                baseline_metric=baseline_metric,
            )
        if baseline_metric["value"] is None:
            return finish(
                "inconclusive",
                "inconclusive",
                ["baseline_metric_unavailable"],
                metric=metric,
                baseline_metric=baseline_metric,
            )
        _require(
            params["baseline"]["metric"] == baseline_selector
            and params["baseline"]["unit"] == baseline_metric["unit"]
            and params["baseline"]["value"] is not None
            and Decimal(params["baseline"]["value"])
            == _decimal(baseline_metric["value"], field_name="baseline_value"),
            "invalid",
            "baseline_readback_mismatch",
        )

    score_decimal = _decimal(metric["value"], field_name="score")
    threshold = _decimal(params["threshold"], field_name="threshold")
    if predicate == "metric_at_least":
        outcome = "satisfied" if score_decimal >= threshold else "contradicted"
    elif predicate == "metric_at_most":
        outcome = "satisfied" if score_decimal <= threshold else "contradicted"
    else:
        assert baseline_metric is not None
        baseline_decimal = _decimal(baseline_metric["value"], field_name="baseline")
        if params["direction"] == "higher_is_better":
            outcome = (
                "satisfied" if score_decimal >= baseline_decimal - threshold else "contradicted"
            )
        else:
            outcome = (
                "satisfied" if score_decimal <= baseline_decimal + threshold else "contradicted"
            )
    return finish(outcome, "evaluated", [], metric=metric, baseline_metric=baseline_metric)


# ---------------------------------------------------------------------------
# Main verification


def _validate_closed_payloads(record: Mapping[str, Any], domain: str) -> None:
    """Contract-closed payload checks that schemas may not be present to make."""

    if domain == "cve":
        if record["kind"] == "run":
            _cve_run_payload(record)
        else:
            _cve_claim(record)
            _cve_policy(record, record["claim"].get("parameters", {}))
    elif domain == "licence":
        if record["kind"] == "run":
            _licence_run_payload(record)
        else:
            _licence_claim(record)
            _licence_policy(record)
    elif domain == "lineage":
        if record["kind"] == "run":
            _lineage_run_payload_shape(record)
        else:
            _reject_unknown(
                record["result"]["value"],
                {
                    "relation",
                    "transformationClass",
                    "score",
                    "calibration",
                    "quantizationRecipe",
                    "transformGroup",
                    "referenceSet",
                },
                reason="lineage_decision_value_invalid",
            )
    elif domain == "mcp" and record["kind"] == "decision":
        _reject_unknown(
            record["claim"].get("parameters", {}),
            {"severity"},
            reason="claim_parameters_invalid",
        )


def _bind_subject(record: Mapping[str, Any], expected_subject: Any, ctx: _Context) -> None:
    if expected_subject is None:
        _fail("unbound", "expected_subject_missing")
    expected_list = (
        expected_subject if isinstance(expected_subject, (list, tuple)) else [expected_subject]
    )
    normalized: list[tuple[str, str, Mapping[str, Any]]] = []
    for item in expected_list:
        if isinstance(item, str) and ":" in item:
            alg, _, value = item.partition(":")
            normalized.append(("*", "*", {"alg": alg, "value": value}))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            normalized.append(("*", str(item[0]), item[1]))
        elif _is_mapping(item):
            digest = item.get("digest", item)
            normalized.append((str(item.get("role", "*")), item.get("type", "*"), digest))
        else:
            _fail("unbound", "expected_subject_invalid")
    domain = _domain_for_record(record)
    required_roles = {
        "lineage": {"tested"},
        "licence": {"base", "candidate"},
        "cve": {"tested"},
        "mcp": {"tested"},
        "skills": {"assessed"},
        "benchmark": {"tested"},
    }.get(domain or "", set())
    subjects = [
        subject
        for subject in record["subjects"]
        if not required_roles or subject["role"] in required_roles
    ]
    matched_expected: set[int] = set()
    for role in required_roles:
        role_subjects = [subject for subject in subjects if subject["role"] == role]
        _require(bool(role_subjects), "unbound", "required_subject_missing")
        matched = False
        for subject in role_subjects:
            for index, (expected_role, expected_type, digest) in enumerate(normalized):
                if expected_role not in {"*", role}:
                    continue
                if expected_type not in {"*", subject["type"]}:
                    continue
                if _same_digest(subject["digest"], digest):
                    matched = True
                    matched_expected.add(index)
        _require(matched, "unbound", "subject_not_bound")
    _require(
        len(matched_expected) == len(normalized),
        "unbound",
        "subject_not_bound",
    )
    if not required_roles:
        for subject in subjects:
            for expected_role, expected_type, digest in normalized:
                if expected_role not in {"*", subject["role"]}:
                    continue
                if expected_type in {"*", subject["type"]} and _same_digest(
                    subject["digest"], digest
                ):
                    return
        _fail("unbound", "subject_not_bound")


def _resolve_runs(
    decision: Mapping[str, Any], ctx: _Context, *, expected_domain: str
) -> list[_ResolvedRun]:
    runs: list[_ResolvedRun] = []
    for ref in decision["observations"]:
        _validate_record_ref(ref, where="observation")
        record = ctx.lookup_record(ref["id"])
        if record is None:
            _fail("indeterminate", "run_unresolved", details={"id": ref["id"]})
        assert record is not None
        _validate_envelope(record)
        _require(canonical.verify_record_id(record), "invalid", "run_id_mismatch")
        _require(record["kind"] == "run", "invalid", "observation_not_run")
        _check_issuer(record, ctx)
        domain, _ = _resolve_semantics(record, ctx)
        if domain != expected_domain:
            _fail("invalid", "run_type_mismatch")
        _check_method_trust(record["run"]["method"], ctx.trust)
        _resolve_all_evidence(record, ctx)
        current_reasons = _current_reasons(record, ctx)
        runs.append(
            _ResolvedRun(
                record=record,
                value=record["result"]["value"],
                current=not current_reasons,
                current_reasons=current_reasons,
            )
        )
    return runs


def _verify_impl(
    record_value: Any,
    record_set: Any,
    artifact_store: Any,
    registry_snapshot: Any,
    trust_policy: Any,
    expected_subject: Any,
    clock: Any,
    *,
    check_conflicts: bool = True,
    check_lifecycle: bool = True,
    bind_expected: bool = True,
) -> VerificationResult:
    record = _as_record(record_value)
    trust = TrustPolicy.from_value(trust_policy)
    registry = _resolve_registry(registry_snapshot, trust)
    records = _normalize_record_set(record_set, record)
    if clock is None:
        parsed_clock = None
    elif isinstance(clock, datetime):
        parsed_clock = clock.astimezone(UTC)
    elif isinstance(clock, str):
        parsed_clock = _parse_time(clock, field_name="clock")
    else:
        raise TypeError("clock must be datetime, RFC3339 string, or None")
    ctx = _Context(
        record_set=records,
        artifact_store=artifact_store,
        registry=registry,
        registry_entry=None,
        trust=trust,
        clock=parsed_clock,
        expected_subject=expected_subject,
    )
    _validate_envelope(record)
    _require(canonical.verify_record_id(record), "invalid", "record_id_mismatch")
    _check_issuer(record, ctx)
    domain, contract_document = _resolve_semantics(record, ctx)
    _validate_closed_payloads(record, domain)
    if bind_expected:
        _bind_subject(record, expected_subject, ctx)
    if record["kind"] == "run":
        _check_method_trust(record["run"]["method"], trust)
        _resolve_all_evidence(record, ctx)
        if check_lifecycle:
            reasons = _current_reasons(record, ctx)
            if reasons:
                return VerificationResult("stale", reasons, record_id=record["id"], gate="hold")
        return VerificationResult("accepted", (), None, record["id"], "hold", {"domain": domain})

    policy_bytes = _resolve_policy(record["policy"], ctx)
    _resolve_all_evidence(record, ctx)
    runs = _resolve_runs(record, ctx, expected_domain=domain)
    if check_lifecycle:
        reasons = _current_reasons(record, ctx)
        if reasons:
            status = "indeterminate" if reasons == ("clock_unavailable",) else "stale"
            return VerificationResult(status, reasons, record_id=record["id"], gate="hold")
    if check_conflicts:
        conflict = _find_conflict(record, ctx, domain)
        if conflict is not None:
            return VerificationResult(
                "conflict",
                ("decision_conflict",),
                record_id=record["id"],
                gate="hold",
                details={"conflictingRecordId": conflict},
            )
    if domain == "lineage":
        outcome, reasons, details = _lineage_procedure(record, runs, ctx, policy_bytes=policy_bytes)
    elif domain == "licence":
        outcome, reasons, details = _licence_procedure(record, runs, ctx)
    elif domain == "cve":
        outcome, reasons, details = _cve_procedure(record, runs, ctx)
    elif domain == "mcp":
        outcome, reasons, details = _mcp_procedure(record, runs, ctx)
    elif domain == "skills":
        outcome, reasons, details = _skills_procedure(record, runs, ctx)
    elif domain == "benchmark":
        outcome, reasons, details = _benchmark_procedure(record, runs, ctx)
    else:  # pragma: no cover - all six domains are dispatched above
        _fail("unsupported", "unknown_contract")
    recorded = record["decision"]["outcome"]
    if recorded != outcome:
        _fail(
            "invalid",
            "outcome_mismatch",
            details={"recorded": recorded, "recomputed": outcome, "reasons": reasons},
        )
    if outcome == "inconclusive":
        _require(
            bool(record["decision"].get("reasons")),
            "invalid",
            "inconclusive_reasons_required",
        )
        _require(
            all(reason in record["decision"]["reasons"] for reason in reasons),
            "invalid",
            "decision_reasons_missing",
        )
    gate = {"satisfied": "pass", "contradicted": "fail", "inconclusive": "hold"}[outcome]
    return VerificationResult(
        "accepted",
        tuple(reasons),
        outcome,
        record["id"],
        gate,
        details or {"domain": domain},
    )


def _find_conflict(record: Mapping[str, Any], ctx: _Context, domain: str) -> str | None:
    if record["decision"]["outcome"] not in {"satisfied", "contradicted"}:
        return None
    scope = _canonical(_scope_for(record, conflict=True, ctx=ctx))
    opposite = {"satisfied": "contradicted", "contradicted": "satisfied"}[
        record["decision"]["outcome"]
    ]
    for other in ctx.record_set:
        if other.get("id") == record.get("id") or other.get("kind") != "decision":
            continue
        if other.get("decision", {}).get("outcome") != opposite:
            continue
        try:
            _validate_envelope(other)
            _require(canonical.verify_record_id(other), "invalid", "record_id_mismatch")
            _check_issuer(other, ctx)
            other_domain, _ = _resolve_semantics(other, ctx)
            if other_domain != domain:
                continue
            if _current_reasons(other, ctx):
                continue
            if _canonical(_scope_for(other, conflict=True, ctx=ctx)) != scope:
                continue
            # A conflict is between valid decisions, not merely well-formed
            # outcome assertions.  Recompute the other decision without
            # recursively applying conflict detection.
            verified = _verify_impl(
                other,
                ctx.record_set,
                ctx.artifact_store,
                ctx.registry,
                ctx.trust,
                {"type": record["subjects"][0]["type"], "digest": record["subjects"][0]["digest"]},
                ctx.clock,
                check_conflicts=False,
                check_lifecycle=False,
                bind_expected=False,
            )
            if verified.status == "accepted" and verified.outcome == opposite:
                return other["id"]
        except _Failure:
            continue
    return None


def verify(
    record: Any,
    record_set: Any = None,
    artifact_store: Any = None,
    registry_snapshot: Any = None,
    trust_policy: TrustPolicy | Mapping[str, Any] | None = None,
    expected_subject: Any = None,
    clock: datetime | str | None = None,
) -> VerificationResult:
    """Verify one record offline and return its processing status and gate.

    ``artifact_store`` may be a mapping keyed by ``sha256:<hex>`` or bare hex,
    or any object exposing ``get``/``resolve``/``get_bytes``.  ``record_set``
    may be a sequence of records or a mapping of records/bytes.  Neither
    argument may trigger network access; the consumer only performs lookups.
    """

    try:
        return _verify_impl(
            record,
            record_set,
            artifact_store,
            registry_snapshot,
            trust_policy,
            expected_subject,
            clock,
        )
    except _Failure as failure:
        status = failure.status if failure.status in STATUSES else "invalid"
        return VerificationResult(
            status,
            failure.reasons,
            None,
            record.get("id") if isinstance(record, Mapping) else None,
            "hold",
            failure.details,
        )
    except canonical.CanonicalError:
        return VerificationResult(
            "invalid",
            ("record_invalid",),
            None,
            record.get("id") if isinstance(record, Mapping) else None,
            "hold",
        )
    except (TypeError, ValueError, KeyError):
        return VerificationResult(
            "invalid",
            ("record_invalid",),
            None,
            record.get("id") if isinstance(record, Mapping) else None,
            "hold",
        )


def gate_for(status: str, outcome: str | None = None) -> str:
    """Default relying-party mapping; non-accepted never passes or fails."""

    if status != "accepted":
        return "hold"
    if outcome == "satisfied":
        return "pass"
    if outcome == "contradicted":
        return "fail"
    return "hold"


__all__ = [
    "ConsumerError",
    "OUTCOMES",
    "STATUSES",
    "TrustPolicy",
    "VerificationResult",
    "gate_for",
    "verify",
]

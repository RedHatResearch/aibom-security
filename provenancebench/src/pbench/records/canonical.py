"""Deterministic JSON parsing, canonicalization, and content addressing.

The record format requires RFC 8785 (JSON Canonicalization Scheme) over the
record with only its top-level ``id`` member removed. All integers are
restricted to the interoperable range 0..2^53-1 and non-finite numbers are
rejected before canonicalization.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import rfc8785

MAX_SAFE_INTEGER = (1 << 53) - 1
DEFAULT_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_DEPTH = 256


class CanonicalError(ValueError):
    """Base class for canonicalization and content-address failures."""


class StrictJSONError(CanonicalError):
    """Raised when input is not strict, interoperable JSON."""


class IdError(CanonicalError):
    """Raised when a record id cannot be computed or does not match."""


def _reject_constant(token: str) -> Any:
    raise StrictJSONError(f"non-finite JSON number is not allowed: {token}")


def _reject_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON member name: {key!r}")
        result[key] = value
    return result


def _parse_int(token: str) -> int:
    value = int(token)
    if abs(value) > MAX_SAFE_INTEGER:
        raise StrictJSONError(f"integer outside the interoperable range: {token}")
    return value


def _check_depth(value: Any, max_depth: int, _depth: int = 0) -> None:
    if _depth > max_depth:
        raise StrictJSONError(f"JSON nesting exceeds {max_depth}")
    if isinstance(value, Mapping):
        for child in value.values():
            _check_depth(child, max_depth, _depth + 1)
    elif isinstance(value, list):
        for child in value:
            _check_depth(child, max_depth, _depth + 1)


def validate_json(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> None:
    """Validate JSON interoperability constraints.

    Rejects non-finite floats, integers outside +/-2^53-1, non-string object
    keys, and values that cannot appear in JSON. The top level must be any JSON
    value; callers that require an object check that separately.
    """
    _check_depth(value, max_depth)
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if item is None or isinstance(item, (bool, str)):
            continue
        if isinstance(item, int):
            if abs(item) > MAX_SAFE_INTEGER:
                raise StrictJSONError(f"integer outside the interoperable range: {item}")
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                raise StrictJSONError("non-finite JSON number is not allowed")
            continue
        if isinstance(item, Mapping):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise StrictJSONError(f"JSON object keys must be strings: {key!r}")
                stack.append(child)
            continue
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        raise StrictJSONError(f"value is not JSON serializable: {type(item).__name__}")


def loads(
    data: str | bytes | bytearray,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> Any:
    """Parse strict RFC 8259 JSON from UTF-8 bytes or text.

    Duplicate member names, trailing content, non-finite constants, and
    integers outside the interoperable range are rejected.
    """
    if isinstance(data, (bytes, bytearray)):
        if len(data) > max_bytes:
            raise StrictJSONError(f"JSON input exceeds {max_bytes} bytes")
        try:
            text = bytes(data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise StrictJSONError("JSON input is not valid UTF-8") from exc
    else:
        text = data
        if len(text.encode("utf-8")) > max_bytes:
            raise StrictJSONError(f"JSON input exceeds {max_bytes} bytes")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
        )
    except json.JSONDecodeError as exc:
        raise StrictJSONError(f"invalid JSON: {exc}") from exc
    except RecursionError as exc:
        raise StrictJSONError("JSON nesting is too deep") from exc
    validate_json(value, max_depth=max_depth)
    return value


def canonical_bytes(value: Any) -> bytes:
    """Return RFC 8785 canonical JSON octets for a JSON-compatible value."""
    validate_json(value)
    try:
        return rfc8785.dumps(value)
    except (rfc8785.FloatDomainError, ValueError, TypeError) as exc:
        raise CanonicalError(f"value cannot be canonicalized: {exc}") from exc


def canonical_text(value: Any) -> str:
    return canonical_bytes(value).decode("utf-8")


def sha256_digest(data: bytes) -> dict[str, str]:
    """Return a core ``Digest`` over exact bytes."""
    return {"alg": "sha256", "value": hashlib.sha256(data).hexdigest()}


def content_digest(value: Any) -> dict[str, str]:
    """Return a core ``Digest`` over a value's RFC 8785 canonical bytes."""
    return sha256_digest(canonical_bytes(value))


def record_body(record: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a record without only its top-level ``id`` member."""
    body = copy.deepcopy(dict(record))
    body.pop("id", None)
    return body


def record_body_digest(record: Mapping[str, Any]) -> dict[str, str]:
    """Digest the canonical record body used by record ids and evidence refs."""
    return content_digest(record_body(record))


def compute_record_id(record: Mapping[str, Any]) -> str:
    """Compute ``sha256:<hex>`` over the canonical record with only id removed."""
    digest = record_body_digest(record)
    return f"{digest['alg']}:{digest['value']}"


def verify_record_id(record: Mapping[str, Any]) -> bool:
    """Recompute a record id and compare it to the carried id."""
    carried = record.get("id")
    if not isinstance(carried, str) or not carried.startswith("sha256:"):
        return False
    try:
        return compute_record_id(record) == carried
    except CanonicalError:
        return False


def seal_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``record`` with its content-addressed id set."""
    sealed = copy.deepcopy(dict(record))
    computed = compute_record_id(sealed)
    existing = sealed.get("id")
    if existing is not None and existing != computed:
        raise IdError(f"record id mismatch: carried {existing!r}, computed {computed!r}")
    sealed["id"] = computed
    return sealed


def compute_policy_digest(policy: Mapping[str, Any]) -> dict[str, str]:
    """Digest a self-contained policy over exactly id, version, parameters."""
    return content_digest(
        {
            "id": policy["id"],
            "version": policy["version"],
            "parameters": policy["parameters"],
        }
    )


def normalise_json_bytes(value: Any) -> bytes:
    """Serialize deterministic on-disk JSON: indent 2, sorted keys, LF, newline."""
    validate_json(value)
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def normalise_json_text(value: Any) -> str:
    return normalise_json_bytes(value).decode("utf-8")

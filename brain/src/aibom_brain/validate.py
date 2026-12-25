"""Pinned-subset JSON Schema validation for brain records.

The validator executes only the keywords in :data:`PINNED_SUBSET`; any other
keyword anywhere in a schema document (including ``$schema``, ``title``,
``format``) raises :class:`UnsupportedSchemaError` before any record is
checked. Schema documents ship as package data under ``aibom_brain/schemas/``
and are loaded via :mod:`importlib.resources` — no schema rule is duplicated
in Python.
"""

import copy
import json
import re
from dataclasses import dataclass
from importlib import resources
from typing import Any

from aibom_brain.errors import UnsupportedSchemaError

__all__ = [
    "PINNED_SUBSET",
    "SchemaFinding",
    "UnsupportedSchemaError",
    "load_schema",
    "validate",
    "validate_import_input",
    "validate_proposal",
    "validate_proposal_input",
    "walk",
]

PINNED_SUBSET = frozenset(
    {
        "type",
        "required",
        "properties",
        "enum",
        "additionalProperties",
        "items",
        "minLength",
        "pattern",
    }
)

_TYPE_NAMES = frozenset({"object", "string", "array", "integer", "number", "boolean", "null"})


@dataclass(frozen=True)
class SchemaFinding:
    """One validation failure: a path into the record and a message."""

    path: str
    message: str


def _type_of(value: Any) -> str:
    return type(value).__name__


def _matches_type(type_name: str, value: Any) -> bool:
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "boolean":
        return isinstance(value, bool)
    return value is None  # "null"


def _precheck(schema: Any, path: str) -> None:
    """Reject any keyword or shape outside the pinned subset, at any depth."""
    if not isinstance(schema, dict):
        raise UnsupportedSchemaError(f"{path}: schema fragment must be an object")
    for key in schema:
        if key not in PINNED_SUBSET:
            raise UnsupportedSchemaError(f"{path}: unsupported keyword {key!r}")
    declared = schema.get("type")
    if declared is not None:
        names = declared if isinstance(declared, list) else [declared]
        for name in names:
            if not isinstance(name, str) or name not in _TYPE_NAMES:
                raise UnsupportedSchemaError(f"{path}: unsupported type {name!r}")
    required = schema.get("required")
    if required is not None and not (
        isinstance(required, list) and all(isinstance(key, str) for key in required)
    ):
        raise UnsupportedSchemaError(f"{path}: 'required' must be a list of strings")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict):
            raise UnsupportedSchemaError(f"{path}: 'properties' must be an object")
        for name, sub in properties.items():
            _precheck(sub, f"{path}.{name}")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise UnsupportedSchemaError(f"{path}: 'enum' must be an array")
    additional = schema.get("additionalProperties")
    if additional is not None and not isinstance(additional, bool):
        raise UnsupportedSchemaError(f"{path}: 'additionalProperties' must be a boolean")
    items = schema.get("items")
    if items is not None:
        _precheck(items, f"{path}.items")
    min_length = schema.get("minLength")
    if min_length is not None and not (
        isinstance(min_length, int) and not isinstance(min_length, bool) and min_length >= 0
    ):
        raise UnsupportedSchemaError(f"{path}: 'minLength' must be a non-negative integer")
    pattern = schema.get("pattern")
    if pattern is not None:
        if not isinstance(pattern, str):
            raise UnsupportedSchemaError(f"{path}: 'pattern' must be a string")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise UnsupportedSchemaError(f"{path}: invalid pattern {pattern!r}") from exc


def _validate(schema: dict[str, Any], value: Any, path: str, findings: list[SchemaFinding]) -> None:
    if "type" in schema:
        declared = schema["type"]
        names = declared if isinstance(declared, list) else [declared]
        if not any(_matches_type(name, value) for name in names):
            expected = " or ".join(names)
            findings.append(SchemaFinding(path, f"expected type {expected}, got {_type_of(value)}"))
            return
    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(entry) for entry in schema["enum"])
        findings.append(SchemaFinding(path, f"value not in enum [{allowed}]"))
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            minimum = schema["minLength"]
            findings.append(
                SchemaFinding(path, f"string shorter than minLength {minimum}: {len(value)}")
            )
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            findings.append(SchemaFinding(path, f"pattern {schema['pattern']!r} does not match"))
    elif isinstance(value, list):
        if "minLength" in schema and len(value) < schema["minLength"]:
            minimum = schema["minLength"]
            findings.append(
                SchemaFinding(path, f"expected at least {minimum} items, got {len(value)}")
            )
        if "items" in schema:
            for index, item in enumerate(value):
                _validate(schema["items"], item, f"{path}[{index}]", findings)
    elif isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                findings.append(SchemaFinding(path, f"missing required property {key!r}"))
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    findings.append(SchemaFinding(f"{path}.{key}", f"unexpected property {key!r}"))
        for key, sub in properties.items():
            if key in value:
                _validate(sub, value[key], f"{path}.{key}", findings)


def walk(schema: dict[str, Any], value: Any, path: str = "$") -> list[SchemaFinding]:
    """Validate ``value`` against ``schema``; fail closed on schema first."""
    _precheck(schema, path)
    findings: list[SchemaFinding] = []
    _validate(schema, value, path, findings)
    return findings


_SCHEMA_CACHE: dict[str, dict[str, Any]] = {}


def load_schema(name: str) -> dict[str, Any]:
    """Load a packaged schema document by name (e.g. ``"claim"``)."""
    try:
        schema = _SCHEMA_CACHE[name]
    except KeyError:
        file = resources.files("aibom_brain").joinpath("schemas", f"{name}.schema.json")
        schema = json.loads(file.read_text(encoding="utf-8"))
        _precheck(schema, name)
        _SCHEMA_CACHE[name] = schema
    return copy.deepcopy(schema)


def validate(record: dict[str, Any], schema_name: str) -> list[SchemaFinding]:
    """Validate a record against a named packaged schema."""
    return walk(load_schema(schema_name), record)


def validate_proposal(doc: dict[str, Any]) -> list[SchemaFinding]:
    """Validate a STORED proposal: base schema, then the kind-specific variant."""
    return _validate_proposal(doc, "proposal")


def validate_proposal_input(doc: dict[str, Any]) -> list[SchemaFinding]:
    """Validate a proposal BEFORE stamping: id/proposed_at optional (CLI owns both)."""
    return _validate_proposal(doc, "proposal-input")


def validate_import_input(doc: dict[str, Any]) -> list[SchemaFinding]:
    """Validate one ``brain import`` manifest row against import-input."""
    return validate(doc, "import-input")


def _validate_proposal(doc: dict[str, Any], base_name: str) -> list[SchemaFinding]:
    """Base schema plus the kind-specific variant; no schema rules in Python."""
    findings = validate(doc, base_name)
    kind = doc.get("kind")
    if kind in ("claim", "assessment"):
        findings = findings + validate(doc, f"proposal-{kind}")
    return findings

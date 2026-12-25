"""brain schema: emit a packaged record schema or the cli.json command contract."""

from __future__ import annotations

from typing import Any

from aibom_brain.validate import load_schema
from aibom_brain.verbs import STANDINGS

FORMAT_VERSION = "1.0.0"
KINDS = ("claim", "assessment", "proposal", "disposition", "cli")

_PROPOSAL_STATUSES = ("accepted", "returned", "pending")
_ROOT_FLAG = {"arg": "path", "required": False, "note": "default: $BRAIN_LEDGER_ROOT"}


def run(kind: str = "cli") -> Any:
    """Emit one schema document; ``cli`` emits the adopted cli.json contract."""
    if kind == "cli":
        return cli_contract()
    return load_schema(kind)


def cli_contract() -> dict[str, Any]:
    """The adopted cli.json shape: commands, enums extracted from schemas, exit codes."""
    assessment = load_schema("assessment")
    proposal = load_schema("proposal")
    disposition = load_schema("disposition")
    return {
        "format_version": FORMAT_VERSION,
        "commands": {
            "propose": _propose_cmd(),
            "list": _list_cmd(),
            "show": _show_cmd(),
            "export": _export_cmd(),
            "import": _import_cmd(),
            "lint": _lint_cmd(),
            "schema": _schema_cmd(),
            "accept": _accept_cmd(),
            "return": _return_cmd(),
        },
        "enums": {
            "assessment.verdict": _enum(assessment, ("properties", "verdict")),
            "proposal.kind": _enum(proposal, ("properties", "kind")),
            "proposal.verdict": _enum(
                load_schema("proposal-assessment"), ("properties", "verdict")
            ),
            "disposition.status": _enum(disposition, ("properties", "status")),
            "standing": list(STANDINGS),
            "proposal_status": list(_PROPOSAL_STATUSES),
        },
        "exit_codes": {
            "0": "ok; stdout carries the command payload",
            "1": 'unexpected crash; stderr carries {"error": ...}, stdout is empty',
            "2": "usage error (argparse or verb usage gate); no stdout",
            "3": "findings or validation refusal; stdout carries the findings envelope",
            "4": "not found: unknown id/prefix, missing root or record",
            "5": "conflict: id collision with different content, or refused transition",
        },
        "ids": {
            "pattern": "[cap]-[0-9a-f]{12}",
            "prefixes": {"claim": "c-", "assessment": "a-", "proposal": "p-"},
            "resolution": "prefixes must carry their type letter; ambiguous prefixes fail closed",
        },
    }


def _enum(schema: dict[str, Any], keys: tuple[str, ...]) -> list[Any]:
    """Extract an enum list from a schema document; the single source of truth."""
    node: Any = schema
    for key in keys:
        node = node[key]
    return list(node["enum"])


def _propose_cmd() -> dict[str, Any]:
    return {
        "args": [],
        "flags": {
            "--root": _ROOT_FLAG,
            "--file": {
                "arg": "string",
                "required": True,
                "note": "- reads the proposal from stdin",
            },
        },
        "stdout": {"created": "bool", "id": "string", "path": "string"},
    }


def _list_cmd() -> dict[str, Any]:
    return {
        "args": [],
        "flags": {
            "--root": _ROOT_FLAG,
            "--source": {"arg": "string"},
            "--standing": {"arg": "enum", "values": list(STANDINGS)},
            "--has-pending": {"arg": None},
            "--limit": {"arg": "int", "default": 50, "note": "0 = all"},
            "--offset": {"arg": "int", "default": 0},
        },
        "stdout": {
            "items": [
                {
                    "id": "string",
                    "statement": "string",
                    "standing": "enum:standing",
                    "pending": "bool",
                }
            ],
            "total": "int",
            "limit": "int",
            "offset": "int",
            "truncated": "bool",
        },
    }


def _show_cmd() -> dict[str, Any]:
    return {
        "args": [{"id-or-prefix": "string"}],
        "flags": {"--root": _ROOT_FLAG},
        "stdout": {
            "claim": "claim view: {claim, assessments, proposals}",
            "assessment": "assessment view: {assessment, claim}",
            "proposal": "proposal view: {proposal, status}",
        },
    }


def _export_cmd() -> dict[str, Any]:
    return {
        "args": [],
        "flags": {
            "--root": _ROOT_FLAG,
            "--format": {"arg": "enum", "values": ["json", "ndjson"], "default": "json"},
            "--kind": {
                "arg": "enum",
                "values": ["claims", "assessments", "proposals", "dispositions"],
                "note": "default emits all four kinds",
            },
        },
        "stdout": {
            "json": "document with all four kind arrays, records sorted by id",
            "ndjson": "one stored record per line in kind order",
        },
    }


def _lint_cmd() -> dict[str, Any]:
    return {
        "args": [],
        "flags": {"--root": _ROOT_FLAG},
        "stdout": {"ok": "bool", "count": "int", "findings": "finding list"},
    }


def _schema_cmd() -> dict[str, Any]:
    return {
        "args": [{"kind": {"arg": "enum", "values": list(KINDS), "default": "cli"}}],
        "flags": {},
        "stdout": "the schema or cli contract document",
    }


def _accept_cmd() -> dict[str, Any]:
    return {
        "args": [{"proposal-id": "string"}],
        "flags": {
            "--root": _ROOT_FLAG,
            "--reviewer": {"arg": "string"},
            "--yes": {"arg": None, "note": "required when stdin is not a TTY"},
        },
        "stdout": {"accepted": "id list", "written": "written record list"},
    }


def _import_cmd() -> dict[str, Any]:
    return {
        "args": [],
        "flags": {
            "--root": _ROOT_FLAG,
            "--file": {
                "arg": "string",
                "required": True,
                "note": "- reads NDJSON rows from stdin",
            },
            "--reviewer": {"arg": "string"},
            "--yes": {"arg": None, "note": "required when stdin is not a TTY"},
        },
        "stdout": {
            "count": "int",
            "created": "int",
            "skipped": "int",
            "records": "per-row created flags",
        },
    }


def _return_cmd() -> dict[str, Any]:
    return {
        "args": [{"proposal-id": "string"}],
        "flags": {
            "--root": _ROOT_FLAG,
            "--reviewer": {"arg": "string"},
            "--reason": {"arg": "string", "required": True},
            "--note": {"arg": "string", "required": True},
            "--yes": {"arg": None, "note": "required when stdin is not a TTY"},
        },
        "stdout": {"returned": "proposal id", "path": "disposition path"},
    }

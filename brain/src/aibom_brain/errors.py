"""Error taxonomy and the finding record shared by lint and refusal payloads.

Exit codes (SKILL rule: stdout parses on exit 3 and only 3 among nonzero codes):
0 ok; 1 unexpected crash; 2 usage (argparse only — never raised by library code);
3 findings / validation refusal (stdout carries the findings envelope); 4 not found;
5 conflict.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Finding:
    """One lint or validation finding.

    Envelope item: {"rule", "record_id", "path", "detail", "remediation"}.
    """

    rule: str
    record_id: str
    path: str
    detail: str
    remediation: str

    def to_json(self) -> dict[str, str]:
        return {
            "rule": self.rule,
            "record_id": self.record_id,
            "path": self.path,
            "detail": self.detail,
            "remediation": self.remediation,
        }


class BrainError(Exception):
    """Base class for brain errors. Carries the exit code the CLI must use."""

    exit_code = 1

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class OperationalError(BrainError):
    """Unexpected operational failure; caught by the top-level crash handler."""

    exit_code = 1


class RefusalError(BrainError):
    """Validation refusal (exit 3). Carries the findings payload for stdout."""

    exit_code = 3

    def __init__(self, message: str, findings: list[Finding]) -> None:
        super().__init__(message)
        self.findings = findings


class NotFoundError(BrainError):
    """Unknown id/prefix, ambiguous prefix, or missing root/record file."""

    exit_code = 4


class ConflictError(BrainError):
    """Id collision with different content, or a refused state transition."""

    exit_code = 5


class UnsupportedSchemaError(RefusalError):
    """Validator encountered a keyword outside the pinned schema subset."""

    def __init__(self, message: str, path: str = "") -> None:
        super().__init__(message, [Finding("L-SCHEMA-01", "", path, message, "")])

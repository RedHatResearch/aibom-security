"""Shared test helpers: fixtures, git scratch repos, record factories.

``conftest.py`` keeps this directory on sys.path, so test modules import
helpers as ``from helpers import ...`` (same mechanism as ``test_records``).
"""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

from pytest import CaptureFixture

from aibom_brain.ids import claim_id, proposal_id
from aibom_brain.jsonio import dumps_record

FROZEN = "2026-12-25T00:00:00Z"
SCHEMA_VERSION = "1.0.0"

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(root), **GIT_ENV},
        timeout=10,
    )


def git_init(root: Path) -> None:
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")


class FakeStdin(io.StringIO):
    """Minimal stdin stand-in: ``isatty()`` drives the TTY gate, ``read()`` feeds ``--file -``."""

    def __init__(self, is_tty: bool, text: str = "") -> None:
        super().__init__(text)
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


def out_json(capsys: CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out)


def assert_skill_rule(rc: int, capsys: CaptureFixture[str]) -> str:
    """SKILL rule: stdout parses on exit 3 and only exit 3 among nonzero codes."""
    captured = capsys.readouterr()
    if rc == 3:
        json.loads(captured.out)  # stdout must parse
    elif rc != 0:
        assert captured.out == ""
    return captured.out


# -- record factories ------------------------------------------------------


def make_claim(statement: str = "model X descends from Y") -> dict[str, Any]:
    return {
        "id": claim_id(
            {
                "statement": statement,
                "scope": "weights",
                "evidence": [{"source": "hf", "pin": "abc123"}],
                "schema_version": SCHEMA_VERSION,
            }
        ),
        "statement": statement,
        "scope": "weights",
        "evidence": [{"source": "hf", "pin": "abc123"}],
        "schema_version": SCHEMA_VERSION,
    }


def make_assessment(
    claim: str,
    verdict: str = "supported",
    supersedes: str | None = None,
    rid: str = "a-000000000001",
    from_proposal: str | None = None,
) -> dict[str, Any]:
    return {
        "id": rid,
        "claim": claim,
        "verdict": verdict,
        "supersedes": supersedes,
        "evidence": [{"source": "hf", "pin": "abc123"}],
        "reviewer": "human",
        "at": FROZEN,
        "note": "looks right",
        "from_proposal": from_proposal,
        "schema_version": SCHEMA_VERSION,
    }


def make_proposal_claim(
    statement: str = "model X descends from Y", pid: str | None = None
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "kind": "claim",
        "statement": statement,
        "scope": "weights",
        "evidence": [{"source": "hf", "pin": "abc123"}],
        "proposed_by": "harness/model-id",
        "proposed_at": FROZEN,
        "schema_version": SCHEMA_VERSION,
    }
    doc["id"] = pid or proposal_id(doc)
    return doc


def make_disposition(pid: str) -> dict[str, Any]:
    return {
        "proposal": pid,
        "status": "returned",
        "reviewer": "human",
        "at": FROZEN,
        "reason": "dup",
        "note": "already covered",
        "schema_version": SCHEMA_VERSION,
    }


def write(root: Path, dirname: str, record: dict[str, Any], name: str | None = None) -> Path:
    directory = root / dirname
    directory.mkdir(parents=True, exist_ok=True)
    key = name or str(record.get("id") or record.get("proposal"))
    path = directory / f"{key}.json"
    path.write_text(dumps_record(record), encoding="utf-8")
    return path

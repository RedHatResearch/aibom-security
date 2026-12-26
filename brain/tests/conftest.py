"""Shared fixtures for the brain test suite.

``helpers`` resolves via the workspace ``pythonpath`` (root pyproject.toml
``[tool.pytest.ini_options]``), same mechanism as ``verifier/tests``.
"""

import sys
from pathlib import Path

import pytest
from helpers import FakeStdin


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """A ledger root with only claims/; other record dirs are created on write."""
    (tmp_path / "claims").mkdir()
    return tmp_path


@pytest.fixture()
def no_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """stdin is not a TTY: commands without --yes must refuse."""
    monkeypatch.setattr(sys, "stdin", FakeStdin(False))


@pytest.fixture()
def tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """stdin is a TTY: the confirmation gate passes without --yes."""
    monkeypatch.setattr(sys, "stdin", FakeStdin(True))

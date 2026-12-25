"""Shared fixtures for the brain test suite.

``helpers`` resolves via the workspace ``pythonpath`` (root pyproject.toml
``[tool.pytest.ini_options]``), same mechanism as ``verifier/tests``.
"""

from pathlib import Path

import pytest


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """A ledger root with only claims/; other record dirs are created on write."""
    (tmp_path / "claims").mkdir()
    return tmp_path

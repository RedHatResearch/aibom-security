"""Assessment record authoring, deterministic generation, and verification.

Public entry points:
- ``pbench-records generate [--check]``
- ``pbench-records verify``
- ``python -m pbench.records ...``

The generated tree is self-contained and offline-verifiable. Fixtures are
written under ``records/fixtures/``; ``generate --check`` fails on drift or
orphaned files.
"""

from pbench.records.generate import main, verify

__all__ = ["main", "verify"]

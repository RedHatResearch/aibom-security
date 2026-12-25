"""Placeholder so pytest collects the brain package before the build lands.

Replaced by the real suite; asserts the workspace edit actually runs brain
tests rather than passing silently with zero collected.
"""

import aibom_brain


def test_package_imports() -> None:
    assert aibom_brain.__version__

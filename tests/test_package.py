"""Smoke tests for the package installation."""

import stitch


def test_version() -> None:
    """The package is importable and exposes a version string."""
    assert isinstance(stitch.__version__, str)

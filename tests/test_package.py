"""Smoke test: the package imports and exposes a version."""

import sln


def test_version() -> None:
    assert isinstance(sln.__version__, str)

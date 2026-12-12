"""Baseline package import test verifying CI test discovery."""

import src


def test_package_importable() -> None:
    """Confirm the root source package imports without external API credentials."""
    assert src.__doc__ is not None

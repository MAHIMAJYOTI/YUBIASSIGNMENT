"""Pytest defaults for the pricing and generator suites."""

from __future__ import annotations

from hypothesis import settings

settings.register_profile("phase1", max_examples=40, derandomize=True, deadline=None)
settings.load_profile("phase1")

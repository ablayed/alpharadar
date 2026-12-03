"""Register the P5C ``artifact`` marker (tests that verify freeze/rehearsal outputs)."""
from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "artifact: verifies files produced by the P5C freeze/rehearsal steps")


from _p5c_fixtures import p5c_template_world, p5c_tripwire, p5c_world  # noqa: E402,F401  (fixtures)

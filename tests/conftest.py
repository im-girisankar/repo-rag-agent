"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

# Path to the tiny sample repository used by all tests
SAMPLE_REPO = Path(__file__).parent / "fixtures" / "sample_repo"


@pytest.fixture(scope="session")
def sample_repo_path() -> Path:
    """Return the path to the sample fixture repository."""
    assert SAMPLE_REPO.exists(), f"Sample repo missing: {SAMPLE_REPO}"
    return SAMPLE_REPO

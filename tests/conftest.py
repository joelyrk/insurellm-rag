"""Shared pytest fixtures for deterministic, offline tests."""

import pytest

from insurellm.config import get_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    """Keep environment-based settings from leaking between tests."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

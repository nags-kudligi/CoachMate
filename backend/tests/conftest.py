"""
Shared pytest fixtures for CoachMate backend tests.
Sets required env vars before any app module is imported so pydantic-settings
does not raise ValidationError due to missing keys.
"""
import os
import pytest

# ── Provide dummy env vars so Settings() can be instantiated without a .env ──
os.environ.setdefault("GEMINI_API_KEY",       "test-gemini-key")
os.environ.setdefault("ANTHROPIC_API_KEY",    "test-anthropic-key")
os.environ.setdefault("OPENAI_API_KEY",       "test-openai-key")
os.environ.setdefault("SECRET_KEY",           "test-secret-key-32-chars-minimum!!")
os.environ.setdefault("CHROMA_PERSIST_DIRECTORY", "/tmp/test_chroma")
os.environ.setdefault("UPLOAD_DIR",           "/tmp/test_uploads")

import asyncio

@pytest.fixture(scope="session")
def event_loop():
    """Single event loop shared across the whole test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()

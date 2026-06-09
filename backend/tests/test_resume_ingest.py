"""
test_resume_ingest.py
=====================
Tests the ResumeRAGPipeline:
  1. A PDF or plain-text resume can be ingested and creates vector chunks.
  2. After ingestion, chunk count > 0 and get_user_resume_stats reports success.
  3. Deleting a resume removes all chunks.
  4. Extractive fallback question is non-empty when chunks exist.

Embeddings are mocked so tests run without a live Gemini key.
"""

import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── Minimal fake embedding that returns fixed-length vectors ──────────────────
class _FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 768 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 768


SAMPLE_RESUME_TEXT = """
John Smith
john.smith@email.com | (555) 123-4567

EXPERIENCE
Software Engineer — Acme Corp  01/2021 - 01/2023
  - Led migration of monolithic service to microservices using Python and Kubernetes
  - Reduced API latency by 40% through caching strategy with Redis
  - Mentored 3 junior engineers on code review practices

EDUCATION
B.S. Computer Science — State University  2017 - 2021

SKILLS
Python, FastAPI, PostgreSQL, Kubernetes, Redis, React
"""


@pytest.fixture
def resume_txt(tmp_path):
    """Create a plain-text resume file."""
    f = tmp_path / "resume.txt"
    f.write_text(SAMPLE_RESUME_TEXT)
    return str(f)


@pytest.fixture
def patched_pipeline(tmp_path):
    """
    Return a ResumeRAGPipeline with embeddings and LLM calls mocked so
    the test does not require real API keys.
    """
    chroma_dir = str(tmp_path / "chroma")
    os.makedirs(chroma_dir, exist_ok=True)

    from app.core import config as cfg
    original = cfg.settings.chroma_persist_directory
    cfg.settings.chroma_persist_directory = chroma_dir

    with patch("app.services.rag.resume_rag.GeminiEmbeddings", return_value=_FakeEmbeddings()), \
         patch("app.services.rag.resume_rag.ClaudeService") as mock_claude, \
         patch("app.services.rag.resume_rag.GeminiService") as mock_gemini:

        # _extract_resume_insights — return minimal dict
        mock_claude.return_value._chat = MagicMock(
            return_value='{"skills":["Python"],"experiences":["SWE at Acme"],"achievements":[],"education":"B.S. CS","strengths":[]}'
        )
        mock_gemini.return_value.generate_personalized_resume_question = AsyncMock(
            return_value="Tell me about your experience with Kubernetes."
        )

        from app.services.rag.resume_rag import ResumeRAGPipeline
        pipeline = ResumeRAGPipeline()
        yield pipeline

    cfg.settings.chroma_persist_directory = original


@pytest.mark.asyncio
async def test_resume_ingest_creates_chunks(patched_pipeline, resume_txt):
    """process_resume should succeed and create at least one chunk."""
    result = await patched_pipeline.process_resume(
        user_id="test_user_001",
        file_path=resume_txt,
    )
    assert result.get("success") is True, f"Ingest failed: {result.get('error')}"
    assert result.get("chunks_processed", 0) > 0, "Expected at least one chunk after ingest"


@pytest.mark.asyncio
async def test_resume_stats_after_ingest(patched_pipeline, resume_txt):
    """get_user_resume_stats should report chunk_count > 0 after ingestion."""
    await patched_pipeline.process_resume(user_id="test_user_002", file_path=resume_txt)
    stats = await patched_pipeline.get_user_resume_stats("test_user_002")
    assert stats.get("success") is True
    assert stats.get("chunk_count", 0) > 0, "chunk_count should be positive after ingest"


@pytest.mark.asyncio
async def test_resume_delete_removes_chunks(patched_pipeline, resume_txt):
    """After deleting a resume, chunk_count should be 0."""
    await patched_pipeline.process_resume(user_id="test_user_003", file_path=resume_txt)
    await patched_pipeline.delete_user_resume("test_user_003")
    stats = await patched_pipeline.get_user_resume_stats("test_user_003")
    assert stats.get("chunk_count", 0) == 0, "chunk_count should be 0 after delete"


@pytest.mark.asyncio
async def test_extractive_fallback_returns_question(patched_pipeline, resume_txt):
    """Extractive fallback should return a non-empty question when chunks exist."""
    await patched_pipeline.process_resume(user_id="test_user_004", file_path=resume_txt)
    result = patched_pipeline.generate_resume_extractive_fallback(
        user_id="test_user_004",
        company="Google",
        resume_slot=1,
    )
    assert result.get("success") is True
    assert result.get("question"), "Extractive fallback question should not be empty"
    assert len(result["question"]) > 20, "Question is suspiciously short"

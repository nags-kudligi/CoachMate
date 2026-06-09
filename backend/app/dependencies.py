"""
Dependency injection functions for FastAPI routes.
This module prevents circular imports by providing factory functions.
"""

from functools import lru_cache
from app.services.memory.memory_manager import MemoryManager
from app.services.rag.rag_pipeline import RAGPipeline
from app.core.config import settings

@lru_cache()
def get_memory_manager() -> MemoryManager:
    """Factory function to create MemoryManager instance."""
    return MemoryManager()

@lru_cache()
def get_rag_pipeline() -> RAGPipeline:
    """Factory function to create RAGPipeline instance."""
    return RAGPipeline()

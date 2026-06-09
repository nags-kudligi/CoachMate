"""
Gemini embedding model for LangChain Chroma stores (replaces OpenAI embeddings).
Uses google-generativeai embed_content with batching.
"""

from typing import List, Optional

import google.generativeai as genai
from langchain_core.embeddings import Embeddings

from app.core.config import settings

_BATCH_SIZE = 100


class GeminiEmbeddings(Embeddings):
    """LangChain Embeddings implementation backed by Google Generative AI."""

    def __init__(self, model: Optional[str] = None) -> None:
        self.model = model or settings.gemini_embedding_model
        genai.configure(api_key=settings.gemini_api_key)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        normalized = [t if (t or "").strip() else " " for t in texts]
        out: List[List[float]] = []
        for i in range(0, len(normalized), _BATCH_SIZE):
            batch = normalized[i : i + _BATCH_SIZE]
            result = genai.embed_content(model=self.model, content=batch)
            emb = result.get("embedding")
            if not emb:
                raise RuntimeError("Gemini embed_content returned no embedding payload")
            if isinstance(emb[0], list):
                out.extend(emb)
            else:
                out.append(emb)
        return out

    def embed_query(self, text: str) -> List[float]:
        t = text if (text or "").strip() else " "
        result = genai.embed_content(model=self.model, content=t)
        return result["embedding"]

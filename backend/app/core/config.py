from pydantic_settings import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    # Gemini Configuration (Primary)
    gemini_api_key: str
    gemini_model: str = "gemini-1.5-flash"  # Free tier model
    # text-embedding-004 was retired from the Gemini API; use gemini-embedding-001
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # Claude Configuration (Fallback)
    anthropic_api_key: str
    claude_model: str = "claude-3-sonnet-20240229"

    # OpenAI Configuration (Backup/Fallback — chat/eval; not used for embeddings)
    openai_api_key: str
    openai_model: str = "gpt-3.5-turbo"
    openai_embedding_model: str = "text-embedding-3-small"

    # Vector Database (collection names include _gemini — new index vs legacy OpenAI embeddings)
    chroma_persist_directory: str = "./data/chroma"
    chroma_collection_name: str = "behavioral_coaching_gemini"
    chroma_company_knowledge_collection: str = "company_knowledge_gemini"
    chroma_user_resumes_collection: str = "user_resumes_gemini"
    
    # File Storage
    upload_dir: str = "./data/uploads"
    max_file_size: int = 10485760  # 10MB
    
    # Database
    database_url: str = "sqlite:///./behavioral_coaching.db"
    
    # Redis
    redis_url: str = "redis://localhost:6379"
    
    # Application
    secret_key: str
    debug: bool = False
    cors_origins: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    
    # Logging
    log_level: str = "INFO"
    
    # RAG Settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_retrieved_docs: int = 5
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()

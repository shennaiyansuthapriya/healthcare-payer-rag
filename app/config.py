from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App
    app_env: Literal["development", "testing", "production"] = "development"
    app_name: str = "healthcare-payer-rag"
    app_version: str = "1.0.0"
    secret_key: str = "dev-secret-key"
    debug: bool = True

    # OpenAI
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = "gpt-4o-2024-08-06"
    openai_embedding_model: str = "text-embedding-3-large"
    openai_temperature: float = 0.0

    # Cohere
    cohere_api_key: str = Field(default="", alias="COHERE_API_KEY")
    cohere_rerank_model: str = "rerank-english-v3.0"
    cohere_rerank_top_n: int = 5

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection_policies: str = "payer_policies"
    qdrant_collection_criteria: str = "clinical_criteria"
    qdrant_vector_size: int = 3072  # text-embedding-3-large dimension

    # Database
    database_url: str = "postgresql+asyncpg://payer_user:payer_pass@localhost:5435/healthcare_rag_db"
    sync_database_url: str = "postgresql://payer_user:payer_pass@localhost:5435/healthcare_rag_db"

    # Redis
    redis_url: str = "redis://localhost:6381/0"

    # RAG
    retrieval_top_k: int = 10
    rerank_top_n: int = 5
    chunk_size: int = 512
    chunk_overlap: int = 64

    # CORS
    allowed_origins: str = "http://localhost:3000,http://localhost:8001"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()

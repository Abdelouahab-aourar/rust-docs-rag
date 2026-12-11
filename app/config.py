from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Rust Docs RAG"
    app_version: str = "0.1.0"
    debug: bool = False
    api_prefix: str = "/api"
    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    # Pinecone serverless index. PINECONE_API_KEY is required.
    pinecone_api_key: str | None = None
    pinecone_index: str = "rust-docs"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Local embedding models (FastEmbed).
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    embedding_batch_size: int = 32
    cache_dir: str = "data/models"

    # Retrieval.
    retrieval_top_k: int = 20
    # Convex combination of the hybrid query: alpha * dense + (1 - alpha) * sparse.
    # Higher favors semantic similarity, lower favors keyword matching. Must be > 0
    # because a dense Pinecone index rejects a query without a dense vector.
    hybrid_alpha: float = Field(default=0.5, gt=0.0, le=1.0)
    # Measured on data/eval_dataset.json: a small cross-encoder improves Recall@5
    # and Hit@5 over hybrid retrieval alone, while a larger one was slower and worse.
    rerank_enabled: bool = True
    rerank_model: str = "ms-marco-TinyBERT-L-2-v2"
    rerank_top_n: int = 6
    max_context_chars: int = 12_000

    # LLM (OpenAI-compatible).
    llm_base_url: str | None = None
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1200
    llm_timeout_seconds: float = 60.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key or self.llm_base_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()

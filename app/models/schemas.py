from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["book", "rustdoc", "markdown"]


class DocumentChunk(BaseModel):
    """One atomic, citable unit of documentation."""

    text: str
    title: str
    url: str
    source_type: SourceType = "markdown"
    doc_id: str
    section: str | None = None
    path: str | None = None
    crate: str | None = None
    version: str | None = None
    order: int = 0
    chunk_id: str | None = None


class SearchFilters(BaseModel):
    source_types: list[SourceType] | None = None
    crate: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=6, ge=1, le=20)
    rerank: bool = True
    filters: SearchFilters | None = None


class SearchHit(BaseModel):
    chunk_id: str
    text: str
    title: str
    url: str
    source_type: str
    section: str | None = None
    doc_id: str
    path: str | None = None
    crate: str | None = None
    version: str | None = None
    score: float = 0.0
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
    took_ms: float


class Citation(BaseModel):
    index: int
    chunk_id: str
    title: str
    url: str
    snippet: str
    source_type: str
    section: str | None = None
    score: float | None = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8_000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4_000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: SearchFilters | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    took_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    collection: str
    collection_exists: bool
    indexed_chunks: int
    llm_configured: bool
    rerank_enabled: bool

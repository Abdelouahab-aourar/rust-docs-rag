"""Hybrid retrieval over Qdrant: dense + sparse prefetch fused with RRF."""

from __future__ import annotations

import asyncio
import logging
import re

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingestion.indexer import DENSE_VECTOR, SPARSE_VECTOR, EmbeddingProvider
from app.models.schemas import SearchFilters, SearchHit

logger = logging.getLogger(__name__)

# The corpus is entirely Rust documentation, so question filler and domain words
# add noise to both dense and lexical matching.
QUERY_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "doing", "how", "what", "why", "when", "where",
        "which", "who", "whom", "i", "me", "my", "we", "our", "you", "your",
        "it", "its", "this", "that", "these", "those", "can", "could", "should",
        "would", "will", "shall", "may", "might", "must", "please", "tell",
        "explain", "show", "give", "about", "of", "for", "to", "in", "on",
        "at", "by", "with", "from", "and", "or", "but", "if", "then", "than",
        "as", "so", "such", "rust", "rustlang", "rust-lang", "official",
        "documentation", "docs", "book",
    }
)


def normalize_query(query: str) -> str:
    """Drop question filler and corpus-wide words, keeping code-like tokens."""
    tokens = []
    for token in query.split():
        cleaned = token.strip("?!.,;:()[]{}\"'").lower()
        cleaned = re.sub(r"['’]s$", "", cleaned)
        if cleaned in QUERY_STOPWORDS:
            continue
        tokens.append(cleaned or token)
    normalized = " ".join(tokens).strip()
    return normalized or query.strip()


class HybridSearcher:
    def __init__(
        self,
        settings: Settings,
        client: QdrantClient,
        embeddings: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.client = client
        self.embeddings = embeddings
        self.collection = settings.qdrant_collection

    async def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        top_k = top_k or self.settings.rerank_top_n
        candidate_limit = max(self.settings.retrieval_top_k, top_k * 4)
        return await asyncio.to_thread(self._search_sync, query, candidate_limit, filters)

    def _search_sync(
        self,
        query: str,
        limit: int,
        filters: SearchFilters | None,
    ) -> list[SearchHit]:
        query = normalize_query(query)
        dense_vector, sparse_vector = self.embeddings.embed_query(query)
        query_filter = self._build_filter(filters)

        try:
            response = self.client.query_points(
                collection_name=self.collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using=DENSE_VECTOR,
                        limit=limit,
                    ),
                    models.Prefetch(
                        query=sparse_vector,
                        using=SPARSE_VECTOR,
                        limit=limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
            points = response.points
        except Exception as exc:
            logger.warning("Hybrid query failed (%s); falling back to dense search", exc)
            response = self.client.query_points(
                collection_name=self.collection,
                query=dense_vector,
                using=DENSE_VECTOR,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
            points = response.points

        hits: list[SearchHit] = []
        for point in points:
            payload = point.payload or {}
            text = payload.get("text") or ""
            if not text:
                continue
            hits.append(
                SearchHit(
                    chunk_id=str(point.id),
                    text=text,
                    title=payload.get("title") or "Untitled",
                    url=payload.get("url") or "",
                    source_type=payload.get("source_type") or "markdown",
                    section=payload.get("section"),
                    doc_id=payload.get("doc_id") or "",
                    path=payload.get("path"),
                    crate=payload.get("crate"),
                    version=payload.get("version"),
                    score=float(point.score or 0.0),
                )
            )
        return hits

    @staticmethod
    def _build_filter(filters: SearchFilters | None) -> models.Filter | None:
        if not filters:
            return None
        must: list[models.Condition] = []
        if filters.source_types:
            must.append(
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchAny(any=list(filters.source_types)),
                )
            )
        if filters.crate:
            must.append(
                models.FieldCondition(
                    key="crate",
                    match=models.MatchValue(value=filters.crate),
                )
            )
        return models.Filter(must=must) if must else None

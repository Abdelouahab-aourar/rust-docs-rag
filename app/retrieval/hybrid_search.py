"""Hybrid retrieval over Pinecone: one query with dense and sparse vectors."""

from __future__ import annotations

import asyncio
import logging
import re

from pinecone import Pinecone

from app.config import Settings
from app.ingestion.indexer import EmbeddingProvider, SparseVector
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


def hybrid_scale(
    dense: list[float],
    sparse: SparseVector,
    alpha: float,
) -> tuple[list[float], SparseVector]:
    """Convex combination of both signals, as Pinecone documents for hybrid search.

    Pinecone stores raw values and combines them in a single dot product, so the
    weighting is applied to the query vectors: ``alpha * dense + (1 - alpha) * sparse``.
    A dense index rejects queries without a dense vector, so ``alpha`` must be > 0.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"hybrid_alpha must be in (0, 1], got {alpha}")
    return (
        [value * alpha for value in dense],
        SparseVector(
            indices=sparse.indices,
            values=[value * (1.0 - alpha) for value in sparse.values],
        ),
    )


def matches_to_hits(matches) -> list[SearchHit]:
    """Convert Pinecone matches to SearchHits, skipping payloads without text."""
    hits: list[SearchHit] = []
    for match in matches or []:
        metadata = match.metadata or {}
        text = metadata.get("text") or ""
        if not text:
            continue
        hits.append(
            SearchHit(
                chunk_id=str(match.id),
                text=text,
                title=metadata.get("title") or "Untitled",
                url=metadata.get("url") or "",
                source_type=metadata.get("source_type") or "markdown",
                section=metadata.get("section"),
                doc_id=metadata.get("doc_id") or "",
                path=metadata.get("path"),
                crate=metadata.get("crate"),
                version=metadata.get("version"),
                score=float(match.score or 0.0),
            )
        )
    return hits


class HybridSearcher:
    def __init__(
        self,
        settings: Settings,
        client: Pinecone,
        embeddings: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.client = client
        self.embeddings = embeddings
        self.index_name = settings.pinecone_index
        self._index = None

    @property
    def index(self):
        """Data-plane client, resolved on first use and cached."""
        if self._index is None:
            self._index = self.client.index(name=self.index_name)
        return self._index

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
        scaled_dense, scaled_sparse = hybrid_scale(
            dense_vector, sparse_vector, self.settings.hybrid_alpha
        )

        try:
            response = self.index.query(
                vector=scaled_dense,
                sparse_vector={
                    "indices": scaled_sparse.indices,
                    "values": scaled_sparse.values,
                },
                top_k=limit,
                filter=query_filter,
                include_metadata=True,
            )
        except Exception as exc:
            logger.warning("Hybrid query failed (%s); falling back to dense-only", exc)
            response = self.index.query(
                vector=dense_vector,
                top_k=limit,
                filter=query_filter,
                include_metadata=True,
            )

        return matches_to_hits(response.matches)[:limit]

    @staticmethod
    def _build_filter(filters: SearchFilters | None) -> dict | None:
        if not filters:
            return None
        query_filter: dict = {}
        if filters.source_types:
            query_filter["source_type"] = {"$in": list(filters.source_types)}
        if filters.crate:
            query_filter["crate"] = {"$eq": filters.crate}
        return query_filter or None

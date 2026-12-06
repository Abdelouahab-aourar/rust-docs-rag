"""Dense + sparse embedding generation and Qdrant indexing."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.models.schemas import DocumentChunk

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Connect to a Qdrant server or fall back to embedded on-disk mode."""
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=30,
        )
    Path(settings.qdrant_local_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=settings.qdrant_local_path)


class EmbeddingProvider:
    """Lazily loaded FastEmbed dense and sparse models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._dense = None
        self._sparse = None
        self._dimension: int | None = None
        self._lock = threading.RLock()

    def _ensure_loaded(self) -> None:
        if self._dense is not None and self._sparse is not None:
            return
        with self._lock:
            if self._dense is not None and self._sparse is not None:
                return
            from fastembed import SparseTextEmbedding, TextEmbedding

            logger.info("Loading dense model %s", self.settings.dense_model)
            self._dense = TextEmbedding(
                model_name=self.settings.dense_model,
                cache_dir=self.settings.cache_dir,
            )
            logger.info("Loading sparse model %s", self.settings.sparse_model)
            self._sparse = SparseTextEmbedding(
                model_name=self.settings.sparse_model,
                cache_dir=self.settings.cache_dir,
            )

    @property
    def dense(self):
        self._ensure_loaded()
        return self._dense

    @property
    def sparse(self):
        self._ensure_loaded()
        return self._sparse

    @property
    def loaded(self) -> bool:
        return self._dense is not None and self._sparse is not None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            with self._lock:
                if self._dimension is None:
                    probe = next(iter(self.dense.embed(["dimension probe"])))
                    self._dimension = len(probe)
        return self._dimension

    def embed_documents(
        self, texts: Sequence[str]
    ) -> tuple[list[list[float]], list[models.SparseVector]]:
        with self._lock:
            dense_vectors = [
                vector.tolist()
                for vector in self.dense.embed(
                    texts, batch_size=self.settings.embedding_batch_size
                )
            ]
            sparse_vectors = [
                models.SparseVector(
                    indices=embedding.indices.tolist(),
                    values=embedding.values.tolist(),
                )
                for embedding in self.sparse.embed(
                    texts, batch_size=self.settings.embedding_batch_size
                )
            ]
        return dense_vectors, sparse_vectors

    def embed_query(self, query: str) -> tuple[list[float], models.SparseVector]:
        with self._lock:
            dense = next(iter(self.dense.query_embed(query))).tolist()
            sparse = next(iter(self.sparse.query_embed(query)))
            sparse_vector = models.SparseVector(
                indices=sparse.indices.tolist(),
                values=sparse.values.tolist(),
            )
        return dense, sparse_vector


def embedding_text(chunk: DocumentChunk) -> str:
    """Text that is embedded, enriched with the heading breadcrumb."""
    header = chunk.title
    if chunk.section and chunk.section != chunk.title:
        header = f"{chunk.title} > {chunk.section}"
    return f"{header}\n\n{chunk.text}" if header else chunk.text


def chunk_uuid(chunk: DocumentChunk) -> str:
    if chunk.chunk_id:
        return chunk.chunk_id
    key = f"{chunk.source_type}|{chunk.doc_id}|{chunk.url}|{chunk.order}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def chunk_payload(chunk: DocumentChunk) -> dict:
    return {
        "text": chunk.text,
        "title": chunk.title,
        "url": chunk.url,
        "source_type": chunk.source_type,
        "section": chunk.section,
        "doc_id": chunk.doc_id,
        "path": chunk.path,
        "crate": chunk.crate,
        "version": chunk.version,
        "order": chunk.order,
    }


class Indexer:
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

    def collection_exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection))

    def count(self) -> int:
        if not self.collection_exists():
            return 0
        return int(self.client.count(self.collection, exact=True).count)

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.collection_exists()
        if recreate and exists:
            logger.info("Recreating collection %s", self.collection)
            self.client.delete_collection(self.collection)
            exists = False
        if exists:
            return

        dimension = self.embeddings.dimension
        logger.info("Creating collection %s (dense dim=%s)", self.collection, dimension)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR: models.SparseVectorParams(),
            },
        )
        for field in ("doc_id", "source_type", "crate"):
            if not self.settings.qdrant_url:
                # Embedded Qdrant ignores payload indexes and warns loudly.
                break
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception as exc:  # local mode may not persist indexes
                logger.debug("Could not create payload index %s: %s", field, exc)

    def delete_doc_ids(self, doc_ids: Iterable[str]) -> None:
        doc_ids = sorted({doc_id for doc_id in doc_ids if doc_id})
        if not doc_ids or not self.collection_exists():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchAny(any=doc_ids),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def upsert(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        delete_existing: bool = True,
        batch_size: int = 64,
    ) -> int:
        if not chunks:
            return 0

        self.ensure_collection()
        if delete_existing:
            self.delete_doc_ids(chunk.doc_id for chunk in chunks)

        total = len(chunks)
        for offset in range(0, total, batch_size):
            batch = chunks[offset : offset + batch_size]
            texts = [embedding_text(chunk) for chunk in batch]
            dense_vectors, sparse_vectors = self.embeddings.embed_documents(texts)

            points = [
                models.PointStruct(
                    id=chunk_uuid(chunk),
                    vector={
                        DENSE_VECTOR: dense_vectors[index],
                        SPARSE_VECTOR: sparse_vectors[index],
                    },
                    payload=chunk_payload(chunk),
                )
                for index, chunk in enumerate(batch)
            ]
            self.client.upsert(
                collection_name=self.collection,
                points=points,
                wait=True,
            )
            logger.info("Indexed %s/%s chunks", min(offset + batch_size, total), total)

        return total

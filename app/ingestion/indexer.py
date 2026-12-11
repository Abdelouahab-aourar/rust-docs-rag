"""Dense + sparse embedding generation and Pinecone indexing."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from pinecone import Pinecone, ServerlessSpec
from pinecone.errors import NotFoundError

from app.config import Settings
from app.models.schemas import DocumentChunk

logger = logging.getLogger(__name__)

READY_TIMEOUT_SECONDS = 180
READY_POLL_SECONDS = 2
DEFAULT_NAMESPACE = ""


@dataclass(frozen=True)
class SparseVector:
    """Sparse term weights, stored alongside the dense vector in Pinecone."""

    indices: list[int]
    values: list[float]


def create_pinecone_client(settings: Settings) -> Pinecone:
    """Connect to Pinecone."""
    if not settings.pinecone_api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is required. Create an API key in the Pinecone console, "
            "then set PINECONE_API_KEY and PINECONE_INDEX in .env."
        )
    return Pinecone(api_key=settings.pinecone_api_key)


def index_exists(client: Pinecone, name: str) -> bool:
    return bool(client.has_index(name))


def count_vectors(client: Pinecone, name: str) -> int:
    """Total vector count for an index, or 0 when the index is missing."""
    if not index_exists(client, name):
        return 0
    stats = client.index(name=name).describe_index_stats()
    return int(stats.total_vector_count or 0)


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
    def dimension(self) -> int:
        if self._dimension is None:
            with self._lock:
                if self._dimension is None:
                    probe = next(iter(self.dense.embed(["dimension probe"])))
                    self._dimension = len(probe)
        return self._dimension

    def embed_documents(
        self, texts: Sequence[str]
    ) -> tuple[list[list[float]], list[SparseVector]]:
        with self._lock:
            dense_vectors = [
                vector.tolist()
                for vector in self.dense.embed(
                    texts, batch_size=self.settings.embedding_batch_size
                )
            ]
            sparse_vectors = [
                SparseVector(
                    indices=embedding.indices.tolist(),
                    values=embedding.values.tolist(),
                )
                for embedding in self.sparse.embed(
                    texts, batch_size=self.settings.embedding_batch_size
                )
            ]
        return dense_vectors, sparse_vectors

    def embed_query(self, query: str) -> tuple[list[float], SparseVector]:
        with self._lock:
            dense = next(iter(self.dense.query_embed(query))).tolist()
            sparse = next(iter(self.sparse.query_embed(query)))
            sparse_vector = SparseVector(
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
    """Metadata stored with the vector. Pinecone rejects null values."""
    payload = {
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
    return {key: value for key, value in payload.items() if value is not None}


def _wait_until(predicate, *, description: str) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(READY_POLL_SECONDS)
    raise RuntimeError(f"Timed out after {READY_TIMEOUT_SECONDS}s waiting for {description}.")


class Indexer:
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
        """Data-plane client, resolved once the index exists."""
        if self._index is None:
            self._index = self.client.index(name=self.index_name)
        return self._index

    def collection_exists(self) -> bool:
        return index_exists(self.client, self.index_name)

    def count(self) -> int:
        return count_vectors(self.client, self.index_name)

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.collection_exists()
        if recreate and exists:
            logger.info("Recreating index %s", self.index_name)
            self.client.delete_index(self.index_name)
            self._index = None
            _wait_until(
                lambda: not self.collection_exists(),
                description=f"deletion of index '{self.index_name}'",
            )
            exists = False
        if exists:
            return

        dimension = self.embeddings.dimension
        logger.info(
            "Creating index %s (dense dim=%s, metric=dotproduct, cloud=%s, region=%s)",
            self.index_name,
            dimension,
            self.settings.pinecone_cloud,
            self.settings.pinecone_region,
        )
        self.client.create_index(
            name=self.index_name,
            dimension=dimension,
            metric="dotproduct",
            spec=ServerlessSpec(
                cloud=self.settings.pinecone_cloud,
                region=self.settings.pinecone_region,
            ),
        )
        _wait_until(self._is_ready, description=f"index '{self.index_name}' to become ready")
        self._index = None

    def _is_ready(self) -> bool:
        try:
            return bool(self.client.describe_index(self.index_name).status.ready)
        except Exception as exc:
            logger.debug("Index %s is not ready yet: %s", self.index_name, exc)
            return False

    def _namespace_vector_count(self) -> int:
        """Vectors in the default namespace, 0 when it does not exist yet."""
        stats = self.index.describe_index_stats()
        namespaces = stats.namespaces or {}
        summary = namespaces.get(DEFAULT_NAMESPACE)
        return int(summary.vector_count) if summary else 0

    def delete_doc_ids(self, doc_ids: Iterable[str]) -> None:
        doc_ids = sorted({doc_id for doc_id in doc_ids if doc_id})
        if not doc_ids or not self.collection_exists():
            return
        # Pinecone creates a namespace on first write and removes it when the last
        # vector is deleted; deleting from a missing namespace raises a 404.
        if self._namespace_vector_count() == 0:
            logger.debug("Namespace %r is empty; nothing to delete", DEFAULT_NAMESPACE)
            return
        try:
            self.index.delete(filter={"doc_id": {"$in": doc_ids}})
        except NotFoundError as exc:
            logger.debug("Namespace disappeared before delete: %s", exc)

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

            vectors = [
                {
                    "id": chunk_uuid(chunk),
                    "values": dense_vectors[index],
                    "sparse_values": {
                        "indices": sparse_vectors[index].indices,
                        "values": sparse_vectors[index].values,
                    },
                    "metadata": chunk_payload(chunk),
                }
                for index, chunk in enumerate(batch)
            ]
            self.index.upsert(vectors=vectors)
            logger.info("Indexed %s/%s chunks", min(offset + batch_size, total), total)

        return total

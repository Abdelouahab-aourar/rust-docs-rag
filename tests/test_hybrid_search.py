from types import SimpleNamespace

import pytest

from app.config import Settings
from app.ingestion.indexer import SparseVector
from app.models.schemas import SearchFilters
from app.retrieval.hybrid_search import (
    HybridSearcher,
    hybrid_scale,
    matches_to_hits,
)


def test_hybrid_scale_applies_the_convex_combination():
    dense, sparse = hybrid_scale(
        [0.5, -0.5],
        SparseVector(indices=[1, 2], values=[2.0, 4.0]),
        alpha=0.25,
    )

    assert dense == pytest.approx([0.125, -0.125])
    assert sparse.indices == [1, 2]
    assert sparse.values == pytest.approx([1.5, 3.0])


def test_hybrid_scale_alpha_one_keeps_only_the_dense_signal():
    dense, sparse = hybrid_scale([1.0, 0.0], SparseVector([1], [3.0]), alpha=1.0)

    assert dense == pytest.approx([1.0, 0.0])
    assert sparse.values == pytest.approx([0.0])


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5])
def test_hybrid_scale_rejects_invalid_alpha(alpha: float):
    with pytest.raises(ValueError):
        hybrid_scale([1.0], SparseVector([1], [1.0]), alpha=alpha)


def test_build_filter_maps_to_pinecone_operators():
    filters = SearchFilters(source_types=["book", "rustdoc"], crate="serde")

    assert HybridSearcher._build_filter(filters) == {
        "source_type": {"$in": ["book", "rustdoc"]},
        "crate": {"$eq": "serde"},
    }


def test_build_filter_is_none_without_filters():
    assert HybridSearcher._build_filter(None) is None
    assert HybridSearcher._build_filter(SearchFilters()) is None


def test_matches_to_hits_maps_metadata_and_skips_empty_text():
    matches = [
        SimpleNamespace(
            id="chunk-1",
            score=0.42,
            metadata={
                "text": "Use `let mut`.",
                "title": "Variables",
                "url": "https://doc.rust-lang.org/book/ch03-01.html",
                "source_type": "book",
                "section": "Mutability",
                "doc_id": "book/ch03-01",
            },
        ),
        SimpleNamespace(id="chunk-2", score=0.3, metadata={"title": "No text"}),
    ]

    hits = matches_to_hits(matches)

    assert len(hits) == 1
    assert hits[0].chunk_id == "chunk-1"
    assert hits[0].section == "Mutability"
    assert hits[0].score == pytest.approx(0.42)
    assert hits[0].path is None


class FakeEmbeddings:
    def embed_query(self, query: str) -> tuple[list[float], SparseVector]:
        return [1.0, 2.0], SparseVector(indices=[3, 4], values=[2.0, 6.0])


class RecordingIndex:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            matches=[
                SimpleNamespace(
                    id="chunk-1",
                    score=0.5,
                    metadata={"text": "answer", "title": "T", "source_type": "book"},
                )
            ]
        )


class FakePinecone:
    def __init__(self, index: RecordingIndex) -> None:
        self._index = index

    def index(self, *, name: str) -> RecordingIndex:
        return self._index


def make_searcher(alpha: float) -> tuple[HybridSearcher, RecordingIndex]:
    index = RecordingIndex()
    settings = Settings(
        pinecone_api_key="test",
        pinecone_index="rust-docs",
        hybrid_alpha=alpha,
        retrieval_top_k=20,
    )
    return HybridSearcher(settings, FakePinecone(index), FakeEmbeddings()), index


def test_search_sends_one_hybrid_query_with_both_vectors():
    searcher, index = make_searcher(alpha=0.5)

    hits = searcher._search_sync("How do I use a variable?", 10, None)

    assert len(index.calls) == 1
    call = index.calls[0]
    assert call["vector"] == pytest.approx([0.5, 1.0])
    assert call["sparse_vector"] == {
        "indices": [3, 4],
        "values": pytest.approx([1.0, 3.0]),
    }
    assert call["top_k"] == 10
    assert call["include_metadata"] is True
    assert [hit.chunk_id for hit in hits] == ["chunk-1"]


def test_search_sends_named_filters():
    searcher, index = make_searcher(alpha=0.5)

    searcher._search_sync(
        "struct", 5, SearchFilters(source_types=["book"], crate="serde")
    )

    assert index.calls[0]["filter"] == {
        "source_type": {"$in": ["book"]},
        "crate": {"$eq": "serde"},
    }


class FailingThenSucceedingIndex(RecordingIndex):
    def query(self, **kwargs):
        if "sparse_vector" in kwargs:
            self.calls.append(kwargs)
            raise RuntimeError("hybrid unavailable")
        return super().query(**kwargs)


def test_search_falls_back_to_dense_only_when_hybrid_fails():
    index = FailingThenSucceedingIndex()
    settings = Settings(pinecone_api_key="test", pinecone_index="rust-docs")
    searcher = HybridSearcher(settings, FakePinecone(index), FakeEmbeddings())

    hits = searcher._search_sync("variable", 5, None)

    assert len(index.calls) == 2
    assert "sparse_vector" not in index.calls[1]
    assert index.calls[1]["vector"] == [1.0, 2.0]
    assert [hit.chunk_id for hit in hits] == ["chunk-1"]

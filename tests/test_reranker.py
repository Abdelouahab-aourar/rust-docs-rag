from app.config import Settings
from app.models.schemas import SearchHit
from app.retrieval.reranker import Reranker


def make_hit(index: int, title: str) -> SearchHit:
    return SearchHit(
        chunk_id=f"chunk-{index}",
        text=f"body {index}",
        title=title,
        url=f"https://example.com/{index}",
        source_type="book",
        doc_id="doc.md",
        score=1.0 / index,
    )


def test_rerank_returns_hybrid_order_when_model_is_unavailable():
    reranker = Reranker(Settings(rerank_enabled=True))
    reranker._failed = True
    hits = [make_hit(1, "First"), make_hit(2, "Second")]

    assert reranker._rerank_sync("query", hits) == hits


async def test_rerank_disabled_truncates_without_loading_model():
    reranker = Reranker(Settings(rerank_enabled=False))
    hits = [make_hit(index, f"Hit {index}") for index in range(1, 6)]

    result = await reranker.rerank("query", hits, top_n=3)

    assert [hit.chunk_id for hit in result] == ["chunk-1", "chunk-2", "chunk-3"]
    assert reranker._ranker is None

from types import SimpleNamespace

from app.config import Settings
from app.ingestion.indexer import Indexer


class FakeIndex:
    def __init__(self, namespaces: dict[str, int]) -> None:
        self.namespaces = namespaces
        self.deletes: list[dict] = []
        self.stats_calls = 0

    def describe_index_stats(self):
        self.stats_calls += 1
        return SimpleNamespace(
            namespaces={
                name: SimpleNamespace(vector_count=count)
                for name, count in self.namespaces.items()
            }
        )

    def delete(self, **kwargs):
        self.deletes.append(kwargs)


class FakePinecone:
    def __init__(self, index: FakeIndex) -> None:
        self._index = index

    def has_index(self, name: str) -> bool:
        return True

    def index(self, *, name: str) -> FakeIndex:
        return self._index


def make_indexer(namespaces: dict[str, int]) -> tuple[Indexer, FakeIndex]:
    index = FakeIndex(namespaces)
    settings = Settings(pinecone_api_key="test", pinecone_index="rust-docs")
    return Indexer(settings, FakePinecone(index), embeddings=None), index


def test_delete_skips_a_namespace_that_does_not_exist_yet():
    indexer, index = make_indexer({})

    indexer.delete_doc_ids(["book/ch01"])

    assert index.deletes == []
    assert index.stats_calls == 1


def test_delete_skips_an_empty_default_namespace():
    indexer, index = make_indexer({"": 0})

    indexer.delete_doc_ids(["book/ch01"])

    assert index.deletes == []


def test_delete_filters_by_doc_id_when_vectors_exist():
    indexer, index = make_indexer({"": 10})

    indexer.delete_doc_ids(["book/ch01", "book/ch01", ""])

    assert index.deletes == [{"filter": {"doc_id": {"$in": ["book/ch01"]}}}]

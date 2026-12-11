#!/usr/bin/env python
"""Measure retrieval quality (Recall@k and MRR) against data/eval_dataset.json.

Dataset entry shape:
    {
      "question": "How do I define a struct?",
      "relevant_urls": ["https://doc.rust-lang.org/book/ch05-01-defining-structs.html"],
      "relevant_titles": ["Defining Structs"]
    }

Usage:
    uv run python scripts/evaluate.py
    uv run python scripts/evaluate.py --top-k 5 --no-rerank
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.ingestion.indexer import (  # noqa: E402
    EmbeddingProvider,
    create_pinecone_client,
    index_exists,
)
from app.models.schemas import SearchHit  # noqa: E402
from app.retrieval.hybrid_search import HybridSearcher  # noqa: E402
from app.retrieval.reranker import Reranker  # noqa: E402


def normalize_url(url: str) -> str:
    return url.split("#", 1)[0].strip().rstrip("/").lower()


def normalize_title(title: str) -> str:
    """Ignore Markdown formatting and punctuation when comparing titles."""
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def matched_titles(hit_title: str, labels: list[str]) -> set[str]:
    normalized_hit = normalize_title(hit_title)
    matched = set()
    for label in labels:
        normalized_label = normalize_title(label)
        if normalized_label and normalized_label in normalized_hit:
            matched.add(f"title:{normalized_label}")
    return matched


def hit_is_relevant(hit: SearchHit, urls: set[str], titles: list[str]) -> bool:
    hit_url = normalize_url(hit.url)
    if hit_url and any(
        hit_url == url or hit_url.startswith(url + "/") or url.startswith(hit_url + "/")
        for url in urls
    ):
        return True
    return bool(matched_titles(hit.title, titles))


def score_question(
    hits: list[SearchHit], entry: dict, top_k: int
) -> tuple[bool, float, float, list[str]]:
    urls = {normalize_url(url) for url in entry.get("relevant_urls", []) if url}
    titles = [title for title in entry.get("relevant_titles", []) if title]
    total_targets = len(urls) + len(titles)
    if total_targets == 0:
        raise ValueError(f"Question has no relevance targets: {entry.get('question')!r}")

    retrieved = hits[:top_k]
    matched: set[str] = set()
    first_rank = 0
    for rank, hit in enumerate(retrieved, start=1):
        hit_url = normalize_url(hit.url)
        for url in urls:
            if hit_url and (
                hit_url == url
                or hit_url.startswith(url + "/")
                or url.startswith(hit_url + "/")
            ):
                matched.add(f"url:{url}")
        matched.update(matched_titles(hit.title, titles))
        if first_rank == 0 and hit_is_relevant(hit, urls, titles):
            first_rank = rank

    recall = len(matched) / total_targets
    reciprocal_rank = 1.0 / first_rank if first_rank else 0.0
    return first_rank > 0, recall, reciprocal_rank, [hit.url for hit in retrieved]


async def evaluate(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        print(f"Dataset not found: {dataset_path}")
        return 1

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, list) or not dataset:
        print("Dataset must be a non-empty JSON list.")
        return 1

    settings = get_settings()
    client = create_pinecone_client(settings)
    if not index_exists(client, settings.pinecone_index):
        print(
            f"Index '{settings.pinecone_index}' does not exist. "
            "Ingest docs first."
        )
        client.close()
        return 1

    embeddings = EmbeddingProvider(settings)
    searcher = HybridSearcher(settings, client, embeddings)
    if args.rerank_model:
        settings.rerank_model = args.rerank_model
    reranker = Reranker(settings)
    reranker.enabled = (
        settings.rerank_enabled if args.rerank is None else args.rerank
    )

    rows = []
    try:
        for entry in dataset:
            question = entry.get("question")
            if not question:
                continue
            hits = await searcher.search(question, top_k=args.top_k)
            if reranker.enabled and hits:
                hits = await reranker.rerank(question, hits, top_n=args.top_k)
            hit, recall, rr, retrieved = score_question(hits, entry, args.top_k)
            rows.append(
                {
                    "question": question,
                    "hit": hit,
                    "recall": recall,
                    "reciprocal_rank": rr,
                    "retrieved": retrieved,
                }
            )
            status = "HIT " if hit else "MISS"
            print(
                f"[{status}] R@{args.top_k}={recall:.2f} RR={rr:.2f}  {question}"
            )
            if args.verbose and not hit:
                for rank, url in enumerate(retrieved, start=1):
                    print(f"    {rank}. {url}")
    finally:
        client.close()

    if not rows:
        print("No questions evaluated.")
        return 1

    recall_at_k = sum(row["recall"] for row in rows) / len(rows)
    hit_rate = sum(1 for row in rows if row["hit"]) / len(rows)
    mrr = sum(row["reciprocal_rank"] for row in rows) / len(rows)

    print("\nSummary")
    print(f"  Questions : {len(rows)}")
    print(f"  Recall@{args.top_k}   : {recall_at_k:.4f}")
    print(f"  Hit@{args.top_k}      : {hit_rate:.4f}")
    print(f"  MRR@{args.top_k}      : {mrr:.4f}")
    print(f"  Reranker  : {reranker.enabled}")
    if reranker.enabled:
        print(f"  Model     : {settings.rerank_model}")

    if args.output:
        output = {
            "top_k": args.top_k,
            "rerank": reranker.enabled,
            "questions": len(rows),
            "recall": recall_at_k,
            "hit_rate": hit_rate,
            "mrr": mrr,
            "rows": rows,
        }
        Path(args.output).write_text(
            json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"  Results   : {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/eval_dataset.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override RERANK_ENABLED (default: use the configured value)",
    )
    parser.add_argument(
        "--rerank-model",
        default="",
        help="Override RERANK_MODEL, e.g. ms-marco-TinyBERT-L-2-v2",
    )
    parser.add_argument("--output", default="")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    return asyncio.run(evaluate(args))


if __name__ == "__main__":
    raise SystemExit(main())

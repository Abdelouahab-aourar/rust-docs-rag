"""Cross-encoder reranking with FlashRank, with graceful degradation."""

from __future__ import annotations

import asyncio
import logging
import threading

from app.config import Settings
from app.models.schemas import SearchHit

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = settings.rerank_enabled
        self._ranker = None
        self._failed = False
        self._lock = threading.Lock()

    def _ensure_ranker(self):
        if self._ranker is not None or self._failed:
            return self._ranker
        with self._lock:
            if self._ranker is not None or self._failed:
                return self._ranker
            try:
                from flashrank import Ranker

                logger.info("Loading reranker %s", self.settings.rerank_model)
                self._ranker = Ranker(
                    model_name=self.settings.rerank_model,
                    cache_dir=self.settings.cache_dir,
                )
            except Exception as exc:
                self._failed = True
                logger.warning("Reranker unavailable, continuing without it: %s", exc)
        return self._ranker

    async def rerank(
        self,
        query: str,
        hits: list[SearchHit],
        *,
        top_n: int | None = None,
    ) -> list[SearchHit]:
        if not self.enabled or len(hits) <= 1:
            return hits[:top_n] if top_n else hits

        top_n = top_n or self.settings.rerank_top_n
        ranked = await asyncio.to_thread(self._rerank_sync, query, hits)
        return ranked[:top_n]

    def _rerank_sync(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        ranker = self._ensure_ranker()
        if ranker is None:
            return hits

        try:
            from flashrank import RerankRequest

            passages = [
                {
                    "id": hit.chunk_id,
                    "text": f"{hit.title}\n\n{hit.text}",
                    "meta": {"chunk_id": hit.chunk_id},
                }
                for hit in hits
            ]
            results = ranker.rerank(RerankRequest(query=query, passages=passages))
        except Exception as exc:
            logger.warning("Reranking failed, keeping hybrid order: %s", exc)
            return hits

        by_id = {hit.chunk_id: hit for hit in hits}
        reranked: list[SearchHit] = []
        for result in results:
            chunk_id = str(result.get("id"))
            hit = by_id.get(chunk_id)
            if hit is None:
                continue
            hit.rerank_score = float(result.get("score", 0.0))
            reranked.append(hit)

        # Keep anything FlashRank dropped so we never lose candidates.
        seen = {hit.chunk_id for hit in reranked}
        reranked.extend(hit for hit in hits if hit.chunk_id not in seen)
        return reranked

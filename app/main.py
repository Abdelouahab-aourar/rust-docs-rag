from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.generation.chat_service import (
    ChatService,
    LLMError,
    LLMNotConfiguredError,
)
from app.ingestion.indexer import EmbeddingProvider, create_qdrant_client
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=logging.DEBUG if settings.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    qdrant = create_qdrant_client(settings)
    embeddings = EmbeddingProvider(settings)
    searcher = HybridSearcher(settings, qdrant, embeddings)
    reranker = Reranker(settings)
    chat_service = ChatService(settings, searcher, reranker)

    app.state.settings = settings
    app.state.qdrant = qdrant
    app.state.embeddings = embeddings
    app.state.searcher = searcher
    app.state.reranker = reranker
    app.state.chat_service = chat_service

    logger.info(
        "Starting %s | collection=%s | qdrant=%s",
        settings.app_name,
        settings.qdrant_collection,
        settings.qdrant_location,
    )
    try:
        yield
    finally:
        with suppress(Exception):
            qdrant.close()


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Grounded RAG API over the official Rust documentation. "
        "Answers cite the exact documentation sections they come from and refuse "
        "to answer when the docs do not cover the question."
    ),
    lifespan=lifespan,
)

allow_credentials = "*" not in settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _collection_ready(qdrant, collection: str) -> None:
    try:
        exists = qdrant.collection_exists(collection)
    except Exception as exc:
        logger.exception("Qdrant is not reachable")
        raise HTTPException(status_code=503, detail=f"Qdrant is unavailable: {exc}") from exc
    if not exists:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Collection '{collection}' is empty or missing. "
                "Run `uv run python scripts/ingest_docs.py book --fetch` first."
            ),
        )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@app.get("/")
def root() -> dict:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "endpoints": {
            "health": "/health",
            "search": f"{settings.api_prefix}/search",
            "chat": f"{settings.api_prefix}/chat",
            "chat_stream": f"{settings.api_prefix}/chat/stream",
        },
    }


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    qdrant = request.app.state.qdrant
    exists = False
    count = 0
    try:
        exists = qdrant.collection_exists(settings.qdrant_collection)
        if exists:
            count = int(qdrant.count(settings.qdrant_collection, exact=True).count)
    except Exception:
        logger.exception("Health check could not query Qdrant")

    return HealthResponse(
        status="ok" if exists else "degraded",
        app=settings.app_name,
        version=settings.app_version,
        collection=settings.qdrant_collection,
        collection_exists=exists,
        indexed_chunks=count,
        llm_configured=settings.llm_configured,
        rerank_enabled=settings.rerank_enabled,
    )


@app.post(f"{settings.api_prefix}/search", response_model=SearchResponse)
async def search(payload: SearchRequest, request: Request) -> SearchResponse:
    started = time.perf_counter()
    qdrant = request.app.state.qdrant
    _collection_ready(qdrant, settings.qdrant_collection)

    searcher: HybridSearcher = request.app.state.searcher
    reranker: Reranker = request.app.state.reranker

    try:
        hits = await searcher.search(
            payload.query,
            top_k=payload.top_k,
            filters=payload.filters,
        )
        if payload.rerank and hits:
            hits = await reranker.rerank(payload.query, hits, top_n=payload.top_k)
        else:
            hits = hits[: payload.top_k]
    except Exception as exc:
        logger.exception("Search failed")
        raise HTTPException(status_code=503, detail=f"Search failed: {exc}") from exc

    return SearchResponse(
        query=payload.query,
        hits=hits[: payload.top_k],
        took_ms=round((time.perf_counter() - started) * 1000, 1),
    )


@app.post(f"{settings.api_prefix}/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    qdrant = request.app.state.qdrant
    _collection_ready(qdrant, settings.qdrant_collection)

    service: ChatService = request.app.state.chat_service
    try:
        return await service.answer(payload)
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc


@app.post(f"{settings.api_prefix}/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request):
    qdrant = request.app.state.qdrant
    _collection_ready(qdrant, settings.qdrant_collection)

    service: ChatService = request.app.state.chat_service

    async def event_stream():
        try:
            async for event in service.stream_chat(payload):
                yield _sse(event["type"], event)
        except LLMNotConfiguredError as exc:
            yield _sse(
                "error",
                {"type": "error", "code": "llm_not_configured", "message": str(exc)},
            )
        except LLMError as exc:
            yield _sse("error", {"type": "error", "code": "llm_error", "message": str(exc)})
        except Exception as exc:
            logger.exception("Chat stream failed")
            yield _sse(
                "error",
                {"type": "error", "code": "internal_error", "message": str(exc)},
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

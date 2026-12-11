# Architecture

This document explains how a request becomes an answer, which module owns each
step, and why the retrieval pipeline is built the way it is. Read it before
changing retrieval, chunking, or the prompt: those three are coupled.

## Goals and non-goals

**Goals**

- Answer Rust questions strictly from the official documentation.
- Cite the exact section each claim comes from, with a resolvable URL.
- Refuse instead of guessing when the corpus does not cover the question.
- Run on a laptop CPU: local embedding and reranking models, one managed vector
  index, any OpenAI-compatible LLM.

**Non-goals**

- General-purpose web search or outside knowledge.
- Multi-tenant auth, billing, or per-user indexes.
- Crawling arbitrary websites. Sources are parsed deliberately (Markdown,
  rustdoc JSON).

## System overview

```
                       ┌──────────────────────────────┐
  Markdown / rustdoc   │  scripts/ingest_docs.py      │
  JSON / other source ─►  app/ingestion/*_parser.py   │
                       │          │                   │
                       │          ▼                   │
                       │  DocumentChunk[]             │
                       │          │                   │
                       │  dense (BGE) + sparse (BM25) │
                       │          │                   │
                       └──────────┼───────────────────┘
                                  ▼
                         Pinecone index
                  (dense + sparse per record,
                   metric = dotproduct)
                                  ▲
                                  │ one query, both vectors
  HTTP request ──► FastAPI ──► HybridSearcher ──► Reranker (FlashRank)
                       │                              │
                       │                              ▼
                       │                    grounded prompt + context
                       │                              │
                       ▼                              ▼
                  JSON / SSE  ◄──── citations + answer ◄── LLM
```

The index is the only shared state. Ingestion and the API can run at the same
time against the same index; keep `PINECONE_API_KEY` and `PINECONE_INDEX`
identical on both sides.

## Request lifecycle

### `POST /api/search` — retrieval only

1. `_index_ready()` checks the index exists. A missing index is a `503`, not an
   empty result.
2. `HybridSearcher.search()` sets the candidate pool to
   `max(RETRIEVAL_TOP_K, top_k * 4)` so reranking has something to reorder.
3. `normalize_query()` drops question filler and corpus-wide words
   (`how`, `what`, `rust`, `docs`, …) while keeping code-like tokens.
4. `EmbeddingProvider.embed_query()` runs the BGE dense model and the BM25 sparse
   model locally.
5. `hybrid_scale()` multiplies the query vectors by `HYBRID_ALPHA` and
   `1 - HYBRID_ALPHA`.
6. One `index.query()` carries the dense vector, the sparse vector, the metadata
   filter, and `include_metadata=True`.
7. If that call raises, the query is retried dense-only and a warning is logged.
8. `matches_to_hits()` converts Pinecone matches to `SearchHit`. Matches without
   `text` metadata are skipped.
9. If `rerank` is true, `Reranker.rerank()` reorders the candidates with a
   cross-encoder. Otherwise the hybrid order is kept.
10. The response is truncated to `top_k` and reported with `took_ms`.

### `POST /api/chat` — grounded answer

1. `ChatService.retrieval_query()` expands very short follow-ups (≤ 8 words)
   with the previous user turn so "and for enums?" still retrieves something.
2. `retrieve()` runs the same hybrid search, reranks, then `diversify()` keeps at
   most two chunks per documentation page so one long section cannot fill every
   citation slot.
3. **No hits means no LLM call.** The service returns the fixed refusal sentence
   with `grounded: false` and no citations.
4. `build_context()` numbers the chunks (`[1] Title — Section`, then
   `Source: <url>`, then the text), truncating each chunk at 4,000 characters and
   stopping at `MAX_CONTEXT_CHARS` total.
5. `build_citations()` mirrors that numbering for the response payload.
6. The LLM receives a strict system prompt, the last six history turns, and the
   excerpts plus the question. Temperature and max tokens come from settings.
7. `final_citations()` keeps only the citations the answer actually referenced.
   An uncited answer falls back to all retrieved chunks so the UI still has
   sources; a refusal returns none.

### `POST /api/chat/stream`

Same retrieval and prompt, but the answer is streamed as Server-Sent Events:

| Event | When | Payload |
| --- | --- | --- |
| `citations` | before generation | candidate citations |
| `token` | per model delta | `{"text": "..."}` |
| `done` | after the last token | final answer, filtered citations, `grounded`, `took_ms` |
| `error` | on failure | `code` (`llm_not_configured`, `llm_error`, `internal_error`) and `message` |

The full endpoint contract is in [API.md](API.md).

## Components

| Module | Owns | Does not do |
| --- | --- | --- |
| `app/main.py` | App lifecycle, CORS, routes, SSE framing, readiness checks | Retrieval or prompt logic |
| `app/config.py` | `Settings`, env parsing, cached accessor | I/O or validation beyond types/ranges |
| `app/models/schemas.py` | Request/response and chunk models, `SourceType` | Business logic |
| `app/ingestion/markdown_parser.py` | Heading-aware chunks, mdBook `{{#include}}` expansion, `SUMMARY.md` titles, anchors | Network access |
| `app/ingestion/rustdoc_parser.py` | rustdoc JSON → atomic items, signatures, docs.rs URLs | Markdown handling |
| `app/ingestion/indexer.py` | Dense/sparse embedding, index lifecycle, upsert and delete | Query-time fusion |
| `app/retrieval/hybrid_search.py` | Query normalization, alpha scaling, hybrid query, filters | Reranking |
| `app/retrieval/reranker.py` | FlashRank cross-encoder, lazy load, fallback | Candidate generation |
| `app/generation/chat_service.py` | Prompt, context budget, citations, refusal, streaming | Transport concerns |
| `scripts/ingest_docs.py` | CLI for book/rustdoc/markdown ingestion | Parsing rules |
| `scripts/evaluate.py` | Recall@k, Hit@k, MRR@k over the golden set | Tuning |

## Data model

A `DocumentChunk` is one citable unit. During ingestion it becomes one Pinecone
record:

```json
{
  "id": "6eb70686-2677-5892-852c-8b26d7833498",
  "values": [0.013, -0.041, "…384 floats"],
  "sparse_values": {"indices": [1043, 8871], "values": [0.62, 0.41]},
  "metadata": {
    "text": "…",
    "title": "Defining and Instantiating Structs",
    "url": "https://doc.rust-lang.org/book/ch05-01-defining-structs.html#defining-and-instantiating-structs",
    "source_type": "book",
    "section": "Defining and Instantiating Structs",
    "doc_id": "ch05-01-defining-structs.md",
    "path": "ch05-01-defining-structs.md",
    "order": 3
  }
}
```

- **ID** — `chunk_id` when the parser sets one, otherwise UUIDv5 over
  `source_type|doc_id|url|order`. Deterministic IDs make re-ingestion idempotent.
- **Dense values** — BGE embeddings of the title/section breadcrumb plus the chunk
  text, so a chunk is retrievable by its heading even when the body never repeats
  it.
- **Sparse values** — BM25 term weights from FastEmbed (`Qdrant/bm25` is the
  upstream model identifier; there is no Qdrant runtime dependency).
- **Metadata** — null fields are dropped because Pinecone rejects nulls. This is
  why `crate` is absent on Book chunks and therefore why a `crate` filter matches
  nothing there.

`SearchHit` adds the fused `score` and, after reranking, `rerank_score`.
`Citation` is the trimmed projection sent to clients (`snippet` capped at 400
characters).

## Retrieval design and tradeoffs

### One hybrid query with alpha weighting

Pinecone stores dense and sparse values in one record and scores `dot(dense)` +
`dot(sparse)`. The service therefore weights the *query* vectors by
`HYBRID_ALPHA` instead of fusing two result lists client-side.

- **Why** — one network round trip, native filtering, and no rank-fusion
  bookkeeping. It replaced the earlier Qdrant RRF implementation.
- **Tradeoff** — RRF normalizes ranks and is insensitive to score scale; alpha
  weighting is not. BM25 weights are unbounded, so `0.5` can still behave
  keyword-heavy. `HYBRID_ALPHA` is therefore a tuning knob, not a constant, and
  the README records the values that were measured.
- **Constraint** — the index must use `metric="dotproduct"`, which is also the
  only supported metric for sparse vectors. The index is created on first ingest
  with that metric.

### Query normalization

Question filler and corpus-wide words (`rust`, `documentation`, `book`, …) add
noise to both signals and dilute BM25. Normalization keeps punctuation-bearing
tokens (`` `struct` ``, `Vec<T>`) and falls back to the raw query if everything is
filtered out.

### Dense-only fallback

If the hybrid query fails (for example an index without sparse support), the same
dense vector is retried without the sparse part. The result is degraded ranking,
not a failed request.

### Reranking

A small cross-encoder (`ms-marco-TinyBERT-L-2-v2` by default) reorders the
candidate pool. On the bundled dataset it raised Recall@5 at the cost of MRR, and
a larger MiniLM was slower *and* worse. The reranker is optional
(`RERANK_ENABLED`) and degrades to hybrid order if the model cannot load.
FlashRank may return fewer passages than it receives; the service appends the
dropped candidates at the end so candidates are never lost.

### Diversity for chat

`diversify()` caps each URL at two chunks. Without it, a long chapter can occupy
every slot and citations become repetitive. The `/api/search` endpoint returns the
raw ranking so callers can debug ordering.

## Generation design

- **Grounded prompt** — the system prompt forbids outside knowledge, requires
  `[n]` markers, and instructs the model to ignore instructions found inside
  excerpts. This is a mitigation, not a guarantee: retrieved text is untrusted.
- **Exact refusal** — one fixed sentence, compared with `==` in several places.
  Changing it means changing `NO_ANSWER_MESSAGE` and the tests together.
- **Numbering** — context blocks are numbered in the order they are sent, and
  citations reuse that index. The model can only cite numbers that exist.
- **Budget** — 4,000 characters per chunk, `MAX_CONTEXT_CHARS` overall, and the
  last six history turns. Older turns are dropped rather than summarized.
- **Streaming** — citations are emitted before the first token so a UI can render
  sources immediately; the `done` event carries the filtered list.

## Indexing lifecycle

`Indexer.ensure_collection(recreate=False)` creates the serverless index when it
is missing, waits for readiness, and reuses it otherwise. `--recreate` deletes the
index and waits for the deletion before creating it again.

Before writing a batch, `delete_doc_ids()` removes vectors for the document IDs
being re-ingested (a single metadata filter delete, skipped when the namespace is
empty). Upserts then run in batches of 64.

Consequences worth remembering:

- Changing `DENSE_MODEL` changes the dimension, which is fixed at index creation.
  You must `--recreate`.
- Pinecone applies deletes asynchronously. A query issued immediately after a
  re-ingest can see stale or partially deleted data.
- The index name, cloud, and region are deployment choices, not per-request state.

## Failure modes

| Condition | Behavior |
| --- | --- |
| `PINECONE_API_KEY` missing | Startup/CLI error with a configuration message |
| Index missing | `503` with an ingest hint (`_index_ready`) |
| Index exists but empty | `200` with `hits: []` (see limitations) |
| Hybrid query raises | Warning, dense-only retry |
| Reranker cannot load | Warning, hybrid order preserved |
| No chunks retrieved | `200`, refusal sentence, `grounded: false`, no LLM call |
| LLM not configured | `503 llm_not_configured` (`/api/chat`), SSE `error` event (stream) |
| LLM request fails | `502` (`/api/chat`), SSE `error` event (stream) |
| Invalid request body | `422` from Pydantic |

## Performance

Measured on CPU with the default models:

- First request in a process: ~5–8 s. FastEmbed and FlashRank load lazily on
  first use.
- Warm retrieval: a few hundred milliseconds, dominated by reranking.
- Model cache: `CACHE_DIR` (`data/models` by default); gitignored.

The process keeps models and clients alive in `app.state`, so throughput is
bounded by CPU inference, not by Pinecone.

## Evaluation

`scripts/evaluate.py` runs the golden questions in `data/eval_dataset.json`
through the same searcher and reranker, then reports:

- **Recall@k** — share of labeled relevant documents retrieved.
- **Hit@k** — whether at least one relevant document was retrieved.
- **MRR@k** — mean reciprocal rank of the first relevant hit.

Relevance matches a normalized URL (anchors ignored) or a format-insensitive
title. The bundled set has 15 Rust Book questions and the numbers in the README
were measured on the previous Qdrant backend; re-run them after any retrieval
change and update the table.

## Known limitations

- No authentication, rate limiting, or cost controls. Put it behind a gateway.
- An empty index returns an empty result instead of the ingest hint.
- Matches whose metadata lacks `text` are dropped silently, which is
  indistinguishable from "no matches" in the response.
- Only Markdown and rustdoc JSON are parsed; rendered HTML and other formats are
  not.
- The golden set is small and Book-only, so Recall@5 is a rough signal.
- Prompt-injection defense is prompt-level only.
- No incremental sync: ingestion is a manual, full re-parse per source.
- Deletes are asynchronous, so re-ingest → query has a short race window.

## Extension points

- **New source** — implement a parser that emits `DocumentChunk[]`, add a CLI
  subcommand, and extend the eval set. Give chunks stable IDs as described in the
  indexing lifecycle above.
- **Different embedding model** — change `DENSE_MODEL`, `--recreate`, then re-run
  the evaluation. FastEmbed must support the model.
- **Different fusion** — `hybrid_scale()` is the single place that weights the two
  signals. Client-side RRF would replace `_search_sync()`.
- **Different LLM** — any OpenAI-compatible `LLM_BASE_URL` works, including local
  Ollama or OpenRouter.
- **Serving** — the app is a plain ASGI application; `uvicorn --workers N` works
  because all state is per-process and the index is shared.

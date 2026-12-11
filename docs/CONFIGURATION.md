# Configuration

Settings live in `app/config.py` (`Settings`, a `pydantic-settings` model) and are
loaded from environment variables and, when present, a `.env` file in the working
directory.

- Variable names are case-insensitive.
- Values in the process environment win over `.env`.
- Unknown variables are ignored, so a stale `.env` entry cannot crash startup.
- `.env` is gitignored. Commit changes to `.env.example`, never real secrets.

## Reference

### Application

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `APP_NAME` | str | `Rust Docs RAG` | Service name in `/` and `/health` |
| `APP_VERSION` | str | `0.1.0` | Reported version and OpenAPI version |
| `API_PREFIX` | str | `/api` | Prefix for the search and chat routes |
| `CORS_ORIGINS` | str | `http://localhost:3000,http://localhost:5173` | Comma-separated allowed browser origins |
| `DEBUG` | bool | `false` | Enables `DEBUG` logging |

`CORS_ORIGINS` is split on commas; empty entries are dropped. Credentials are
enabled unless `*` is present (the browser rejects `*` with credentials).

### Pinecone

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `PINECONE_API_KEY` | str \| null | — (**required**) | API key from <https://app.pinecone.io> |
| `PINECONE_INDEX` | str | `rust-docs` | Serverless index name; created on first ingest |
| `PINECONE_CLOUD` | str | `aws` | Cloud used when creating the index |
| `PINECONE_REGION` | str | `us-east-1` | Region used when creating the index |

The index is created with `metric=dotproduct` and a dimension taken from
`DENSE_MODEL`. Both are fixed at creation: changing the embedding model requires
`--recreate`, and changing the index name starts from an empty index.

### Embeddings

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `DENSE_MODEL` | str | `BAAI/bge-small-en-v1.5` | FastEmbed dense model (384 dimensions here) |
| `SPARSE_MODEL` | str | `Qdrant/bm25` | FastEmbed sparse model ID; not a Qdrant dependency |
| `EMBEDDING_BATCH_SIZE` | int | `32` | Texts per embedding batch (ingestion) |
| `CACHE_DIR` | str | `data/models` | Model cache directory (gitignored) |

Models are downloaded and loaded lazily on first use; the first request after a
restart is noticeably slower.

### Retrieval

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `RETRIEVAL_TOP_K` | int | `20` | Minimum candidate pool; effective pool is `max(this, top_k * 4)` |
| `HYBRID_ALPHA` | float | `0.5` | Dense weight in `alpha * dense + (1 - alpha) * sparse`; must be `> 0` and `<= 1` |
| `RERANK_ENABLED` | bool | `true` | Toggle the cross-encoder pass |
| `RERANK_MODEL` | str | `ms-marco-TinyBERT-L-2-v2` | FlashRank model |
| `RERANK_TOP_N` | int | `6` | Default chunks returned / sent to the LLM when the request omits `top_k` |
| `MAX_CONTEXT_CHARS` | int | `12000` | Total prompt budget for documentation excerpts |

Notes:

- `HYBRID_ALPHA = 1.0` is effectively dense-only; values near `0` lean keyword.
  BM25 weights are unbounded, so `0.5` can still behave keyword-heavy. Measure on
  the golden set (see [ARCHITECTURE.md](ARCHITECTURE.md#evaluation)).
- `RERANK_TOP_N` is a fallback, not a hard cap: request-level `top_k` wins.
- Reranking failures are non-fatal; the hybrid order is returned.

### LLM

| Variable | Type | Default | Purpose |
| --- | --- | --- | --- |
| `LLM_BASE_URL` | str \| null | — | OpenAI-compatible base URL; omit for OpenAI itself |
| `LLM_API_KEY` | str | `""` | API key; any placeholder for local servers |
| `LLM_MODEL` | str | `gpt-4o-mini` | Chat model name |
| `LLM_TEMPERATURE` | float | `0.1` | Keep low for factual answers |
| `LLM_MAX_TOKENS` | int | `1200` | Per-answer token budget |
| `LLM_TIMEOUT_SECONDS` | float | `60.0` | Upstream request timeout |

`LLM_BASE_URL` or `LLM_API_KEY` being set marks the LLM as configured
(`/health → llm_configured`). With neither set, search and health still work and
the chat routes return `503`.

## Example configurations

**Minimal, OpenAI:**

```dotenv
PINECONE_API_KEY=pcsk_...
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

**Local, no cloud LLM:**

```dotenv
PINECONE_API_KEY=pcsk_...
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.1
```

**Retrieval-focused, no chat:**

```dotenv
PINECONE_API_KEY=pcsk_...
RERANK_ENABLED=false
HYBRID_ALPHA=0.3
```

## Tuning workflow

1. Set the candidate pool and fusion: try `HYBRID_ALPHA` in `0.3`, `0.5`, `0.7`.
2. Measure each change:

   ```bash
   uv run python scripts/evaluate.py --top-k 5
   uv run python scripts/evaluate.py --top-k 5 --no-rerank
   ```

3. Keep the setting only if Recall@5 or MRR@5 improves on
   `data/eval_dataset.json`, and record the result in the README table.
4. For latency, disable reranking first; model load and rerank dominate warm
   request time.

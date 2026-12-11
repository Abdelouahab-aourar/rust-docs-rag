# Installation

A complete local setup takes about ten minutes, most of it spent downloading the
embedding and reranking models (~150 MB) and indexing the Rust Book.

## Prerequisites

| Requirement | Notes |
| --- | --- |
| Python 3.12+ | `pyproject.toml` requires `>=3.12` |
| [uv](https://docs.astral.sh/uv/) | Installs the environment and runs the CLIs |
| Git | Clones the repo and the Rust Book |
| Pinecone account | Free serverless tier is enough for the Book; you need an API key |
| LLM endpoint | Any OpenAI-compatible API, or a local Ollama server |

## 1. Clone and install

```bash
git clone https://github.com/Abdelouahab-aourar/rust-docs-rag.git
cd rust-docs-rag
uv sync --group dev
```

`--group dev` adds `pytest` and `ruff`. Drop it for a runtime-only install.

## 2. Configure the environment

```bash
cp .env.example .env        # Windows: Copy-Item .env.example .env
```

Minimum configuration:

```dotenv
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX=rust-docs-rag
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

Get the Pinecone key from <https://app.pinecone.io>. The index does not need to
exist: the ingestion script creates it on first run with `metric=dotproduct`,
which sparse vectors require.

All settings and their defaults are documented in
[CONFIGURATION.md](CONFIGURATION.md). The API port and host are not settings; pass
them to `uvicorn`.

### LLM alternatives

```dotenv
# Local Ollama (no key needed)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.1

# OpenRouter
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-...
LLM_MODEL=anthropic/claude-3.5-sonnet
```

Only the chat endpoints need an LLM. `/api/search` and `/health` work without one;
`/health` reports `llm_configured`.

## 3. Index the Rust Book

```bash
uv run python scripts/ingest_docs.py book --fetch
```

This clones <https://github.com/rust-lang/book> into `data/raw/book`, parses it
into citable chunks, embeds them, creates the Pinecone index if needed, and
upserts the vectors. Expect a few minutes on CPU; the first run also downloads
the FastEmbed models into `data/models`.

Useful variants:

```bash
# Rebuild the index from scratch (required after changing DENSE_MODEL)
uv run python scripts/ingest_docs.py book --recreate

# Pull the latest book and re-index
uv run python scripts/ingest_docs.py book --update

# Parse only: no models, no Pinecone writes
uv run python scripts/ingest_docs.py book --dry-run
```

The command prints how many chunks it parsed, a sample citation, and the vector
count before and after.

### Other sources

```bash
# rustdoc JSON (needs a nightly toolchain)
cargo +nightly rustdoc --lib -- -Z unstable-options --output-format json
uv run python scripts/ingest_docs.py rustdoc \
  --path target/doc/my_crate.json --crate my_crate --version 0.1.0

# A folder of Markdown files
uv run python scripts/ingest_docs.py markdown \
  --path ./notes --base-url https://example.com/docs/
```

Re-ingesting a document deletes its existing vectors by `doc_id` first, so
repeated runs do not duplicate chunks. Pinecone applies deletes asynchronously:
allow a few seconds before searching.

## 4. Run the API

```bash
uv run uvicorn app.main:app --reload --port 8000
```

| URL | Purpose |
| --- | --- |
| <http://localhost:8000/docs> | Swagger UI |
| <http://localhost:8000/openapi.json> | OpenAPI 3 schema |
| <http://localhost:8000/health> | Index status, vector count, LLM status |

## 5. Verify the installation

```bash
curl -s http://localhost:8000/health
```

```json
{
  "status": "ok",
  "app": "Rust Docs RAG",
  "version": "0.1.0",
  "collection": "rust-docs-rag",
  "collection_exists": true,
  "indexed_chunks": 1234,
  "llm_configured": true,
  "rerank_enabled": true
}
```

Retrieval without an LLM:

```bash
curl -s http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how do I define a struct?", "top_k": 3}'
```

A grounded answer:

```bash
curl -s http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How do I define a struct in Rust?"}'
```

The first request in a fresh process takes 5–8 seconds while the models load;
after that, retrieval is a few hundred milliseconds.

> In Swagger UI, **Try it out** pre-fills optional fields. Remove the generated
> `"filters": {"crate": "string"}` object — placeholder values match no document
> and the response is a valid but empty `"hits": []`.

## Windows notes

- `cp` is `Copy-Item` and `export VAR=value` is `$env:VAR = "value"`.
- `.env` is read automatically, so environment variables are optional.
- The default shell works with `uv run …`; no activation is required.

## Cleanup

- Index: delete it in the Pinecone console, or run
  `uv run python scripts/ingest_docs.py book --recreate` to rebuild in place.
- Models and cloned docs: delete `data/models` and `data/raw`. Both are
  gitignored.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `RuntimeError: PINECONE_API_KEY is required` | `PINECONE_API_KEY` is empty or `.env` is missing |
| `503 … Index 'x' is empty or missing` | Run the ingestion script; the API never creates the index |
| `503 … Pinecone is unavailable: …` | Bad key, wrong region, or no network | 
| `401` / `403` from Pinecone | Key belongs to another project, or the index name does not exist yet |
| `503 No LLM configured` | Set `LLM_API_KEY` (or `LLM_BASE_URL`) for the chat endpoints |
| `502 LLM request failed` | Wrong `LLM_BASE_URL`/`LLM_MODEL`, invalid key, or upstream timeout |
| `200` with `"hits": []` | A filter matched nothing (check `filters`, especially placeholder `crate`), the index is empty, or a re-ingest is in progress |
| First request is slow | Model load; subsequent requests are fast |
| `dimension mismatch` on upsert or query | `DENSE_MODEL` changed without `--recreate`; the index dimension is fixed |
| Model download fails | Corporate proxy or offline machine; pre-populate `CACHE_DIR` |
| `Address already in use` | Another process owns port 8000; use `--port 8001` |
| Browser blocked by CORS | Add the origin to `CORS_ORIGINS` (comma-separated) |
| Tests fail with import errors | Run `uv sync --group dev` and execute from the repo root |

For anything not covered here, open an issue with the bug report template and
include the `/health` response and the failing request (redact keys).

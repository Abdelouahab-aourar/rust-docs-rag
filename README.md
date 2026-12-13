# Rust Docs RAG

[![CI](https://github.com/Abdelouahab-aourar/rust-docs-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdelouahab-aourar/rust-docs-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![Vector store: Pinecone](https://img.shields.io/badge/vector%20store-Pinecone-1B1B1F.svg)](https://www.pinecone.io/)

A grounded retrieval-augmented generation API over the official Rust documentation. It answers questions from The Rust Book and rustdoc JSON, cites the exact documentation sections it used, and refuses to answer when the docs do not cover the question.

**Answer contract**

- Every answer is built from retrieved documentation chunks.
- Citations are returned as structured data (`title`, `url`, `snippet`, `section`) and as `[n]` markers in the answer text.
- If retrieval finds nothing relevant, or the model cannot ground an answer in the excerpts, the response is exactly:

  > I couldn't find this in the official Rust documentation.

**Documentation**

| Document | Read it for |
| --- | --- |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | Prerequisites, Pinecone and LLM setup, first ingest, verification, troubleshooting |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Every environment variable and the tuning workflow |
| [docs/API.md](docs/API.md) | Endpoint contracts, schemas, errors, and the SSE event protocol |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Request flow, module map, design tradeoffs, limitations |

---

## Web UI

A companion Next.js chat client consumes this API. It streams answers token by
token over the `POST /api/chat/stream` SSE endpoint, turns every `[n]` marker
into a link to the exact documentation page, and lists the cited sources under
each answer. There is no auth and no server-side session: the client is a thin
consumer of the contract documented below.

<img src="docs/screenshots/01-landing.png" alt="Rust Docs chat landing screen with a gear logo and four suggested questions" width="820" />

### Grounded answers with code

<img src="docs/screenshots/02-struct-definition.png" alt="Answer to 'How do I define a struct in Rust and instantiate it?' with two Rust code blocks, inline citation chips and linked source cards" width="820" />

*Every claim carries a `[n]` marker that links back to the Rust Book section it came from.*

### Inline citations and sources

<img src="docs/screenshots/03-string-vs-str.png" alt="Answer comparing String and &amp;str with citation chips and four source cards" width="820" />

*Citation chips open the cited page; the cards below the answer repeat the title, section and source for each one.*

### Markdown rendering

<img src="docs/screenshots/04-comparison-table.png" alt="Answer rendered as a comparison table between String and &amp;str" width="820" />

*Tables, lists, inline code and fenced Rust blocks are rendered while the answer streams.*

### Refusal

<img src="docs/screenshots/05-refusal.png" alt="Refusal for an off-topic question: I couldn't find this in the official Rust documentation" width="820" />

*Questions the docs do not cover return the fixed no-answer sentence with `grounded: false`.*

## How it works

```
Markdown / rustdoc JSON
        │
        ▼
header-aware chunkers ──► dense embeddings (BGE) + sparse embeddings (BM25)
        │                              │
        │                              ▼
        │                         Pinecone index
        │                         dense + sparse vectors
        ▼                              │
  citation metadata                    ▼
  (title, url, section)       one hybrid query (alpha)
                              dense + sparse fused by dotproduct
                                       │
                                       ▼
                              FlashRank cross-encoder
                                       │
                                       ▼
                          grounded prompt + streaming LLM
                                       │
                                       ▼
                         answer + structured citations
```

- **Chunking**: Markdown is split by headings, with breadcrumb paths and section anchors. mdBook `{{#include ...}}` directives are resolved so code examples are real code. rustdoc items become atomic chunks with generated signatures and docs.rs links.
- **Retrieval**: a single Pinecone query carries both the dense and the sparse vector. Pinecone stores them in one record and scores the sum of the dot products, so the service scales the query vectors by `HYBRID_ALPHA` (`alpha * dense + (1 - alpha) * sparse`) to weight the two signals. Dense-only search is used as a fallback if the hybrid query fails.
- **Reranking**: FlashRank reranks the hybrid candidate set, with a graceful fallback if the model is unavailable.
- **Generation**: an OpenAI-compatible chat model receives only the retrieved excerpts. The system prompt forbids outside knowledge and requires citations.
- **Refusal**: if no chunks are retrieved, no LLM call is made; the fixed no-answer sentence is returned with `grounded: false`.

## Quickstart

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Git, and a Pinecone account with an API key.

```bash
uv sync --group dev

cp .env.example .env
# Edit .env:
#   PINECONE_API_KEY            (required)
#   PINECONE_INDEX / PINECONE_CLOUD / PINECONE_REGION
#   LLM_BASE_URL / LLM_API_KEY / LLM_MODEL

# Clone and index The Rust Book (first run downloads ~150 MB of local models)
uv run python scripts/ingest_docs.py book --fetch --recreate

# Start the API
uv run uvicorn app.main:app --reload --port 8000
```

Open:

- API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>

Test a question:

```bash
curl -s http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How do I declare a mutable variable in Rust?"}'
```

Example response shape:

```json
{
  "answer": "Use `let mut` instead of `let` [2].\n\n```rust\nlet mut x = 5;\nx = 6;\n```",
  "citations": [
    {
      "index": 2,
      "chunk_id": "…",
      "title": "Variables and Mutability",
      "url": "https://doc.rust-lang.org/book/ch03-01-variables-and-mutability.html#variables-and-mutability",
      "snippet": "…",
      "source_type": "book",
      "section": "Variables and Mutability",
      "score": 0.99
    }
  ],
  "grounded": true,
  "took_ms": 812.4
}
```

## Configuration

Copy `.env.example` to `.env`. The most important settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_BASE_URL` | OpenAI | Any OpenAI-compatible endpoint |
| `LLM_API_KEY` | — | API key; use `ollama` for local Ollama |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model name |
| `LLM_TEMPERATURE` | `0.1` | Keep low for factual answers |
| `PINECONE_API_KEY` | — (required) | Pinecone API key from <https://app.pinecone.io> |
| `PINECONE_INDEX` | `rust-docs` | Index name; lowercase letters, numbers, and hyphens |
| `PINECONE_CLOUD` | `aws` | Cloud for the serverless index created on first ingest |
| `PINECONE_REGION` | `us-east-1` | Region for the serverless index created on first ingest |
| `DENSE_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed dense model |
| `SPARSE_MODEL` | `Qdrant/bm25` | FastEmbed sparse model ID (the name is the upstream model identifier) |
| `RETRIEVAL_TOP_K` | `20` | Hybrid candidate pool size |
| `HYBRID_ALPHA` | `0.5` | Dense vs sparse weighting: `alpha * dense + (1 - alpha) * sparse`; must be > 0 |
| `RERANK_ENABLED` | `true` | Toggle cross-encoder reranking |
| `RERANK_MODEL` | `ms-marco-TinyBERT-L-2-v2` | FlashRank model; measured best on the eval set |
| `RERANK_TOP_N` | `6` | Chunks sent to the LLM |
| `MAX_CONTEXT_CHARS` | `12000` | Prompt context budget |
| `CORS_ORIGINS` | localhost:3000,5173 | Comma-separated frontend origins |

`LLM_BASE_URL` examples:

```dotenv
# OpenAI
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini

# Ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.1

# OpenRouter
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-...
LLM_MODEL=anthropic/claude-3.5-sonnet
```

## Ingestion

### The Rust Book

```bash
# Clone if missing, then index
uv run python scripts/ingest_docs.py book --fetch

# Re-clone/update and rebuild the index
uv run python scripts/ingest_docs.py book --update --recreate

# Parse only (no models, no Pinecone writes)
uv run python scripts/ingest_docs.py book --dry-run
```

Citations point at `https://doc.rust-lang.org/book/...` with section anchors. Chapter titles come from `SUMMARY.md`, and code listings are inlined from the book repository.

### rustdoc JSON

Generate JSON for a crate (nightly is required):

```bash
cargo +nightly rustdoc --lib -- -Z unstable-options --output-format json
uv run python scripts/ingest_docs.py rustdoc \
  --path target/doc/my_crate.json \
  --crate my_crate \
  --version 0.1.0
```

The parser emits signatures and docs for public items, includes field/variant documentation, and builds docs.rs URLs such as:

```
https://docs.rs/serde/1.0.0/serde/de/struct.Deserializer.html
```

Use the published crate version so citations resolve. For `--base-url`, pass a docs.rs mirror if needed.

### Arbitrary Markdown

```bash
uv run python scripts/ingest_docs.py markdown \
  --path ./notes \
  --base-url https://example.com/docs/
```

Each file becomes header-aware chunks. If the directory contains `SUMMARY.md`, its chapter titles and link targets are used.

### Pinecone setup

The service talks to a Pinecone serverless index. Create a Pinecone account, copy an API key from the console, then ingest:

```bash
export PINECONE_API_KEY=...
export PINECONE_INDEX=rust-docs
export PINECONE_CLOUD=aws
export PINECONE_REGION=us-east-1
uv run python scripts/ingest_docs.py book --fetch --recreate
```

The index is created automatically on first ingest with `metric=dotproduct`, which Pinecone requires before a record can store sparse values. The dense dimension is taken from the embedding model; changing `DENSE_MODEL` requires `--recreate`. If `PINECONE_API_KEY` is missing, the API and CLI fail with a clear configuration error.

Records store the chunk text and citation fields as metadata, so `source_type`, `crate`, and `doc_id` filters work without a separate payload index.

**Migrating from Qdrant:** replace the `QDRANT_*` variables with `PINECONE_*` and re-run ingestion. Vectors are not exported from Qdrant; chunk IDs, text, and metadata are rebuilt deterministically from the same source documents.

## API

### `GET /health`

Returns index status, indexed chunk count, and whether an LLM is configured. The response keeps the `collection` field name (the index name) so existing clients do not break.

### `POST /api/search`

Retrieval only. Useful for debugging ranking and for search UIs.

```bash
curl -s http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do I define a struct?",
    "top_k": 5,
    "rerank": true,
    "filters": {"source_types": ["book"]}
  }'
```

Response: `query`, `took_ms`, and `hits[]` with full chunk text, title, URL, section, fused score, and optional rerank score.

### `POST /api/chat`

Non-streaming grounded answer. Body:

```json
{
  "message": "What does the ? operator do?",
  "history": [
    {"role": "user", "content": "How do I handle errors?"},
    {"role": "assistant", "content": "Use Result [1]."}
  ],
  "top_k": 6,
  "filters": {"source_types": ["book", "rustdoc"]}
}
```

Response: `answer`, `citations[]`, `grounded`, `took_ms`. Only citations actually referenced by `[n]` markers are returned; if the model gives an answer without citing anything, all retrieved chunks are returned so the UI still has sources. A refusal returns an empty `citations` list with `grounded: false`.

### `POST /api/chat/stream` (SSE)

Server-Sent Events over POST. Event types:

| Event | Data |
| --- | --- |
| `citations` | Candidate citations, sent before generation |
| `token` | `{"text": "..."}` incremental answer text |
| `done` | Final `answer`, filtered `citations`, `grounded`, `took_ms` |
| `error` | `code` and `message` |

Browser example (POST SSE needs `fetch`, not `EventSource`):

```js
const response = await fetch("http://localhost:8000/api/chat/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ message: userQuestion }),
});

const reader = response.body.getReader();
const decoder = new TextDecoder();
let buffer = "";

while (true) {
  const { value, done } = await reader.read();
  if (done) break;
  buffer += decoder.decode(value, { stream: true });

  const frames = buffer.split("\n\n");
  buffer = frames.pop() ?? "";

  for (const frame of frames) {
    const lines = frame.split("\n");
    const event = lines.find((line) => line.startsWith("event: "))?.slice(7);
    const dataLine = lines.find((line) => line.startsWith("data: "));
    if (!event || !dataLine) continue;
    const data = JSON.parse(dataLine.slice(6));

    if (event === "token") appendToken(data.text);
    if (event === "citations") renderSources(data.citations);
    if (event === "done") finish(data.answer, data.citations);
    if (event === "error") showError(data.message);
  }
}
```

## Evaluation

`scripts/evaluate.py` measures retrieval against `data/eval_dataset.json`:

```bash
uv run python scripts/evaluate.py --top-k 5
uv run python scripts/evaluate.py --top-k 5 --no-rerank
uv run python scripts/evaluate.py --top-k 5 --rerank-model ms-marco-TinyBERT-L-2-v2
uv run python scripts/evaluate.py --top-k 5 --output data/eval_results.json
```

Metrics: Recall@k, Hit@k, and MRR@k. Relevance matches a normalized URL or a format-insensitive title, so a citation to an anchored section counts for its page and `Result` matches `` `Result` ``.

Baseline on the bundled dataset (15 Rust Book questions, top-k = 5, CPU only, measured with the previous Qdrant backend — re-run after the Pinecone migration):

| Configuration | Recall@5 | Hit@5 | MRR@5 | Latency/query |
| --- | --- | --- | --- | --- |
| Hybrid RRF + TinyBERT (default) | 0.833 | 1.000 | 0.722 | ~0.8 s |
| Hybrid RRF only | 0.800 | 0.933 | 0.800 | ~0.3 s |
| Hybrid RRF + MiniLM‑L‑12 | 0.633 | 0.800 | 0.680 | ~20 s |

The small cross-encoder buys the highest Recall@5 and covers every question at rank 5, at the cost of a lower MRR than hybrid retrieval alone. The larger MiniLM reranker was both slower and worse on this corpus. Reproduce with:

```bash
uv run python scripts/evaluate.py --top-k 5 --no-rerank
uv run python scripts/evaluate.py --top-k 5 --rerank-model ms-marco-MiniLM-L-12-v2
```

Tune `HYBRID_ALPHA` on the same set: lower values lean keyword, higher values lean semantic. BM25 weights are unbounded, so a `0.5` split can still behave keyword-heavy; try `0.3`, `0.5`, and `0.7` and keep the best `MRR@5`.

Keep the dataset growing as you add sources.

To add a test case:

```json
{
  "question": "How do I use match with enums?",
  "relevant_urls": ["https://doc.rust-lang.org/book/ch06-02-match.html"],
  "relevant_titles": ["The match Control Flow Construct"]
}
```

## Tests and lint

```bash
uv run pytest -q
uv run ruff check .
```

Tests cover Markdown chunking, anchors, mdBook include resolution, rustdoc parsing/signatures, citation building, query normalization, hybrid vector scaling, reranker fallback, and evaluation title matching. They do not download models, call an LLM, or call Pinecone.

## Project layout

```
app/
  main.py                     FastAPI app, lifespan, CORS, SSE
  config.py                   Pydantic settings
  models/schemas.py           Requests, responses, citations
  ingestion/
    markdown_parser.py        Header-aware splitter, mdBook includes, SUMMARY titles
    rustdoc_parser.py         rustdoc JSON -> atomic chunks + docs.rs URLs
    indexer.py                FastEmbed dense/sparse + Pinecone upserts
  retrieval/
    hybrid_search.py          Hybrid dense + sparse query, query normalization
    reranker.py               FlashRank cross-encoder with fallback
  generation/
    chat_service.py           Grounded prompt, streaming, citations, refusal
scripts/
  ingest_docs.py              book / rustdoc / markdown CLI
  evaluate.py                 Recall@k and MRR evaluation
data/
  eval_dataset.json           Golden questions
  raw/                        Cloned docs and rustdoc JSON (gitignored)
  models/                     FastEmbed/FlashRank cache (gitignored)
tests/                        Offline unit tests
docs/                         Installation, configuration, API, architecture
.github/                      CI workflow, issue and PR templates
```

## Operational notes

- **First request is slow.** FastEmbed and FlashRank download and load models lazily. After the first call, retrieval takes milliseconds to a few hundred milliseconds on CPU.
- **Re-ingesting.** Upserts use deterministic vector IDs and delete existing vectors per `doc_id` before writing. Pinecone applies deletes asynchronously, so allow a few seconds after a re-ingest before evaluating retrieval. Use `--recreate` when chunking changes, when documents were removed, or when `DENSE_MODEL` changes (the index dimension is fixed at creation).
- **Shared Pinecone index.** Ingestion and the API can run at the same time against the same index; keep `PINECONE_API_KEY` and `PINECONE_INDEX` consistent between them.
- **No authentication is included.** Put the API behind your gateway/auth layer and rate limits before exposing it publicly. Set `CORS_ORIGINS` to your real frontend origin.
- **Prompt injection.** Retrieved docs are treated as untrusted reference text; the system prompt tells the model to ignore instructions inside excerpts. This reduces, but does not eliminate, injection risk when ingesting untrusted Markdown.
- **Citations are section-level.** Anchors are generated to match mdBook's slugs. If a heading changes upstream, the page still resolves even if the anchor drifts.
- **No-answer behavior.** A missing index returns HTTP 503 with an ingest hint. A missing LLM configuration returns HTTP 503. A grounded refusal returns HTTP 200 with `grounded: false` and the fixed sentence.
- **Empty results.** `/api/search` returns `200` with `"hits": []` when nothing matches, including when a filter value matches no chunk (for example `crate` on Book content, which has no crate metadata). Check `/health` and the filter values before suspecting retrieval.
- **Logging.** Set `DEBUG=true` for verbose logs.

## Contributing

Issues and pull requests are welcome. Before opening a pull request, run `uv run pytest -q` and `uv run ruff check .`. For retrieval changes, include `uv run python scripts/evaluate.py --top-k 5` numbers before and after, and note which index you measured against.

## License

[MIT](LICENSE) © 2026 Abdelouahab-aourar.

## Sources and attribution

The Rust Book content is © The Rust Project Developers and rustdoc content belongs to the respective crate authors; both are used here as ingested documentation. This repository stores only parsing, indexing, and serving code. Cloned documentation and model caches are gitignored and are not redistributed.

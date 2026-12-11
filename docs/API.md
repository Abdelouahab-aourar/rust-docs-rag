# API reference

- Base URL: `http://localhost:8000` (scheme, host, and port depend on how you run
  uvicorn).
- Content type: `application/json` for request bodies except the SSE endpoint,
  which returns `text/event-stream`.
- Authentication: none. Put the service behind your own gateway before exposing
  it publicly.
- Machine-readable schema: `GET /openapi.json`; interactive docs: `/docs` and
  `/redoc`. The schema is generated from the Pydantic models in
  `app/models/schemas.py`, so this page and `/docs` should always agree.

Route prefix: `API_PREFIX` (`/api` by default). The health and root routes are not
prefixed.

## `GET /`

Service metadata and route discovery.

```json
{
  "name": "Rust Docs RAG",
  "version": "0.1.0",
  "docs": "/docs",
  "endpoints": {
    "health": "/health",
    "search": "/api/search",
    "chat": "/api/chat",
    "chat_stream": "/api/chat/stream"
  }
}
```

## `GET /health`

Readiness for the index and the LLM, plus the vector count. Never fails because
Pinecone is unreachable: it reports `degraded` instead.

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

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | `ok` \| `degraded` | `ok` only when the configured index exists |
| `collection` | string | Index name (kept for client compatibility) |
| `collection_exists` | boolean | Index present in the Pinecone project |
| `indexed_chunks` | integer | Total vectors across namespaces, `0` if unknown |
| `llm_configured` | boolean | `LLM_API_KEY` or `LLM_BASE_URL` set |
| `rerank_enabled` | boolean | Cross-encoder enabled in settings |

`indexed_chunks` is a total, not a per-namespace count. An index can report a
positive count and still return no hits if data lives in another namespace or a
recent re-ingest is in progress.

## `POST /api/search`

Retrieval only: hybrid search, optional reranking, no LLM. Use it to debug ranking
and to build search UIs.

### Request

| Field | Type | Default | Constraints |
| --- | --- | --- | --- |
| `query` | string | — | 1–2000 characters |
| `top_k` | integer | `6` | 1–20 |
| `rerank` | boolean | `true` | Reorder candidates with the cross-encoder |
| `filters` | object \| null | `null` | Optional metadata filter |

`filters`:

| Field | Type | Meaning |
| --- | --- | --- |
| `source_types` | array of `book` \| `rustdoc` \| `markdown` | Keep only these sources |
| `crate` | string | Exact crate name; only rustdoc chunks carry it |

An empty object (`{}`) or empty list is ignored — it does not restrict results.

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

### Response

```json
{
  "query": "How do I define a struct?",
  "hits": [
    {
      "chunk_id": "20cccafd-5f75-5f65-888c-a71168d69851",
      "text": "Rust also supports structs that look similar to tuples…",
      "title": "Creating Different Types with Tuple Structs",
      "url": "https://doc.rust-lang.org/book/ch05-01-defining-structs.html#creating-different-types-with-tuple-structs",
      "source_type": "book",
      "section": "Defining and Instantiating Structs > Creating Different Types with Tuple Structs",
      "doc_id": "ch05-01-defining-structs.md",
      "path": "ch05-01-defining-structs.md",
      "crate": null,
      "version": null,
      "score": 2.30358553,
      "rerank_score": 0.9908355474472046
    }
  ],
  "took_ms": 2434.0
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `hits[].chunk_id` | string | Pinecone record ID (stable across re-ingests) |
| `hits[].text` | string | Full chunk text |
| `hits[].title` | string | Section title |
| `hits[].url` | string | Citation URL, usually with a section anchor |
| `hits[].source_type` | string | `book`, `rustdoc`, or `markdown` |
| `hits[].section` | string \| null | Heading breadcrumb |
| `hits[].doc_id` | string | Source document identifier |
| `hits[].path` | string \| null | Path inside the source tree |
| `hits[].crate` / `version` | string \| null | rustdoc only |
| `hits[].score` | number | Fused dotproduct score (dense + sparse) |
| `hits[].rerank_score` | number \| null | Cross-encoder score; `null` when reranking is off |
| `took_ms` | number | Server-side elapsed time |

Scores are not probabilities and are not comparable across queries:
`HYBRID_ALPHA` scales them, and BM25 contributes unbounded weights. Use the order,
not the absolute value.

An empty `hits` array is a successful response: the request was valid and nothing
matched. Check `filters` first, then `/health`.

## `POST /api/chat`

Grounded, non-streaming answer over the retrieved excerpts.

### Request

| Field | Type | Default | Constraints |
| --- | --- | --- | --- |
| `message` | string | — | 1–4000 characters |
| `history` | array of messages | `[]` | Max 20 entries |
| `top_k` | integer \| null | settings `RERANK_TOP_N` | 1–20 |
| `filters` | object \| null | `null` | Same shape as search |

Each history entry:

| Field | Type | Values |
| --- | --- | --- |
| `role` | string | `user` or `assistant` |
| `content` | string | 1–8000 characters |

Only the last six history turns are sent to the model. When `message` has eight
words or fewer and the history contains a user turn, the previous message is
prepended for retrieval only, so follow-ups still find the right sections.

```bash
curl -s http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "How do I define a struct in Rust?",
    "top_k": 6,
    "history": [
      {"role": "user", "content": "How do I declare a mutable variable?"},
      {"role": "assistant", "content": "Use `let mut` [1]."}
    ]
  }'
```

### Response

```json
{
  "answer": "Use the `struct` keyword followed by a name and a braced body [1].\n\n```rust\nstruct User {\n    active: bool,\n}\n```",
  "citations": [
    {
      "index": 1,
      "chunk_id": "6eb70686-2677-5892-852c-8b26d7833498",
      "title": "Defining and Instantiating Structs",
      "url": "https://doc.rust-lang.org/book/ch05-01-defining-structs.html#defining-and-instantiating-structs",
      "snippet": "Structs are similar to tuples…",
      "source_type": "book",
      "section": "Defining and Instantiating Structs",
      "score": 0.98
    }
  ],
  "grounded": true,
  "took_ms": 812.4
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `answer` | string | Markdown answer with `[n]` markers |
| `citations` | array | Sources, numbered to match the markers |
| `grounded` | boolean | `false` for the fixed refusal |
| `took_ms` | number | Retrieval + generation |

Citation rules:

- `index` matches the bracketed marker in `answer`.
- Only citations actually referenced are returned. If the answer cites nothing,
  every context chunk is returned so the UI still has sources.
- A refusal returns `citations: []` and `grounded: false`.
- `snippet` is truncated to 400 characters; `score` is the rerank score when
  available, otherwise the fused score.

If retrieval finds nothing, the model is not called and the response is:

```json
{
  "answer": "I couldn't find this in the official Rust documentation.",
  "citations": [],
  "grounded": false,
  "took_ms": 3.1
}
```

The same sentence is returned when the model declines to answer from the excerpts.

## `POST /api/chat/stream`

Same request body as `/api/chat`; the response is a Server-Sent Events stream.
Because this is a POST request, `EventSource` cannot be used — read the body with
`fetch`.

Event types:

| `event:` | `data:` payload |
| --- | --- |
| `citations` | `{"type": "citations", "citations": [...]}` |
| `token` | `{"type": "token", "text": "..."}` |
| `done` | `{"type": "done", "answer": "...", "citations": [...], "grounded": true, "took_ms": 812.4}` |
| `error` | `{"type": "error", "code": "llm_error", "message": "..."}` |

Frames are separated by a blank line:

```
event: token
data: {"type": "token", "text": "Use "}

```

Ordering: `citations` is emitted before generation, then zero or more `token`
events, then exactly one `done`. A failure produces one `error` event and ends the
stream; no `done` follows.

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
    const event = frame.split("\n").find((l) => l.startsWith("event: "))?.slice(7);
    const dataLine = frame.split("\n").find((l) => l.startsWith("data: "));
    if (!event || !dataLine) continue;
    const data = JSON.parse(dataLine.slice(6));

    if (event === "citations") renderSources(data.citations);
    if (event === "token") appendToken(data.text);
    if (event === "done") finish(data);
    if (event === "error") showError(data.message);
  }
}
```

## Errors

| Status | When | Body |
| --- | --- | --- |
| `422` | Body fails validation (missing field, `top_k` out of range, message too long) | FastAPI validation detail |
| `503` | Index missing, Pinecone unreachable, or LLM not configured | `{"detail": "..."}` |
| `502` | Upstream LLM call failed (`/api/chat`) | `{"detail": "LLM request failed: ..."}` |
| `500` | Unexpected failure (`/api/chat`) | `{"detail": "Chat failed: ..."}` |

On `/api/chat/stream` transport failures are reported as an SSE `error` event
(`llm_not_configured`, `llm_error`, `internal_error`) after the response has
started, so the HTTP status is `200`.

The index check runs before retrieval on every request: an unindexed deployment
gets `503` with the ingest command rather than an empty `200`.

## CORS

Browser origins must be listed in `CORS_ORIGINS` (comma-separated). The default
allows `localhost:3000` and `localhost:5173`. Credentials are enabled unless the
origin list contains `*`.

# Enterprise RAG (self-start)

A local-first Retrieval-Augmented Generation (RAG) pipeline: it ingests documents
(PDF, DOCX, PPTX, HTML, TXT) from a folder, parses and cleans them, splits them
into chunks, embeds the chunks with a locally-run model, and stores the vectors
in Qdrant for later retrieval. Everything except the vector store runs offline —
no API keys or per-request costs for embedding.

## Status

**Ingestion**, **dense retrieval**, and a first **LangGraph agent** are built
and tested (see `rag_app/ingestion/`, `rag_app/vectorstore/`,
`rag_app/retrieval/`, `rag_app/agent/`, `scripts/ingest.py`,
`scripts/query.py`, `scripts/chat.py`). The agent classifies each message as
technical (answered from the ingested corpus via retrieval, falling back to
a web search via the conversation node if nothing relevant is found) or
conversational (answered via chat history plus a web search tool), then
generates the final reply with an LLM. It runs on a free Groq model during
development, with a swap to an Anthropic model as the intended
production/final backend (`LLM_PROVIDER=anthropic`) once the project reaches
that stage.

**Guardrails** (`rag_app/guardrails/`) are safety checks built on NeMo
Guardrails: incoming messages are screened before anything processes them, and
finished replies before they are shown. On the retrieval path, replies are also
checked against the retrieved passages. Each check is an extra LLM call; see
`rag_app/guardrails/README.md` for the settings that turn them off.

A **web UI** sits on top of all of it (`rag_app/api/`, `frontend/`,
`scripts/serve.py`): a home page offering the two things you can do with the
project, an interactive diagram of the pipeline where each stage opens a page
explaining its internals, and a chat page that drives the same agent and shows
the retrieved passages behind every answer.

## How it fits together

```
scripts/ingest.py            CLI entrypoint (index)         scripts/query.py     CLI entrypoint (search)
        |                                                           |
        v                                                           v
rag_app/ingestion/pipeline.py   ingest_folder()          rag_app/retrieval/dense.py   DenseRetriever
        |                                                           |
        +-- file_discovery.py     walk a folder, hash + classify files
        +-- parser/                one parser class per file type (txt/html/pdf/docx/pptx)
        |     `-- docling_utils.py   shared Docling conversion helper (primary path)
        +-- cleaners/cleaners.py   normalize whitespace/unicode/control chars
        +-- chunking/chunking.py  deterministic, content-hashed chunking
        +-- checkpoint.py         per-file cache so a crash doesn't reparse finished files
        +-- embeddings/            EmbeddingProvider implementations (Nomic, fallback chain)
        `-- ../vectorstore/         VectorStore implementations (Qdrant) -- shared by both sides

scripts/chat.py               CLI entrypoint (chat)
        |
        v
rag_app/agent/graph.py   build_agent_graph()
        |
        +-- nodes/guard_input.py    safety check on the message; a blocked one ends the turn
        +-- nodes/reader.py         classify query: technical or conversational
        +-- nodes/retrieve.py       technical path -- wraps retrieval/dense.py
        +-- nodes/grade_context.py  can the retrieved passages answer it? if not, go to converse.py
        +-- nodes/converse.py       conversational path, and the fallback above -- chat history + web search
        +-- nodes/format_reply.py   generation step -- LLM turns collected info into the reply
        `-- nodes/guard_output.py   safety check on the reply before it is shown

scripts/serve.py              CLI entrypoint (web UI + API)
        |
        v
rag_app/api/app.py       create_app() -- builds the retriever + graph once at startup
        |
        +-- routes.py            /api/health, /api/sessions, /api/chat
        +-- agent_runner.py      the only code that invokes the graph
        +-- sessions.py          per-conversation chat history, in memory
        `-- ../../frontend/       React app (Vite); built into frontend/dist and served by app.py
```

Each stage is a small, swappable piece behind a `Protocol`/ABC
(`parser.base.BaseParser`, `embeddings.base.EmbeddingProvider`,
`vectorstore.base.VectorStore`, `retrieval.base.Retriever`), so new file
types, embedding backends, vector databases, or retrieval strategies (hybrid
search, reranking) can be added without touching the pipeline orchestration
in `pipeline.py` or callers of `retrieve()`. See `rag_app/ingestion/README.md`,
`rag_app/vectorstore/README.md`, `rag_app/retrieval/README.md`,
`rag_app/agent/README.md`, and `rag_app/guardrails/README.md` for details on
each layer.

## Setup

Requires Python 3.11+ (uses `X | Y` union syntax and `dataclass(slots=True)`).

```bash
python -m venv .venv
.venv/Scripts/activate   # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the values you need:

```bash
cp .env.example .env
```

- `QDRANT_URL` / `QDRANT_API_KEY` — required only when actually writing to
  Qdrant (not needed for `--dry-run`). Get a free cluster at
  [cloud.qdrant.io](https://cloud.qdrant.io).
- `LOGFIRE_TOKEN` — optional; ingestion runs and logs locally without it.
- `NOMIC_EMBED_DEVICE` / `NOMIC_EMBED_CACHE_DIR` — optional overrides for the
  local embedding model (device defaults to whatever `torch` auto-selects).
- `DOCLING_ACCELERATOR_DEVICE` — CPU by default. Docling's layout/table models
  exhausted GPU VRAM on large PDFs during testing, so they stay on CPU unless
  you override this and know you have headroom.
- `LLM_PROVIDER` — `groq` (default), `anthropic` or `gemini`.
- `RAG_GUARDRAILS_*` — turns the safety checks on or off and can give them their
  own model (`GEMINI_API_KEY` is needed if that is Gemini). See
  `rag_app/guardrails/README.md`.

## Running ingestion

```bash
# Parse + chunk only, no embedding or vector store writes:
python scripts/ingest.py DATA/true_data --dry-run

# Full run: parse, chunk, embed locally, upsert into Qdrant:
python scripts/ingest.py DATA/true_data --collection rag_documents

# Long/noisy corpora: Docling leaks memory across files within one process
# and eventually dies. --auto-resume restarts it in a fresh process on crash,
# replaying already-finished files from the checkpoint cache each time:
python scripts/ingest.py DATA --auto-resume
```

Run `python scripts/ingest.py --help` for the full flag list (chunk size/overlap,
checkpoint directory, disabling the cache, max resume attempts).

Ingestion is idempotent per file: each file's parsed+chunked output is cached
in `.ingest_cache/` (see `rag_app/ingestion/checkpoint.py`), keyed by content
hash and chunk parameters, so re-running a folder only redoes work for files
that changed or weren't finished last time.

Re-running also brings the collection in line with the folder:

- Unchanged files are not re-embedded or uploaded again.
- Byte-identical copies in the same run are ingested once, whatever their name.
- Chunks from edited, renamed or deleted files are removed. A file that fails
  to parse keeps the chunks it already had, and other folders are untouched.

Use `--reembed` after changing the embedding model.

## Querying

```bash
python scripts/query.py "how does copy-on-write memory work"
python scripts/query.py "kubernetes autoscaling" --limit 5 --source-type .pdf
python scripts/query.py "malloc" --min-score 0.5 --json
```

The query is embedded locally with the same Nomic model as ingestion (tagged
with the query task prefix, not the document one -- see
`rag_app/retrieval/README.md`), then searched against Qdrant. Run
`python scripts/query.py --help` for the full flag list. Requires
`QDRANT_URL` and, for a new collection, indexed metadata fields -- both are
handled automatically if the collection was created via
`QdrantVectorStore.ensure_collection()`.

## Chatting with the agent

```bash
python scripts/chat.py
python scripts/chat.py --collection rag_documents --verbose
```

Starts an interactive REPL running the LangGraph agent in `rag_app/agent/`:
each message is classified as technical (routed to retrieval over the
Qdrant collection, falling back to the same web-search chat node if
retrieval finds nothing relevant) or conversational (routed directly to
that chat node), and an LLM generates the final reply, tagged with whether
it came from the knowledge base, the internet, or the model alone.
"Nothing relevant" is decided by `--min-score` (default `0.6` -- chunks
scoring below this cosine similarity don't count as a match, so a weak
top-k result triggers the web-search fallback instead of being handed to
the reply as if it answered the question). Requires `GROQ_API_KEY` and
`TAVILY_API_KEY` in `.env` (see `.env.example`) in addition to
`QDRANT_URL`/`QDRANT_API_KEY`. Retrieved passages that do not answer the
question also trigger the web search. See `rag_app/agent/README.md` for
how the graph is wired.

## Running the web UI

```bash
python scripts/serve.py
```

Serves the API on <http://127.0.0.1:8000> and, once the frontend has been
built, the UI at the same address. Startup loads the embedding model before
reporting ready, so the first question is no slower than the rest. Same
requirements as the chat REPL: `QDRANT_URL`/`QDRANT_API_KEY`, `GROQ_API_KEY`
and `TAVILY_API_KEY`.

Build the frontend once (Node 20+ required):

```bash
cd frontend && npm install && npm run build
```

While working on the frontend, run Vite alongside the API instead — it proxies
`/api` through to port 8000, so the app behaves identically to production:

```bash
cd frontend && npm run dev
```

The API binds to localhost only, and deliberately runs a single worker:
conversation history lives in that process's memory. See
`rag_app/api/README.md` for the endpoints and the reasoning.

## Tests

```bash
pytest
```

Test layout mirrors `rag_app/`: `tests/ingestion/`, `tests/vectorstore/`,
`tests/retrieval/`, `tests/agent/`, `tests/guardrails/`, `tests/api/`,
`tests/scripts/`.

## Data

`DATA/true_data/` holds real project documents used as retrieval targets.
`DATA/noisy_data/` is a synthetic corpus of unrelated public documents (see
`DATA/noisy_data/README.txt`) used to test parsing/ingestion at scale without
exercising real content.

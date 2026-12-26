# Enterprise RAG

A RAG app (retrieval-augmented generation: the model answers using passages found
in your own documents). Python backend, React chat frontend. Start with
`README.md` for setup and commands, then the README in the package you are changing.

## Layout

| Path | What it does |
| --- | --- |
| `rag_app/ingestion/` | Parse (Docling), clean, chunk and embed documents (local Nomic model) |
| `rag_app/vectorstore/` | Qdrant storage (default collection `rag_documents`) |
| `rag_app/retrieval/` | Dense (meaning-based) search |
| `rag_app/agent/` | LangGraph agent; model choice is in `llm.py`, step logging in `streaming.py` |
| `rag_app/guardrails/` | NeMo Guardrails checks on input and output |
| `rag_app/api/` | FastAPI server; also serves the built frontend |
| `frontend/` | React + Vite app; the Architecture page text is in `src/content/architecture.ts`, so update it when the agent flow changes |
| `scripts/` | `ingest.py`, `query.py`, `chat.py`, `serve.py` |
| `DATA/true_data/` | Real documents to search; `DATA/noisy_data/` is filler for scale tests |

Agent flow (`rag_app/agent/graph.py`):

```
guard_input -> reader -> retrieve -> grade_context -> format_reply -> guard_output
                      \-> converse (chat + web search) -^
```

`grade_context` also sends a turn to `converse` when the retrieved passages
cannot answer it. A message blocked by `guard_input` ends the turn there.

## Commands (PowerShell, from the repo root)

- Run the app: `.venv\Scripts\python.exe scripts\serve.py --verbose`, then open http://127.0.0.1:8000
- Tests: `.venv\Scripts\python.exe -m pytest -q`
- Lint and doc checks: `.venv\Scripts\pre-commit.exe run --all-files`
- Rebuild the UI after frontend changes: `npm run build` inside `frontend\`
- The `run-rag-app` skill starts, checks and stops the server.

## Rules

- Every function and class needs a docstring and type annotations (`ruff.toml`; tests are exempt).
- Each agent node needs a `logfire.span` with a `logfire.info` inside it. Add new
  nodes to `scripts/check_logfire.py`.
- A new documented subsystem needs a README and an entry in `scripts/check_docs.py`.
- In new tests that build the graph, pass `gate=NullGuardrailGate()`, or real model calls are made.
- `.env` holds working keys. Do not print it; `.env.example` lists the settings.

## Models

`LLM_PROVIDER` picks `groq` (default, development), `anthropic` (planned for
production) or `gemini`. Guardrails can use a different one through
`RAG_GUARDRAILS_LLM_PROVIDER`; read `rag_app/guardrails/README.md` before editing
their prompts.

## Decisions

- Web search uses Tavily, not DuckDuckGo.
- Hybrid (keyword plus meaning) search is deferred until dense search shows real
  misses. It needs a new collection but no re-embedding.
- PDFs use Docling's pdfium reader because the default one runs out of memory.
  OCR runs only on PDFs with scanned pages. If parsing changes, bump
  `CHECKPOINT_SCHEMA_VERSION` so saved results are redone.
- Chunks follow headings and tables, up to 1200 characters, and open with their
  section path. Only Docling output is trusted to contain real headings.
- Documents are parsed one at a time. Docling can still leak memory; use
  `scripts/ingest.py --auto-resume` on large folders.

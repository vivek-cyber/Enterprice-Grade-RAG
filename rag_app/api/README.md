# rag_app.api

The HTTP layer over the agent. It exposes the same thing `scripts/chat.py`
does at a terminal — one agent turn, with history carried between turns —
and additionally serves the built React frontend from `frontend/dist/`.

Run it with `python scripts/serve.py` (add `--verbose` for Logfire spans on
the console). That script is the supported launcher: it configures Logfire,
fixes the Windows console encoding, and loads `.env` before importing
anything that reads it.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Whether the agent is built, and what it points at |
| `POST` | `/api/sessions` | Start a conversation, returns `session_id` |
| `DELETE` | `/api/sessions/{id}` | Forget a conversation |
| `POST` | `/api/chat` | Run one agent turn |

`POST /api/chat` takes `{message, session_id?}` and returns the reply, the
`source` tag the agent set (`rag` / `internet` / `llm`), and the retrieved
chunks behind the answer. `documents` is empty on the conversational and
web-search paths, so clients should decide whether to show a sources panel
from `documents.length` rather than from `source`.

Error codes arrive as `{"detail": {"code": ...}}`: `agent_not_ready` (503,
startup still running), `session_not_found` (404, unknown or expired id — the
client should drop its stored id and retry), `agent_failed` (502, the graph
raised).

## Layout

| Module | Role |
|---|---|
| `app.py` | `create_app()`, lifespan, CORS, static mount |
| `routes.py` | The four endpoints |
| `models.py` | Pydantic request/response schemas |
| `agent_runner.py` | `AgentRunner` — the only code that touches the graph |
| `sessions.py` | In-memory conversation store |
| `config.py` | `ApiSettings`, read from `RAG_API_*` env vars |

## Two things to preserve when editing

**The agent turn must not run on the event loop.** `AgentRunner.run_turn`
streams the graph; it is synchronous and takes seconds. Called directly
inside an `async def` handler it blocks the entire process for the duration
of the turn — the health check stops answering and every other request
queues behind it. `routes.chat` runs it through `run_in_threadpool`, which
also leaves session bookkeeping on the loop thread where it needs no locking
of its own. The per-session
`asyncio.Lock` is separate, and stops two rapid submits in one tab from
interleaving reads and writes of the same history.

**One worker only.** Chat history is per-process, so a second worker would
answer follow-up questions with no idea what came before, and would load its
own copy of the embedding model besides. `scripts/serve.py` does not expose
a `--workers` flag for this reason; `sessions.py` documents the upgrade path
(LangGraph's checkpointer) if persistence is ever needed.

## Configuration

`RAG_API_COLLECTION`, `RAG_API_MIN_SCORE`, `RAG_API_SESSION_TTL_SECONDS`,
`RAG_API_MAX_SESSIONS`, `RAG_API_ALLOWED_ORIGINS`, `RAG_API_WARM_UP_ON_START`
— all optional, all with defaults in `config.py`. The `QDRANT_*`, `GROQ_*` /
`ANTHROPIC_*` and `TAVILY_API_KEY` variables the layers underneath need are
unchanged.

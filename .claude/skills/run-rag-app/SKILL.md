---
name: run-rag-app
description: Build, start, stop, and drive the RAG web app (FastAPI backend + React chat frontend). Use when asked to run/start/serve/launch the app, check if it's up, hit its chat API, or verify a change works end-to-end (retrieval + LLM reply + cited sources).
---

The app is a FastAPI server (`rag_app/api/`) that also serves the built
React frontend (`frontend/dist/`) at the same origin, fronting a
LangGraph agent (`rag_app/agent/`) that answers questions from a Qdrant
knowledge base or falls back to web search. Drive it via
`.claude/skills/run-rag-app/driver.sh` — a curl-based harness that
starts the server, blocks until it's actually ready (not just "port
open"), and can fire a real chat request end-to-end. All paths below
are relative to the repo root.

## Prerequisites

- A Python venv at `.venv/` with `requirements.txt` + `requirements-dev.txt`
  installed (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python`
  elsewhere — the driver checks both).
- Node/npm for the frontend build (verified with Node v24.15.0 / npm 11.12.1;
  no lower bound known).
- A populated `.env` at the repo root (see `.env.example` for the full list).
  The app will start without it but every retrieval/chat request fails
  without at least: `QDRANT_URL`, `QDRANT_API_KEY`, `GROQ_API_KEY` (or
  `ANTHROPIC_API_KEY` + `LLM_PROVIDER=anthropic`), `TAVILY_API_KEY`. This repo
  checkout already has a working `.env` — don't regenerate it, don't print
  its contents.

## Build

Frontend must be built at least once (`app.py` silently skips mounting the
UI if `frontend/dist/index.html` is missing, and you get a bare API with a
404 on `/`):

```bash
cd frontend && npm install && npm run build
```

Verified: `npm run build` → `tsc -b && vite build`, completes in ~4s,
produces `frontend/dist/{index.html,assets/}`.

No separate backend build step — `scripts/serve.py` runs `rag_app/` directly.

## Run (agent path)

```bash
bash .claude/skills/run-rag-app/driver.sh start        # launches serve.py in the background
bash .claude/skills/run-rag-app/driver.sh wait-ready 90 # blocks until /api/health says ready:true
bash .claude/skills/run-rag-app/driver.sh smoke "What is in the knowledge base?"
bash .claude/skills/run-rag-app/driver.sh status
bash .claude/skills/run-rag-app/driver.sh stop
```

| command | what it does |
|---|---|
| `start` | Launches `scripts/serve.py` on `127.0.0.1:8000` (override with `RAG_APP_PORT`) via nohup, backgrounded. Refuses to launch a second instance if the port is already bound. |
| `wait-ready [timeout_s]` | Polls `/api/health` until `"ready":true` (embedding-model warm-up takes ~15-45s) or the timeout (default 90s) elapses. Prints the health JSON. On timeout, dumps the last 30 log lines. |
| `smoke [question]` | POSTs `{"message": question}` to `/api/chat` and prints the full JSON response (reply, source, cited chunks, elapsed_ms). Default question is `"What is in the knowledge base?"`. This is the real end-to-end check — it exercises Qdrant retrieval + the LangGraph agent + the LLM call. |
| `status` | One-shot `/api/health` check. |
| `stop` | Kills whatever is listening on the port. |

Log file: `.tmp/run-rag-app/serve.log` (`.tmp/` is already gitignored).
No pidfile is used — see Gotchas for why.

Once running, the UI is at `http://127.0.0.1:8000/` (home →
`/chat` for the chat page, `/architecture` for the pipeline diagram).
If you have a browser tool available, drive it there directly; the
`smoke` command above covers the API contract without one.

## Run (human path)

```bash
.venv/Scripts/python.exe scripts/serve.py --verbose
```

Blocks in the foreground, streaming Logfire spans; `Ctrl-C` to stop.
Same `--port`/`--collection`/`--min-score`/`--no-warm-up` flags as the
driver passes through (`--help` for the full list).

## Test

```bash
.venv/Scripts/python.exe -m pytest -q
```

Verified: 133 passed, 0 failed (~2.5 min). Tests never touch Qdrant or
load the embedding model (`warm_up_on_start=False` in `create_app()`
under test), so they pass without a working `.env`.

## Gotchas

- **`$!` right after `nohup ... &` is not the real server PID.** On this
  Windows + Git Bash setup, the MSYS-visible PID `$!` captures does not
  match the Windows PID that ends up `LISTENING` on the port — a *second*,
  different `python.exe` (observed: the base interpreter, not the venv's)
  ends up holding the socket. Killing the `$!` PID reports success but
  leaves the real server running. The driver works around this entirely
  by resolving the owning PID from `netstat -ano | grep :PORT | grep
  LISTENING` for both the "already running?" check in `start` and the
  kill target in `stop` — never trust a captured `$!` for this app.
- **`/api/health` returning 200 does not mean the app is usable.** It
  returns immediately with `"status":"starting","ready":false` while the
  embedding model is still loading in the startup lifespan hook; only
  `"ready":true` means chat requests will actually work. `wait-ready`
  checks for that field specifically, not just a 200.
- **A stale `frontend/dist/` still serves.** `_mount_frontend()` only
  checks that `index.html` exists, not that it's current — an old build
  is silently served after frontend source changes. Rebuild if UI changes
  don't show up.

## Troubleshooting

- **`curl: (7) Failed to connect ... port 8000`** right after `start`:
  normal for the first 15-45s (embedding model load) — use `wait-ready`
  instead of polling by hand.
- **`taskkill` says `ERROR: The process "<pid>" not found` but the server
  is still reachable afterward**: you killed the wrong PID (see the `$!`
  gotcha above). Use `driver.sh stop`, not a manually-captured `$!`.
- **`/api/chat` returns 503 `{"code":"agent_not_ready"}`**: caught the
  server before the lifespan startup hook finished; wait for `wait-ready`
  to return before calling `smoke`.

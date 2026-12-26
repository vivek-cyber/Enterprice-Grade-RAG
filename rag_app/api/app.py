"""FastAPI application factory.

`create_app()` wires the pieces together; the module-level `app` exists so
`uvicorn rag_app.api.app:app` works, but `scripts/serve.py` is the supported
launcher because it also configures Logfire and the console encoding.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import logfire
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from rag_app.api.agent_runner import AgentRunner
from rag_app.api.config import ApiSettings
from rag_app.api.routes import router
from rag_app.api.sessions import SessionStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the retriever and agent graph once, before the first request."""

    settings: ApiSettings = app.state.settings
    with logfire.span("api.startup", collection=settings.collection):
        runner = AgentRunner(settings)
        if settings.warm_up_on_start:
            # Loading the embedding model takes seconds; doing it on the
            # event loop would block uvicorn's startup handling entirely.
            await run_in_threadpool(runner.warm_up)
        app.state.agent = runner
        app.state.ready = True
        logfire.info(
            "api: ready on collection {collection}",
            collection=settings.collection,
        )

    yield

    app.state.agent = None
    app.state.ready = False


def _mount_frontend(app: FastAPI) -> None:
    """Serve the built React app, if `npm run build` has been run.

    Registered after the API router so `/api/*`, `/docs` and `/openapi.json`
    win over the catch-all. Skipped entirely when there is no build, so a
    backend-only dev session gets a normal 404 instead of a missing-file
    error.
    """

    if not (FRONTEND_DIST / "index.html").is_file():
        return

    assets = FRONTEND_DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> FileResponse:
        """Return index.html so client-side routes survive a hard refresh."""

        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Build the API application.

    Tests call this with `warm_up_on_start=False` and assign a fake runner to
    `app.state.agent`, which keeps the suite offline.
    """

    load_dotenv()
    settings = settings or ApiSettings()

    app = FastAPI(title="Enterprise RAG API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.sessions = SessionStore(
        max_sessions=settings.max_sessions,
        ttl_seconds=settings.session_ttl_seconds,
    )
    app.state.agent = None
    app.state.ready = False

    # Requests normally arrive same-origin (Vite proxies /api in development,
    # FastAPI serves the build in production). This is the fallback for
    # anyone hitting the API directly from the dev server's origin.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api")
    _mount_frontend(app)

    # Auto-traces every HTTP request (method, path, status, duration) on top
    # of the hand-written agent.*/api.* spans, including routes -- like
    # static/frontend ones -- that no one instrumented by hand.
    logfire.instrument_fastapi(app)

    return app


app = create_app()

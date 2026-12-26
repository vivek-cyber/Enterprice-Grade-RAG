"""HTTP endpoints for the chat UI.

The one thing to preserve when editing this module: running the agent turn
(`AgentRunner.run_turn`, which streams the graph) is synchronous and takes
seconds. Calling it directly inside an `async def` handler blocks the event
loop for the whole turn, which stalls every other request in the process
(including the health check) and looks exactly like a deadlock. It runs in a
worker thread via `run_in_threadpool` instead, which also keeps session
bookkeeping on the loop thread where it needs no locking of its own.
"""

from __future__ import annotations

import os
import time

import logfire
from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from rag_app.api.agent_runner import TurnRunner
from rag_app.api.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    NewSessionResponse,
    SourceChunk,
)
from rag_app.api.sessions import SessionNotFoundError, SessionStore

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Report whether the agent is built and which backends it points at."""

    app = request.app
    ready = bool(app.state.ready)
    return HealthResponse(
        status="ok" if ready else "starting",
        ready=ready,
        collection=app.state.settings.collection,
        llm_provider=os.getenv("LLM_PROVIDER", "groq"),
        active_sessions=len(app.state.sessions),
    )


@router.post("/sessions", response_model=NewSessionResponse, status_code=201)
async def create_session(request: Request) -> NewSessionResponse:
    """Start a fresh conversation and return its identifier."""

    store: SessionStore = request.app.state.sessions
    return NewSessionResponse(session_id=store.create().id)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str, request: Request) -> Response:
    """Forget a conversation's history."""

    store: SessionStore = request.app.state.sessions
    store.discard(session_id)
    return Response(status_code=204)


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Run one agent turn and return the reply plus its retrieved sources."""

    runner: TurnRunner | None = request.app.state.agent
    if runner is None:
        raise HTTPException(status_code=503, detail={"code": "agent_not_ready"})

    store: SessionStore = request.app.state.sessions
    try:
        session = (
            store.get(payload.session_id) if payload.session_id else store.create()
        )
    except SessionNotFoundError:
        raise HTTPException(
            status_code=404, detail={"code": "session_not_found"}
        ) from None

    async with session.lock:
        started = time.perf_counter()
        with logfire.span("api.chat", session_id=session.id, turn=session.turns + 1):
            try:
                result = await run_in_threadpool(
                    runner.run_turn,
                    query=payload.message,
                    chat_history=session.chat_history,
                )
            except Exception as exc:
                logfire.error("api.chat failed: {error}", error=str(exc))
                raise HTTPException(
                    status_code=502, detail={"code": "agent_failed"}
                ) from exc

            session.chat_history = result.chat_history
            session.turns += 1
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logfire.info(
                "chat: {source} reply in {elapsed_ms}ms with {doc_count} source(s)"
                "{guardrail}",
                source=result.source,
                elapsed_ms=elapsed_ms,
                doc_count=len(result.documents),
                guardrail=(
                    ""
                    if not result.guardrail_block
                    else f" (blocked by {result.guardrail_block})"
                ),
            )

    return ChatResponse(
        session_id=session.id,
        reply=result.reply,
        source=result.source,
        documents=[SourceChunk.from_chunk(chunk) for chunk in result.documents],
        elapsed_ms=elapsed_ms,
        turn=session.turns,
        guardrail_block=result.guardrail_block,
    )

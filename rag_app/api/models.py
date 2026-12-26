"""Request and response schemas for the web API.

These models are the contract the React frontend codes against, so they are
deliberately explicit rather than a pass-through of internal dataclasses.
`SourceChunk` in particular picks named fields off `RetrievedChunk` instead
of forwarding its metadata dict, which carries chunk offsets and whatever a
future parser decides to add.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from rag_app.retrieval.base import RetrievedChunk

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _relative_source_path(raw_path: str) -> str:
    """Return a repo-relative source path, or just the filename if outside it.

    Ingestion stores absolute paths -- the repo's DATA folder spelled out
    from the drive root. That is the developer's filesystem layout, not
    something a browser has any use for, so it is trimmed off here rather
    than shipped to every client.
    """

    if not raw_path:
        return ""
    try:
        return Path(raw_path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(raw_path).name


class ChatRequest(BaseModel):
    """A single user message plus the conversation it belongs to."""

    message: str = Field(min_length=1, max_length=4000)
    # Absent on the first turn; the response carries the id to send back.
    session_id: str | None = None


class SourceChunk(BaseModel):
    """One retrieved chunk, shaped for the UI's collapsible sources panel."""

    chunk_id: str
    rank: int
    score: float
    source_name: str
    source_path: str
    source_type: str = ""
    text: str

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk) -> SourceChunk:
        """Project a retrieved chunk onto the fields the frontend renders."""

        return cls(
            chunk_id=chunk.chunk_id,
            rank=chunk.rank,
            score=chunk.score,
            source_name=chunk.source_name,
            source_path=_relative_source_path(chunk.source_path),
            source_type=str(chunk.metadata.get("source_type", "")),
            text=chunk.text,
        )


class ChatResponse(BaseModel):
    """The agent's answer plus where the information behind it came from."""

    session_id: str
    # Already carries format_reply's trailing "_Source: ..._" line.
    reply: str
    source: Literal["rag", "internet", "llm"]
    # Empty on the conversational and web-search paths -- the UI keys its
    # sources panel off this list's length, not off `source`.
    documents: list[SourceChunk] = []
    elapsed_ms: int
    turn: int
    # Names the guardrail that stopped this turn, when one did; null
    # otherwise. `reply` already carries the refusal, so a client can ignore
    # this field entirely -- it is here so the UI can style a refusal
    # differently from an answer, and so blocks are visible in API logs.
    guardrail_block: str | None = None


class NewSessionResponse(BaseModel):
    """Identifier for a freshly created conversation."""

    session_id: str


class HealthResponse(BaseModel):
    """Liveness snapshot: whether the agent is built and what it points at."""

    status: Literal["ok", "starting"]
    ready: bool
    collection: str
    llm_provider: str
    active_sessions: int

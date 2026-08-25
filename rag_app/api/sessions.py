"""In-memory store of per-conversation chat history.

The agent's `chat_history` is a list of LangChain `BaseMessage` objects, not
something that round-trips through a browser, so history stays server-side
and the client only carries an opaque session id.

Consequences worth knowing before deploying this:

* History is per-process and dies on restart. Running uvicorn with more than
  one worker breaks follow-up questions -- requests round-robin across
  processes, and only one of them holds a given conversation (each would
  also load its own copy of the embedding model). `scripts/serve.py` runs a
  single worker for exactly this reason.
* The upgrade path is LangGraph's own checkpointer: `AgentState.chat_history`
  already uses the `add_messages` reducer, so passing a checkpointer to
  `build_agent_graph` and invoking with `thread_id=<session id>` would move
  history into durable storage. That changes the graph's public signature,
  so it is deliberately left for when persistence is actually needed.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage

DEFAULT_MAX_SESSIONS = 100
DEFAULT_TTL_SECONDS = 2 * 60 * 60


class SessionNotFoundError(KeyError):
    """Raised when a client sends a session id the server no longer holds."""


@dataclass(slots=True)
class Session:
    """One browser conversation's server-side state."""

    id: str
    chat_history: list[BaseMessage] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)
    last_used_at: float = field(default_factory=time.monotonic)
    turns: int = 0
    # Held for the duration of a turn so two rapid submits in one tab can't
    # both read the same history and have the second clobber the first.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    """LRU + TTL store of conversations, keyed by session id."""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        """Configure how many conversations to keep and for how long."""

        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def __len__(self) -> int:
        """Report how many conversations are currently held."""

        return len(self._sessions)

    def create(self) -> Session:
        """Start a new conversation, evicting the oldest if the store is full."""

        self._sweep_expired()
        session = Session(id=uuid.uuid4().hex)
        self._sessions[session.id] = session
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return session

    def get(self, session_id: str) -> Session:
        """Return a live conversation, marking it most recently used.

        Raises SessionNotFoundError if the id is unknown or has expired --
        the caller turns that into a 404 so the frontend can start a fresh
        conversation, rather than silently handing back an empty history and
        making the agent look like it forgot the last three turns.
        """

        self._sweep_expired()
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        session.last_used_at = time.monotonic()
        self._sessions.move_to_end(session_id)
        return session

    def discard(self, session_id: str) -> None:
        """Forget a conversation; unknown ids are a no-op."""

        self._sessions.pop(session_id, None)

    def _sweep_expired(self) -> None:
        """Drop conversations idle for longer than the configured TTL."""

        if self._ttl_seconds <= 0:
            return
        cutoff = time.monotonic() - self._ttl_seconds
        expired = [
            key
            for key, session in self._sessions.items()
            if session.last_used_at < cutoff
        ]
        for key in expired:
            del self._sessions[key]

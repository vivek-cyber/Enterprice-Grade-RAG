"""The single place the API touches the LangGraph agent.

Everything here mirrors the per-turn pattern in `scripts/chat.py`: build the
retriever and compile the graph once, then invoke the graph per turn and
carry only `chat_history` forward. Routes depend on the `TurnRunner`
Protocol rather than this class, so tests can substitute a fake without a
Qdrant connection or an embedding model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import logfire
from langchain_core.messages import BaseMessage

from rag_app.agent.graph import build_agent_graph
from rag_app.agent.state import AgentState, InfoSource
from rag_app.api.config import ApiSettings
from rag_app.retrieval import DenseRetriever, RetrievedChunk, build_query_embedder
from rag_app.vectorstore.qdrant_store import QdrantVectorStore


@dataclass(slots=True)
class TurnResult:
    """One completed agent turn: what to show, where it came from, new history."""

    reply: str
    source: InfoSource
    documents: list[RetrievedChunk] = field(default_factory=list)
    chat_history: list[BaseMessage] = field(default_factory=list)


class TurnRunner(Protocol):
    """Something that can run one agent turn given the conversation so far."""

    def run_turn(self, *, query: str, chat_history: list[BaseMessage]) -> TurnResult:
        """Answer one message and return the reply plus the updated history."""

    def warm_up(self) -> None:
        """Do any expensive one-off setup before the first real request."""


class AgentRunner:
    """Owns the retriever and the compiled graph for the process lifetime."""

    def __init__(self, settings: ApiSettings) -> None:
        """Build the dense retriever and compile the agent graph once."""

        self._settings = settings
        self._retriever = DenseRetriever(
            embedding_provider=build_query_embedder(),
            vector_store=QdrantVectorStore(collection_name=settings.collection),
            score_threshold=(settings.min_score if settings.min_score >= 0 else None),
        )
        self._graph = build_agent_graph(self._retriever)

    def warm_up(self) -> None:
        """Force the lazy embedding-model load so the first turn isn't slow.

        `build_query_embedder()` defers loading sentence-transformers until
        the first embed call, which means an un-warmed server makes its first
        user wait for a multi-second model load on top of the LLM round trip.
        Failures here are logged and swallowed: a Qdrant hiccup at boot must
        not stop the server from coming up.
        """

        with logfire.span("api.warm_up"):
            try:
                self._retriever.retrieve("warm up", limit=1)
                logfire.info("warm_up: embedding model loaded")
            except Exception as exc:
                logfire.warn("warm_up failed: {error}", error=str(exc))

    def run_turn(self, *, query: str, chat_history: list[BaseMessage]) -> TurnResult:
        """Invoke the graph for one turn.

        Blocking, and slow enough to matter (embedding + Qdrant + one or more
        LLM calls) -- callers must run this in a worker thread rather than on
        the event loop.
        """

        with logfire.span("api.run_turn"):
            # Only chat_history carries over between turns -- the reader's
            # classification, retrieved documents and source tag all start
            # fresh, exactly as in the CLI REPL.
            state: AgentState = self._graph.invoke(
                {"query": query, "chat_history": chat_history}
            )
            documents = list(state.get("documents") or [])
            logfire.info(
                "run_turn: answered from {source} with {doc_count} document(s)",
                source=state.get("source", "llm"),
                doc_count=len(documents),
            )

        return TurnResult(
            reply=state["reply"],
            source=state.get("source", "llm"),
            documents=documents,
            chat_history=state["chat_history"],
        )

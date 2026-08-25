"""Shared fakes for the API tests.

Kept out of the test modules so the runner stand-in stays in one place: it
has to satisfy the TurnRunner Protocol, and drifting copies would each need
updating when that Protocol changes.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from rag_app.api.agent_runner import TurnResult
from rag_app.retrieval.base import RetrievedChunk

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CANNED_REPLY = "canned reply\n\n_Source: the internal knowledge base (RAG)_"


def make_chunk(
    *,
    rank: int = 1,
    score: float = 0.72,
    source_name: str = "cronjobs.docx",
) -> RetrievedChunk:
    """Build a retrieved chunk with the metadata ingestion actually writes."""

    return RetrievedChunk(
        chunk_id=f"chunk-{rank}",
        rank=rank,
        score=score,
        text="chunk text",
        metadata={
            "source_name": source_name,
            "source_path": str(PROJECT_ROOT / "DATA" / "true_data" / source_name),
            "source_type": ".docx",
        },
    )


class FakeRunner:
    """TurnRunner stand-in: no Qdrant, no embedding model, no LLM."""

    def __init__(
        self,
        *,
        source: str = "rag",
        documents: list[RetrievedChunk] | None = None,
        raises: Exception | None = None,
    ) -> None:
        """Configure what every turn should return, or which error to raise."""

        self.source = source
        self.documents = [make_chunk()] if documents is None else documents
        self.raises = raises
        self.calls: list[tuple[str, int]] = []

    def warm_up(self) -> None:
        """Do nothing; there is no model to load."""

    def run_turn(self, *, query: str, chat_history: list[BaseMessage]) -> TurnResult:
        """Record the call and return a canned turn."""

        self.calls.append((query, len(chat_history)))
        if self.raises is not None:
            raise self.raises
        return TurnResult(
            reply=CANNED_REPLY,
            source=self.source,
            documents=list(self.documents),
            chat_history=[*chat_history, HumanMessage(query), AIMessage(CANNED_REPLY)],
        )

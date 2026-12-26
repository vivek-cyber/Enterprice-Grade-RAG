"""Retrieval node: pulls the most relevant chunks from the vector store."""

from __future__ import annotations

from collections.abc import Callable

import logfire

from rag_app.agent.state import AgentState, WebscrapeRequired
from rag_app.agent.streaming import record_node_state
from rag_app.retrieval.base import RetrievedChunk, Retriever

DEFAULT_RETRIEVAL_LIMIT = 5


def build_retrieve_node(
    retriever: Retriever, *, limit: int = DEFAULT_RETRIEVAL_LIMIT
) -> Callable[[AgentState], dict[str, object]]:
    """Bind a Retriever into a node function for the agent graph.

    The retriever is injected rather than constructed here, following the
    Protocol-based dependency injection used throughout rag_app (see
    rag_app.retrieval.base.Retriever), so the graph doesn't hardcode Qdrant
    or dense search and can be pointed at a fake in tests or a hybrid
    retriever later without changing this node.
    """

    def retrieve_node(state: AgentState) -> dict[str, object]:
        """Retrieve chunks for the standalone query and populate documents/info/source.

        Searches with state['standalone_query'] (reader_node's rewritten,
        context-resolved form) rather than the raw state['query'], so a
        follow-up like "explain that in more detail" searches for what
        "that" actually referred to, not the pronoun itself.
        """

        search_query = state.get("standalone_query") or state["query"]

        with logfire.span("agent.retrieve", query=search_query) as span:
            result = retriever.retrieve(search_query, limit=limit)
            webscrape_required: WebscrapeRequired = "Y" if result.is_empty else "N"
            logfire.info(
                "retrieve: {chunk_count} chunk(s) returned for {query} "
                "({candidates} candidate(s) considered, {dropped} dropped by "
                "the per-document cap, webscrape_required={webscrape_required})",
                chunk_count=len(result.chunks),
                query=search_query,
                candidates=result.candidates_considered,
                dropped=result.dropped_by_document_cap,
                webscrape_required=webscrape_required,
            )
            update = {
                "documents": result.chunks,
                "info": _format_chunks(result.chunks),
                "source": "rag",
                "webscrape_required": webscrape_required,
            }
            record_node_state(span, state, update)

        return update

    return retrieve_node


def _format_chunks(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks into a context blob for the format-reply LLM call."""

    if not chunks:
        return "No matching content was found in the knowledge base."

    return "\n\n".join(
        f"[{chunk.rank}] (source: {chunk.source_name})\n{chunk.text}"
        for chunk in chunks
    )

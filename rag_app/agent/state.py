"""Shared state definition for the LangGraph agentic workflow.

Every node in `rag_app.agent.graph` reads and writes this single dict. Nodes
return only the keys they change; LangGraph merges those into the running
state (and, for `chat_history`, appends via `add_messages` rather than
overwriting -- see the field comment below).
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from rag_app.retrieval.base import RetrievedChunk

# "technical": answerable from the ingested document corpus -- routes to the
# retrieval node. "conversational": chit-chat, opinions, or general/current
# questions that don't belong in the knowledge base -- routes to the
# converse node instead.
ReaderLabel = Literal["conversational", "technical"]

# Where `info` (the data handed to format_reply) came from, so the final
# reply can disclose it to the user.
InfoSource = Literal["rag", "internet", "llm"]

# Set by retrieve_node: "Y" when it found zero chunks, so the conditional
# edge after retrieve falls back to converse for a web search instead of
# handing format_reply an empty result. Defaults to "N" (retrieve_node sets
# this explicitly on every return -- there's no separate initialization).
WebscrapeRequired = Literal["Y", "N"]


class AgentState(TypedDict, total=False):
    """State threaded through reader -> (retrieve | converse) -> format_reply.

    total=False because most keys don't exist yet when a turn starts -- only
    `query` and `chat_history` are guaranteed to be set on entry.
    """

    # The user's current message for this turn, exactly as typed.
    query: str

    # `query` rewritten by reader_node into a standalone question using
    # chat_history -- e.g. "explain that in more detail" becomes "explain
    # cache coherence in more detail" if that's what the conversation was
    # about. Equal to `query` unchanged when no rewriting was needed.
    # retrieve_node searches with this instead of the raw `query`, since a
    # follow-up's pronouns/references mean nothing to a vector search on
    # their own.
    standalone_query: str

    # Reader node's classification of `standalone_query`.
    reader: ReaderLabel

    # Full session history (prior turns' human/AI messages). Annotated with
    # add_messages so returning new messages from a node appends them
    # instead of replacing the list -- the standard LangGraph pattern for
    # accumulating chat state across turns.
    chat_history: Annotated[list[BaseMessage], add_messages]

    # Raw retrieved chunks (technical path only), kept alongside `info` so
    # callers that want citations/scores don't have to re-parse it out of text.
    documents: list[RetrievedChunk]

    # Collected data handed to format_reply: retrieved chunks rendered as
    # text (technical path) or the converse node's answer (conversational
    # path).
    info: str

    # Where `info` came from -- format_reply reads this to disclose it.
    source: InfoSource

    # "Y" if retrieve found nothing and the graph should fall back to
    # converse for a web search; "N" otherwise.
    webscrape_required: WebscrapeRequired

    # format_reply's final, user-facing answer.
    reply: str

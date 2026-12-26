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

# Whether the graph should fall back to converse for a web search instead of
# answering from the corpus. Two nodes can set it to "Y":
#   retrieve_node   -- it found zero chunks at all
#   grade_context   -- it found chunks, but they do not answer the question
# Defaults to "N" (retrieve_node sets this explicitly on every return --
# there's no separate initialization).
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

    # True when the user explicitly asked for a web/internet lookup ("search
    # online", "look this up", "what's the latest ..."). Routed on ahead of
    # `reader`, because an explicit instruction outranks the classifier's
    # guess about where the answer lives: before this existed, "search the
    # internet and tell me how CronJobs work" was classified technical, found
    # chunks, and answered from the corpus without ever searching.
    wants_web_search: bool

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

    # "Y" if the corpus cannot answer this turn -- either retrieve found
    # nothing, or grade_context judged what it found insufficient -- and the
    # graph should fall back to converse for a web search; "N" otherwise.
    webscrape_required: WebscrapeRequired

    # grade_context's verdict on whether `documents` actually answer the
    # question. False is what turns a non-empty but useless retrieval into a
    # web search; absent when grading did not run (the conversational path).
    context_sufficient: bool

    # format_reply's final, user-facing answer -- replaced by a refusal if
    # guard_output blocks it.
    reply: str

    # Name of the guardrail that stopped this turn, absent when none did.
    # Set by guard_input (which then ends the turn immediately) or by
    # guard_output (which swaps the reply for a refusal). Carries NeMo's
    # exception type -- "InputRailException", "OutputRailException",
    # "FactCheckRailException" -- so logs and the API can say which rail
    # fired, not merely that something did.
    guardrail_block: str

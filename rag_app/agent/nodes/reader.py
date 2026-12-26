"""Reader node: rewrites the query into a standalone form and classifies it."""

from __future__ import annotations

import logfire
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rag_app.agent.llm import get_chat_model
from rag_app.agent.state import AgentState, ReaderLabel
from rag_app.agent.streaming import record_node_state

_SYSTEM_PROMPT = (
    "You are the front door of a Retrieval-Augmented Generation assistant. "
    "Given the conversation so far and the user's new message, do two "
    "things:\n"
    "1. Rewrite the new message into a standalone question that makes "
    "sense with no other context -- resolve pronouns and references like "
    "'that', 'it', or 'the document' using the conversation history. If "
    "the message already stands on its own, or there is no prior "
    "conversation, return it unchanged.\n"
    "2. Classify that standalone question as exactly one of:\n"
    "- 'technical': a question likely answerable from the assistant's "
    "ingested document knowledge base -- it asks for specific facts, data, "
    "or content that documents would contain.\n"
    "- 'conversational': greetings, opinions, small talk, or general/current "
    "questions that should be handled by chatting (with a web search if "
    "needed) rather than the internal knowledge base.\n"
    "3. Decide whether the user explicitly asked for a web or internet "
    "lookup -- phrases like 'search the internet', 'look it up online', "
    "'check the web', or a request for the newest/current version of "
    "something. Only say yes when the user actually asked for it; a question "
    "that merely happens to be about a current topic is not a request."
)


class _Classification(BaseModel):
    """Structured output for the reader's rewrite + classification call."""

    standalone_query: str = Field(
        description=(
            "The new message rewritten to stand on its own, or unchanged "
            "if it already does."
        )
    )
    label: ReaderLabel = Field(description="Either 'technical' or 'conversational'.")
    wants_web_search: bool = Field(
        description=(
            "True only if the user explicitly asked to search the internet or "
            "look something up online."
        )
    )


def reader_node(state: AgentState) -> dict[str, object]:
    """Rewrite state['query'] into a standalone form and classify it."""

    model = get_chat_model().with_structured_output(_Classification)
    messages = [
        SystemMessage(_SYSTEM_PROMPT),
        *state.get("chat_history", []),
        HumanMessage(state["query"]),
    ]

    with logfire.span("agent.reader", query=state["query"]) as span:
        result: _Classification = model.invoke(messages)
        span.set_attribute("label", result.label)
        span.set_attribute("standalone_query", result.standalone_query)
        span.set_attribute("wants_web_search", result.wants_web_search)
        logfire.info(
            "reader: rewrote {query} to {standalone_query}, classified as "
            "{label} (wants_web_search={wants_web_search})",
            query=state["query"],
            standalone_query=result.standalone_query,
            label=result.label,
            wants_web_search=result.wants_web_search,
        )
        update = {
            "reader": result.label,
            "standalone_query": result.standalone_query,
            "wants_web_search": result.wants_web_search,
        }
        record_node_state(span, state, update)

    return update

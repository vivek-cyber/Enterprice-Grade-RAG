"""Format-reply node: turns collected info into the final, source-tagged answer.

This is the RAG "generation" step: the retrieval node only gathers context
(or the converse node only gathers a raw answer) -- this node is where an LLM
actually turns that into the reply the user sees.
"""

from __future__ import annotations

import logfire
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag_app.agent.llm import get_chat_model
from rag_app.agent.state import AgentState, InfoSource

_SOURCE_LABELS: dict[InfoSource, str] = {
    "rag": "the internal knowledge base (RAG)",
    "internet": "a web search",
    "llm": "general knowledge (no external lookup)",
}

_SYSTEM_PROMPT = (
    "You write the final reply shown to the user. Using ONLY the collected "
    "information below, answer the user's question clearly and concisely. "
    "If the collected information doesn't answer the question, say so "
    "rather than guessing."
)


def format_reply_node(state: AgentState) -> dict[str, object]:
    """Generate the final reply from state['info'] and tag it with its source."""

    model = get_chat_model(temperature=0.1)
    source: InfoSource = state.get("source", "llm")

    prompt = [
        SystemMessage(_SYSTEM_PROMPT),
        HumanMessage(
            f"User question: {state['query']}\n\n"
            f"Collected information:\n{state['info']}"
        ),
    ]

    with logfire.span("agent.format_reply", source=source):
        answer = model.invoke(prompt).content
        reply = f"{answer}\n\n_Source: {_SOURCE_LABELS[source]}_"
        logfire.info(
            "format_reply: generated a {source}-sourced reply ({length} chars) for {query}",
            source=source,
            length=len(reply),
            query=state["query"],
        )

    return {
        "reply": reply,
        "chat_history": [HumanMessage(state["query"]), AIMessage(reply)],
    }

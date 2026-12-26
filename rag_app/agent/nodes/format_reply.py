"""Format-reply node: turns collected info into the final, source-tagged answer.

This is the RAG "generation" step: the retrieval node only gathers context
(or the converse node only gathers a raw answer) -- this node is where an LLM
actually turns that into the reply the user sees.
"""

from __future__ import annotations

import logfire
from langchain_core.messages import HumanMessage, SystemMessage

from rag_app.agent.llm import get_chat_model
from rag_app.agent.state import AgentState, InfoSource
from rag_app.agent.streaming import record_node_state

_SOURCE_LABELS: dict[InfoSource, str] = {
    "rag": "the internal knowledge base (RAG)",
    "internet": "a web search",
    "llm": "general knowledge (no external lookup)",
}

# "Using ONLY the collected information" was the whole instruction here once,
# and it did not hold: measured against a real question and its real retrieved
# chunks, the answer still introduced nine specifics that appear nowhere in
# them -- `spec.schedule`, `successfulJobsHistoryLimit`, sample cron
# expressions. All true of Kubernetes, none of them from this corpus, and a
# reader has no way to tell which is which.
#
# The fix is not a stronger word than "ONLY" but a concrete one: name what
# counts as a specific, and say plainly that rewording is fine while adding
# specifics is not. Restricting specifics rather than prose also keeps the
# groundedness rail and this node judging answers by the same standard --
# see rag_app/guardrails/README.md.
_SYSTEM_PROMPT = (
    "You write the final reply shown to the user. Answer the question from "
    "the collected information below, clearly and concisely.\n\n"
    "Every specific in your answer -- names, numbers, flags, commands, "
    "option names, defaults, described behaviours -- must come from the "
    "collected information, not from what you already know. Rewording and "
    "reorganising it is fine; adding specifics it does not contain is not.\n\n"
    "If it answers the question only partly, answer that part and say which "
    "part it does not cover. Do not pad the answer to look complete."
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

    with logfire.span("agent.format_reply", source=source) as span:
        answer = model.invoke(prompt).content
        reply = f"{answer}\n\n_Source: {_SOURCE_LABELS[source]}_"
        logfire.info(
            "format_reply: generated a {source}-sourced reply ({length} chars) for {query}",
            source=source,
            length=len(reply),
            query=state["query"],
        )
        # Only the reply. Committing this turn to `chat_history` is
        # guard_output's job, because the reply still has an output rail to
        # clear -- appending it here would leave a blocked answer in the
        # history that later turns replay into the prompt.
        update = {"reply": reply}
        record_node_state(span, state, update)

    return update

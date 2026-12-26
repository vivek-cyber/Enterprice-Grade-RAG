"""Guard-output node: screens the finished reply, and records the turn.

Last node before END. It does two jobs that have to happen together:

1. Screens `state["reply"]` for unsafe content, and -- on the retrieval
   path, where there is evidence to check against -- for claims the
   retrieved chunks do not actually support.

2. Writes this turn into `chat_history`.

The second job used to belong to `format_reply`, and moving it here is not
tidying. `chat_history` accumulates through LangGraph's `add_messages`,
which appends; had `format_reply` already appended its answer, a reply
blocked a moment later would still be sitting in the conversation the next
turn replays into the prompt. Writing history only once the reply has
cleared the rails keeps one invariant true: what is stored is what the user
was actually shown.

That is also why this node runs unconditionally, with a no-op gate when
guardrails are switched off, instead of being edged out of the graph.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import logfire
from langchain_core.messages import AIMessage, HumanMessage

from rag_app.agent.state import AgentState
from rag_app.agent.streaming import record_node_state

# Imported for typing only, and deliberately so: `rag_app.guardrails` reaches
# back into `rag_app.agent.llm` for the shared chat model, so a runtime import
# here would close a cycle (guardrails -> agent.llm -> agent/__init__ -> graph
# -> this module -> guardrails). `from __future__ import annotations` makes the
# annotation below a string, so nothing is needed at run time.
if TYPE_CHECKING:
    from rag_app.guardrails.gate import GuardrailGate


def build_guard_output_node(
    gate: GuardrailGate,
) -> Callable[[AgentState], dict[str, object]]:
    """Bind a guardrail gate into a reply-screening node function.

    Takes the gate as a parameter -- the same dependency-injection pattern
    as `build_retrieve_node(retriever)` -- so tests can pass a stub that
    decides without loading a rails config or calling an LLM.
    """

    def guard_output_node(state: AgentState) -> dict[str, object]:
        """Screen the reply, then commit the turn to the conversation."""

        query = state["query"]
        reply = state.get("reply", "")

        # Fact-check only what was actually written from the corpus. The
        # source tag, not the presence of `documents`, is what decides that:
        # a turn can retrieve chunks, have grade_context judge them
        # insufficient, and then be answered from a web search instead. The
        # chunks would still be in state, and checking a web answer against
        # them would fail it for not matching documents it was never built
        # from.
        evidence = (
            [chunk.text for chunk in state.get("documents") or []]
            if state.get("source") == "rag"
            else []
        )

        with logfire.span("agent.guard_output") as span:
            decision = gate.check_output(query=query, reply=reply, evidence=evidence)
            span.set_attribute("allowed", decision.allowed)
            span.set_attribute("rail", decision.rail or "")
            span.set_attribute("evidence_chunks", len(evidence))
            logfire.info(
                "guard_output: {verdict} the reply ({evidence_chunks} chunk(s) "
                "of evidence){detail}",
                verdict="allowed" if decision.allowed else "blocked",
                evidence_chunks=len(evidence),
                detail="" if decision.allowed else f" ({decision.rail})",
            )

            final_reply = reply if decision.allowed else (decision.message or "")
            update: dict[str, object] = {
                "reply": final_reply,
                "chat_history": [HumanMessage(query), AIMessage(final_reply)],
            }
            if not decision.allowed:
                update["guardrail_block"] = decision.rail or "output"
            record_node_state(span, state, update)

        return update

    return guard_output_node

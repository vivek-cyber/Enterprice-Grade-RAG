"""Guard-input node: screens the user's message before the agent acts on it.

First node in the graph, so a blocked message never reaches the reader, the
retriever, or a web search -- the point of an input rail is that the
suspect text is not processed, not merely that the answer is withheld.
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

# What a blocked message is replaced with in the stored conversation.
#
# The raw text is deliberately not kept. Chat history is replayed into the
# prompt of every later turn, so storing a blocked jailbreak attempt would
# hand it a second route into the model -- one that skips the input rail,
# because the rail only ever sees the *current* message. NeMo's own
# `self check input` flow masks for the same reason. The user still sees
# what they typed in the UI; only the agent's memory of it is redacted.
MASKED_INPUT = "[message withheld by the input guardrail]"


def build_guard_input_node(
    gate: GuardrailGate,
) -> Callable[[AgentState], dict[str, object]]:
    """Bind a guardrail gate into an input-screening node function.

    Takes the gate as a parameter -- the same dependency-injection pattern
    as `build_retrieve_node(retriever)` -- so tests can pass a stub that
    decides without loading a rails config or calling an LLM.
    """

    def guard_input_node(state: AgentState) -> dict[str, object]:
        """Allow the turn to continue, or end it with a refusal."""

        query = state["query"]

        with logfire.span("agent.guard_input") as span:
            decision = gate.check_input(query)
            span.set_attribute("allowed", decision.allowed)
            span.set_attribute("rail", decision.rail or "")
            logfire.info(
                "guard_input: {verdict} the incoming message{detail}",
                verdict="allowed" if decision.allowed else "blocked",
                detail="" if decision.allowed else f" ({decision.rail})",
            )

            if decision.allowed:
                # No state change: the router keys off `guardrail_block`
                # being absent, and every downstream node reads `query` as
                # before.
                update: dict[str, object] = {}
            else:
                refusal = decision.message or ""
                update = {
                    "reply": refusal,
                    "source": "llm",
                    "guardrail_block": decision.rail or "input",
                    # Written here rather than by `guard_output`, which this
                    # turn never reaches -- the graph goes straight to END.
                    "chat_history": [
                        HumanMessage(MASKED_INPUT),
                        AIMessage(refusal),
                    ],
                }
            record_node_state(span, state, update)

        return update

    return guard_input_node

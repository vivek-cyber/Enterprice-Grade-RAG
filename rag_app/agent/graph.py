"""Builds the LangGraph agent.

guard_input -> reader -> (retrieve -> grade_context | converse)
            -> format_reply -> guard_output

The two guard nodes bracket the rest: nothing is processed before the
incoming message clears the input rail, and nothing is returned before the
finished reply clears the output rails. They are wired here, in the graph,
rather than around it in the API, because both entry points -- the web API
(`rag_app.api.agent_runner`) and the CLI REPL (`scripts/chat.py`) -- call
`build_agent_graph`. Guarding the graph guards both; guarding the API would
have left the REPL unscreened.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import logfire
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_app.agent.nodes.converse import build_converse_node
from rag_app.agent.nodes.format_reply import format_reply_node
from rag_app.agent.nodes.grade_context import grade_context_node
from rag_app.agent.nodes.guard_input import build_guard_input_node
from rag_app.agent.nodes.guard_output import build_guard_output_node
from rag_app.agent.nodes.reader import reader_node
from rag_app.agent.nodes.retrieve import build_retrieve_node
from rag_app.agent.state import AgentState
from rag_app.retrieval.base import Retriever

# Typing only -- see the note in rag_app/agent/nodes/guard_input.py. `build_gate`
# is imported inside build_agent_graph() for the same reason.
if TYPE_CHECKING:
    from rag_app.guardrails.gate import GuardrailGate


def _route_after_guard_input(state: AgentState) -> str:
    """End the turn on a blocked message, otherwise carry on to the reader."""

    blocked = bool(state.get("guardrail_block"))
    destination = "blocked" if blocked else "reader"
    logfire.info(
        "graph: routing guard_input result to {destination}",
        destination=destination,
    )
    return destination


def _route_after_reader(state: AgentState) -> str:
    """Send technical queries to retrieval, everything else to conversation.

    An explicit "search the internet" request overrides the classification.
    The reader labels by where an answer *could* live, which is not the same
    question as where the user asked it to look: "search the web and tell me
    how CronJobs work" is textbook technical, and answering it from the
    corpus ignores the actual instruction. converse is the only node with a
    search tool, so honouring the request means going there.
    """

    if state.get("wants_web_search"):
        logfire.info(
            "graph: user asked for a web search, routing {reader} query to converse",
            reader=state.get("reader"),
        )
        return "converse"

    destination = "retrieve" if state["reader"] == "technical" else "converse"
    logfire.info(
        "graph: routing {reader} query to {destination}",
        reader=state["reader"],
        destination=destination,
    )
    return destination


def _route_after_grading(state: AgentState) -> str:
    """Fall back to converse when the corpus cannot answer this turn.

    Reads the single `webscrape_required` flag, which by this point carries
    both reasons to give up on the corpus: retrieve found nothing, or
    grade_context found nothing useful.
    """

    webscrape_required = state.get("webscrape_required", "N")
    destination = "converse" if webscrape_required == "Y" else "format_reply"
    logfire.info(
        "graph: routing graded retrieval (webscrape_required={webscrape_required}, "
        "context_sufficient={context_sufficient}) to {destination}",
        webscrape_required=webscrape_required,
        context_sufficient=state.get("context_sufficient"),
        destination=destination,
    )
    return destination


def build_agent_graph(
    retriever: Retriever,
    *,
    search_tool: BaseTool | None = None,
    gate: GuardrailGate | None = None,
) -> CompiledStateGraph:
    """Assemble and compile the guarded reader/retrieve/converse/reply graph.

    search_tool and gate are forwarded to their node factories -- same DI
    pattern as retriever -- so tests (or a caller without TAVILY_API_KEY, or
    one that wants guardrails off) can build the graph with a stand-in
    instead of a real TavilySearch or a real rails config.

    gate defaults to whatever `RAG_GUARDRAILS_*` asks for, which is a no-op
    gate when guardrails are disabled. The graph's shape does not change
    either way: guard_output writes the turn into chat_history whether or
    not it screens anything, so it is always present.
    """

    from rag_app.guardrails.gate import build_gate

    gate = gate if gate is not None else build_gate()

    graph = StateGraph(AgentState)
    graph.add_node("guard_input", build_guard_input_node(gate))
    graph.add_node("reader", reader_node)
    graph.add_node("retrieve", build_retrieve_node(retriever))
    graph.add_node("grade_context", grade_context_node)
    graph.add_node("converse", build_converse_node(search_tool))
    graph.add_node("format_reply", format_reply_node)
    graph.add_node("guard_output", build_guard_output_node(gate))

    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges(
        "guard_input",
        _route_after_guard_input,
        {"reader": "reader", "blocked": END},
    )
    graph.add_conditional_edges(
        "reader",
        _route_after_reader,
        {"retrieve": "retrieve", "converse": "converse"},
    )
    graph.add_edge("retrieve", "grade_context")
    graph.add_conditional_edges(
        "grade_context",
        _route_after_grading,
        {"converse": "converse", "format_reply": "format_reply"},
    )
    graph.add_edge("converse", "format_reply")
    graph.add_edge("format_reply", "guard_output")
    graph.add_edge("guard_output", END)

    return graph.compile()

"""Builds the LangGraph agent: reader -> (retrieve | converse) -> format_reply."""

from __future__ import annotations

import logfire
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_app.agent.nodes.converse import build_converse_node
from rag_app.agent.nodes.format_reply import format_reply_node
from rag_app.agent.nodes.reader import reader_node
from rag_app.agent.nodes.retrieve import build_retrieve_node
from rag_app.agent.state import AgentState
from rag_app.retrieval.base import Retriever


def _route_after_reader(state: AgentState) -> str:
    """Send technical queries to retrieval, everything else to conversation."""

    destination = "retrieve" if state["reader"] == "technical" else "converse"
    logfire.info(
        "graph: routing {reader} query to {destination}",
        reader=state["reader"],
        destination=destination,
    )
    return destination


def _route_after_retrieve(state: AgentState) -> str:
    """Fall back to converse for a web search when retrieve found nothing."""

    webscrape_required = state.get("webscrape_required", "N")
    destination = "converse" if webscrape_required == "Y" else "format_reply"
    logfire.info(
        "graph: routing retrieve result (webscrape_required={webscrape_required}) "
        "to {destination}",
        webscrape_required=webscrape_required,
        destination=destination,
    )
    return destination


def build_agent_graph(
    retriever: Retriever, *, search_tool: BaseTool | None = None
) -> CompiledStateGraph:
    """Assemble and compile the reader/retrieve/converse/format-reply graph.

    search_tool is forwarded to build_converse_node -- same DI pattern as
    retriever -- so tests (or a caller without TAVILY_API_KEY) can build the
    graph with a fake instead of a real TavilySearch.
    """

    graph = StateGraph(AgentState)
    graph.add_node("reader", reader_node)
    graph.add_node("retrieve", build_retrieve_node(retriever))
    graph.add_node("converse", build_converse_node(search_tool))
    graph.add_node("format_reply", format_reply_node)

    graph.add_edge(START, "reader")
    graph.add_conditional_edges(
        "reader",
        _route_after_reader,
        {"retrieve": "retrieve", "converse": "converse"},
    )
    graph.add_conditional_edges(
        "retrieve",
        _route_after_retrieve,
        {"converse": "converse", "format_reply": "format_reply"},
    )
    graph.add_edge("converse", "format_reply")
    graph.add_edge("format_reply", END)

    return graph.compile()

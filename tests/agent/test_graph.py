"""Tests for the graph's routing decisions and the retrieve-miss fallback."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from rag_app.agent.graph import (
    _route_after_reader,
    _route_after_retrieve,
    build_agent_graph,
)
from rag_app.retrieval.base import RetrievalResult


class RouteAfterReaderTests(unittest.TestCase):
    def test_technical_routes_to_retrieve(self) -> None:
        self.assertEqual("retrieve", _route_after_reader({"reader": "technical"}))

    def test_conversational_routes_to_converse(self) -> None:
        self.assertEqual("converse", _route_after_reader({"reader": "conversational"}))


class RouteAfterRetrieveTests(unittest.TestCase):
    def test_webscrape_required_routes_to_converse(self) -> None:
        self.assertEqual("converse", _route_after_retrieve({"webscrape_required": "Y"}))

    def test_webscrape_not_required_routes_to_format_reply(self) -> None:
        self.assertEqual(
            "format_reply", _route_after_retrieve({"webscrape_required": "N"})
        )

    def test_missing_key_defaults_to_format_reply(self) -> None:
        self.assertEqual("format_reply", _route_after_retrieve({}))


class EmptyRetriever:
    """Retriever stand-in that always returns zero chunks."""

    retriever_name = "empty"

    def retrieve(self, query: str, *, limit: int = 10, filters=None) -> RetrievalResult:
        """Return an empty RetrievalResult regardless of the query."""

        return RetrievalResult(query=query, chunks=[], retriever_name="empty")


class FakeToolCallModel:
    """Chat-model stand-in that replays a fixed sequence of responses."""

    def __init__(self, responses: list[AIMessage]) -> None:
        """Store the canned responses and set up empty call tracking."""

        self._responses = list(responses)

    def bind_tools(self, tools: list) -> "FakeToolCallModel":
        """Return self -- tests don't distinguish bound vs. unbound calls."""

        return self

    def invoke(self, messages: list) -> AIMessage:
        """Return the next canned response."""

        return self._responses.pop(0)


class FakeSearchTool:
    """Search tool stand-in returning a fixed result."""

    def invoke(self, args: dict) -> str:
        """Return a fixed search result regardless of the arguments."""

        return "fresh web result"


class EmptyRetrievalFallsBackToConverseTests(unittest.TestCase):
    """Prove the graph is actually wired the way the router functions expect --
    a router-only unit test can't catch a wrong node name or edge-map key in
    build_agent_graph's add_conditional_edges call."""

    def test_empty_retrieval_reaches_format_reply_via_converse(self) -> None:
        reader_structured_model = MagicMock()
        reader_structured_model.invoke.return_value = MagicMock(
            label="technical", standalone_query="not in the corpus"
        )
        reader_model = MagicMock()
        reader_model.with_structured_output.return_value = reader_structured_model

        converse_model = FakeToolCallModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "fake_search", "args": {"query": "x"}, "id": "call1"}
                    ],
                ),
                AIMessage(content="answer from the web"),
            ]
        )

        format_reply_model = MagicMock()
        format_reply_model.invoke.return_value = MagicMock(content="final answer")

        graph = build_agent_graph(EmptyRetriever(), search_tool=FakeSearchTool())

        with (
            patch(
                "rag_app.agent.nodes.reader.get_chat_model",
                return_value=reader_model,
            ),
            patch(
                "rag_app.agent.nodes.converse.get_chat_model",
                return_value=converse_model,
            ),
            patch(
                "rag_app.agent.nodes.format_reply.get_chat_model",
                return_value=format_reply_model,
            ),
        ):
            result = graph.invoke({"query": "not in the corpus", "chat_history": []})

        self.assertEqual("Y", result["webscrape_required"])
        self.assertEqual("internet", result["source"])
        self.assertIn("final answer", result["reply"])
        self.assertIn("a web search", result["reply"])


if __name__ == "__main__":
    unittest.main()

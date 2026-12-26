"""Tests for the reader node's rewrite + classification wiring (LLM is mocked)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from rag_app.agent.nodes.reader import reader_node


def _mock_reader_model(
    *, label: str, standalone_query: str, wants_web_search: bool = False
) -> tuple[MagicMock, MagicMock]:
    """Build a (base_model, structured_model) pair wired the way reader_node expects.

    wants_web_search must be set explicitly: a bare MagicMock attribute is
    truthy, which would silently route every mocked turn to the web-search
    branch.
    """

    structured_model = MagicMock()
    structured_model.invoke.return_value = MagicMock(
        label=label,
        standalone_query=standalone_query,
        wants_web_search=wants_web_search,
    )
    base_model = MagicMock()
    base_model.with_structured_output.return_value = structured_model
    return base_model, structured_model


class ReaderNodeTests(unittest.TestCase):
    def test_returns_label_and_standalone_query_from_model(self) -> None:
        base_model, _ = _mock_reader_model(
            label="technical", standalone_query="what is a mutex"
        )

        with patch(
            "rag_app.agent.nodes.reader.get_chat_model", return_value=base_model
        ):
            update = reader_node({"query": "what is a mutex"})

        self.assertEqual(
            {
                "reader": "technical",
                "standalone_query": "what is a mutex",
                "wants_web_search": False,
            },
            update,
        )

    def test_conversational_label_passes_through(self) -> None:
        base_model, _ = _mock_reader_model(
            label="conversational", standalone_query="good morning!"
        )

        with patch(
            "rag_app.agent.nodes.reader.get_chat_model", return_value=base_model
        ):
            update = reader_node({"query": "good morning!"})

        self.assertEqual("conversational", update["reader"])

    def test_rewritten_standalone_query_can_differ_from_raw_query(self) -> None:
        base_model, _ = _mock_reader_model(
            label="technical",
            standalone_query="explain cache coherence in more detail",
        )

        with patch(
            "rag_app.agent.nodes.reader.get_chat_model", return_value=base_model
        ):
            update = reader_node(
                {
                    "query": "explain that in more detail",
                    "chat_history": [
                        HumanMessage("what is cache coherence"),
                        AIMessage("Cache coherence is..."),
                    ],
                }
            )

        self.assertEqual(
            "explain cache coherence in more detail", update["standalone_query"]
        )

    def test_query_is_included_in_the_messages_sent_to_the_model(self) -> None:
        base_model, structured_model = _mock_reader_model(
            label="technical", standalone_query="how does copy-on-write work"
        )

        with patch(
            "rag_app.agent.nodes.reader.get_chat_model", return_value=base_model
        ):
            reader_node({"query": "how does copy-on-write work"})

        sent_messages = structured_model.invoke.call_args[0][0]
        contents = [message.content for message in sent_messages]
        self.assertIn("how does copy-on-write work", contents)

    def test_chat_history_is_included_in_the_messages_sent_to_the_model(self) -> None:
        base_model, structured_model = _mock_reader_model(
            label="technical",
            standalone_query="explain cache coherence in more detail",
        )
        history = [
            HumanMessage("what is cache coherence"),
            AIMessage("Cache coherence is..."),
        ]

        with patch(
            "rag_app.agent.nodes.reader.get_chat_model", return_value=base_model
        ):
            reader_node(
                {"query": "explain that in more detail", "chat_history": history}
            )

        sent_messages = structured_model.invoke.call_args[0][0]
        self.assertIn(history[0], sent_messages)
        self.assertIn(history[1], sent_messages)

    def test_an_explicit_search_request_is_reported(self) -> None:
        """The graph routes on this, so it has to survive the node boundary."""

        base_model, _ = _mock_reader_model(
            label="technical",
            standalone_query="how do CronJobs schedule work",
            wants_web_search=True,
        )

        with patch(
            "rag_app.agent.nodes.reader.get_chat_model", return_value=base_model
        ):
            update = reader_node(
                {"query": "search the internet: how do CronJobs schedule work"}
            )

        self.assertTrue(update["wants_web_search"])


if __name__ == "__main__":
    unittest.main()

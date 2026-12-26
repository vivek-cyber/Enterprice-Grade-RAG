"""Tests for the format-reply node's source labeling and history bookkeeping."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from rag_app.agent.nodes.format_reply import format_reply_node


class FormatReplyNodeTests(unittest.TestCase):
    def test_appends_source_label_for_rag(self) -> None:
        fake_model = MagicMock()
        fake_model.invoke.return_value = MagicMock(content="Mutexes prevent races.")

        with patch(
            "rag_app.agent.nodes.format_reply.get_chat_model",
            return_value=fake_model,
        ):
            update = format_reply_node(
                {"query": "what is a mutex", "info": "context blob", "source": "rag"}
            )

        self.assertIn("Mutexes prevent races.", update["reply"])
        self.assertIn("internal knowledge base (RAG)", update["reply"])

    def test_appends_source_label_for_internet(self) -> None:
        fake_model = MagicMock()
        fake_model.invoke.return_value = MagicMock(content="It's sunny.")

        with patch(
            "rag_app.agent.nodes.format_reply.get_chat_model",
            return_value=fake_model,
        ):
            update = format_reply_node(
                {"query": "weather?", "info": "sunny, 25C", "source": "internet"}
            )

        self.assertIn("a web search", update["reply"])

    def test_defaults_to_llm_source_when_absent(self) -> None:
        fake_model = MagicMock()
        fake_model.invoke.return_value = MagicMock(content="answer")

        with patch(
            "rag_app.agent.nodes.format_reply.get_chat_model",
            return_value=fake_model,
        ):
            update = format_reply_node({"query": "q", "info": "info"})

        self.assertIn("general knowledge", update["reply"])

    def test_does_not_write_chat_history(self) -> None:
        """History is guard_output's job now.

        If this node appended the turn, a reply the output rail went on to
        block would still be sitting in the history that later turns replay
        into the prompt -- see rag_app/agent/nodes/guard_output.py.
        """

        fake_model = MagicMock()
        fake_model.invoke.return_value = MagicMock(content="answer")

        with patch(
            "rag_app.agent.nodes.format_reply.get_chat_model",
            return_value=fake_model,
        ):
            update = format_reply_node(
                {"query": "q", "info": "info", "source": "internet"}
            )

        self.assertNotIn("chat_history", update)


if __name__ == "__main__":
    unittest.main()

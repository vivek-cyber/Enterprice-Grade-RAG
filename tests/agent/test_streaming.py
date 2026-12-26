"""Tests for streaming.py: the per-step breadcrumb and the node-span state attr."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rag_app.agent.streaming import record_node_state, stream_and_log


class StreamAndLogTests(unittest.TestCase):
    def test_returns_the_last_streamed_state(self) -> None:
        graph = MagicMock()
        graph.stream.return_value = [
            {"query": "hi"},
            {"query": "hi", "reader": "technical"},
            {"query": "hi", "reader": "technical", "reply": "done", "chat_history": []},
        ]

        state = stream_and_log(graph, {"query": "hi", "chat_history": []})

        self.assertEqual("done", state["reply"])

    def test_streams_in_values_mode(self) -> None:
        graph = MagicMock()
        graph.stream.return_value = [{"reply": "x"}]

        stream_and_log(graph, {"query": "q", "chat_history": []})

        graph.stream.assert_called_once_with(
            {"query": "q", "chat_history": []}, stream_mode="values"
        )

    def test_empty_stream_gives_back_an_empty_state(self) -> None:
        graph = MagicMock()
        graph.stream.return_value = []

        self.assertEqual({}, stream_and_log(graph, {"query": "q", "chat_history": []}))

    def test_logs_one_breadcrumb_per_streamed_step(self) -> None:
        graph = MagicMock()
        graph.stream.return_value = [{"query": "hi"}, {"reader": "technical"}]

        with patch("rag_app.agent.streaming.logfire") as logfire:
            stream_and_log(graph, {"query": "hi", "chat_history": []})

        self.assertEqual(2, logfire.info.call_count)


class RecordNodeStateTests(unittest.TestCase):
    def test_writes_input_merged_with_result_as_the_state_attribute(self) -> None:
        span = MagicMock()

        record_node_state(
            span,
            {"query": "q", "reader": "technical"},
            {"standalone_query": "q", "source": "rag"},
        )

        span.set_attribute.assert_called_once_with(
            "state",
            {
                "query": "q",
                "reader": "technical",
                "standalone_query": "q",
                "source": "rag",
            },
        )

    def test_flattens_documents_and_chat_history(self) -> None:
        chunk = SimpleNamespace(
            chunk_id="c1",
            rank=1,
            score=0.9,
            source_name="doc.txt",
            source_path="DATA/doc.txt",
            text="chunk body",
        )
        message = SimpleNamespace(type="human", content="earlier question")
        span = MagicMock()

        record_node_state(
            span, {"documents": [chunk]}, {"chat_history": [message], "reply": "hi"}
        )

        _, payload = span.set_attribute.call_args.args
        self.assertEqual("hi", payload["reply"])
        self.assertEqual(
            [
                {
                    "chunk_id": "c1",
                    "rank": 1,
                    "score": 0.9,
                    "source_name": "doc.txt",
                    "source_path": "DATA/doc.txt",
                    "text": "chunk body",
                }
            ],
            payload["documents"],
        )
        self.assertEqual(
            [{"role": "human", "content": "earlier question"}], payload["chat_history"]
        )

    def test_unexpected_document_element_does_not_raise(self) -> None:
        span = MagicMock()

        record_node_state(span, {"documents": ["not a chunk"]}, {})

        _, payload = span.set_attribute.call_args.args
        self.assertEqual(
            [
                {
                    "chunk_id": None,
                    "rank": None,
                    "score": None,
                    "source_name": None,
                    "source_path": None,
                    "text": None,
                }
            ],
            payload["documents"],
        )

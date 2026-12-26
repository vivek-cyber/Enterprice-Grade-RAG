"""Tests for how AgentRunner maps graph state onto a TurnResult."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from rag_app.api.agent_runner import AgentRunner
from rag_app.api.config import ApiSettings


def build_runner(state: dict) -> tuple[AgentRunner, MagicMock]:
    # Patching all three collaborators keeps the runner offline: the real
    # constructor would open a Qdrant client eagerly and build an embedder.
    graph = MagicMock()
    # run_turn streams the graph (stream_mode="values") and keeps the last
    # value yielded as the final state. A one-item stream is enough for the
    # mapping assertions here.
    graph.stream.return_value = [state]
    with (
        patch("rag_app.api.agent_runner.build_query_embedder"),
        patch("rag_app.api.agent_runner.QdrantVectorStore"),
        patch("rag_app.api.agent_runner.build_agent_graph", return_value=graph),
    ):
        runner = AgentRunner(ApiSettings(warm_up_on_start=False))
    return runner, graph


class RunTurnTests(unittest.TestCase):
    def test_maps_reply_source_documents_and_history(self) -> None:
        history = [HumanMessage("earlier"), AIMessage("answer")]
        runner, graph = build_runner(
            {
                "reply": "the answer",
                "source": "rag",
                "documents": ["chunk"],
                "chat_history": history,
            }
        )

        result = runner.run_turn(query="why", chat_history=[])

        self.assertEqual("the answer", result.reply)
        self.assertEqual("rag", result.source)
        self.assertEqual(["chunk"], result.documents)
        self.assertEqual(history, result.chat_history)

    def test_absent_documents_become_an_empty_list(self) -> None:
        # The conversational path never sets `documents` at all.
        runner, _ = build_runner({"reply": "hi", "source": "llm", "chat_history": []})

        self.assertEqual([], runner.run_turn(query="hi", chat_history=[]).documents)

    def test_absent_source_falls_back_to_llm(self) -> None:
        runner, _ = build_runner({"reply": "hi", "chat_history": []})

        self.assertEqual("llm", runner.run_turn(query="hi", chat_history=[]).source)

    def test_only_query_and_history_are_passed_to_the_graph(self) -> None:
        history = [HumanMessage("earlier")]
        runner, graph = build_runner({"reply": "x", "chat_history": history})

        runner.run_turn(query="next", chat_history=history)

        graph.stream.assert_called_once_with(
            {"query": "next", "chat_history": history}, stream_mode="values"
        )


class WarmUpTests(unittest.TestCase):
    def test_retrieval_failure_is_swallowed(self) -> None:
        runner, _ = build_runner({"reply": "x", "chat_history": []})
        runner._retriever = MagicMock()
        runner._retriever.retrieve.side_effect = RuntimeError("qdrant is down")

        runner.warm_up()  # must not raise -- startup has to survive this

        runner._retriever.retrieve.assert_called_once()

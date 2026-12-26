"""Tests for the context-grading node (LLM is mocked)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from rag_app.agent.nodes.grade_context import MAX_EVIDENCE_CHARS, grade_context_node
from rag_app.retrieval.base import RetrievedChunk


def _mock_grader(*, sufficient: bool) -> tuple[MagicMock, MagicMock]:
    """Build a (base_model, structured_model) pair wired the way the node expects."""

    structured_model = MagicMock()
    structured_model.invoke.return_value = MagicMock(sufficient=sufficient)
    base_model = MagicMock()
    base_model.with_structured_output.return_value = structured_model
    return base_model, structured_model


def _chunk(text: str = "chunk text", rank: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{rank}",
        rank=rank,
        score=0.7,
        text=text,
        metadata={"source_name": "cronjobs.docx"},
    )


class GradeContextNodeTests(unittest.TestCase):
    def test_sufficient_context_continues_to_the_answer(self) -> None:
        base_model, _ = _mock_grader(sufficient=True)

        with patch(
            "rag_app.agent.nodes.grade_context.get_chat_model", return_value=base_model
        ):
            update = grade_context_node({"query": "q", "documents": [_chunk()]})

        self.assertTrue(update["context_sufficient"])
        self.assertNotIn("webscrape_required", update)

    def test_insufficient_context_asks_for_a_web_search(self) -> None:
        """The gap this node exists to close: chunks found, question unanswered."""

        base_model, _ = _mock_grader(sufficient=False)

        with patch(
            "rag_app.agent.nodes.grade_context.get_chat_model", return_value=base_model
        ):
            update = grade_context_node({"query": "q", "documents": [_chunk()]})

        self.assertFalse(update["context_sufficient"])
        self.assertEqual("Y", update["webscrape_required"])

    def test_insufficient_context_drops_the_unusable_chunks(self) -> None:
        """They did not answer the question, so they must not be cited as sources."""

        base_model, _ = _mock_grader(sufficient=False)

        with patch(
            "rag_app.agent.nodes.grade_context.get_chat_model", return_value=base_model
        ):
            update = grade_context_node({"query": "q", "documents": [_chunk()]})

        self.assertEqual([], update["documents"])

    def test_no_documents_leaves_the_earlier_decision_alone(self) -> None:
        """retrieve_node already set webscrape_required="Y" for the empty case."""

        base_model, _ = _mock_grader(sufficient=True)

        with patch(
            "rag_app.agent.nodes.grade_context.get_chat_model", return_value=base_model
        ) as get_model:
            update = grade_context_node(
                {"query": "q", "documents": [], "webscrape_required": "Y"}
            )

        self.assertEqual({}, update)
        get_model.assert_not_called()

    def test_grading_uses_the_standalone_query(self) -> None:
        """A follow-up's pronouns mean nothing to a coverage judgement."""

        base_model, structured_model = _mock_grader(sufficient=True)

        with patch(
            "rag_app.agent.nodes.grade_context.get_chat_model", return_value=base_model
        ):
            grade_context_node(
                {
                    "query": "explain that in more detail",
                    "standalone_query": "explain cache coherence in more detail",
                    "documents": [_chunk()],
                }
            )

        sent = "\n".join(m.content for m in structured_model.invoke.call_args[0][0])
        self.assertIn("explain cache coherence in more detail", sent)

    def test_evidence_shown_to_the_grader_is_capped(self) -> None:
        """Judging coverage does not need every chunk in full, and costs tokens."""

        base_model, structured_model = _mock_grader(sufficient=True)
        huge = [_chunk("x" * 5000, rank=i) for i in range(1, 4)]

        with patch(
            "rag_app.agent.nodes.grade_context.get_chat_model", return_value=base_model
        ):
            grade_context_node({"query": "q", "documents": huge})

        human_message = structured_model.invoke.call_args[0][0][-1]
        self.assertLessEqual(len(human_message.content), MAX_EVIDENCE_CHARS + 200)


if __name__ == "__main__":
    unittest.main()

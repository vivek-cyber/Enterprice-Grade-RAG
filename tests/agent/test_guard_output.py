"""Tests for the guard-output node (the gate is stubbed; no rails, no LLM)."""

from __future__ import annotations

import unittest

from rag_app.agent.nodes.guard_output import build_guard_output_node
from rag_app.guardrails.gate import GuardrailDecision
from rag_app.retrieval.base import RetrievedChunk


class StubGate:
    """Gate stand-in returning a fixed verdict and recording what it saw."""

    def __init__(self, decision: GuardrailDecision) -> None:
        """Store the verdict to return and set up call tracking."""

        self.decision = decision
        self.calls: list[dict[str, object]] = []

    def check_input(self, query: str) -> GuardrailDecision:
        """Never used by this node."""

        raise AssertionError("guard_output must not run input checks")

    def check_output(self, *, query, reply, evidence=()) -> GuardrailDecision:
        """Record the arguments and return the canned verdict."""

        self.calls.append({"query": query, "reply": reply, "evidence": list(evidence)})
        return self.decision


def _chunk(text: str, rank: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{rank}", rank=rank, score=0.8, text=text, metadata={}
    )


def _allowed() -> GuardrailDecision:
    return GuardrailDecision(allowed=True)


def _blocked() -> GuardrailDecision:
    return GuardrailDecision(
        allowed=False, rail="FactCheckRailException", message="couldn't confirm that"
    )


class GuardOutputNodeTests(unittest.TestCase):
    def test_allowed_reply_passes_through_unchanged(self) -> None:
        node = build_guard_output_node(StubGate(_allowed()))

        update = node({"query": "q", "reply": "the answer"})

        self.assertEqual("the answer", update["reply"])

    def test_allowed_reply_records_no_guardrail_block(self) -> None:
        node = build_guard_output_node(StubGate(_allowed()))

        update = node({"query": "q", "reply": "the answer"})

        self.assertNotIn("guardrail_block", update)

    def test_this_node_writes_the_turn_into_chat_history(self) -> None:
        node = build_guard_output_node(StubGate(_allowed()))

        update = node({"query": "q", "reply": "the answer"})

        stored = [message.content for message in update["chat_history"]]
        self.assertEqual(["q", "the answer"], stored)

    def test_blocked_reply_is_replaced_everywhere_it_is_recorded(self) -> None:
        """A rejected answer must not survive in the history either."""

        node = build_guard_output_node(StubGate(_blocked()))

        update = node({"query": "q", "reply": "a hallucinated answer"})

        self.assertEqual("couldn't confirm that", update["reply"])
        self.assertEqual("FactCheckRailException", update["guardrail_block"])
        stored = [message.content for message in update["chat_history"]]
        self.assertEqual(["q", "couldn't confirm that"], stored)

    def test_retrieved_chunks_are_passed_as_evidence(self) -> None:
        gate = StubGate(_allowed())
        node = build_guard_output_node(gate)

        node(
            {
                "query": "q",
                "reply": "the answer",
                "source": "rag",
                "documents": [_chunk("cron runs on a schedule"), _chunk("pods", 2)],
            }
        )

        self.assertEqual(["cron runs on a schedule", "pods"], gate.calls[0]["evidence"])

    def test_no_documents_means_no_evidence_to_fact_check_against(self) -> None:
        """The conversational and web-search paths have nothing local to check."""

        gate = StubGate(_allowed())
        node = build_guard_output_node(gate)

        node({"query": "q", "reply": "the answer", "source": "internet"})

        self.assertEqual([], gate.calls[0]["evidence"])


if __name__ == "__main__":
    unittest.main()

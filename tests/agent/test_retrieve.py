"""Tests for the retrieval node: chunk formatting and state keys populated."""

from __future__ import annotations

import unittest

from rag_app.agent.nodes.retrieve import build_retrieve_node
from rag_app.retrieval.base import RetrievalResult, RetrievedChunk


class FakeRetriever:
    """Minimal Retriever stand-in that returns a canned result."""

    def __init__(self, result: RetrievalResult) -> None:
        """Store the canned result and record every retrieve() call."""

        self.retriever_name = "fake"
        self._result = result
        self.calls: list[dict] = []

    def retrieve(self, query: str, *, limit: int = 10, filters=None) -> RetrievalResult:
        """Record the call's arguments and return the canned result."""

        self.calls.append({"query": query, "limit": limit, "filters": filters})
        return self._result


def _chunk(chunk_id: str, rank: int, *, source: str = "doc.pdf") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        rank=rank,
        score=0.9,
        text=f"text for {chunk_id}",
        metadata={"source_name": source},
    )


class RetrieveNodeTests(unittest.TestCase):
    def test_passes_query_and_limit_to_retriever(self) -> None:
        retriever = FakeRetriever(
            RetrievalResult(query="q", chunks=[], retriever_name="fake")
        )
        node = build_retrieve_node(retriever, limit=7)

        node({"query": "how does X work"})

        self.assertEqual(
            {"query": "how does X work", "limit": 7, "filters": None},
            retriever.calls[0],
        )

    def test_searches_with_standalone_query_when_present(self) -> None:
        retriever = FakeRetriever(
            RetrievalResult(query="q", chunks=[], retriever_name="fake")
        )
        node = build_retrieve_node(retriever)

        node(
            {
                "query": "explain that in more detail",
                "standalone_query": "explain cache coherence in more detail",
            }
        )

        self.assertEqual(
            "explain cache coherence in more detail", retriever.calls[0]["query"]
        )

    def test_populates_documents_info_and_source(self) -> None:
        chunks = [_chunk("a", 1, source="a.pdf"), _chunk("b", 2, source="b.pdf")]
        retriever = FakeRetriever(
            RetrievalResult(query="q", chunks=chunks, retriever_name="fake")
        )
        node = build_retrieve_node(retriever)

        update = node({"query": "q"})

        self.assertEqual(chunks, update["documents"])
        self.assertEqual("rag", update["source"])
        self.assertEqual("N", update["webscrape_required"])
        self.assertIn("text for a", update["info"])
        self.assertIn("a.pdf", update["info"])
        self.assertIn("text for b", update["info"])

    def test_empty_result_yields_placeholder_info(self) -> None:
        retriever = FakeRetriever(
            RetrievalResult(query="q", chunks=[], retriever_name="fake")
        )
        node = build_retrieve_node(retriever)

        update = node({"query": "q"})

        self.assertEqual([], update["documents"])
        self.assertEqual("Y", update["webscrape_required"])
        self.assertIn("No matching content", update["info"])


if __name__ == "__main__":
    unittest.main()

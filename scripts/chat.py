"""CLI entrypoint for chatting with the LangGraph agent.

Runs the reader -> (retrieve | converse) -> format_reply graph from
rag_app.agent as an interactive REPL, carrying chat history forward across
turns.

Usage:
    python scripts/chat.py
    python scripts/chat.py --collection rag_documents --verbose
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import logfire
from dotenv import load_dotenv

# Running this file directly puts scripts/ on sys.path, not the project root, so
# `rag_app` would not resolve. The package is not pip-installable yet (no
# pyproject.toml), so add the repo root explicitly instead of relying on the
# caller to export PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_app.agent.graph import build_agent_graph  # noqa: E402
from rag_app.agent.state import AgentState  # noqa: E402
from rag_app.agent.streaming import stream_and_log  # noqa: E402
from rag_app.retrieval import DenseRetriever, build_query_embedder  # noqa: E402
from rag_app.vectorstore.qdrant_store import QdrantVectorStore  # noqa: E402

# Dense search always returns its nearest neighbors, relevant or not -- with
# no cutoff, retrieve_node's "found nothing" signal (webscrape_required)
# would almost never fire, since there's almost always *something* nearby in
# vector space. Calibrated against rag_documents: queries topically covered
# by the corpus scored 0.68-0.70; queries clearly outside it ("recipe for
# chocolate chip cookies", "what is the capital of France") scored 0.51-0.56.
# 0.6 sits in the gap. Override with --min-score if the corpus changes.
DEFAULT_MIN_SCORE = 0.6


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the chat REPL."""

    parser = argparse.ArgumentParser(description="Chat with the RAG agent.")
    parser.add_argument(
        "--collection", default="rag_documents", help="Qdrant collection name."
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help=(
            "Drop retrieved chunks scoring below this cosine similarity "
            f"(0-1, default: {DEFAULT_MIN_SCORE}). A retrieval with nothing "
            "left above this bar counts as a miss and falls back to a web "
            "search. Pass a negative number to disable filtering."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show Logfire spans (routing, retrieval, tool use) on the console.",
    )
    return parser.parse_args()


def main() -> int:
    """Run an interactive chat loop against the compiled agent graph."""

    # Chunk text and web results can contain characters the default Windows
    # console codepage (cp1252) can't encode -- same fix as scripts/query.py.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv()
    args = parse_args()
    logfire.configure(
        service_name="rag-agent",
        send_to_logfire="if-token-present",
        console=logfire.ConsoleOptions() if args.verbose else False,
    )

    retriever = DenseRetriever(
        embedding_provider=build_query_embedder(),
        vector_store=QdrantVectorStore(collection_name=args.collection),
        score_threshold=args.min_score if args.min_score >= 0 else None,
    )
    graph = build_agent_graph(retriever)

    chat_history: list = []
    print("Chatting with the RAG agent. Type 'exit' or Ctrl+C to quit.\n")

    while True:
        try:
            query = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in {"exit", "quit"}:
            break

        # Only chat_history carries over between turns -- everything else
        # (reader's classification, retrieved documents, the source tag,
        # etc.) starts fresh each turn rather than dragging along whatever
        # the previous, unrelated question happened to leave behind.
        #
        # stream_and_log streams the graph a step at a time and logs the
        # state after each one (Logfire "graph: state now has ..." lines,
        # visible on the console with --verbose); the return value is the
        # same end state graph.invoke() would have given.
        with logfire.span("cli.turn", query=query):
            state: AgentState = stream_and_log(
                graph, {"query": query, "chat_history": chat_history}
            )
        chat_history = state["chat_history"]
        print(f"\nagent> {state['reply']}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

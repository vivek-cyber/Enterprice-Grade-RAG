"""CLI entrypoint for the web API and UI.

Runs the FastAPI app from rag_app.api, which serves the chat endpoints and,
once `npm run build` has been run in frontend/, the built React app as well.

Usage:
    python scripts/serve.py
    python scripts/serve.py --port 8000 --collection rag_documents --verbose
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import logfire
import uvicorn
from dotenv import load_dotenv

# Running this file directly puts scripts/ on sys.path, not the project root, so
# `rag_app` would not resolve. The package is not pip-installable yet (no
# pyproject.toml), so add the repo root explicitly instead of relying on the
# caller to export PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_app.api.app import create_app  # noqa: E402
from rag_app.api.config import DEFAULT_MIN_SCORE, ApiSettings  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the API server."""

    parser = argparse.ArgumentParser(description="Serve the RAG web UI and API.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help=(
            "Interface to bind (default: 127.0.0.1). There is no auth and "
            "every chat request spends Groq/Tavily quota, so binding this to "
            "a public interface exposes both."
        ),
    )
    parser.add_argument("--port", type=int, default=8000, help="Port to bind.")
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
        "--no-warm-up",
        action="store_true",
        help=(
            "Skip loading the embedding model at startup. The server comes up "
            "faster, but the first chat request pays the load instead."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show Logfire spans (routing, retrieval, tool use) on the console.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the API server until interrupted."""

    # Chunk text and web results can contain characters the default Windows
    # console codepage (cp1252) can't encode -- same fix as scripts/chat.py.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv()
    args = parse_args()
    logfire.configure(
        service_name="rag-api",
        send_to_logfire="if-token-present",
        console=logfire.ConsoleOptions() if args.verbose else False,
    )

    settings = ApiSettings(
        collection=args.collection,
        min_score=args.min_score,
        warm_up_on_start=not args.no_warm_up,
    )

    # Single worker on purpose: chat history lives in this process's memory
    # (see rag_app/api/sessions.py), and each extra worker would also load
    # its own copy of the embedding model.
    uvicorn.run(create_app(settings), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

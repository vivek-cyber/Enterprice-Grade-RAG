"""HTTP API layer: serves the agent and the built React frontend over FastAPI."""

from rag_app.api.app import create_app

__all__ = ["create_app"]

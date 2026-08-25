"""Environment-driven configuration for the web API.

Mirrors the knobs `scripts/chat.py` exposes as CLI flags (collection name,
minimum similarity score) so the web UI and the REPL can be pointed at the
same corpus with the same relevance bar. Everything reads from `RAG_API_*`
environment variables, keeping the API's own settings namespaced away from
the `QDRANT_*`/`GROQ_*` variables the layers underneath already own.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

# Dense search always returns its nearest neighbors, relevant or not. The
# same 0.6 cutoff scripts/chat.py calibrated against rag_documents applies
# here: it is what makes retrieve_node's "found nothing" signal fire at all.
DEFAULT_MIN_SCORE = 0.6


class ApiSettings(BaseSettings):
    """Runtime configuration for one API process."""

    model_config = SettingsConfigDict(env_prefix="RAG_API_", extra="ignore")

    collection: str = "rag_documents"
    # Pass a negative number to disable score filtering entirely.
    min_score: float = DEFAULT_MIN_SCORE
    # How long a conversation survives without a request, in seconds.
    session_ttl_seconds: int = 2 * 60 * 60
    # Conversations kept in memory before the least recently used is evicted.
    max_sessions: int = 100
    # The Vite dev server's default origins. Production is same-origin (the
    # API serves the built frontend), so this only matters during development.
    allowed_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    # Load the embedding model during startup instead of on the first chat
    # request. Turned off in tests, which must never touch Qdrant or torch.
    warm_up_on_start: bool = True

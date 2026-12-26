"""Tests that repeated ingestion keeps the vector store in line with the folder.

Runs against Qdrant's in-memory mode: the real client and real point
semantics, with no network and no cluster.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient

from rag_app.ingestion.embeddings.base import EmbeddingRecord
from rag_app.ingestion.models import IngestionReport
from rag_app.ingestion.pipeline import ingest_folder
from rag_app.vectorstore import qdrant_store
from rag_app.vectorstore.qdrant_store import QdrantVectorStore


class CountingEmbedder:
    """Embeds everything to the same vector and records what it was given."""

    provider_name = "fake"
    model_name = "fake-model"

    def __init__(self) -> None:
        """Start with nothing embedded."""

        self.texts: list[str] = []

    def embed_texts(
        self, texts: list[str], *, progress_callback=None
    ) -> list[EmbeddingRecord]:
        self.texts = list(texts)
        if progress_callback is not None:
            progress_callback(len(texts), len(texts))
        return [
            EmbeddingRecord(chunk_id="", vector=[1.0, 0.0], model=self.model_name)
            for _ in texts
        ]


class StoreSyncTests(unittest.TestCase):
    """Verifies skip, replace, and removal behaviour across ingestion runs."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name).resolve() / "docs"
        self.root.mkdir()
        with patch.object(
            qdrant_store, "QdrantClient", return_value=QdrantClient(":memory:")
        ):
            self.store = QdrantVectorStore(
                collection_name="chunks", url="http://unused"
            )
        self.embedder = CountingEmbedder()

    def _write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def _ingest(self, folder: Path | None = None, **kwargs) -> IngestionReport:
        self.embedder.texts = []
        return ingest_folder(
            folder or self.root,
            embedding_provider=self.embedder,
            vector_store=self.store,
            **kwargs,
        )

    def _stored_names(self) -> list[str]:
        return sorted(Path(path).name for path in self.store.list_sources().values())

    def _stored_texts(self) -> list[str]:
        return sorted(match.text for match in self.store.search([1.0, 0.0], limit=100))

    def test_unchanged_files_are_not_embedded_or_stored_again(self) -> None:
        self._write("a.txt", "alpha")
        self._ingest()

        report = self._ingest()

        self.assertEqual([], self.embedder.texts)
        self.assertEqual(1, report.unchanged_chunks)
        self.assertEqual(["alpha"], self._stored_texts())

    def test_edited_file_replaces_its_old_chunks_only(self) -> None:
        self._write("a.txt", "old text")
        self._write("b.txt", "beta")
        self._ingest()

        self._write("a.txt", "new text")
        report = self._ingest()

        self.assertEqual(["new text"], self.embedder.texts)
        self.assertEqual(1, report.removed_chunks)
        self.assertEqual(["beta", "new text"], self._stored_texts())

    def test_shortened_file_drops_its_trailing_chunks(self) -> None:
        sizing = {"chunk_size": 40, "chunk_overlap": 5}
        self._write("a.txt", "word " * 60)
        self._ingest(**sizing)
        self.assertGreater(len(self._stored_names()), 1)

        self._write("a.txt", "short")
        self._ingest(**sizing)

        self.assertEqual(["short"], self._stored_texts())

    def test_identical_copy_is_ingested_once(self) -> None:
        self._write("a.txt", "alpha")
        self._write("copy/renamed.txt", "alpha")

        report = self._ingest()

        self.assertEqual(["a.txt"], self._stored_names())
        self.assertEqual(
            {self.root / "copy" / "renamed.txt": self.root / "a.txt"},
            report.duplicate_files,
        )

    def test_copies_stored_by_an_earlier_version_are_cleaned_up(self) -> None:
        self._write("a.txt", "alpha")
        self._write("b.txt", "alpha")
        with patch("rag_app.ingestion.pipeline._find_duplicates", return_value={}):
            self._ingest()
        self.assertEqual(["a.txt", "b.txt"], self._stored_names())

        self._ingest()

        self.assertEqual(["a.txt"], self._stored_names())

    def test_renamed_file_leaves_one_copy(self) -> None:
        old = self._write("old.txt", "alpha")
        self._ingest()

        old.rename(self.root / "new.txt")
        self._ingest()

        self.assertEqual(["new.txt"], self._stored_names())

    def test_deleted_file_is_removed(self) -> None:
        self._write("a.txt", "alpha")
        gone = self._write("b.txt", "beta")
        self._ingest()

        gone.unlink()
        report = self._ingest()

        self.assertEqual(1, report.removed_chunks)
        self.assertEqual(["a.txt"], self._stored_names())

    def test_file_that_fails_to_parse_keeps_its_stored_chunks(self) -> None:
        self._write("a.txt", "alpha")
        self._write("b.txt", "beta")
        self._ingest()

        self._write("b.txt", "edited but unreadable")
        original = Path.read_text

        def fail_on_b(path: Path, *args, **kwargs) -> str:
            if path.name == "b.txt":
                raise OSError("unreadable")
            return original(path, *args, **kwargs)

        with (
            patch.object(Path, "read_text", fail_on_b),
            patch.object(Path, "read_bytes", side_effect=OSError("unreadable")),
        ):
            report = self._ingest()

        self.assertEqual(1, report.failed_count)
        self.assertEqual(["a.txt", "b.txt"], self._stored_names())

    def test_other_folders_and_unmatched_files_are_left_alone(self) -> None:
        self._write("one/a.txt", "alpha")
        self._write("two/b.txt", "beta")
        self._ingest()

        self._ingest(self.root / "one")
        self._ingest(include_globs=["one/*.txt"])

        self.assertEqual(["a.txt", "b.txt"], self._stored_names())

    def test_emptied_folder_does_not_wipe_the_store(self) -> None:
        path = self._write("a.txt", "alpha")
        self._ingest()

        path.unlink()
        self._ingest()

        self.assertEqual(["a.txt"], self._stored_names())

    def test_reembed_sends_unchanged_chunks_again(self) -> None:
        self._write("a.txt", "alpha")
        self._ingest()

        self._ingest(reembed=True)

        self.assertEqual(["alpha"], self.embedder.texts)
        self.assertEqual(["a.txt"], self._stored_names())

    def test_list_sources_reads_every_page(self) -> None:
        for index in range(5):
            self._write(f"{index}.txt", f"text {index}")
        self._ingest()

        with patch.object(qdrant_store, "DEFAULT_SCROLL_PAGE_SIZE", 2):
            self.assertEqual(5, len(self.store.list_sources()))


if __name__ == "__main__":
    unittest.main()

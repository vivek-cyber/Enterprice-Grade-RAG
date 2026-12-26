"""Tests for heading- and table-aware chunking."""

from __future__ import annotations

import unittest
from pathlib import Path

from rag_app.ingestion.chunking import chunk_document
from rag_app.ingestion.models import Document, DocumentChunk


def _chunk(
    content: str, *, engine: str = "docling", size: int = 200, overlap: int = 30
) -> list[DocumentChunk]:
    document = Document(
        id="doc",
        source_path=Path("doc.docx"),
        source_type=".docx",
        title="Doc",
        content=content,
        metadata={"parser_engine": engine},
    )
    return chunk_document(document, chunk_size=size, chunk_overlap=overlap)


def _sentences(topic: str, count: int) -> str:
    return " ".join(f"{topic} sentence number {n}." for n in range(count))


class HeadingTests(unittest.TestCase):
    """Verifies that chunks follow sections and carry their headings."""

    def test_long_sections_do_not_share_a_chunk(self) -> None:
        chunks = _chunk(
            f"# A\n\n{_sentences('Alpha', 7)}\n\n# B\n\n{_sentences('Beta', 7)}"
        )

        for chunk in chunks:
            self.assertFalse("Alpha" in chunk.text and "Beta" in chunk.text)

    def test_every_chunk_names_its_section(self) -> None:
        chunks = _chunk(f"# Guide\n\n## Scaling\n\n{_sentences('Pod', 20)}")

        self.assertGreater(len(chunks), 2)
        for chunk in chunks[1:]:
            self.assertTrue(chunk.text.startswith("Guide > Scaling\n\n"))
            self.assertEqual("Guide > Scaling", chunk.metadata["section"])

    def test_short_neighbours_are_merged(self) -> None:
        self.assertEqual(1, len(_chunk("# A\n\none\n\n# B\n\ntwo\n\n# C\n\nthree")))

    def test_merging_never_puts_text_under_the_wrong_parent(self) -> None:
        long = _sentences("Intro", 8)
        chunks = _chunk(
            f"# One\n\n{long}\n\n## Child\n\nchild text\n\n# Two\n\ntwo text"
        )

        for chunk in chunks:
            self.assertFalse("child text" in chunk.text and "two text" in chunk.text)

    def test_hash_comments_in_code_and_plain_text_are_not_headings(self) -> None:
        fenced = _chunk(
            f"# Real\n\n```\n# comment\nkey: 1\n```\n\n{_sentences('X', 15)}"
        )
        self.assertTrue(all("comment" not in c.metadata["section"] for c in fenced))

        plain = _chunk(f"# comment\n{_sentences('X', 15)}", engine="fallback")
        self.assertTrue(all(c.metadata["section"] == "" for c in plain))

    def test_unfenced_code_comments_are_not_top_level_headings(self) -> None:
        body = _sentences("Pod", 15)
        chunks = _chunk(f"## Jobs\n\nExample:\n\n# Every minute\n\n{body}")

        self.assertEqual({"Jobs"}, {c.metadata["section"] for c in chunks[1:]})


class TableTests(unittest.TestCase):
    """Verifies that tables are split between rows with headings repeated."""

    HEADER = "| Name | Value |\n| --- | --- |\n"

    def _table(self, rows: int) -> str:
        return self.HEADER + "".join(f"| item {n} | {n * 10} |\n" for n in range(rows))

    def test_long_table_repeats_column_headings_and_keeps_rows_whole(self) -> None:
        chunks = _chunk(f"# T\n\n{self._table(40)}")

        self.assertGreater(len(chunks), 2)
        rows = []
        for chunk in chunks:
            self.assertEqual(1, chunk.text.count(self.HEADER))
            rows += [r for r in chunk.text.splitlines() if r.startswith("| item")]
        self.assertEqual([f"| item {n} | {n * 10} |" for n in range(40)], rows)

    def test_table_that_fits_is_kept_whole(self) -> None:
        chunks = _chunk(f"# T\n\n{_sentences('Lead', 5)}\n\n{self._table(6)}\nAfter.")

        holding = [c for c in chunks if "| item" in c.text]
        self.assertEqual(1, len(holding))
        self.assertEqual(6, holding[0].text.count("| item"))

    def test_row_longer_than_a_chunk_does_not_loop_or_lose_text(self) -> None:
        chunks = _chunk(self.HEADER + "| big | " + "word " * 200 + "|\n| last | 1 |\n")

        self.assertGreaterEqual(sum(c.text.count("word") for c in chunks), 200)
        self.assertIn("| last | 1 |", chunks[-1].text)


class SplittingTests(unittest.TestCase):
    """Verifies size limits, overlap, and that nothing is dropped."""

    def test_overlap_starts_on_a_whole_word(self) -> None:
        text = _sentences("Overlapping", 30)
        chunks = _chunk(text, engine="fallback")

        self.assertLess(
            chunks[1].metadata["chunk_start"], chunks[0].metadata["chunk_end"]
        )
        for chunk in chunks:
            self.assertIn(chunk.text.split()[0], text.split())

    def test_no_chunk_exceeds_the_limit_and_no_text_is_lost(self) -> None:
        content = (
            f"Preamble.\n\n# {'Long title ' * 10}\n\n{_sentences('A', 30)}\n\n"
            f"### Deep\n\n| H |\n| --- |\n" + "| cell |\n" * 60 + "\n" + "x" * 900
        )
        for size, overlap in ((60, 20), (200, 30), (1200, 150)):
            chunks = _chunk(content, size=size, overlap=overlap)
            covered = set()
            for chunk in chunks:
                self.assertLessEqual(len(chunk.text), size)
                covered.update(
                    range(chunk.metadata["chunk_start"], chunk.metadata["chunk_end"])
                )
            missing = [i for i in range(len(content)) if i not in covered]
            self.assertTrue(all(content[i].isspace() for i in missing))

    def test_code_indentation_survives_at_the_start_of_a_chunk(self) -> None:
        content = "\n".join(f"key{n}:\n    nested{n}: value" for n in range(40))
        chunks = _chunk(content, engine="fallback", size=120, overlap=0)

        lines = "\n".join(chunk.text for chunk in chunks)
        self.assertEqual(content, lines)

    def test_same_input_gives_the_same_ids(self) -> None:
        text = f"# A\n\n{_sentences('Alpha', 20)}"

        ids = [chunk.id for chunk in _chunk(text)]
        self.assertEqual(ids, [chunk.id for chunk in _chunk(text)])
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()

"""Tests for detecting scanned PDFs and switching OCR on only for them."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from rag_app.ingestion.parser.docling_utils import _build_converter, has_scanned_pages


def _text_pdf(text: str) -> bytes:
    """Build a one-page PDF whose text is real text, not an image."""

    stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    body = b"%PDF-1.4\n"
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += b"%d 0 obj%s endobj\n" % (number, content)
    xref = len(body)
    body += b"xref\n0 6\n0000000000 65535 f \n"
    body += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return body + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref


class ScannedPdfTests(unittest.TestCase):
    """Verifies scan detection and the OCR switch it drives."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.scanned = Path(temp_dir.name) / "scanned.pdf"
        Image.new("RGB", (612, 792), "white").save(self.scanned)
        self.text = Path(temp_dir.name) / "text.pdf"
        self.text.write_bytes(_text_pdf("This page has a proper line of text."))
        self.broken = Path(temp_dir.name) / "broken.pdf"
        self.broken.write_bytes(b"not a pdf")

    def _pdf_options(self, path: Path):
        from docling import document_converter
        from docling.datamodel.base_models import InputFormat

        converter = _build_converter(path, document_converter)
        return converter.format_to_options[InputFormat.PDF].pipeline_options

    def test_image_only_page_counts_as_scanned(self) -> None:
        self.assertTrue(has_scanned_pages(self.scanned))

    def test_page_with_text_does_not(self) -> None:
        self.assertFalse(has_scanned_pages(self.text))

    def test_unreadable_or_missing_file_does_not_raise(self) -> None:
        self.assertFalse(has_scanned_pages(self.broken))
        self.assertFalse(has_scanned_pages(self.broken.with_name("missing.pdf")))

    def test_ocr_is_on_for_scans_only(self) -> None:
        scanned = self._pdf_options(self.scanned)
        self.assertTrue(scanned.do_ocr)
        self.assertEqual(["english"], scanned.ocr_options.lang)
        self.assertFalse(self._pdf_options(self.text).do_ocr)


if __name__ == "__main__":
    unittest.main()

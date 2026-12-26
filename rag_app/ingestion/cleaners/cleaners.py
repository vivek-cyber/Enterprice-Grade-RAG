"""Text normalization for parsed documents."""

from __future__ import annotations

import re
import unicodedata


CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HORIZONTAL_SPACE = re.compile(r"[ \t]+")
MANY_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize text while preserving paragraphs and indentation.

    Runs of spaces inside a line are noise and collapse to one. Spaces at the
    start of a line are kept: in YAML and Python they carry the meaning.
    """

    normalized = unicodedata.normalize("NFKC", text)
    normalized = CONTROL_CHARS.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = []
    for line in normalized.split("\n"):
        content = line.lstrip(" \t")
        indent = line[: len(line) - len(content)]
        cleaned_lines.append((indent + HORIZONTAL_SPACE.sub(" ", content)).rstrip())

    normalized = "\n".join(cleaned_lines)
    normalized = MANY_BLANK_LINES.sub("\n\n", normalized)
    return normalized.strip()

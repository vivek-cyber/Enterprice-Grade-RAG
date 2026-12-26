"""Deterministic, heading- and table-aware text chunking.

Docling hands over Markdown, so section headings and tables are visible in the
text. Chunks follow that structure: a new section starts a new chunk, each
chunk opens with the headings it sits under, and a table too long for one
chunk is split between rows with its column headings repeated.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from rag_app.ingestion.models import Document, DocumentChunk

_HEADING = re.compile(r"(#{1,6})\s+(\S.*)")
_TABLE_DIVIDER = re.compile(r"\|[\s:|-]*-[\s:|-]*")
_FENCE = re.compile(r"\s*(```|~~~)")
_LEADING_BLANK_LINES = re.compile(r"\A(?:[^\S\n]*\n)+")

_SECTION_SEPARATOR = " > "


@dataclass(slots=True)
class _Table:
    """Where a table sits in the text, and where its rows begin."""

    start: int
    end: int
    header: str
    row_starts: list[int]


@dataclass(slots=True)
class _Section:
    """A run of text under one heading, or several short neighbours merged."""

    start: int
    end: int
    # 0 for text that comes before any heading.
    level: int
    # Headings above the section, shown on its first chunk.
    parents: tuple[str, ...]
    # The same plus its own heading, shown on every later chunk.
    path: tuple[str, ...]


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split a document into stable chunks that follow its headings and tables."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = document.content.strip()
    if not text:
        return []

    # Only Docling writes Markdown. In .txt files and fallback-parser output, a
    # line starting with "#" is a script comment or a C #define, not a heading.
    structured = document.metadata.get("parser_engine") == "docling"
    sections, tables = _parse_structure(text, structured=structured)

    chunks: list[DocumentChunk] = []
    for section in _merge_short_sections(text, sections, chunk_size):
        for start, end, path, header in _split_section(
            text, section, tables, chunk_size, chunk_overlap
        ):
            body = _trim(text, start, end)
            if not body:
                continue
            section_path = _SECTION_SEPARATOR.join(path)
            context = _context_line(path, chunk_size)
            chunk_text = (f"{context}\n\n" if context else "") + header + body
            chunk_index = len(chunks)
            chunks.append(
                DocumentChunk(
                    id=_stable_chunk_id(document.id, chunk_index, chunk_text),
                    document_id=document.id,
                    text=chunk_text,
                    chunk_index=chunk_index,
                    metadata={
                        **document.metadata,
                        "source_path": str(document.source_path),
                        "source_type": document.source_type,
                        "section": section_path,
                        "chunk_start": start,
                        "chunk_end": end,
                    },
                )
            )

    return chunks


def _trim(text: str, start: int, end: int) -> str:
    """Drop surrounding whitespace, but keep the first line's indentation."""

    piece = text[start:end].rstrip()
    if start == 0 or text[start - 1] == "\n":
        return _LEADING_BLANK_LINES.sub("", piece)
    return piece.lstrip()


def _parse_structure(
    text: str, *, structured: bool
) -> tuple[list[_Section], list[_Table]]:
    """Find the sections and tables, ignoring anything inside a code block."""

    sections = [_Section(0, len(text), 0, (), ())]
    tables: list[_Table] = []
    if not structured:
        return sections, tables

    lines: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        lines.append((offset, line.rstrip()))
        offset += len(line)

    open_headings: list[tuple[int, str]] = []
    top_level: int | None = None
    index = 0
    while index < len(lines):
        start, line = lines[index]

        if fence := _FENCE.match(line):
            index = _after_code_block(lines, index, fence.group(1))
            continue

        heading = _HEADING.fullmatch(line)
        level = len(heading.group(1)) if heading else 0
        # Code samples in Word files lose their code block, leaving comments
        # such as "# Every minute" looking like top-level headings. Docling
        # starts those documents at "##", so a later "#" is not a heading.
        if heading and not (level == 1 and top_level not in (None, 1)):
            top_level = level if top_level is None else top_level
            title = heading.group(2).strip()
            open_headings = [item for item in open_headings if item[0] < level]
            sections[-1].end = start
            parents = tuple(name for _, name in open_headings)
            sections.append(
                _Section(start, len(text), level, parents, (*parents, title))
            )
            open_headings.append((level, title))

        is_table = (
            line.startswith("|")
            and index + 1 < len(lines)
            and _TABLE_DIVIDER.fullmatch(lines[index + 1][1])
        )
        if is_table:
            first = index
            while index < len(lines) and lines[index][1].startswith("|"):
                index += 1
            rows = [row_start for row_start, _ in lines[first + 2 : index]]
            end = lines[index][0] if index < len(lines) else len(text)
            header = f"{line}\n{lines[first + 1][1]}\n"
            tables.append(_Table(start, end, header, rows))
            continue

        index += 1

    return [s for s in sections if text[s.start : s.end].strip()], tables


def _after_code_block(lines: list[tuple[int, str]], index: int, fence: str) -> int:
    """Return the line after a code block, or the next line if it never closes."""

    for closing in range(index + 1, len(lines)):
        if lines[closing][1].strip() == fence:
            return closing + 1
    return index + 1


def _merge_short_sections(
    text: str, sections: list[_Section], chunk_size: int
) -> list[_Section]:
    """Join neighbouring sections that fit in one chunk together.

    Slides and step-by-step guides have many sections of a line or two, which
    are too small to search well alone. A section only joins one at the same
    or a higher level, so the headings a chunk opens with are true of all of it.
    A heading with no text of its own always joins the section after it.
    """

    merged: list[_Section] = []
    for section in sections:
        previous = merged[-1] if merged else None
        if previous is not None and section.level >= previous.level:
            context = len(_context_line(previous.parents, chunk_size))
            if section.end - previous.start + context + 2 <= chunk_size:
                previous.end = section.end
                continue
            if (
                previous.level
                and "\n" not in text[previous.start : previous.end].strip()
            ):
                previous.end = section.end
                previous.path = section.path
                continue
        merged.append(section)
    return merged


def _split_section(
    text: str,
    section: _Section,
    tables: list[_Table],
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int, tuple[str, ...], str]]:
    """Cut a section into (start, end, headings, table header) pieces."""

    pieces: list[tuple[int, int, tuple[str, ...], str]] = []
    start = section.start
    while start < section.end:
        # The section's own heading is already the first line of its first
        # piece; later pieces have lost it and need it added back.
        path = section.parents if start == section.start else section.path
        context = _context_line(path, chunk_size)
        budget = chunk_size - (len(context) + 2 if context else 0)

        header = ""
        table = _table_containing(tables, start)
        if table is not None and len(table.header) <= budget // 2:
            header = table.header
            budget -= len(header)

        end = min(start + budget, section.end)
        overlap = min(chunk_overlap, budget // 2)
        if end < section.end:
            cut = _table_cut(tables, start, end, budget)
            if cut is not None:
                end, overlap = cut, 0
            else:
                end = _find_boundary(text, start, end)
        pieces.append((start, end, path, header))

        if end >= section.end:
            break
        start = _next_start(text, tables, start, end, overlap)
    return pieces


def _table_containing(tables: list[_Table], position: int) -> _Table | None:
    """Return the table whose rows position falls in, past its header."""

    for table in tables:
        if table.start < position < table.end:
            return table
    return None


def _table_cut(tables: list[_Table], start: int, end: int, budget: int) -> int | None:
    """Pick where to cut when end lands inside a table; None if it does not.

    A table that fits in a chunk of its own is moved there whole, unless that
    would strand a short lead-in such as its caption. Otherwise the cut goes
    between rows. A single row longer than a chunk has no such cut, and is
    left to the ordinary boundary search.
    """

    for table in tables:
        if not table.start < end < table.end:
            continue
        fits_alone = table.end - table.start <= budget
        if fits_alone and table.start - start >= budget // 4:
            return table.start
        # The first row is not a cut: it would leave a header with no rows.
        return max(
            (row for row in table.row_starts[1:] if start < row <= end), default=None
        )
    return None


def _next_start(
    text: str, tables: list[_Table], start: int, end: int, overlap: int
) -> int:
    """Step back by the overlap, but not into a table or the middle of a word."""

    candidate = end - overlap
    if candidate <= start or _table_containing(tables, candidate) is not None:
        return end
    if not text[candidate - 1].isspace():
        while candidate < end and not text[candidate].isspace():
            candidate += 1
        if candidate == end:
            # One unbroken run of characters: there is no word start to find.
            return end - overlap
    return candidate


def _context_line(path: tuple[str, ...], chunk_size: int) -> str:
    """Render the headings above a chunk, keeping the nearest if space is short."""

    limit = chunk_size // 4
    kept: list[str] = []
    for title in reversed(path):
        if len(_SECTION_SEPARATOR.join([title, *kept])) > limit:
            break
        kept.insert(0, title)
    return _SECTION_SEPARATOR.join(kept)


def _find_boundary(text: str, start: int, end: int) -> int:
    window = text[start:end]
    for separator in ("\n\n", "\n", ". ", " "):
        index = window.rfind(separator)
        if index >= int(len(window) * 0.5):
            return start + index + len(separator)
    return end


def _stable_chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(
        f"{document_id}:{chunk_index}:{text}".encode("utf-8")
    ).hexdigest()
    return digest

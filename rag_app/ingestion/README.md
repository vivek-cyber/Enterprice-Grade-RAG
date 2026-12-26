# `rag_app.ingestion`

Everything needed to turn a folder of source documents into embedded,
checkpointed chunks. The entrypoint is `ingest_folder()` in `pipeline.py`;
everything else in this package is a stage it calls, in this order:

1. **`file_discovery.py`** — walk the source folder, hash each file
   (sha256), and classify it as supported or skipped based on extension.
2. **`parser/`** — one `BaseParser` subclass per file type
   (`txt_parser.py`, `html_parser.py`, `pdf_parser.py`, `docx_parser.py`,
   `pptx_parser.py`). `parser/__init__.py` maps extensions to parser
   instances via `build_parser_registry()`.
3. **`cleaners/cleaners.py`** — `clean_text()` normalizes unicode, strips
   control characters, and collapses excess whitespace/blank lines.
4. **`chunking/chunking.py`** — `chunk_document()` splits cleaned text into
   overlapping, deterministically-ID'd chunks (same input always produces
   the same chunk IDs, which is what makes checkpointing and re-ingestion
   safe).
5. **`checkpoint.py`** — `ChunkCheckpointStore` persists each file's
   parsed+chunked result to `.ingest_cache/` as soon as it's produced, keyed
   by content hash + chunk parameters, so a crashed run resumes without
   reparsing finished files.
6. **`embeddings/`** — `EmbeddingProvider` implementations that turn chunk
   text into vectors (see below).

`models.py` holds the shared dataclasses (`Document`, `DocumentChunk`,
`FileRecord`, `ParseResult`, `IngestionReport`) that every stage passes
between each other.

## Parsers (`parser/`)

Every rich-format parser (`pdf`, `docx`, `pptx`, `html`) follows the same
two-tier pattern, implemented via `parse_with_docling()` /
`parse_with_fallback()`:

- **Primary path**: convert via [Docling](https://github.com/docling-project/docling)
  (`docling_utils.py`), which does layout-aware extraction (tables, reading
  order) and exports Markdown.
- **Fallback path**: if Docling isn't installed, fails, or (for PDFs)
  silently drops pages — `docling_utils._reject_incomplete_conversion`
  treats a partial-success conversion as a failure rather than returning a
  truncated document — fall back to a format-specific plain extractor
  (`pypdf`, `python-docx`, `python-pptx`, or a raw XML/BeautifulSoup parse).

PDFs are read with Docling's **pdfium** reader. Its default reader passed 5.5 GB
of memory on a 6-page paper, so most PDFs used to end up on the fallback path
and lose their tables; pdfium stayed near 3 GB on the same files.

**OCR** (reading text from page images) switches on only for PDFs that contain
scanned pages, as found by `has_scanned_pages()`. It uses RapidOCR's English
models, and within such a PDF reads only pages mostly covered by an image.
Formulas are not transcribed, and charts and pictures are not described.

`TxtParser` has no Docling path; it just tries a list of encodings in order
(`encodings` class attribute) and records which one it used.

Add a new file type by subclassing `BaseParser`, setting `parser_name` and
`supported_extensions`, and registering the instance in
`parser/__init__.py`'s `DEFAULT_PARSERS`.

## Embeddings (`embeddings/`)

- **`base.py`** — the `EmbeddingProvider` Protocol (`embed_texts(texts,
  progress_callback=...) -> list[EmbeddingRecord]`) that every provider
  implements.
- **`nomic_provider.py`** — the only production backend: runs
  `nomic-ai/nomic-embed-text-v1.5` locally via `sentence-transformers`
  (offline, 768-dim, no rate limits). Handles Matryoshka truncation
  (`output_dimensionality`) and prefix-conditioning — **documents and
  queries need different prefixes** (`search_document: ` vs.
  `search_query: `); ingestion always uses the document prefix, so any
  future retrieval code must apply `DEFAULT_QUERY_PREFIX` itself.
- **`fallback_provider.py`** — `FallbackEmbeddingProvider` chains several
  providers and falls through to the next on any exception; not currently
  wired into `scripts/ingest.py` (which uses `NomicEmbeddingProvider`
  directly) but available for a future multi-backend setup.

## Chunking

`chunk_document()` follows the headings and tables in Docling's Markdown, with
`chunk_size` (1200 characters) as the upper limit:

- A new section starts a new chunk. Short neighbouring sections are merged.
- Each chunk opens with the headings it sits under (`Guide > Scaling`), also
  stored as `section` in its metadata.
- A table is kept whole if it fits, otherwise split between rows with its
  column headings repeated (unless those take over half the chunk).
- Long text still overlaps by `chunk_overlap`, starting on a whole word.

Indentation at the start of a line is kept, since YAML and Python depend on it.
Docling drops it from code samples in Word files, so those still lose it.

Text not produced by Docling (`.txt` files, fallback parsers) has no reliable
headings, so there only the size limit and natural breaks apply.

## Re-ingesting a folder

With a vector store, `ingest_folder()` compares its chunks with
`VectorStore.list_sources()` and only embeds and uploads the missing ones. It
uploads before it deletes, so an edited file is never absent from the store.
`_find_stale_chunks()` decides what is deleted and is deliberately cautious: a
file that failed to parse or came back empty, a file in another folder, and a
run that produced no chunks at all never cause a delete.

Identical copies are detected within one run only. The same file ingested from
two separate folders in separate runs is still stored twice. Chunk ids do not
depend on the embedding model, so pass `reembed=True` (`--reembed`) after
changing it.

## Checkpointing (`checkpoint.py`)

`ChunkCheckpointStore` is content-addressed: the cache key is a hash of
`(schema version, resolved file path, file sha256, chunk_size,
chunk_overlap)`. Editing a source file, moving it, or changing chunk
parameters naturally misses the cache instead of serving stale chunks.
Entries are written atomically (temp file + `os.replace`) so a kill mid-write
can't corrupt an entry — worst case it's just a cache miss on the next run.

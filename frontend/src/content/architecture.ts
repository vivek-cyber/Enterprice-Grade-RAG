/** The architecture content: diagrams and prose for every pipeline stage.
 *
 * Positions are hand-authored on the grids below rather than computed by a
 * layout engine. These diagrams are written content, not runtime data --
 * hand coordinates are reviewable in a diff, they let the fallback edges and
 * annotations be placed deliberately, and every canvas uses fitView so the
 * absolute numbers never need to be responsive.
 */

import type {
  ArchitectureContent,
  ArchitectureStage,
  StageId,
} from './architecture.types'

/** Column and row pitch for the high-level diagram. */
/* The column pitch has to clear the 250px node plus its edge label, or
 * the label renders on top of the next node. */
export const GRID = { col: 440, row: 230 }
/** Detail diagrams run denser and mostly top-to-bottom. */
const DETAIL = { col: 400, row: 150 }

const at = (col: number, row: number) => ({
  x: col * DETAIL.col,
  y: row * DETAIL.row,
})

export const STAGE_ORDER: readonly StageId[] = [
  'ingestion',
  'vectorstore',
  'retrieval',
  'agent',
]

const ingestion: ArchitectureStage = {
  id: 'ingestion',
  title: 'Ingestion',
  tagline: 'files to embedded chunks',
  overview: [
    'Ingestion is a batch process that turns a folder of documents into searchable data. It reads each file, splits the content into smaller chunks, and generates a 768-dimensional embedding vector for each chunk that captures its semantic meaning. These vectors are then stored in a vector database for similarity-based search.',
    'The ingestion process runs locally without network access, except for the final write to the vector database. It only needs to be rerun when the source documents change. It is also fault-tolerant and resumable: after each file is successfully processed, its progress is persisted to disk, so if the job is interrupted or crashes, it can resume from the last completed file rather than reprocessing the entire corpus.',
  ],
  steps: [
    {
      id: 'discover',
      title: 'Discover and hash',
      what: 'Walks the source folder, including every subfolder, and writes down one entry per file: where it is, what type it is, how big it is, and a fingerprint of its contents.',
      why: 'The pipeline needs a list of what to process, and a trustworthy way to tell whether a file has changed since the last run. Filenames cannot answer that — a file can be edited without being renamed, or renamed without being edited.',
      how: 'The fingerprint is a SHA-256 hash: a short string calculated from the file\'s bytes, where identical bytes always give the same string and any edit gives a completely different one. It is read in 1 MB blocks, so a huge PDF never has to fit in memory just to be identified.',
      notes: [
        'The hash identifies content, not filenames. That is what lets every later step be safely repeated — re-running over an unchanged file produces exactly the same result.',
        'A file whose type has no parser is recorded as skipped, with the reason, rather than silently dropped.',
      ],
      sourceFiles: ['rag_app/ingestion/file_discovery.py'],
    },
    {
      id: 'checkpoint',
      title: 'Check the cache',
      what: 'Before doing any real work on a file, looks it up in an on-disk record of files already processed. On a hit, it skips reading, cleaning and chunking entirely and loads the finished chunks straight from a saved file.',
      why: 'Reading documents is the expensive, restart-hostile part of the stage: a large PDF costs minutes of CPU, and a run killed later on used to throw every one of those minutes away. Without this record an interrupted run would start again from zero every single time, which on a corpus this size means it might never finish at all.',
      how: 'The cache key is a hash of five things together: the schema version, the file\'s full path, its content fingerprint, the chunk size and the chunk overlap. If any one of them changes, the key changes, the lookup misses, and the file is reprocessed.',
      notes: [
        'Two identical files sitting at different paths stay separate entries, and changing the chunk size automatically invalidates every existing entry.',
        'Entries are written to a temporary file which is then renamed — an operation the filesystem completes either fully or not at all. A process killed mid-write can only ever produce a cache miss, never a half-written entry that would be read back as valid.',
      ],
      sourceFiles: ['rag_app/ingestion/checkpoint.py'],
    },
    {
      id: 'parse',
      title: 'Parse with Docling',
      what: 'Turns each file into plain text, keeping the structure that matters — tables stay tables, and the text comes out in proper reading order.',
      why: 'PDFs, Word files and slide decks store text tangled up with layout information. Pulling the text out naively gives you a two-column page read straight across as a single jumbled line, and tables flattened into meaningless runs of numbers. Text that arrives scrambled here stays scrambled through every later step.',
      how: 'PDF, Word, PowerPoint and HTML each have their own parser, and all four try Docling first — a converter that looks at the page layout to work out what is a heading, a column or a table cell, and writes the result out as Markdown. Plain text files skip all of this and go straight to working out their character encoding.',
      notes: [
        'Scanned pages are photographs of text, so PDFs that contain them are read with OCR, which turns the picture of a page back into words. Other PDFs skip it, because it is slow and their text is already readable.',
        'Classifying and describing pictures is switched off. It exhausted memory partway through most documents, and the figure captions the author wrote are already sitting in the text layer anyway.',
        'PDFs are opened with the pdfium reader. Docling\'s default reader used more than 5.5 GB on a six-page paper; pdfium stayed near 3 GB.',
        'Docling is pinned to the CPU. Running its layout model on the GPU exhausted 8 GB of video memory on one large PDF; the GPU is spent on the embedding step instead, which is the bulk of the work and behaves predictably there.',
      ],
      sourceFiles: [
        'rag_app/ingestion/parser/docling_utils.py',
        'rag_app/ingestion/parser/pdf_parser.py',
      ],
    },
    {
      id: 'guard',
      title: 'Reject partial conversions',
      what: 'Checks whether the conversion actually finished, and treats anything less than complete as a failure.',
      why: 'Docling does not raise an error when a page fails partway through — it quietly drops that page and hands back a result flagged as partial. The output looks like a perfectly normal document while silently missing content. That is worse than an outright crash, because nothing further down the line has any way to notice, and the missing pages simply become answers the system cannot give.',
      how: 'The guard reads the status Docling reports and rejects anything marked failed or partly successful, along with any conversion that comes back empty. That forces a simpler backup parser to run instead, one per format: pypdf for PDFs, a direct read of the raw XML inside the file for Word and PowerPoint, and Python\'s built-in HTML parser for web pages.',
      notes: [
        'A backup parse loses the layout awareness — tables and reading order stop being understood — but still produces usable text, and the run reports it separately so a degraded file is visible rather than indistinguishable from a clean one.',
        'beautifulsoup4, python-docx and python-pptx are installed as dependencies but nothing currently imports them; the backup parsers read the underlying XML directly instead.',
      ],
      sourceFiles: [
        'rag_app/ingestion/parser/docling_utils.py',
        'rag_app/ingestion/parser/pdf_parser.py',
        'rag_app/ingestion/parser/docx_parser.py',
      ],
    },
    {
      id: 'clean',
      title: 'Normalise the text',
      what: 'Tidies the extracted text into one consistent form before anything is measured against it.',
      why: 'The same visible character can be stored several different ways, and documents arrive full of invisible junk — stray control characters, Windows versus Unix line endings, doubled spaces. None of it changes what the text means to a reader, but all of it changes the numbers calculated later, so identical sentences from two sources would not look identical to the system.',
      how: 'Text is converted to Unicode NFKC, a standard form that rewrites look-alike characters into one canonical spelling. Control characters are stripped, line endings are converted to Unix style, runs of spaces and tabs within a line are collapsed to a single space, trailing whitespace is trimmed off each line, and three or more line breaks in a row are reduced to two — so at most one blank line ever survives between paragraphs.',
      sourceFiles: ['rag_app/ingestion/cleaners/cleaners.py'],
    },
    {
      id: 'chunk',
      title: 'Split along headings and tables',
      what: 'Cuts each document into chunks — short passages of at most about 1200 characters. When a long passage has to be cut, the next chunk repeats its last 150 characters. That repeat is the chunk overlap.',
      why: 'A whole document is too large to be a useful search result: a question deserves the paragraph that answers it, not a 60-page PDF. The overlap exists because a sentence that happens to land exactly on a boundary would otherwise be cut in half, leaving neither piece able to answer a question about it.',
      how: 'A new section starts a new chunk, and each chunk opens with the headings it sits under. A table that is too long is cut between rows, with its column headings repeated. Long text is cut at a paragraph, line, sentence or word boundary, as long as that boundary falls in the back half of the chunk. Each chunk gets an id built by hashing the document id, the chunk\'s position and its text together.',
      notes: [
        'Those ids are deterministic — the same content always produces the same id, byte for byte. That is precisely what makes both the cache lookup and the write to Qdrant safe to repeat without creating duplicates.',
      ],
      sourceFiles: ['rag_app/ingestion/chunking/chunking.py'],
    },
    {
      id: 'embed',
      title: 'Embed locally',
      what: 'Converts each chunk into an embedding: a vector of 768 floating-point numbers that represents its meaning, arranged so that chunks about similar topics end up with similar vectors. "Embedding" is what the vector represents; "vector" is the data structure — in practice the two words are used interchangeably.',
      why: 'A computer cannot compare meaning directly. Embedding text as a vector is what makes "these two chunks are about the same thing" into something measurable — a distance between two points that can be calculated and sorted, which is the entire basis of the search later.',
      how: 'Chunks go through Nomic Embed Text v1.5 in batches of 32, running on this machine through sentence-transformers. Because it runs locally there is no per-request cost, no rate limit and no network round trip.',
      notes: [
        'Documents are embedded with a "search_document: " prefix, and questions use a different prefix at search time. Mixing the two up ranks noticeably worse while producing no error message anywhere — see the prefix guard in the Retrieval stage.',
        'Asking for fewer than 768 numbers does not just slice the end off the vector: the full-width vector is re-centred and re-scaled first, then truncated, then scaled back to unit length so the short version is still comparable to everything else.',
        'The model is loaded on the first embed call rather than up front, so building a provider that never gets used costs nothing.',
      ],
      sourceFiles: ['rag_app/ingestion/embeddings/nomic_provider.py'],
    },
    {
      id: 'upsert',
      title: 'Write to Qdrant',
      what: 'Sends every vector, along with the chunk text and its metadata, to Qdrant — the vector database, a store whose whole specialty is holding vectors and finding the ones nearest to a given one. They go over in batches of 256.',
      why: 'This is the point where the work becomes searchable — everything before it was preparation held in memory and on local disk.',
      how: 'The operation is an upsert, meaning insert-or-update: writing a chunk that is already there overwrites it in place instead of adding a second copy. Combined with the deterministic ids from the splitting step, that makes re-running ingestion harmless. Chunks already stored are skipped before embedding, and once the new ones are written, chunks left over from edited or deleted files are removed. This is the only step in the whole stage that uses the network.',
      sourceFiles: [
        'rag_app/ingestion/pipeline.py',
        'rag_app/vectorstore/qdrant_store.py',
      ],
    },
    {
      id: 'resume',
      title: 'Survive the leak',
      what: 'Runs ingestion under a wrapper — the --auto-resume flag — that restarts the script as a brand new process whenever it exits with an error.',
      why: 'Docling\'s PDF reader leaks memory — it keeps claiming memory and never gives it back — so on a large corpus the process grows until the operating system kills it. Fixing that inside somebody else\'s library was not realistic, so the run is made to survive it instead.',
      how: 'The wrapper watches the exit code and starts the script again from scratch on anything non-zero. A fresh process starts with clean memory, and because every completed file is already in the cache, each restart only reparses the one file that was in progress when it died.',
      notes: [
        'Progress is measured by counting cache entries on disk, not by reading the subprocess output.',
        'It gives up after 20 attempts by default, or as soon as a restart produces no new cached files at all — a restart loop that is not making progress is a bug to surface, not something to sit through.',
        'The cache covers reading, cleaning and chunking only. Embedding and the write to Qdrant run once, after every file has been chunked, so a process that dies during embedding replays the cache in seconds and then embeds the whole corpus again from the start.',
      ],
      sourceFiles: ['scripts/ingest.py'],
    },
  ],
  detailDiagram: {
    nodes: [
      { id: 'files', label: 'Source folder', caption: 'PDF · DOCX · PPTX · HTML · TXT', kind: 'artifact', position: at(0, 0) },
      { id: 'discover', label: 'Discover and hash', caption: 'recursive glob · SHA-256', kind: 'step', position: at(0, 1) },
      { id: 'checkpoint', label: 'Cached already?', caption: 'key: version + path + hash + chunk sizing', kind: 'decision', position: at(0, 2) },
      { id: 'parse', label: 'Parse with Docling', caption: 'layout-aware · tables · reading order', kind: 'step', position: at(0, 3) },
      { id: 'guard', label: 'Conversion complete?', caption: 'partial results are rejected', kind: 'decision', position: at(0, 4) },
      { id: 'fallback', label: 'Fallback parser', explainedBy: 'guard', caption: 'pypdf · raw OOXML · slide XML · built-in HTML', kind: 'step', position: at(1, 4) },
      { id: 'clean', label: 'Normalise the text', caption: 'NFKC · strip control chars · collapse space', kind: 'step', position: at(0, 5) },
      { id: 'chunk', label: 'Split into chunks', caption: 'by heading and table · up to 1200 characters', kind: 'step', position: at(0, 6) },
      { id: 'save', label: 'Write the checkpoint', explainedBy: 'checkpoint', caption: 'atomic, one file at a time', kind: 'step', position: at(1, 6) },
      { id: 'embed', label: 'Embed locally', caption: 'Nomic v1.5 · 768-d · document prefix', kind: 'step', position: at(0, 7) },
      { id: 'upsert', label: 'Upsert to Qdrant', caption: 'batches of 256', kind: 'step', position: at(0, 8) },
      { id: 'qdrant', label: 'Qdrant', caption: 'the only network call in this stage', explainedBy: 'upsert', kind: 'store', accent: 'vectorstore', position: at(1, 8) },
      { id: 'resume', label: 'Docling slowly claims memory it never gives back, so a long run eventually dies. Auto-resume simply restarts the script on any error, and because finished files are already cached, each restart only reparses the one file that was in progress.', kind: 'note', position: at(1, 2) },
    ],
    edges: [
      { id: 'i1', source: 'files', target: 'discover' },
      { id: 'i2', source: 'discover', target: 'checkpoint' },
      { id: 'i3', source: 'checkpoint', target: 'parse', label: 'miss' },
      { id: 'i4', source: 'checkpoint', target: 'embed', label: 'hit — reuse the chunks', variant: 'cached', sourceHandle: 'left', targetHandle: 'left' },
      { id: 'i5', source: 'parse', target: 'guard' },
      { id: 'i6', source: 'guard', target: 'clean', label: 'complete' },
      { id: 'i7', source: 'guard', target: 'fallback', label: 'partial or failed', variant: 'fallback', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'i8', source: 'fallback', target: 'clean', sourceHandle: 'bottom', targetHandle: 'right' },
      { id: 'i9', source: 'clean', target: 'chunk' },
      { id: 'i10', source: 'chunk', target: 'save', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'i11', source: 'chunk', target: 'embed' },
      { id: 'i12', source: 'embed', target: 'upsert' },
      { id: 'i13', source: 'upsert', target: 'qdrant', sourceHandle: 'right', targetHandle: 'left' },
    ],
  },
}

const vectorstore: ArchitectureStage = {
  id: 'vectorstore',
  title: 'Vector store',
  tagline: 'where the vectors live',
  overview: [
    'The vector store is a deliberately thin abstraction layer over the vector database. It exposes exactly five operations — ensure a collection exists, upsert points into it, search it, list what is stored, and delete from it — behind a single Protocol that both Ingestion and Retrieval are written against.',
    'Neither stage imports Qdrant directly, which keeps all database-specific code behind one boundary. Adopting a different vector database means writing one new implementation of that Protocol rather than rewriting two stages, and the test suite can substitute a fake implementation at no cost.',
  ],
  steps: [
    {
      id: 'protocol',
      title: 'The five operations',
      what: 'Defines the contract every vector database has to satisfy to be usable here: ensure a collection, upsert points, search, list what is stored, delete.',
      why: 'It keeps all database-specific code behind one boundary. Ingestion and Retrieval never import Qdrant, so the day another store is needed, nothing above this line has to change — and in the meantime the tests can substitute a fake one for free.',
      how: 'It is a Python Protocol, which is simply a list of methods an implementation must provide. Everything above it speaks in three plain records: a point going in, a match coming out, and a metadata filter.',
      notes: [
        'The filter supports exact match and any-of, combined with AND. Ranges, substring matching and negation are deliberately left out until something actually needs them.',
      ],
      sourceFiles: ['rag_app/vectorstore/base.py'],
    },
    {
      id: 'collection',
      title: 'Create the collection',
      what: 'Makes sure the collection — the named container that holds the vectors — exists, and quietly does nothing if it already does.',
      why: 'Being safe to call every single run means there is no separate setup step to remember, and no failure the first time the app meets an empty database.',
      how: 'A new collection is created using cosine distance, which measures the angle between two vectors rather than how long they are, so it compares direction — meaning — and ignores magnitude. The vector width is not hardcoded anywhere: ingestion measures the first vector it actually produced and creates the collection to fit.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'indexes',
      title: 'Index the filter fields',
      what: 'Creates lookup indexes on three metadata fields — source type, source name and source extension — at the same moment the collection is created.',
      why: 'This is not a speed optimisation, it is a correctness requirement. Qdrant Cloud rejects a filter on a field that has no index with a 400 error rather than falling back to a slower scan, so without these, filtering does not run slowly — it simply fails.',
      how: 'The indexes are created alongside the collection so the two can never drift apart. Filtering on any field outside that set, against a collection that already exists, needs its index created by hand first.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'pointid',
      title: 'Derive a stable point id',
      what: 'Converts each chunk id into a form Qdrant is willing to accept as a point id.',
      why: 'Chunk ids are SHA-256 hex strings, and Qdrant only accepts either an unsigned integer or a UUID as a point id. Some conversion has to happen, and it has to be repeatable — a conversion that produced a different id each run would fill the vector database with duplicates of the same chunk.',
      how: 'Each chunk id is mapped to a UUIDv5 under a fixed namespace, which is a deterministic transformation: the same chunk id always produces the same UUID. Re-ingesting an unchanged chunk therefore overwrites the same point instead of adding another copy.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'search',
      title: 'Search',
      what: 'Takes a query vector, a maximum number of results, an optional filter and an optional minimum score, and returns the matching chunks with their text, metadata and score.',
      why: 'This is the read path, and it is the only call Retrieval gets to make. Everything that stage does — its candidate budget, its filter, its score floor — has to be expressible in these arguments, because there is no second round trip in which to apply any of it.',
      how: 'The minimum score is applied by Qdrant itself rather than by the caller afterwards, so weak matches are discarded inside the vector database and never travel back over the network at all.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'filters',
      title: 'Translate the filter',
      what: 'Converts the plain filter record used everywhere else into the specific shape Qdrant expects.',
      why: 'It is the piece that keeps Qdrant\'s query syntax from leaking into calling code — without it, every caller would have to build database-specific filter objects and the wrapper would be pointless.',
      how: 'A filter that is absent or empty becomes no filter at all, rather than an empty one Qdrant would still spend time evaluating. Otherwise each field becomes one condition and all the conditions are combined with AND.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
  ],
  detailDiagram: {
    nodes: [
      { id: 'protocol', label: 'VectorStore Protocol', caption: 'ensure · upsert · search · list · delete', kind: 'artifact', position: at(0, 0) },
      { id: 'collection', label: 'Ensure the collection', caption: 'cosine distance · 768 dimensions', kind: 'step', position: at(0, 1) },
      { id: 'indexes', label: 'Index the filter fields', caption: 'source type · name · extension', kind: 'step', position: at(0, 2) },
      { id: 'pointid', label: 'Derive the point id', caption: 'UUIDv5 from the SHA-256 chunk id', kind: 'step', position: at(0, 3) },
      { id: 'upsert', label: 'Upsert', caption: 'batches of 256', explainedBy: 'pointid', kind: 'step', position: at(0, 4) },
      { id: 'search', label: 'Search', caption: 'vector + limit + score threshold', kind: 'step', position: at(1, 2) },
      { id: 'filters', label: 'Translate the filter', caption: 'equals · any-of, combined with AND', kind: 'step', position: at(1, 3) },
      { id: 'qdrant', label: 'Qdrant collection', explainedBy: 'collection', caption: 'cloud or self-hosted', kind: 'store', position: at(1, 5) },
      { id: 'why', label: 'Filtering on a field with no index does not run slowly — it fails outright with an error, because Qdrant Cloud never falls back to scanning. So these indexes are required for filtering to work at all, not a speed setting.', kind: 'note', position: at(1, 1) },
    ],
    edges: [
      { id: 'v1', source: 'protocol', target: 'collection' },
      { id: 'v2', source: 'collection', target: 'indexes' },
      { id: 'v3', source: 'indexes', target: 'pointid' },
      { id: 'v4', source: 'pointid', target: 'upsert' },
      { id: 'v5', source: 'upsert', target: 'qdrant', label: 'writes', sourceHandle: 'bottom', targetHandle: 'left' },
      { id: 'v6', source: 'protocol', target: 'search', sourceHandle: 'right', targetHandle: 'top' },
      { id: 'v7', source: 'search', target: 'filters' },
      { id: 'v8', source: 'filters', target: 'qdrant', label: 'reads' },
    ],
  },
}

const retrieval: ArchitectureStage = {
  id: 'retrieval',
  title: 'Retrieval',
  tagline: 'question to ranked chunks',
  overview: [
    'Retrieval is Ingestion run in reverse. The same model embeds an incoming question rather than a document, and the vector database is searched for the nearest vectors rather than written to. Because the match is computed over embeddings rather than keywords, a question can retrieve the passage that answers it even when the two share no vocabulary.',
    'The substantive work sits between the search and the result. The retriever over-fetches candidates, caps how many chunks any single source document may contribute, and discards everything below a minimum cosine similarity of 0.6. That floor is what makes an empty result meaningful: "nothing here matches" becomes an outcome the agent can act on rather than a near-miss dressed up as an answer.',
  ],
  steps: [
    {
      id: 'guard',
      title: 'Refuse the wrong embedder',
      what: 'Checks, at the moment the retriever is built, that it was handed a question-embedder rather than a document-embedder, and refuses to start otherwise.',
      why: 'Documents are embedded with one prefix and questions with another, and using the wrong one produces no error, no crash and no warning — just quietly worse results. That is the hardest class of bug there is, because everything appears to work and only the answer quality suffers. Failing loudly at startup converts a silent, permanent degradation into an obvious one-line failure.',
      how: 'The retriever reads the prefix the provider was configured with and raises immediately if it is the document one; a provider carrying no prefix at all, such as a stub in a test, is left alone. Callers go through the query-embedder builder rather than constructing the provider by hand.',
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'embed',
      title: 'Embed the question',
      what: 'Embeds the question into a vector of the same 768 dimensions the document chunks were embedded into.',
      why: 'The question vector and the chunk vectors have to live in the same vector space to be comparable at all. Using the same model, in the same way, is what makes the distance between a question and a chunk mean anything — and that distance is the whole of the matching. Nothing here looks for shared words, which is what makes the search dense: a question can find the chunk that answers it even when the two have no vocabulary in common.',
      how: 'The same local Nomic model from ingestion runs the question through with the "search_query: " prefix. Because it is local, there is no network call and no per-question cost.',
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'oversample',
      title: 'Over-fetch candidates',
      what: 'Asks the vector database for four times as many candidate chunks as the caller actually wants.',
      why: 'The per-document cap in a moment throws some matches away. If the search had only fetched exactly the number requested, every discarded match would leave a hole and the caller would get a short list — asking for ten and receiving four — instead of the next best chunk from a different document.',
      how: 'The requested limit is multiplied by four before the search runs, and the list is trimmed back down to size after the filtering steps have taken their cut.',
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'threshold',
      title: 'Apply the similarity floor',
      what: 'Throws away any chunk scoring below 0.6 cosine similarity, leaving an empty result if nothing clears the bar.',
      why: 'This is the most important step in the stage. A dense vector search always hands back its nearest neighbours whether or not they are actually relevant — ask it about a cookie recipe and it will still cheerfully return the five closest chunks about Kubernetes. Without a floor there is no such thing as "no result", so the system could never tell a real hit from the closest available miss, and would answer every question with equal confidence. The floor is what turns an empty result into a legitimate, meaningful outcome the agent can act on.',
      how: 'The value is measured rather than guessed. Against this corpus, questions the documents genuinely cover scored between 0.68 and 0.70, while questions plainly outside it — a cookie recipe, the capital of France — scored between 0.51 and 0.56. The threshold sits in the gap between those two bands. Qdrant applies it during the search itself.',
      notes: [
        'The floor is configuration, not a constant buried in the retriever: the web API reads RAG_API_MIN_SCORE and the chat REPL takes --min-score. A negative value switches the filter off, which also switches off the agent\'s ability to notice a miss.',
      ],
      sourceFiles: ['scripts/chat.py', 'rag_app/api/config.py'],
    },
    {
      id: 'cap',
      title: 'Cap each document',
      what: 'Allows no single source document to contribute more than three chunks to the results.',
      why: 'Without it, one long PDF whose sections all score reasonably well takes every available slot, and the answer ends up drawn entirely from a single source — which reads as confident and well-supported while actually being one document\'s opinion.',
      how: 'The matches are walked in score order, counting how many have come from each document. Once a document has filled its quota of three, its later chunks are skipped, and the number skipped is recorded.',
      notes: [
        'A document here means a source file path. Ingestion does not write a document id into the stored metadata, so the path stands in as identity — it is on every point and unique per file.',
      ],
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'result',
      title: 'Return the result with its diagnostics',
      what: 'Returns the ranked chunks along with two counts: how many candidates were looked at, and how many the per-document cap discarded.',
      why: 'With over-fetching and capping both in play, "why did I get four results when I asked for ten?" is otherwise impossible to answer without re-running the query by hand and instrumenting it. Carrying the counts makes the result explain itself.',
      how: 'Both numbers are tallied during the filtering steps and travel back attached to the chunks.',
      sourceFiles: ['rag_app/retrieval/base.py'],
    },
  ],
  detailDiagram: {
    nodes: [
      { id: 'question', label: 'Question', kind: 'artifact', position: at(0, 0) },
      { id: 'guard', label: 'Prefix guard', caption: 'refuses a document-prefixed embedder', kind: 'decision', position: at(1, 0) },
      { id: 'embed', label: 'Embed the question', caption: 'Nomic v1.5 · query prefix', kind: 'step', position: at(0, 1) },
      { id: 'oversample', label: 'Over-fetch', caption: 'four times the requested limit', kind: 'step', position: at(0, 2) },
      { id: 'threshold', label: 'Similarity floor', caption: 'cosine 0.6 and above', kind: 'step', position: at(0, 3) },
      { id: 'qdrant', label: 'Qdrant', caption: 'cosine search', explainedBy: 'threshold', kind: 'store', accent: 'vectorstore', position: at(1, 3) },
      { id: 'cap', label: 'Cap each document', caption: 'at most three chunks per source file', kind: 'step', position: at(0, 4) },
      { id: 'result', label: 'Ranked chunks', caption: 'plus candidates seen and chunks dropped', kind: 'artifact', position: at(0, 5) },
      { id: 'empty', label: 'Coming back with nothing is a legitimate outcome here, not a failure — and it is exactly the signal the agent uses to decide to search the web instead.', kind: 'note', position: at(1, 5) },
    ],
    edges: [
      { id: 'r1', source: 'question', target: 'embed' },
      { id: 'r2', source: 'guard', target: 'embed', sourceHandle: 'bottom', targetHandle: 'right' },
      { id: 'r3', source: 'embed', target: 'oversample' },
      { id: 'r4', source: 'oversample', target: 'threshold' },
      { id: 'r5', source: 'threshold', target: 'qdrant', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'r6', source: 'threshold', target: 'cap' },
      { id: 'r7', source: 'cap', target: 'result' },
    ],
  },
}

const agent: ArchitectureStage = {
  id: 'agent',
  title: 'Agent',
  tagline: 'routing and the written answer',
  overview: [
    'The agent is a LangGraph state machine that determines, for each incoming message, whether to answer from the ingested documents or to hold an ordinary conversation. A safety check screens the message first; a reader then rewrites it into a standalone question and classifies it, retrieval and a passage check handle technical questions, a conversational node handles everything else, a formatter composes the reply, and a second safety check screens it before it is shown.',
    'When retrieval returns nothing, or nothing that answers the question, the graph falls back to a live web search rather than answering unaided, and every reply is tagged with the source its information came from. One piece of state survives from message to message: the conversation history.',
  ],
  steps: [
    {
      id: 'guard_input',
      title: 'Screen the message',
      what: 'A guardrail (a safety check that can stop a turn) judges the incoming message before anything else touches it. A blocked message gets a refusal and the turn ends.',
      why: 'A message that tries to override the assistant\'s instructions should not be acted on at all: not searched for, not sent to the web, not answered.',
      how: 'NeMo Guardrails asks a model whether the message breaks the input policy. The blocked text is replaced with a placeholder in the history, so it cannot slip into a later prompt.',
      notes: [
        'Technical and security questions are explicitly allowed. The policy targets misuse of the assistant, not the subjects in the documents.',
        'If the check itself fails, the turn is let through unless RAG_GUARDRAILS_FAIL_CLOSED is true.',
      ],
      sourceFiles: ['rag_app/agent/nodes/guard_input.py', 'rag_app/guardrails/rails.py'],
    },
    {
      id: 'reader',
      title: 'Rewrite and classify, in one call',
      what: 'Does two jobs in a single model call: rewrites the new message into a question that stands on its own, and labels it either technical or conversational.',
      why: 'Follow-up messages are full of words that point backwards. "Explain that in more detail" means nothing by itself — searching for those exact words returns nonsense, and deciding how to route them is guesswork. Both jobs need to read the same conversation history, so doing them separately would mean paying for two calls that read the same thing.',
      how: 'The call uses structured output, meaning the model is required to answer in a fixed shape rather than free-form text, so the rewritten question and the label come back as separate named fields. With the history in front of it, "explain that in more detail" becomes "explain cache coherence in more detail".',
      sourceFiles: ['rag_app/agent/nodes/reader.py'],
    },
    {
      id: 'route1',
      title: 'First branch: which kind of question',
      what: 'Sends technical questions — the ones the ingested documents could answer — to retrieval, and everything else straight to conversation.',
      why: 'Searching a Kubernetes corpus for "hello" or "what is the weather" wastes a search and, worse, risks dressing up an irrelevant chunk as an answer. Questions that were never going to be in the documents should not be looked for there.',
      how: 'Nothing here calls a model. The graph is a fixed set of nodes with a small routing function on each branch, and this one only reads the label the previous step produced and names the node to run next — the decision itself was already made upstream.',
      sourceFiles: ['rag_app/agent/graph.py'],
    },
    {
      id: 'retrieve',
      title: 'Search the knowledge base',
      what: 'Runs the Retrieval stage against the rewritten standalone question, asking for five chunks.',
      why: 'Searching with the rewritten question rather than the raw message is what makes follow-ups work at all — the search sees "explain cache coherence in more detail" instead of a sentence whose subject is a pronoun.',
      how: 'The retriever is handed to the graph from outside rather than built here, so the agent code has no idea Qdrant exists and the tests can pass in a stub.',
      sourceFiles: ['rag_app/agent/nodes/retrieve.py'],
    },
    {
      id: 'route2',
      title: 'Second branch: did it find anything',
      what: 'Checks whether the search came back with anything, and diverts to a web search if it did not.',
      why: 'Zero chunks means the documents genuinely do not cover this question. The alternatives are both bad: hand the writer an empty result and let it apologise, or let the model answer unaided and risk inventing something. Searching the web instead is the useful third option.',
      how: 'The retrieve node marks the result empty or not as it returns, and this branch reads that mark. It only ever functions because of the similarity floor back in Retrieval — without that floor the search would always return its nearest neighbours, the result would never be empty, and this fallback could never fire.',
      sourceFiles: ['rag_app/agent/graph.py'],
    },
    {
      id: 'grade',
      title: 'Check the passages answer the question',
      what: 'Asks a model whether the retrieved chunks can answer the question, and diverts to a web search if they cannot.',
      why: 'A chunk can clear the similarity floor and still not contain what was asked. Without this check the turn ended with "the documents do not cover it" while a web search sat unused.',
      how: 'One structured yes-or-no call that reads at most 4000 characters of the retrieved text. On "no" the chunks are dropped, so they are not shown as sources.',
      sourceFiles: ['rag_app/agent/nodes/grade_context.py'],
    },
    {
      id: 'converse',
      title: 'Converse, with a search tool',
      what: 'Answers from the conversation history, first calling a Tavily web search if the question needs facts it does not already have.',
      why: 'It is where every turn not answered from the documents ends up — small talk, a request to search the web, and failed retrieval alike — and it treats them identically, so there is only one path that has to be right.',
      how: 'When the model calls the search tool, the results are deliberately not appended to the running tool-call trace. The node starts a fresh message list and passes the results in as a system message instead.',
      notes: [
        'That workaround exists because some Groq models keep calling the tool over and over for as long as they can see an open tool trajectory to continue — even when the tools have been unbound. Starting a clean message list removes the thing they were continuing.',
        'One search hop only, never a chain of them.',
      ],
      sourceFiles: ['rag_app/agent/nodes/converse.py'],
    },
    {
      id: 'format',
      title: 'Write the answer',
      what: 'Turns whatever material was collected into the final reply, and tags it with where the information came from.',
      why: 'An answer from the knowledge base, an answer from a web search, and an answer from the model alone are three genuinely different things with three different levels of trust attached. Presenting them identically would hide that from the reader, so the reply always says which one it is.',
      how: 'The node is instructed to work only from the material it was handed, and to say plainly when that material does not actually answer the question rather than filling the gap from memory.',
      sourceFiles: ['rag_app/agent/nodes/format_reply.py'],
    },
    {
      id: 'guard_output',
      title: 'Screen the reply and remember the turn',
      what: 'Checks the finished reply before it is shown, then adds both messages to the history for next time.',
      why: 'The reply can be unsafe, or can invent details the documents never said. Saving history only after this check means what is stored is what the user actually saw.',
      how: 'One guardrail call checks the reply for unsafe content. For answers built from the documents, a second compares it with the retrieved chunks and blocks contradictions or made-up specifics.',
      sourceFiles: ['rag_app/agent/nodes/guard_output.py', 'rag_app/guardrails/rails.py'],
    },
    {
      id: 'llm',
      title: 'One place that knows the provider',
      what: 'Gives every node a single factory to ask for its chat model, instead of each one building its own.',
      why: 'Groq runs the free tier used during development and Anthropic is the production choice. Keeping that decision in one file means switching between them is a single environment variable rather than an edit in every node.',
      how: 'The factory reads the LLM_PROVIDER environment variable — Groq unless it says otherwise — and returns the configured chat model, with GROQ_MODEL, ANTHROPIC_MODEL and GEMINI_MODEL naming the exact model. The guardrails can be pointed at a different provider, such as Gemini, with RAG_GUARDRAILS_LLM_PROVIDER. No other file in the project imports a provider SDK.',
      sourceFiles: ['rag_app/agent/llm.py'],
    },
  ],
  detailDiagram: {
    nodes: [
      { id: 'question', label: 'Message', caption: 'plus the conversation history', kind: 'artifact', position: at(0, 0) },
      { id: 'llm', label: 'Chat model', caption: 'Groq · Anthropic · Gemini', kind: 'store', position: at(1, 2) },
      { id: 'guard_input', label: 'guard_input', caption: 'safety check on the message', kind: 'decision', position: at(0, 1) },
      { id: 'refusal', label: 'Refusal', caption: 'the turn ends here', explainedBy: 'guard_input', kind: 'artifact', position: at(1, 1) },
      { id: 'reader', label: 'reader', caption: 'rewrite to standalone · classify', kind: 'step', position: at(0, 2) },
      { id: 'route1', label: 'Technical?', caption: 'answerable from the corpus', kind: 'decision', position: at(0, 3) },
      { id: 'retrieve', label: 'retrieve', caption: 'search the standalone question, limit 5', kind: 'step', accent: 'retrieval', position: at(0, 4) },
      { id: 'route2', label: 'Found anything?', caption: 'zero chunks means a miss', kind: 'decision', position: at(0, 5) },
      { id: 'grade', label: 'grade_context', caption: 'do the chunks answer it?', kind: 'decision', position: at(0, 6) },
      { id: 'converse', label: 'converse', caption: 'history plus a web search', kind: 'step', position: at(1, 5) },
      { id: 'tavily', label: 'Tavily', explainedBy: 'converse', caption: 'one search hop', kind: 'store', position: at(2, 5) },
      { id: 'format', label: 'format_reply', caption: 'writes the answer · tags its source', kind: 'step', position: at(0, 7) },
      { id: 'guard_output', label: 'guard_output', caption: 'safety and fact check · saves history', kind: 'step', position: at(0, 8) },
      { id: 'answer', label: 'Answer', caption: 'knowledge base · web · model alone', kind: 'artifact', position: at(0, 9) },
    ],
    edges: [
      { id: 'a0', source: 'question', target: 'guard_input' },
      { id: 'a1', source: 'guard_input', target: 'reader', label: 'allowed' },
      { id: 'a12', source: 'guard_input', target: 'refusal', label: 'blocked', variant: 'conditional', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'a2', source: 'llm', target: 'reader', label: 'model calls', variant: 'cached', sourceHandle: 'left', targetHandle: 'right' },
      { id: 'a3', source: 'reader', target: 'route1' },
      { id: 'a4', source: 'route1', target: 'retrieve', label: 'technical', variant: 'conditional' },
      { id: 'a5', source: 'route1', target: 'converse', label: 'chat or web request', variant: 'conditional', sourceHandle: 'right', targetHandle: 'top' },
      { id: 'a6', source: 'retrieve', target: 'route2' },
      { id: 'a7', source: 'route2', target: 'grade', label: 'chunks found' },
      { id: 'a8', source: 'route2', target: 'converse', label: 'nothing above the floor', variant: 'fallback', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'a13', source: 'grade', target: 'format', label: 'answers it' },
      { id: 'a14', source: 'grade', target: 'converse', label: 'does not', variant: 'fallback', sourceHandle: 'right', targetHandle: 'bottom' },
      { id: 'a9', source: 'converse', target: 'tavily', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'a10', source: 'converse', target: 'format', sourceHandle: 'bottom', targetHandle: 'right' },
      { id: 'a11', source: 'format', target: 'guard_output' },
      { id: 'a15', source: 'guard_output', target: 'answer' },
    ],
  },
}

export const ARCHITECTURE: ArchitectureContent = {
  intro: [
    'This is a retrieval-augmented generation pipeline: the model answers from passages retrieved out of your own documents rather than from its training data alone. Documents enter along one path and questions along another, and the two paths meet at the vector store in the middle.',
    'The two run on different schedules. Everything on the top row is offline work, executed once whenever the source documents change. Everything below it runs again on every question. Open any stage to read what happens inside it, step by step.',
  ],
  highLevel: {
    nodes: [
      { id: 'docs', label: 'Documents', caption: 'PDF · DOCX · PPTX · HTML · TXT', kind: 'artifact', accent: 'ingestion', position: { x: 0, y: 0 } },
      { id: 'ingestion', label: ingestion.title, caption: ingestion.tagline, kind: 'stage', accent: 'ingestion', position: { x: GRID.col, y: 0 }, navigateTo: '/architecture/ingestion' },
      { id: 'vectorstore', label: vectorstore.title, caption: vectorstore.tagline, kind: 'stage', accent: 'vectorstore', position: { x: GRID.col * 2, y: 0 }, navigateTo: '/architecture/vectorstore' },
      { id: 'question', label: 'Question', caption: 'typed on the chat page', kind: 'artifact', accent: 'agent', position: { x: 0, y: GRID.row } },
      { id: 'agent', label: agent.title, caption: agent.tagline, kind: 'stage', accent: 'agent', position: { x: GRID.col, y: GRID.row }, navigateTo: '/architecture/agent' },
      { id: 'retrieval', label: retrieval.title, caption: retrieval.tagline, kind: 'stage', accent: 'retrieval', position: { x: GRID.col * 2, y: GRID.row }, navigateTo: '/architecture/retrieval' },
      { id: 'web', label: 'Web search', caption: 'when the corpus has nothing', kind: 'store', accent: 'agent', position: { x: 0, y: GRID.row * 2 } },
      { id: 'answer', label: 'Answer', caption: 'tagged with where it came from', kind: 'artifact', accent: 'agent', position: { x: GRID.col * 2, y: GRID.row * 2 } },
    ],
    edges: [
      { id: 'h1', source: 'docs', target: 'ingestion' },
      { id: 'h2', source: 'ingestion', target: 'vectorstore', label: '768-d vectors' },
      { id: 'h3', source: 'question', target: 'agent' },
      { id: 'h4', source: 'agent', target: 'retrieval', label: 'technical question', variant: 'conditional' },
      { id: 'h5', source: 'vectorstore', target: 'retrieval', label: 'cosine search' },
      { id: 'h6', source: 'retrieval', target: 'answer', label: 'chunks scoring 0.6 and above' },
      { id: 'h7', source: 'agent', target: 'web', label: 'nothing relevant', variant: 'fallback', sourceHandle: 'bottom', targetHandle: 'right' },
      { id: 'h8', source: 'web', target: 'answer', label: 'web results', variant: 'fallback' },
    ],
  },
  stages: { ingestion, vectorstore, retrieval, agent },
}

export function getStage(id: string | undefined): ArchitectureStage | undefined {
  if (!id) return undefined
  return ARCHITECTURE.stages[id as StageId]
}

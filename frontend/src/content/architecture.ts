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
  overview:
    'Ingestion turns a folder of source documents into embedded, checkpointed chunks. It runs entirely offline apart from the final write to Qdrant, and it is built to be interrupted: every file is content-hashed, parsed once, and cached to disk, so a crashed or killed run resumes where it stopped instead of reparsing the corpus.',
  steps: [
    {
      id: 'discover',
      title: 'Discover and hash',
      summary:
        'The pipeline walks the source folder recursively and records one entry per file: its path, its extension, its size, and a SHA-256 hash of its bytes. Files whose extension has no registered parser are recorded as skipped, with the reason, rather than silently ignored.',
      details: [
        'Hashing is streamed in 1 MB blocks, so a large PDF never has to fit in memory just to be identified.',
        'The hash is what makes everything downstream idempotent — it identifies content, not filenames.',
      ],
      sourceFiles: ['rag_app/ingestion/file_discovery.py'],
    },
    {
      id: 'checkpoint',
      title: 'Check the cache',
      summary:
        'Before any parsing happens, the file is looked up in an on-disk cache. A hit skips parsing, cleaning and chunking entirely and loads the finished chunks straight from JSON.',
      details: [
        'The cache key hashes the schema version, the resolved path, the file hash, and the chunk size and overlap together. Two identical files at different paths stay distinct, and changing chunk parameters invalidates every entry automatically.',
        'Entries are written atomically, to a temporary file that is then renamed. A process killed mid-write can only produce a cache miss, never a corrupt entry.',
      ],
      sourceFiles: ['rag_app/ingestion/checkpoint.py'],
    },
    {
      id: 'parse',
      title: 'Parse with Docling',
      summary:
        'Each format has its own parser, and each tries Docling first — a layout-aware converter that understands tables and reading order, and exports to Markdown. Plain-text files skip this and go straight to encoding detection.',
      details: [
        'For PDFs, Docling runs with OCR, picture classification and image generation all switched off. Those vision extras exhausted memory partway through most documents, and author-written figure captions are already in the text layer.',
        'Docling is pinned to the CPU. Running its layout model on CUDA exhausted 8 GB of VRAM on a large PDF; the GPU is spent on embedding instead, which is the bulk of the work and stable there.',
      ],
      sourceFiles: [
        'rag_app/ingestion/parser/docling_utils.py',
        'rag_app/ingestion/parser/pdf.py',
      ],
    },
    {
      id: 'guard',
      title: 'Reject partial conversions',
      summary:
        'Docling does not raise when a page fails mid-pipeline — it drops the page and returns a result marked partial. That produces a plausible-looking document quietly missing content, which is worse than an outright failure because nothing downstream can detect it.',
      details: [
        'The guard inspects the conversion status and treats anything short of full success as an error, which forces the fallback parser to run instead.',
        'Fallbacks are per-format: pypdf, python-docx, python-pptx, or BeautifulSoup. A degraded parse still produces chunks, and the run reports it separately from an outright failure.',
      ],
      sourceFiles: ['rag_app/ingestion/parser/docling_utils.py'],
    },
    {
      id: 'clean',
      title: 'Normalise the text',
      summary:
        'Text is normalised to Unicode NFKC, stripped of control characters, converted to Unix line endings, and collapsed: repeated spaces within a line, and runs of three or more blank lines down to two.',
      sourceFiles: ['rag_app/ingestion/cleaners/cleaners.py'],
    },
    {
      id: 'chunk',
      title: 'Split into overlapping windows',
      summary:
        'Documents are cut into 1200-character windows overlapping by 150 characters. The splitter prefers to break at a paragraph, line, sentence or word boundary rather than mid-word, provided that boundary falls in the back half of the window.',
      details: [
        'Each chunk id is a SHA-256 of the document id, the chunk index and the chunk text — deterministic, so re-running over unchanged content produces byte-identical ids.',
        'That determinism is what makes both the checkpoint cache and the vector-store upsert safe to repeat.',
      ],
      sourceFiles: ['rag_app/ingestion/chunking/chunking.py'],
    },
    {
      id: 'embed',
      title: 'Embed locally',
      summary:
        'Chunks are embedded in batches by Nomic Embed Text v1.5 running locally through sentence-transformers — 768 dimensions, offline, no per-request cost and no rate limit.',
      details: [
        'Documents are embedded with the "search_document: " prefix. Queries use a different prefix at retrieval time, and mixing the two ranks badly with no visible error anywhere.',
        'Requesting fewer than 768 dimensions layer-normalises, truncates, then re-normalises rather than naively slicing the vector.',
        'The model loads lazily on the first embed call, so constructing a provider that is never used costs nothing.',
      ],
      sourceFiles: ['rag_app/ingestion/embeddings/nomic_provider.py'],
    },
    {
      id: 'upsert',
      title: 'Write to Qdrant',
      summary:
        'Vectors, chunk text and metadata are written to the collection in batches. This is the only step in the whole stage that touches the network.',
      sourceFiles: ['rag_app/ingestion/pipeline.py'],
    },
    {
      id: 'resume',
      title: 'Survive the leak',
      summary:
        'Docling’s PDF backend leaks memory within a single process and eventually dies on a large corpus. Rather than fight the leak, the auto-resume flag re-runs the script as a fresh subprocess after any non-zero exit; the cache means each restart only redoes the one file that was in flight.',
      details: [
        'Progress is measured by counting cache entries on disk, not by parsing the subprocess output.',
        'It gives up after a set number of attempts, or as soon as a restart produces no new cached files — a restart loop that is not making progress is a bug, not patience.',
      ],
      sourceFiles: ['scripts/ingest.py'],
    },
  ],
  detailDiagram: {
    nodes: [
      { id: 'files', label: 'Source folder', caption: 'PDF · DOCX · PPTX · HTML · TXT', kind: 'artifact', position: at(0, 0) },
      { id: 'discover', label: 'Discover and hash', caption: 'recursive glob · SHA-256', kind: 'step', position: at(0, 1) },
      { id: 'checkpoint', label: 'Cached already?', caption: 'key: version + path + hash + chunk size', kind: 'decision', position: at(0, 2) },
      { id: 'parse', label: 'Parse with Docling', caption: 'layout-aware · tables · reading order', kind: 'step', position: at(0, 3) },
      { id: 'guard', label: 'Conversion complete?', caption: 'partial results are rejected', kind: 'decision', position: at(0, 4) },
      { id: 'fallback', label: 'Fallback parser', explainedBy: 'guard', caption: 'pypdf · python-docx · python-pptx · bs4', kind: 'step', position: at(1, 4) },
      { id: 'clean', label: 'Normalise the text', caption: 'NFKC · strip control chars · collapse space', kind: 'step', position: at(0, 5) },
      { id: 'chunk', label: 'Split into windows', caption: '1200 characters, 150 overlap', kind: 'step', position: at(0, 6) },
      { id: 'save', label: 'Write the checkpoint', explainedBy: 'checkpoint', caption: 'atomic, one file at a time', kind: 'step', position: at(1, 6) },
      { id: 'embed', label: 'Embed locally', caption: 'Nomic v1.5 · 768-d · document prefix', kind: 'step', position: at(0, 7) },
      { id: 'upsert', label: 'Upsert to Qdrant', caption: 'batches of 256', kind: 'step', position: at(0, 8) },
      { id: 'qdrant', label: 'Qdrant', caption: 'the only network call in this stage', explainedBy: 'upsert', kind: 'store', accent: 'vectorstore', position: at(1, 8) },
      { id: 'resume', label: 'Docling leaks memory within one process. Auto-resume re-runs the script on any non-zero exit, and the cache means each restart redoes only the file that was in flight.', kind: 'note', position: at(1, 2) },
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
  overview:
    'A deliberately thin abstraction over a vector database. Four operations — ensure a collection, upsert points, search, delete — behind a Protocol that both ingestion and retrieval depend on, so neither imports Qdrant directly. Qdrant is the only implementation today; the seam exists so that it does not have to be the last one.',
  steps: [
    {
      id: 'protocol',
      title: 'The four operations',
      summary:
        'The Protocol is intentionally small: ensure a collection, upsert points, search, delete. Everything above it speaks in three plain records — a point going in, a match coming out, and a metadata filter.',
      details: [
        'The filter supports exact match and any-of, combined with AND. Ranges, substring matching and negation are deliberately absent until something actually needs them.',
      ],
      sourceFiles: ['rag_app/vectorstore/base.py'],
    },
    {
      id: 'collection',
      title: 'Create the collection',
      summary:
        'Creating a collection is a no-op if it already exists. New ones are created with cosine distance and the vector size the embedding model reports.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'indexes',
      title: 'Index the filter fields',
      summary:
        'Keyword payload indexes are created on source type, source name and source extension at the same time as the collection. This is not an optimisation.',
      details: [
        'Qdrant Cloud returns a 400 — index required but not found — when you filter on an unindexed field. It does not fall back to a slow scan, so filtering without the index simply fails.',
        'Filtering on a field outside that set, against a collection that already exists, needs the index created by hand first.',
      ],
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'pointid',
      title: 'Derive a stable point id',
      summary:
        'Chunk ids are SHA-256 hex digests, which Qdrant will not accept as point ids — it wants an unsigned integer or a UUID. Each chunk id is therefore mapped to a UUIDv5 under a fixed namespace.',
      details: [
        'The mapping is deterministic, so re-ingesting an unchanged chunk overwrites the same point instead of adding a duplicate. Idempotent ingestion rests on this and on the deterministic chunk id upstream.',
      ],
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'search',
      title: 'Search',
      summary:
        'A query vector, a limit, an optional filter and an optional score threshold go in; scored matches with their text and metadata come out. The threshold is applied by Qdrant, so weak matches are dropped before they are ever returned.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
    {
      id: 'filters',
      title: 'Translate the filter',
      summary:
        'An absent or empty filter becomes no filter at all, rather than an empty one Qdrant would still have to evaluate. Otherwise each field becomes a condition and all conditions are combined with AND.',
      sourceFiles: ['rag_app/vectorstore/qdrant_store.py'],
    },
  ],
  detailDiagram: {
    nodes: [
      { id: 'protocol', label: 'VectorStore Protocol', caption: 'ensure · upsert · search · delete', kind: 'artifact', position: at(0, 0) },
      { id: 'collection', label: 'Ensure the collection', caption: 'cosine distance · 768 dimensions', kind: 'step', position: at(0, 1) },
      { id: 'indexes', label: 'Index the filter fields', caption: 'source type · name · extension', kind: 'step', position: at(0, 2) },
      { id: 'pointid', label: 'Derive the point id', caption: 'UUIDv5 from the SHA-256 chunk id', kind: 'step', position: at(0, 3) },
      { id: 'upsert', label: 'Upsert', caption: 'batches of 256', explainedBy: 'pointid', kind: 'step', position: at(0, 4) },
      { id: 'search', label: 'Search', caption: 'vector + limit + score threshold', kind: 'step', position: at(1, 2) },
      { id: 'filters', label: 'Translate the filter', caption: 'equals · any-of, combined with AND', kind: 'step', position: at(1, 3) },
      { id: 'qdrant', label: 'Qdrant collection', explainedBy: 'collection', caption: 'cloud or self-hosted', kind: 'store', position: at(1, 5) },
      { id: 'why', label: 'Qdrant Cloud returns a 400 when you filter on an unindexed field rather than falling back to a scan, so those indexes are a correctness requirement, not a tuning knob.', kind: 'note', position: at(1, 1) },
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
  overview:
    'Retrieval is ingestion run backwards: the same model embeds a question instead of a document, and the vector store is searched instead of written. What sits between the search and the result is the interesting part — an over-fetch, a per-document cap, and a similarity floor that lets the honest answer be "nothing here matches".',
  steps: [
    {
      id: 'guard',
      title: 'Refuse the wrong embedder',
      summary:
        'Documents are embedded with one prefix and questions with another. Handing the retriever a document-prefixed embedder produces no error and no crash — just quietly worse rankings, which is the hardest kind of bug to notice.',
      details: [
        'So the retriever checks at construction time and refuses outright. Callers use the query-embedder builder rather than constructing the provider directly.',
      ],
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'embed',
      title: 'Embed the question',
      summary:
        'The question is embedded by the same local Nomic model used during ingestion, with the "search_query: " prefix. No network call, no per-question cost.',
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'oversample',
      title: 'Over-fetch candidates',
      summary:
        'The store is asked for four times as many candidates as the caller wants. The per-document cap below discards matches, and without spare candidates it would return short instead of promoting the next-best chunk from a different document.',
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'threshold',
      title: 'Apply the similarity floor',
      summary:
        'Matches below the cosine threshold are dropped by Qdrant itself. The default of 0.6 is measured, not guessed: against this corpus, questions it covers scored 0.68 to 0.70, and questions plainly outside it — a cookie recipe, the capital of France — scored 0.51 to 0.56. The threshold sits in the gap.',
      details: [
        'Dense search always returns its nearest neighbours whether they are relevant or not, so without a floor there is no such thing as "no result" and the agent could never detect a miss.',
        'That is exactly what the floor buys: an empty result becomes a legitimate, meaningful outcome.',
      ],
      sourceFiles: ['scripts/chat.py', 'rag_app/api/config.py'],
    },
    {
      id: 'cap',
      title: 'Cap each document',
      summary:
        'Walking the matches in score order, no single source document may contribute more than three chunks. Later chunks from a document that has filled its quota are dropped, and counted.',
      details: [
        'Without this, one long PDF whose sections all score well fills every result slot, and the answer is drawn from a single source.',
      ],
      sourceFiles: ['rag_app/retrieval/dense.py'],
    },
    {
      id: 'result',
      title: 'Return the result with its diagnostics',
      summary:
        'The result carries the ranked chunks plus how many candidates were considered and how many the document cap dropped. With over-fetching and capping in play, "why did I get four results when I asked for ten" is otherwise unanswerable without re-running the query.',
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
      { id: 'empty', label: 'Nothing left above the floor is a legitimate outcome, and it is precisely the signal the agent routes on.', kind: 'note', position: at(1, 5) },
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
  overview:
    'A LangGraph state machine that decides, per message, whether to answer from the ingested corpus or to hold a conversation — falling back to a live web search when the corpus turns up nothing. Four nodes, two branch points, and one piece of state that survives between turns: the conversation history.',
  steps: [
    {
      id: 'reader',
      title: 'Rewrite and classify, in one call',
      summary:
        'A single structured-output call does two jobs at once. It rewrites the new message into a standalone question using the conversation history — "explain that in more detail" becomes "explain cache coherence in more detail" — and it labels the result technical or conversational.',
      details: [
        'Both jobs need the same context, so splitting them would mean two calls reading the same history.',
        'Without the rewrite, both the search and the routing decision would be made from a sentence full of pronouns that refer to nothing.',
      ],
      sourceFiles: ['rag_app/agent/nodes/reader.py'],
    },
    {
      id: 'route1',
      title: 'First branch: which kind of question',
      summary:
        'Technical questions — ones answerable from the ingested documents — go to retrieval. Everything else, from small talk to current events, goes straight to conversation.',
      sourceFiles: ['rag_app/agent/graph.py'],
    },
    {
      id: 'retrieve',
      title: 'Search the knowledge base',
      summary:
        'Retrieval runs against the rewritten standalone question, not the raw message, and asks for five chunks. The retriever is injected rather than constructed here, so the graph does not know Qdrant exists.',
      sourceFiles: ['rag_app/agent/nodes/retrieve.py'],
    },
    {
      id: 'route2',
      title: 'Second branch: did it find anything',
      summary:
        'Zero chunks means the corpus does not cover this question, and the graph falls back to a web search rather than handing the writer an empty result.',
      details: [
        'This branch only works because of the similarity floor in retrieval — dense search would otherwise always return its nearest neighbours, and the fallback would never fire.',
      ],
      sourceFiles: ['rag_app/agent/graph.py'],
    },
    {
      id: 'converse',
      title: 'Converse, with a search tool',
      summary:
        'The conversational node answers from history, calling a Tavily web search first if the question needs facts it does not already have. It is reached from both branches and treats them identically.',
      details: [
        'When the model calls the tool, the results are not appended to the tool-call trace. The node re-invokes with a fresh message list carrying the results as a system message instead — some Groq models keep re-calling the tool for as long as they can see an open tool trajectory to continue, even with tools unbound.',
        'One search hop only.',
      ],
      sourceFiles: ['rag_app/agent/nodes/converse.py'],
    },
    {
      id: 'format',
      title: 'Write the answer',
      summary:
        'The last node turns whatever was collected into the reply, working from that material only and saying so plainly when it does not answer the question. It tags the reply with where the information came from, and appends both messages to the history for the next turn.',
      details: [
        'The source tag is the honest part of the design: an answer from the knowledge base, from a web search, and from the model alone are three different things, and the reply says which one it is.',
      ],
      sourceFiles: ['rag_app/agent/nodes/format_reply.py'],
    },
    {
      id: 'llm',
      title: 'One place that knows the provider',
      summary:
        'Every node asks a single factory for its chat model. Groq runs the free development tier; moving to Anthropic in production is one environment variable, because nothing else imports a provider SDK.',
      sourceFiles: ['rag_app/agent/llm.py'],
    },
  ],
  detailDiagram: {
    nodes: [
      { id: 'question', label: 'Message', caption: 'plus the conversation history', kind: 'artifact', position: at(0, 0) },
      { id: 'llm', label: 'Groq or Anthropic', caption: 'one factory, one env var', kind: 'store', position: at(1, 0) },
      { id: 'reader', label: 'reader', caption: 'rewrite to standalone · classify', kind: 'step', position: at(0, 1) },
      { id: 'route1', label: 'Technical?', caption: 'answerable from the corpus', kind: 'decision', position: at(0, 2) },
      { id: 'retrieve', label: 'retrieve', caption: 'search the standalone question, limit 5', kind: 'step', accent: 'retrieval', position: at(0, 3) },
      { id: 'route2', label: 'Found anything?', caption: 'zero chunks means a miss', kind: 'decision', position: at(0, 4) },
      { id: 'converse', label: 'converse', caption: 'history plus a web search', kind: 'step', position: at(1, 4) },
      { id: 'tavily', label: 'Tavily', explainedBy: 'converse', caption: 'one search hop', kind: 'store', position: at(2, 4) },
      { id: 'format', label: 'format_reply', caption: 'writes the answer · tags its source', kind: 'step', position: at(0, 5) },
      { id: 'answer', label: 'Answer', caption: 'knowledge base · web · model alone', kind: 'artifact', position: at(0, 6) },
    ],
    edges: [
      { id: 'a1', source: 'question', target: 'reader' },
      { id: 'a2', source: 'llm', target: 'reader', label: 'every node', variant: 'cached', sourceHandle: 'left', targetHandle: 'right' },
      { id: 'a3', source: 'reader', target: 'route1' },
      { id: 'a4', source: 'route1', target: 'retrieve', label: 'technical', variant: 'conditional' },
      { id: 'a5', source: 'route1', target: 'converse', label: 'conversational', variant: 'conditional', sourceHandle: 'right', targetHandle: 'top' },
      { id: 'a6', source: 'retrieve', target: 'route2' },
      { id: 'a7', source: 'route2', target: 'format', label: 'chunks found' },
      { id: 'a8', source: 'route2', target: 'converse', label: 'nothing above the floor', variant: 'fallback', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'a9', source: 'converse', target: 'tavily', sourceHandle: 'right', targetHandle: 'left' },
      { id: 'a10', source: 'converse', target: 'format', sourceHandle: 'bottom', targetHandle: 'right' },
      { id: 'a11', source: 'format', target: 'answer' },
    ],
  },
}

export const ARCHITECTURE: ArchitectureContent = {
  intro:
    'Documents go in along one path and answers come out along another. The two meet at the vector store: everything on the top row runs once, offline, when the corpus changes, and everything below it runs per question. Open any stage to see what happens inside it.',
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

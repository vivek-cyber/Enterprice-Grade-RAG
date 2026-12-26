/** Shapes for the architecture diagrams and their prose.
 *
 * One module feeds both diagram levels and every detail page, so a stage is
 * renamed, re-coloured or re-explained in exactly one place.
 */

export type StageId = 'ingestion' | 'vectorstore' | 'retrieval' | 'agent'

export type NodeKind =
  /** A top-level pipeline stage. Clickable; opens its detail page. */
  | 'stage'
  /** An ordinary processing step inside a stage. */
  | 'step'
  /** A branch: the flow continues down one of two labelled edges. */
  | 'decision'
  /** An external system: Qdrant, Groq, Anthropic, Tavily. */
  | 'store'
  /** Data at rest: source files, chunks, vectors, ranked results. */
  | 'artifact'
  /** An annotation. Carries no handles and takes part in no edge. */
  | 'note'

export type EdgeVariant =
  | 'default'
  /** A branch the flow takes only under a stated condition. */
  | 'conditional'
  /** The path taken when the normal one found nothing. */
  | 'fallback'
  /** A shortcut past work that was already done and cached. */
  | 'cached'

export type HandleSide = 'top' | 'right' | 'bottom' | 'left'

export interface DiagramNodeSpec {
  id: string
  label: string
  /** One line rendered inside the node, under the label. */
  caption?: string
  kind: NodeKind
  position: { x: number; y: number }
  /** Whose hue this node wears. Defaults to the stage it belongs to. */
  accent?: StageId
  /** Route to open on click. Set only on top-level stage nodes. */
  navigateTo?: string
  /** The StageStep id that explains this node, when the prose covers it
   *  inside another step's section rather than one of its own. Steps whose
   *  id already matches a section need nothing here. */
  explainedBy?: string
}

export interface DiagramEdgeSpec {
  id: string
  source: string
  target: string
  label?: string
  variant?: EdgeVariant
  sourceHandle?: HandleSide
  targetHandle?: HandleSide
}

export interface DiagramSpec {
  nodes: DiagramNodeSpec[]
  edges: DiagramEdgeSpec[]
}

/** Every step is explained the same way: what it does, why it has to exist,
 *  and how it actually works. Three named fields rather than one paragraph,
 *  because a reader looking for "why is this here at all" should not have to
 *  hunt for it inside prose, and an author adding a step cannot quietly skip
 *  the question. Written in plain language -- terms like "chunk", "embedding"
 *  or "upsert" get defined where they first appear rather than assumed. */
export interface StageStep {
  /** Matches a node id in the stage's detailDiagram, which is what lets a
   *  click on a diagram node scroll to the prose that explains it. */
  id: string
  title: string
  /** What this step does. One or two sentences, no jargon. */
  what: string
  /** Why the step is required -- what breaks or goes silently wrong without
   *  it. This is the field most worth writing carefully. */
  why: string
  /** How it works: the mechanism, the parameters, the actual numbers. */
  how: string
  /** Extra specifics that are worth knowing but would clutter the three
   *  answers above -- edge cases, measured values, hard-won gotchas. */
  notes?: string[]
  /** Repo-relative paths, shown as monospace references. */
  sourceFiles?: string[]
}

export interface ArchitectureStage {
  id: StageId
  title: string
  /** The node caption in the high-level diagram. */
  tagline: string
  /** The opening of the detail page, one string per paragraph. Two by
   *  convention: the first says what the stage does, in order; the second
   *  states the properties that matter -- what runs where, when it has to
   *  run, how it behaves when something goes wrong.
   *
   *  Written as technical summary rather than as teaching. Domain terms are
   *  used precisely and left undefined here -- "768-dimensional embedding
   *  vector", not "a vector, meaning a list of 768 numbers" -- because the
   *  steps below define them where the detail actually lives. */
  overview: readonly string[]
  steps: StageStep[]
  detailDiagram: DiagramSpec
}

export interface ArchitectureContent {
  /** The opening of the architecture index, one string per paragraph, in the
   *  same register as a stage `overview`. */
  intro: readonly string[]
  /** The four stage nodes here carry navigateTo. */
  highLevel: DiagramSpec
  stages: Record<StageId, ArchitectureStage>
}

/** Mirrors the Pydantic models in rag_app/api/models.py, field for field. */

export type InfoSource = 'rag' | 'internet' | 'llm'

export interface SourceChunk {
  chunk_id: string
  /** 1-based position in the ranked result list. */
  rank: number
  /** Cosine similarity, 0-1. */
  score: number
  source_name: string
  /** Repo-relative; the server trims the absolute path before sending it. */
  source_path: string
  source_type: string
  text: string
}

export interface ChatRequest {
  message: string
  session_id?: string | null
}

export interface ChatResponse {
  session_id: string
  /** Already carries the agent's trailing "_Source: ..._" line. */
  reply: string
  source: InfoSource
  /** Empty on the conversational and web-search paths, and on a blocked turn. */
  documents: SourceChunk[]
  elapsed_ms: number
  turn: number
  /**
   * Names the guardrail that stopped this turn, when one did; null otherwise.
   * `reply` already carries the refusal, so rendering can ignore this -- it is
   * here so a refusal can be styled differently from an answer.
   */
  guardrail_block?: string | null
}

export interface NewSessionResponse {
  session_id: string
}

export interface HealthResponse {
  status: 'ok' | 'starting'
  ready: boolean
  collection: string
  llm_provider: string
  active_sessions: number
}

/** Error codes the API returns in `detail.code`. */
export type ApiErrorCode =
  | 'agent_not_ready'
  | 'session_not_found'
  | 'agent_failed'
  | 'network'
  | 'timeout'
  | 'unknown'

export class ApiError extends Error {
  readonly status: number
  readonly code: ApiErrorCode

  constructor(message: string, status: number, code: ApiErrorCode) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

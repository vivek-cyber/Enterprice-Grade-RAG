/** Thin fetch wrapper over the API.
 *
 * Every path is relative: Vite proxies /api to the backend in development,
 * and FastAPI serves this build from the same origin in production, so there
 * is no base URL to configure and no dev/prod branch to get wrong.
 */

import {
  ApiError,
  type ApiErrorCode,
  type ChatRequest,
  type ChatResponse,
  type HealthResponse,
  type NewSessionResponse,
} from './types'

/** A cold first request loads the embedding model, which genuinely can take
 *  around a minute. Anything past three minutes is a hang, not a slow model. */
const TIMEOUT_MS = 180_000

const MESSAGES: Record<ApiErrorCode, string> = {
  agent_not_ready: 'The agent is still starting up. Try again in a moment.',
  session_not_found: 'This conversation expired.',
  agent_failed: 'The agent could not answer that. Try rephrasing, or ask again.',
  network: 'Could not reach the server. Check that it is running, then retry.',
  timeout: 'The server took too long to answer. Retry.',
  unknown: 'Something went wrong. Retry.',
}

async function toApiError(response: Response): Promise<ApiError> {
  let code: ApiErrorCode = 'unknown'
  try {
    const body = await response.json()
    const detail = body?.detail
    if (detail && typeof detail === 'object' && typeof detail.code === 'string') {
      code = detail.code as ApiErrorCode
    }
  } catch {
    // A non-JSON error body (a proxy 502, say) leaves the code as 'unknown'.
  }
  return new ApiError(MESSAGES[code] ?? MESSAGES.unknown, response.status, code)
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  signal?: AbortSignal,
): Promise<T> {
  const timeout = AbortSignal.timeout(TIMEOUT_MS)
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout

  let response: Response
  try {
    response = await fetch(path, {
      ...init,
      signal: combined,
      headers: { 'content-type': 'application/json', ...init.headers },
    })
  } catch (error) {
    if (signal?.aborted) throw error
    const timedOut = timeout.aborted
    throw new ApiError(
      timedOut ? MESSAGES.timeout : MESSAGES.network,
      0,
      timedOut ? 'timeout' : 'network',
    )
  }

  if (!response.ok) throw await toApiError(response)
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

export function postChat(
  body: ChatRequest,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  return request<ChatResponse>(
    '/api/chat',
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  )
}

export function createSession(): Promise<NewSessionResponse> {
  return request<NewSessionResponse>('/api/sessions', { method: 'POST' })
}

export function deleteSession(sessionId: string): Promise<void> {
  return request<void>(`/api/sessions/${sessionId}`, { method: 'DELETE' })
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>('/api/health', {}, signal)
}

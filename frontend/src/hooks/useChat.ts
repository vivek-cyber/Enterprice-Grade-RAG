/** Conversation state: the message list, the pending turn, and the session id. */

import { useCallback, useRef, useState } from 'react'

import { deleteSession, postChat } from '../api/client'
import { ApiError, type InfoSource, type SourceChunk } from '../api/types'

export interface ChatTurn {
  id: string
  role: 'user' | 'agent'
  text: string
  source?: InfoSource
  documents?: SourceChunk[]
  elapsedMs?: number
}

let turnCounter = 0
const nextId = () => `turn-${++turnCounter}`

export function useChat() {
  const [messages, setMessages] = useState<ChatTurn[]>([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const sessionId = useRef<string | null>(null)

  const send = useCallback(async (text: string) => {
    const message = text.trim()
    if (!message || pending) return

    setError(null)
    setMessages((current) => [
      ...current,
      { id: nextId(), role: 'user', text: message },
    ])
    setPending(true)

    try {
      let response
      try {
        response = await postChat({ message, session_id: sessionId.current })
      } catch (err) {
        // The server restarted, or the conversation aged out of its store.
        // Drop the stale id and retry once as a fresh conversation rather
        // than surfacing an error the user can do nothing about.
        if (err instanceof ApiError && err.code === 'session_not_found') {
          sessionId.current = null
          response = await postChat({ message, session_id: null })
        } else {
          throw err
        }
      }

      sessionId.current = response.session_id
      setMessages((current) => [
        ...current,
        {
          id: nextId(),
          role: 'agent',
          text: response.reply,
          source: response.source,
          documents: response.documents,
          elapsedMs: response.elapsed_ms,
        },
      ])
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : 'Something went wrong. Retry.',
      )
    } finally {
      setPending(false)
    }
  }, [pending])

  const reset = useCallback(async () => {
    const previous = sessionId.current
    sessionId.current = null
    setMessages([])
    setError(null)
    if (previous) {
      // Best effort: the server evicts abandoned conversations on its own,
      // so a failed cleanup is not worth telling the user about.
      await deleteSession(previous).catch(() => undefined)
    }
  }, [])

  return { messages, pending, error, send, reset }
}

/** Polls /api/health until the agent reports ready.
 *
 * The point is the first-request wait: an un-warmed server spends up to a
 * minute loading the embedding model, and a bare spinner for that long reads
 * as a hang. Knowing `ready` lets the chat page say what it is waiting for.
 */

import { useEffect, useState } from 'react'

import { getHealth } from '../api/client'
import type { HealthResponse } from '../api/types'

const POLL_MS = 3_000

export function useHealth() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [reachable, setReachable] = useState(true)

  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined
    let cancelled = false

    const poll = async () => {
      try {
        const next = await getHealth(controller.signal)
        if (cancelled) return
        setHealth(next)
        setReachable(true)
        // Stop polling once the agent is up; nothing else changes after that.
        if (!next.ready) timer = window.setTimeout(poll, POLL_MS)
      } catch {
        if (cancelled) return
        setReachable(false)
        timer = window.setTimeout(poll, POLL_MS)
      }
    }

    void poll()
    return () => {
      cancelled = true
      controller.abort()
      if (timer) window.clearTimeout(timer)
    }
  }, [])

  return { health, reachable, ready: health?.ready ?? false }
}

/** Keeps a scroll container pinned to the bottom as new content arrives. */

import { useEffect, useRef } from 'react'

export function useAutoScroll<T extends HTMLElement>(
  dependencies: readonly unknown[],
) {
  const ref = useRef<T>(null)

  useEffect(() => {
    const element = ref.current
    if (!element) return
    element.scrollTo({ top: element.scrollHeight, behavior: 'smooth' })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, dependencies)

  return ref
}

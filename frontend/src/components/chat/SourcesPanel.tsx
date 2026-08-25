/** The passages behind an answer, collapsed by default. */

import { ChevronDown } from 'lucide-react'

import type { SourceChunk } from '../../api/types'
import { SourceCard } from './SourceCard'
import styles from './SourcesPanel.module.css'

export function SourcesPanel({ documents }: { documents: SourceChunk[] }) {
  if (documents.length === 0) return null

  return (
    <details className={styles.panel}>
      <summary className={styles.summary}>
        <ChevronDown size={14} strokeWidth={2} className={styles.chevron} aria-hidden />
        {documents.length} {documents.length === 1 ? 'source' : 'sources'}
      </summary>
      <ul className={styles.list}>
        {documents.map((chunk) => (
          <SourceCard key={chunk.chunk_id} chunk={chunk} />
        ))}
      </ul>
    </details>
  )
}

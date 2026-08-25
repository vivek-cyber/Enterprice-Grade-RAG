/** One turn in the transcript: a typed question, or a written answer. */

import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import type { ChatTurn } from '../../hooks/useChat'
import { SourceBadge } from './SourceBadge'
import { SourcesPanel } from './SourcesPanel'
import styles from './MessageBubble.module.css'

export function MessageBubble({ turn }: { turn: ChatTurn }) {
  if (turn.role === 'user') {
    return (
      <div className={styles.row} data-role="user">
        <div className={styles.bubble}>{turn.text}</div>
      </div>
    )
  }

  return (
    <div className={styles.row} data-role="agent">
      <div className={styles.bubble}>
        <div className={styles.meta}>
          {turn.source ? <SourceBadge source={turn.source} /> : null}
          {turn.elapsedMs !== undefined ? (
            <span className={styles.elapsed}>
              {(turn.elapsedMs / 1000).toFixed(1)}s
            </span>
          ) : null}
        </div>

        <div className={styles.body}>
          <Markdown remarkPlugins={[remarkGfm]}>{turn.text}</Markdown>
        </div>

        {/* Keyed off the document count, not the source tag: a retrieval miss
         * that fell back to a web search reports source "internet" with an
         * empty document list. */}
        <SourcesPanel documents={turn.documents ?? []} />
      </div>
    </div>
  )
}

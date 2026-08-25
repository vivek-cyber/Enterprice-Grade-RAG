/** Says where an answer's information came from: corpus, web, or model. */

import { BookOpen, Globe, Sparkles } from 'lucide-react'

import type { InfoSource } from '../../api/types'
import styles from './SourceBadge.module.css'

const LABELS: Record<InfoSource, { text: string; Icon: typeof BookOpen }> = {
  rag: { text: 'knowledge base', Icon: BookOpen },
  internet: { text: 'web search', Icon: Globe },
  llm: { text: 'model only', Icon: Sparkles },
}

export function SourceBadge({ source }: { source: InfoSource }) {
  const { text, Icon } = LABELS[source]
  return (
    <span className={styles.badge} data-source={source}>
      <Icon size={12} strokeWidth={2} aria-hidden />
      {text}
    </span>
  )
}

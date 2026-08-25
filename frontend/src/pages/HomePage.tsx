/** Two doors: understand the pipeline, or use it. */

import { ArrowRight, GitBranch, MessageSquare, Network } from 'lucide-react'
import { Link } from 'react-router-dom'

import { CalibrationScale } from '../components/CalibrationScale'
import styles from './HomePage.module.css'

export function HomePage() {
  return (
    <div className={styles.page}>
      <div className={styles.masthead}>
        <span className={styles.eyebrow}>
          <GitBranch size={13} strokeWidth={2} aria-hidden />
          local-first retrieval
        </span>
        <h1 className={styles.title}>Enterprise RAG</h1>
        <p className={styles.standfirst}>
          Documents are parsed, split and embedded on this machine, then searched to
          answer questions about them — with the sources shown alongside every answer.
        </p>
      </div>

      {/* The first branch, drawn in the diagram's own stroke. */}
      <div className={styles.branch} aria-hidden>
        <span className={styles.origin} />
        <span className={styles.stem} />
        <svg
          className={styles.edges}
          viewBox="0 0 100 40"
          preserveAspectRatio="none"
          focusable="false"
        >
          <path d="M50 0 V16 H24 V40" vectorEffect="non-scaling-stroke" />
          <path d="M50 0 V16 H76 V40" vectorEffect="non-scaling-stroke" />
        </svg>
      </div>

      <div className={styles.doors}>
        <Link
          to="/architecture"
          className={styles.door}
          style={{ '--door-accent': 'var(--stage-ingestion)' } as React.CSSProperties}
        >
          <Network size={26} strokeWidth={1.75} className={styles.doorIcon} aria-hidden />
          <span className={styles.doorTitle}>Explain the architecture</span>
          <span className={styles.doorBody}>
            How a document becomes an answer, stage by stage. Open any stage in the
            diagram to see what happens inside it.
          </span>
          <span className={styles.doorGo}>
            Open the diagram
            <ArrowRight size={14} strokeWidth={2} aria-hidden />
          </span>
        </Link>

        <Link
          to="/chat"
          className={styles.door}
          style={{ '--door-accent': 'var(--stage-agent)' } as React.CSSProperties}
        >
          <MessageSquare size={26} strokeWidth={1.75} className={styles.doorIcon} aria-hidden />
          <span className={styles.doorTitle}>Chat</span>
          <span className={styles.doorBody}>
            Ask the knowledge base a question. Every answer says where it came from,
            and shows the passages behind it.
          </span>
          <span className={styles.doorGo}>
            Start a conversation
            <ArrowRight size={14} strokeWidth={2} aria-hidden />
          </span>
        </Link>
      </div>

      <div className={styles.readout}>
        <p className={styles.readoutLabel}>
          Relevance is measured, not assumed. A passage counts as an answer only above
          cosine 0.60 — a cutoff calibrated against this corpus, not a round number.
        </p>
        <CalibrationScale showLegend />
      </div>
    </div>
  )
}

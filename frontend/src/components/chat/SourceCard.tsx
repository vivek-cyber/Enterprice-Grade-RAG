/** One retrieved passage, with its score plotted on the calibration scale. */

import { useState } from 'react'

import type { SourceChunk } from '../../api/types'
import { CalibrationScale } from '../CalibrationScale'
import styles from './SourceCard.module.css'

/** Roughly the clamp height in characters; below it, a toggle would be noise. */
const CLAMP_AT = 380

export function SourceCard({ chunk }: { chunk: SourceChunk }) {
  const [expanded, setExpanded] = useState(false)
  const clampable = chunk.text.length > CLAMP_AT

  return (
    <li className={styles.card}>
      <div className={styles.head}>
        <span className={styles.rank}>{String(chunk.rank).padStart(2, '0')}</span>
        <span className={styles.name}>{chunk.source_name}</span>
        <span className={styles.score}>{chunk.score.toFixed(3)}</span>
      </div>

      <div className={styles.meter}>
        <CalibrationScale score={chunk.score} compact />
      </div>

      <p className={styles.text} data-clamped={clampable && !expanded}>
        {chunk.text}
      </p>

      {clampable ? (
        <button
          type="button"
          className={styles.toggle}
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? 'Show less' : 'Show the full passage'}
        </button>
      ) : null}

      {chunk.source_path ? <p className={styles.path}>{chunk.source_path}</p> : null}
    </li>
  )
}

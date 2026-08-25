/** Plots cosine similarity against this corpus's measured threshold.
 *
 * The numbers are not decorative. They come from the calibration recorded in
 * scripts/chat.py: questions the corpus covers scored 0.68-0.70, questions
 * plainly outside it scored 0.51-0.56, and the 0.6 cutoff sits in the gap.
 * An empty retrieval is what makes the agent fall back to a web search, so
 * this scale is the hinge the whole system turns on.
 */

import styles from './CalibrationScale.module.css'

/** Where the cutoff sits. Mirrors DEFAULT_MIN_SCORE in rag_app/api/config.py. */
export const THRESHOLD = 0.6

const OFF_CORPUS = { from: 0.51, to: 0.56 }
const ON_CORPUS = { from: 0.68, to: 0.7 }

/** The scale is clipped to the range where anything actually happens --
 *  cosine scores below 0.4 never occur in practice, and the full 0-to-1
 *  range would squeeze the interesting part into a sliver. */
const FLOOR = 0.4
const CEILING = 0.85

const pct = (value: number) =>
  `${((Math.min(Math.max(value, FLOOR), CEILING) - FLOOR) / (CEILING - FLOOR)) * 100}%`

interface CalibrationScaleProps {
  /** A chunk's score to plot on the scale. Omit to show the scale alone. */
  score?: number
  /** Smaller variant for use inside a source card. */
  compact?: boolean
  showLegend?: boolean
}

export function CalibrationScale({
  score,
  compact = false,
  showLegend = false,
}: CalibrationScaleProps) {
  return (
    <div className={`${styles.scale} ${compact ? styles.compact : ''}`}>
      <div className={styles.track}>
        <span
          className={styles.band}
          data-band="off"
          style={{ left: pct(OFF_CORPUS.from), right: `calc(100% - ${pct(OFF_CORPUS.to)})` }}
        />
        <span
          className={styles.band}
          data-band="on"
          style={{ left: pct(ON_CORPUS.from), right: `calc(100% - ${pct(ON_CORPUS.to)})` }}
        />
        <span className={styles.threshold} style={{ left: pct(THRESHOLD) }} />
        {score !== undefined ? (
          <span className={styles.marker} style={{ left: pct(score) }} />
        ) : null}
      </div>

      {!compact ? (
        <div className={styles.axis} aria-hidden>
          <span className={styles.tick} style={{ left: pct(FLOOR) }}>
            {FLOOR.toFixed(2)}
          </span>
          <span className={styles.tick} data-emphasis="true" style={{ left: pct(THRESHOLD) }}>
            {THRESHOLD.toFixed(2)}
          </span>
          <span className={styles.tick} style={{ left: pct(CEILING) }}>
            {CEILING.toFixed(2)}
          </span>
        </div>
      ) : null}

      {showLegend ? (
        <div className={styles.legend}>
          <span className={styles.legendItem}>
            <span
              className={styles.swatch}
              style={{
                background:
                  'repeating-linear-gradient(135deg, var(--rule-strong) 0 2px, transparent 2px 5px)',
              }}
              aria-hidden
            />
            measured off-corpus, 0.51–0.56
          </span>
          <span className={styles.legendItem}>
            <span
              className={styles.swatch}
              style={{
                background: 'color-mix(in srgb, var(--stage-retrieval) 22%, transparent)',
              }}
              aria-hidden
            />
            measured on-corpus, 0.68–0.70
          </span>
          <span className={styles.legendItem}>
            <span
              className={styles.swatch}
              style={{ background: 'var(--ink)', width: 2 }}
              aria-hidden
            />
            the cutoff, 0.60
          </span>
        </div>
      ) : null}
    </div>
  )
}

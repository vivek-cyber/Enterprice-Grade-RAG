/** Two waiting states, because the two waits differ by an order of magnitude.
 *
 * A normal turn takes seconds and needs no explanation. The first turn after
 * the server starts also loads the embedding model, which can take about a
 * minute -- long enough that an unexplained animation reads as a hang.
 */

import styles from './TypingIndicator.module.css'

export function TypingIndicator({ waking = false }: { waking?: boolean }) {
  if (waking) {
    return (
      <p className={styles.waking}>
        Loading the embedding model. The first answer takes about a minute; every
        one after it is quick.
      </p>
    )
  }

  return (
    <span className={styles.dots} aria-hidden>
      <span className={styles.dot} />
      <span className={styles.dot} />
      <span className={styles.dot} />
    </span>
  )
}

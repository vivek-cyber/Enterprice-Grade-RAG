/** The high-level diagram, plus a text route to the same four stages. */

import { Link } from 'react-router-dom'

import { FlowCanvas } from '../components/diagram/FlowCanvas'
import { Layout } from '../components/Layout'
import { ARCHITECTURE, STAGE_ORDER } from '../content/architecture'
import { STAGE_ICONS } from '../content/stageIcons'
import styles from './ArchitecturePage.module.css'

export function ArchitecturePage() {
  return (
    <Layout back={{ to: '/', label: 'Home' }}>
      <div className={styles.page}>
        <header className={styles.header}>
          <span className={styles.eyebrow}>Architecture</span>
          <h1 className={styles.title}>How a document becomes an answer</h1>
          <div className={styles.intro}>
            {ARCHITECTURE.intro.map((paragraph) => (
              <p key={paragraph}>{paragraph}</p>
            ))}
          </div>
        </header>

        <FlowCanvas
          spec={ARCHITECTURE.highLevel}
          accent="agent"
          height={520}
          label="Pipeline overview. Each stage opens its own page."
        />

        <p className={styles.hint}>
          Click a stage in the diagram, or pick one below.
        </p>

        {/* The same four destinations as plain links: the diagram is the
         * interesting route, not the only one. */}
        <nav className={styles.cards}>
          {STAGE_ORDER.map((id, index) => {
            const stage = ARCHITECTURE.stages[id]
            const Icon = STAGE_ICONS[id]
            return (
              <Link
                key={id}
                to={`/architecture/${id}`}
                className={styles.card}
                style={{ '--card-accent': `var(--stage-${id})` } as React.CSSProperties}
              >
                <span className={styles.cardHead}>
                  <Icon size={18} strokeWidth={1.75} className={styles.cardIcon} aria-hidden />
                  <span className={styles.cardTitle}>{stage.title}</span>
                  <span className={styles.cardStep}>{String(index + 1).padStart(2, '0')}</span>
                </span>
                <span className={styles.cardBody}>{stage.tagline}</span>
              </Link>
            )
          })}
        </nav>
      </div>
    </Layout>
  )
}

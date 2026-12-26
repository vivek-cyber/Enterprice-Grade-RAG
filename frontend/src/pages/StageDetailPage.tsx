/** One pipeline stage: what it does, in prose and in its own sub-diagram. */

import { ArrowLeft, ArrowRight } from 'lucide-react'
import { useCallback, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'

import { CalibrationScale } from '../components/CalibrationScale'
import { FlowCanvas } from '../components/diagram/FlowCanvas'
import { Layout } from '../components/Layout'
import { ARCHITECTURE, STAGE_ORDER, getStage } from '../content/architecture'
import { STAGE_ICONS } from '../content/stageIcons'
import { NotFoundPage } from './NotFoundPage'
import styles from './StageDetailPage.module.css'

export function StageDetailPage() {
  const { stageId } = useParams()
  const stage = getStage(stageId)
  const [selected, setSelected] = useState<string | null>(null)
  const sections = useRef(new Map<string, HTMLElement>())

  // The diagram node ids and the prose section ids are the same strings by
  // construction, so a click needs no lookup table -- just the element.
  const onSelect = useCallback((nodeId: string) => {
    const section = sections.current.get(nodeId)
    if (!section) return
    setSelected(nodeId)
    section.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }, [])

  if (!stage) return <NotFoundPage />

  const Icon = STAGE_ICONS[stage.id]
  const index = STAGE_ORDER.indexOf(stage.id)
  const previous = index > 0 ? ARCHITECTURE.stages[STAGE_ORDER[index - 1]] : null
  const next =
    index < STAGE_ORDER.length - 1 ? ARCHITECTURE.stages[STAGE_ORDER[index + 1]] : null

  return (
    <Layout back={{ to: '/architecture', label: 'All stages' }}>
      <div
        className={styles.page}
        style={{ '--stage-accent': `var(--stage-${stage.id})` } as React.CSSProperties}
      >
        <header className={styles.header}>
          <span className={styles.eyebrow}>
            <Icon size={14} strokeWidth={2} aria-hidden />
            Stage {index + 1} of {STAGE_ORDER.length}
          </span>
          <h1 className={styles.title}>{stage.title}</h1>
          <div className={styles.overview}>
            {stage.overview.map((paragraph) => (
              <p key={paragraph}>{paragraph}</p>
            ))}
          </div>
        </header>

        <FlowCanvas
          spec={stage.detailDiagram}
          accent={stage.id}
          height={560}
          onSelect={onSelect}
          label={`Inside ${stage.title}. Click a step to read about it.`}
        />

        <p className={styles.hint}>Click a step in the diagram to jump to it.</p>

        <div className={styles.steps}>
          {stage.steps.map((step, stepIndex) => (
            <section
              key={step.id}
              id={step.id}
              className={styles.step}
              data-selected={selected === step.id}
              ref={(element) => {
                if (element) sections.current.set(step.id, element)
                else sections.current.delete(step.id)
              }}
            >
              <div className={styles.stepHead}>
                <span className={styles.stepIndex}>
                  {String(stepIndex + 1).padStart(2, '0')}
                </span>
                <h2 className={styles.stepTitle}>{step.title}</h2>
              </div>
              <dl className={styles.qa}>
                <dt className={styles.qaLabel}>What it does</dt>
                <dd className={styles.qaBody}>{step.what}</dd>
                <dt className={styles.qaLabel}>Why it&rsquo;s needed</dt>
                <dd className={styles.qaBody}>{step.why}</dd>
                <dt className={styles.qaLabel}>How it works</dt>
                <dd className={styles.qaBody}>{step.how}</dd>
              </dl>

              {step.notes ? (
                <ul className={styles.details}>
                  {step.notes.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              ) : null}

              {step.sourceFiles ? (
                <div className={styles.files}>
                  {step.sourceFiles.map((file) => (
                    <span key={file} className={styles.file}>
                      {file}
                    </span>
                  ))}
                </div>
              ) : null}
            </section>
          ))}
        </div>

        {/* The threshold is retrieval's own subject, so the scale belongs on
         * that page rather than on all four. */}
        {stage.id === 'retrieval' ? (
          <div className={styles.readout}>
            <p className={styles.readoutLabel}>
              The measurement this stage turns on. Everything left of the cutoff is
              treated as a miss, which is what lets the agent fall back to a web search
              instead of answering from passages that only look close.
            </p>
            <CalibrationScale showLegend />
          </div>
        ) : null}

        <nav className={styles.next}>
          {previous ? (
            <Link to={`/architecture/${previous.id}`} className={styles.nextLink}>
              <ArrowLeft size={15} strokeWidth={2} aria-hidden />
              {previous.title}
            </Link>
          ) : null}
          {next ? (
            <Link
              to={`/architecture/${next.id}`}
              className={styles.nextLink}
              style={{ marginLeft: 'auto' }}
            >
              {next.title}
              <ArrowRight size={15} strokeWidth={2} aria-hidden />
            </Link>
          ) : null}
        </nav>
      </div>
    </Layout>
  )
}

/** Page shell: the brand bar, an optional back link, and the main region. */

import { ArrowLeft, Crosshair } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'

import styles from './Layout.module.css'

interface LayoutProps {
  children: ReactNode
  /** Omitted on the home page, which is itself the way back. */
  back?: { to: string; label: string }
  /** Hides the bar entirely, for the home page's full-viewport composition. */
  bare?: boolean
  /** Pin the shell to exactly one viewport, for pages that scroll inside
   *  themselves rather than scrolling the page. */
  fill?: boolean
}

export function Layout({ children, back, bare = false, fill = false }: LayoutProps) {
  return (
    <div className={styles.shell} data-fill={fill}>
      {!bare ? (
        <header className={styles.bar}>
          <Link to="/" className={styles.brand}>
            <Crosshair size={18} strokeWidth={2} className={styles.brandMark} aria-hidden />
            Enterprise RAG
          </Link>
          {back ? (
            <Link to={back.to} className={styles.back}>
              <ArrowLeft size={15} strokeWidth={2} aria-hidden />
              {back.label}
            </Link>
          ) : null}
        </header>
      ) : null}

      {/* tabIndex -1 so route changes can move focus here for screen readers
       * without adding a tab stop for everyone else. */}
      <main id="main" className={styles.main} tabIndex={-1}>
        {children}
      </main>
    </div>
  )
}

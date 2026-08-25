/** Nothing lives at this address. */

import { Link } from 'react-router-dom'

import { Layout } from '../components/Layout'
import styles from './NotFoundPage.module.css'

export function NotFoundPage() {
  return (
    <Layout back={{ to: '/', label: 'Home' }}>
      <div className={styles.page}>
        <span className={styles.code}>Not found</span>
        <h1>No page at this address</h1>
        <p className={styles.body}>
          The link may be out of date, or the stage name misspelled.
        </p>
        <Link to="/architecture" className={styles.link}>
          See the four pipeline stages
        </Link>
      </div>
    </Layout>
  )
}

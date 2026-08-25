/** The chat page: transcript above, composer pinned below. */

import { AlertCircle, RotateCcw } from 'lucide-react'

import { ChatInput } from '../components/chat/ChatInput'
import { MessageBubble } from '../components/chat/MessageBubble'
import { TypingIndicator } from '../components/chat/TypingIndicator'
import { Layout } from '../components/Layout'
import { useAutoScroll } from '../hooks/useAutoScroll'
import { useChat } from '../hooks/useChat'
import { useHealth } from '../hooks/useHealth'
import styles from './ChatPage.module.css'

const SUGGESTIONS = [
  'What is in the knowledge base?',
  'Summarise the main topics covered by these documents',
  'What does the documentation say about scheduling jobs?',
]

export function ChatPage() {
  const { messages, pending, error, send, reset } = useChat()
  const { health, reachable, ready } = useHealth()
  const transcript = useAutoScroll<HTMLDivElement>([messages.length, pending])

  const empty = messages.length === 0

  return (
    <Layout back={{ to: '/', label: 'Home' }} fill>
      <div className={styles.page}>
        <div className={styles.transcript} ref={transcript}>
          <div className={styles.measure}>
            {empty ? (
              <div className={styles.empty}>
                <h1 className={styles.emptyTitle}>Ask the knowledge base</h1>
                <p className={styles.emptyBody}>
                  Questions the ingested documents cover are answered from those
                  documents, with the passages shown underneath. Anything they do not
                  cover falls back to a web search, and the answer says so.
                </p>
                <div className={styles.chips}>
                  {SUGGESTIONS.map((suggestion) => (
                    <button
                      key={suggestion}
                      type="button"
                      className={styles.chip}
                      onClick={() => void send(suggestion)}
                    >
                      {suggestion}
                    </button>
                  ))}
                </div>
              </div>
            ) : null}

            {messages.map((turn) => (
              <MessageBubble key={turn.id} turn={turn} />
            ))}

            {pending ? (
              <div className={styles.pending}>
                <div className={styles.pendingBubble} aria-live="polite">
                  {/* An un-warmed server spends up to a minute loading the
                   * embedding model, which needs saying rather than animating. */}
                  <TypingIndicator waking={!ready} />
                </div>
              </div>
            ) : null}
          </div>
        </div>

        <div className={styles.composerArea}>
          <div className={styles.measure}>
            {error ? (
              <div className={styles.error} role="alert">
                <AlertCircle size={16} strokeWidth={2} className={styles.errorIcon} aria-hidden />
                <span>{error}</span>
              </div>
            ) : null}

            {!reachable ? (
              <p className={styles.offline}>
                The server is not responding. Start it with `python scripts/serve.py`.
              </p>
            ) : null}

            <div className={styles.toolbar}>
              <span className={styles.collection}>
                {health ? `${health.collection} · ${health.llm_provider}` : 'connecting…'}
              </span>
              <button
                type="button"
                className={styles.reset}
                onClick={() => void reset()}
                disabled={empty || pending}
              >
                <RotateCcw size={13} strokeWidth={2} aria-hidden />
                New conversation
              </button>
            </div>

            <ChatInput onSend={(text) => void send(text)} disabled={pending} />
          </div>
        </div>
      </div>
    </Layout>
  )
}

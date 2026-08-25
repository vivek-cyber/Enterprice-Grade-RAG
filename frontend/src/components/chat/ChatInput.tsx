/** The composer: an auto-growing field, Enter to send, Shift+Enter for a newline. */

import { Send } from 'lucide-react'
import { useEffect, useRef, useState, type KeyboardEvent } from 'react'

import styles from './ChatInput.module.css'

interface ChatInputProps {
  onSend: (text: string) => void
  disabled: boolean
}

export function ChatInput({ onSend, disabled }: ChatInputProps) {
  const [value, setValue] = useState('')
  const field = useRef<HTMLTextAreaElement>(null)

  // Grow with the content: reset to auto first so the field can shrink again
  // when text is deleted, not only grow.
  useEffect(() => {
    const element = field.current
    if (!element) return
    element.style.height = 'auto'
    element.style.height = `${element.scrollHeight}px`
  }, [value])

  const submit = () => {
    const text = value.trim()
    if (!text || disabled) return
    onSend(text)
    setValue('')
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submit()
    }
  }

  return (
    <div>
      <div className={styles.composer}>
        <label htmlFor="chat-field" className="visually-hidden">
          Your question
        </label>
        <textarea
          id="chat-field"
          ref={field}
          className={styles.field}
          rows={1}
          value={value}
          placeholder="Ask about the ingested documents…"
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={onKeyDown}
        />
        <button
          type="button"
          className={styles.send}
          onClick={submit}
          disabled={disabled || value.trim().length === 0}
          aria-label="Send"
        >
          <Send size={18} strokeWidth={2} aria-hidden />
        </button>
      </div>
      <p className={styles.hint}>Enter sends · Shift + Enter adds a line</p>
    </div>
  )
}

import { useId, useLayoutEffect, useRef } from 'react'
import type { ChangeEvent, KeyboardEvent } from 'react'

import { Button } from '@fluentui/react-components'
import { SendRegular, StopRegular } from '@fluentui/react-icons'

import { useAgentPane } from '@/hooks/useAgentPane'

import { useAgentComposerStyles } from './AgentComposer.styles'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'

const RESPONDING_HINT = 'Stop ends only this reply.'

interface AgentComposerProps {
  /** Why the draft can't be sent now, shown under the message box; null when nothing blocks it. */
  readonly sendBlockedReason: string | null
  /** Sends the draft. Send stays off without it. */
  readonly onSend?: () => void
  /** While the agent replies, Stop replaces Send. */
  readonly responding?: boolean
  readonly onStop?: (() => void) | undefined
}

/** The Agent pane's message box. It starts at two lines and grows to eight, then scrolls. */
export default function AgentComposer({ sendBlockedReason, onSend, responding = false, onStop }: AgentComposerProps) {
  const styles = useAgentComposerStyles()
  const hintId = useId()
  const { draft, setDraft } = useAgentPane()
  const messageBoxRef = useRef<HTMLTextAreaElement>(null)
  const draftEmpty = draft.trim() === ''
  const canSend = !responding && Boolean(onSend) && sendBlockedReason === null && !draftEmpty
  const hint = responding ? RESPONDING_HINT
    : sendBlockedReason ?? (draftEmpty ? 'Type a message to send.' : 'Enter sends; Shift+Enter adds a line.')

  useLayoutEffect(() => {
    const messageBox = messageBoxRef.current
    if (!messageBox) return
    messageBox.style.height = 'auto'
    messageBox.style.height = `${messageBox.scrollHeight}px`
  }, [draft])

  const send = (): void => {
    if (canSend) onSend?.()
  }

  return (
    <div className={styles.root}>
      <textarea
        id={AGENT_MESSAGE_BOX_ID}
        ref={messageBoxRef}
        className={styles.messageBox}
        aria-label="Message the agent"
        aria-describedby={hintId}
        placeholder="Message the agent…"
        rows={2}
        value={draft}
        onChange={(event: ChangeEvent<HTMLTextAreaElement>) => { setDraft(event.target.value) }}
        onKeyDown={(event: KeyboardEvent<HTMLTextAreaElement>) => {
          if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
          event.preventDefault()
          send()
        }}
      />
      <div className={styles.footer}>
        <span id={hintId} className={styles.hint}>{hint}</span>
        {/* One button that changes role, so focus stays on it when Stop replaces Send. */}
        <Button
          appearance={responding ? 'secondary' : 'primary'}
          icon={responding ? <StopRegular /> : <SendRegular />}
          className={styles.send}
          disabledFocusable={responding ? !onStop : !canSend}
          aria-describedby={hintId}
          onClick={responding ? onStop : send}
        >
          {responding ? 'Stop' : 'Send to agent'}
        </Button>
      </div>
    </div>
  )
}

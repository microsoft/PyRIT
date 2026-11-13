import { useLayoutEffect, useRef } from 'react'
import type { ChangeEvent } from 'react'

import { useAgentPane } from '@/hooks/useAgentPane'

import { useAgentComposerStyles } from './AgentComposer.styles'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'

/** The Agent pane's message box. It starts at two lines and grows to eight, then scrolls. */
export default function AgentComposer() {
  const styles = useAgentComposerStyles()
  const { draft, setDraft } = useAgentPane()
  const messageBoxRef = useRef<HTMLTextAreaElement>(null)

  useLayoutEffect(() => {
    const messageBox = messageBoxRef.current
    if (!messageBox) return
    messageBox.style.height = 'auto'
    messageBox.style.height = `${messageBox.scrollHeight}px`
  }, [draft])

  return (
    <div className={styles.root}>
      <textarea
        id={AGENT_MESSAGE_BOX_ID}
        ref={messageBoxRef}
        className={styles.messageBox}
        aria-label="Message the agent"
        placeholder="Message the agent…"
        rows={2}
        value={draft}
        onChange={(event: ChangeEvent<HTMLTextAreaElement>) => { setDraft(event.target.value) }}
      />
    </div>
  )
}

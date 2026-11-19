import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { Message } from '@/types'

import { useAgentConversationStyles } from './AgentConversation.styles'

const INTERRUPTED_TEXT = 'The backend stopped before the reply finished.'

interface AgentConversationProps {
  readonly messages: Message[]
  /** From Send until the reply ends. */
  readonly responding: boolean
  /** The last reply was cut off without a saved turn end, as after a crash. */
  readonly interrupted: boolean
}

/**
 * The open agent conversation: the operator's messages, the agent's replies as Markdown, and one
 * neutral line for each turn that ended without a reply.
 */
export default function AgentConversation({ messages, responding, interrupted }: AgentConversationProps) {
  const styles = useAgentConversationStyles()

  return (
    <div className={styles.root} role="log" aria-label="Agent conversation" aria-live="polite">
      {messages.map((message: Message) => {
        const key = message.sequence ?? message.timestamp
        if (message.error) {
          return <p key={key} className={styles.turnEnd}>{message.error.description ?? message.content}</p>
        }
        if (message.role === 'user') {
          return <div key={key} className={styles.operatorMessage}>{message.content}</div>
        }
        return message.content ? <MarkdownContent key={key} content={message.content} className={styles.reply} /> : null
      })}
      {interrupted && !responding && <p className={styles.turnEnd}>{INTERRUPTED_TEXT}</p>}
      {responding && (
        <div role="status" className={styles.responding}>
          Responding<span className={styles.ellipsis}>…</span>
        </div>
      )}
    </div>
  )
}

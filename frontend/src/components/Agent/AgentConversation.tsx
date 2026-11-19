import { Fragment, type ReactNode } from 'react'

import { Button, Divider } from '@fluentui/react-components'
import { ArrowDownRegular } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { FollowLatest } from '@/hooks/useFollowLatest'
import type { AgentMessage, TargetInstance } from '@/types'

import { useAgentConversationStyles } from './AgentConversation.styles'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'

const INTERRUPTED_TEXT = 'The backend stopped before the reply finished.'

interface AgentConversationProps {
  readonly messages: AgentMessage[]
  /** From Send until the reply ends. */
  readonly responding: boolean
  /** The last reply was cut off without a saved turn end, as after a crash. */
  readonly interrupted: boolean
  /** Keeps the log at its newest content; owned by the pane, so Send can return to it. */
  readonly follow: FollowLatest<HTMLDivElement>
  /** Registered targets, to name the model of a target the conversation switches to. */
  readonly targets: readonly TargetInstance[]
}

function describeSwitch(targetName: string, targets: readonly TargetInstance[]): string {
  const identifier = targets.find((item: TargetInstance) => item.target_registry_name === targetName)?.identifier
  // A deployment name can be anything, so prefer the underlying model, as the agent's system prompt does.
  const model = identifier?.underlying_model_name || identifier?.model_name
  return model ? `Switched to ${targetName} · ${model}` : `Switched to ${targetName}`
}

/** For each message, the switch line shown before it, if the operator sent it to a different agent target. */
function describeSwitches(messages: readonly AgentMessage[], targets: readonly TargetInstance[]): Array<string | null> {
  let previousTarget: string | undefined
  return messages.map((message: AgentMessage) => {
    if (message.role !== 'user' || message.agentTargetName === undefined) return null
    const switched = previousTarget !== undefined && message.agentTargetName !== previousTarget
    previousTarget = message.agentTargetName
    return switched ? describeSwitch(message.agentTargetName, targets) : null
  })
}

/**
 * The open agent conversation: the operator's messages, the agent's replies as Markdown, one
 * neutral line for each turn that ended without a reply, and a divider where the operator switched
 * agent targets. It follows new content until the reader scrolls up, then offers Jump to latest.
 */
export default function AgentConversation({ messages, responding, interrupted, follow, targets }: AgentConversationProps) {
  const styles = useAgentConversationStyles()
  const { ref, onScroll, following, jumpToLatest } = follow
  const switches = describeSwitches(messages, targets)

  const renderMessage = (message: AgentMessage): ReactNode => {
    if (message.error) {
      return <p className={styles.turnEnd}>{message.error.description ?? message.content}</p>
    }
    if (message.role === 'user') {
      return <div className={styles.operatorMessage}>{message.content}</div>
    }
    return message.content ? <MarkdownContent content={message.content} className={styles.reply} /> : null
  }

  return (
    <div className={styles.root}>
      <div ref={ref} className={styles.log} role="log" aria-label="Agent conversation" aria-live="polite"
        onScroll={onScroll}>
        {messages.map((message: AgentMessage, index: number) => {
          const switchText = switches[index]
          return (
            <Fragment key={message.sequence ?? message.timestamp}>
              {switchText && <Divider className={styles.targetSwitch}>{switchText}</Divider>}
              {renderMessage(message)}
            </Fragment>
          )
        })}
        {interrupted && !responding && <p className={styles.turnEnd}>{INTERRUPTED_TEXT}</p>}
        {responding && (
          <div role="status" className={styles.responding}>
            Responding<span className={styles.ellipsis}>…</span>
          </div>
        )}
      </div>
      {!following && (
        <Button size="small" icon={<ArrowDownRegular />} className={styles.jump}
          onClick={() => {
            jumpToLatest()
            // The button leaves as it's used, so focus moves to where the reader goes next.
            document.getElementById(AGENT_MESSAGE_BOX_ID)?.focus()
          }}>
          Jump to latest
        </Button>
      )}
    </div>
  )
}

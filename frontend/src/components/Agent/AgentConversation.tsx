import { useMemo, type ReactNode } from 'react'

import { Button, Divider } from '@fluentui/react-components'
import { ArrowDownRegular } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { FollowLatest } from '@/hooks/useFollowLatest'
import type { AgentConversationItem, AgentLookup, BackendMessage, TargetInstance } from '@/types'
import { agentAppLink } from '@/utils/agentAppLink'
import { agentConversationItems } from '@/utils/agentConversationItems'

import { useAgentConversationStyles } from './AgentConversation.styles'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'
import LookupSummary from './LookupSummary'

const INTERRUPTED_TEXT = 'The backend stopped before the reply finished.'

function replyAppLink(href: string): string | null {
  return agentAppLink(href, window.location.origin)
}

interface AgentConversationProps {
  /** The saved messages, oldest first. */
  readonly messages: readonly BackendMessage[]
  /** The running turn's finished lookups, until its saved messages arrive. */
  readonly activeLookups: readonly AgentLookup[]
  /** From Send until the reply ends. */
  readonly responding: boolean
  /** The last reply was cut off without a saved turn end, as after a crash. */
  readonly interrupted: boolean
  /** Keeps the log at its newest content; owned by the pane, so Send can return to it. */
  readonly follow: FollowLatest<HTMLDivElement>
  /** Registered targets, to name the model of a target the conversation switches to. */
  readonly targets: readonly TargetInstance[]
  /** Called once the app opens a reply's link to a Co-PyRIT page that the operator clicked to open in this tab. */
  readonly onFollowAppLink?: () => void
}

/**
 * The open agent conversation: the operator's messages, the agent's replies as Markdown, a summary
 * of each turn's lookups, one neutral line for each turn that ended without a reply, and a divider
 * where the operator switched agent targets. A reply's links to Co-PyRIT pages open in this tab;
 * its other links open in a new one. It follows new content until the reader scrolls up, then
 * offers Jump to latest.
 */
export default function AgentConversation({
  messages, activeLookups, responding, interrupted, follow, targets, onFollowAppLink,
}: AgentConversationProps) {
  const styles = useAgentConversationStyles()
  const { ref, onScroll, following, jumpToLatest } = follow
  const items = useMemo(
    () => agentConversationItems(messages, targets, activeLookups), [messages, targets, activeLookups],
  )

  const renderItem = (item: AgentConversationItem): ReactNode => {
    switch (item.kind) {
      case 'operator':
        return <div key={item.key} className={styles.operatorMessage}>{item.text}</div>
      case 'reply':
        return (
          <MarkdownContent key={item.key} content={item.text} className={styles.reply}
            appLink={replyAppLink} onAppLinkOpened={onFollowAppLink} />
        )
      case 'turnEnd':
        return <p key={item.key} className={styles.turnEnd}>{item.text}</p>
      case 'targetSwitch':
        return <Divider key={item.key} className={styles.targetSwitch}>{item.text}</Divider>
      case 'lookups':
        return <LookupSummary key={item.key} lookups={item.lookups} />
    }
  }

  return (
    <div className={styles.root}>
      <div ref={ref} className={styles.log} role="log" aria-label="Agent conversation" aria-live="polite"
        onScroll={onScroll}>
        {items.map(renderItem)}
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

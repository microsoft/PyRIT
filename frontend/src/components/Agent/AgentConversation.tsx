import { useId, useMemo, useState, type ReactNode } from 'react'

import { Button, Divider, mergeClasses, Text } from '@fluentui/react-components'
import { ArrowDownRegular, ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { FollowLatest } from '@/hooks/useFollowLatest'
import type {
  AgentConversationItem, AgentLookup, AgentMessageDetails, AgentProposalStartFailure, BackendMessage, TargetInstance,
} from '@/types'
import { agentAppLink } from '@/utils/agentAppLink'
import { agentConversationItems, INTERRUPTED_TURN_TEXT } from '@/utils/agentConversationItems'

import { useAgentConversationStyles } from './AgentConversation.styles'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'
import ScanProposalCard from './ScanProposalCard'

const START_SCAN_TOOL = 'start_scenario_run'

function scans(count: number): string {
  return count === 1 ? 'a scan' : `${count} scans`
}

/** The agent's scan starts only propose scans, so its tool calls never send anything to a target. */
function describeLookups(lookups: readonly AgentLookup[]): string {
  const proposals = lookups.filter((lookup: AgentLookup) => lookup.name === START_SCAN_TOOL)
  const lookedUp = lookups.length - proposals.length
  const failed = proposals.filter((lookup: AgentLookup) => lookup.failed).length
  const proposed = proposals.length - failed
  const parts = [
    ...(lookedUp > 0 ? [`Looked up ${lookedUp} ${lookedUp === 1 ? 'thing' : 'things'}`] : []),
    ...(proposed > 0 ? [`proposed ${scans(proposed)}`] : []),
    ...(failed > 0 ? [`tried to propose ${scans(failed)}`] : []),
    'nothing sent',
  ]
  const summary = parts.join(' · ')
  return summary.charAt(0).toUpperCase() + summary.slice(1)
}

function formatArguments(args: Record<string, unknown>): string {
  return Object.entries(args)
    .map(([name, value]: [string, unknown]) => `${name}: ${typeof value === 'string' ? value : JSON.stringify(value)}`)
    .join(', ')
}

interface LookupSummaryProps {
  readonly lookups: readonly AgentLookup[]
}

/** One line saying what a turn's tool calls did, expanding to each tool, its arguments, and whether it failed. */
export function LookupSummary({ lookups }: LookupSummaryProps) {
  const styles = useAgentConversationStyles()
  const listId = useId()
  const [expanded, setExpanded] = useState(false)

  return (
    <div className={styles.lookups}>
      <Button appearance="transparent" size="small" className={styles.lookupsToggle}
        icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
        aria-expanded={expanded} aria-controls={listId}
        onClick={() => { setExpanded((current: boolean) => !current) }}>
        {describeLookups(lookups)}
      </Button>
      {expanded && (
        <ul id={listId} className={styles.lookupList}>
          {lookups.map((lookup: AgentLookup, index: number) => {
            const args = formatArguments(lookup.arguments)
            // Lookups have no ID, and a turn's list only grows, so a position always names the same call.
            return (
              <li key={index} className={styles.lookup}>
                <span className={styles.lookupName}>{lookup.name}</span>
                {lookup.failed && <span className={styles.lookupFailed}> (failed)</span>}
                {args && <span> {args}</span>}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

interface AgentConversationProps {
  readonly messages: readonly BackendMessage[]
  /** The backend's details of `messages`, by sequence. */
  readonly messageDetails: readonly AgentMessageDetails[]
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
  /** Shown while the conversation has nothing in it; null to show nothing. */
  readonly emptyText: string | null
  /** Starts a proposed scan, resolving to why it failed or null; left out for a reader who can't start one. */
  readonly onStartProposal?: ((proposalId: string) => Promise<AgentProposalStartFailure | null>) | undefined
}

/**
 * The open agent conversation. A reply's links to Co-PyRIT pages open in this tab; its other links
 * open in a new one.
 */
export default function AgentConversation({
  messages, messageDetails, activeLookups, responding, interrupted, follow, targets, emptyText, onStartProposal,
}: AgentConversationProps) {
  const styles = useAgentConversationStyles()
  const { ref, onScroll, following, jumpToLatest } = follow
  const items = useMemo(
    () => agentConversationItems(messages, messageDetails, targets, activeLookups),
    [messages, messageDetails, targets, activeLookups],
  )
  const empty = items.length === 0 && !responding && !interrupted

  const renderItem = (item: AgentConversationItem): ReactNode => {
    switch (item.kind) {
      case 'operator':
        return <div key={item.key} className={styles.operatorMessage}>{item.text}</div>
      case 'reply':
        return (
          <MarkdownContent key={item.key} content={item.text} className={styles.reply} appLink={agentAppLink} />
        )
      case 'turnEnd':
        // A stopped or interrupted turn is routine; any other ended on an error.
        return (
          <Text key={item.key} as="p" size={200} className={mergeClasses(
            styles.turnEnd, item.outcome !== 'stopped' && item.outcome !== 'interrupted' && styles.turnEndFailed,
          )}>
            {item.text}
          </Text>
        )
      case 'targetSwitch':
        return <Divider key={item.key} className={styles.targetSwitch}>{item.text}</Divider>
      case 'lookups':
        return <LookupSummary key={item.key} lookups={item.lookups} />
      case 'proposal':
        return (
          <ScanProposalCard key={item.key} proposal={item.proposal} start={item.start} onStart={onStartProposal}
            disabled={responding} />
        )
    }
  }

  return (
    <div className={styles.root}>
      <div ref={ref} className={styles.log} role="log" aria-label="Agent conversation" aria-live="polite"
        onScroll={onScroll}>
        {empty && emptyText !== null && <Text as="p" size={300} className={styles.empty}>{emptyText}</Text>}
        {items.map(renderItem)}
        {interrupted && !responding && <Text as="p" size={200} className={styles.turnEnd}>{INTERRUPTED_TURN_TEXT}</Text>}
        {responding && (
          <Text role="status" size={200} className={styles.responding}>
            Responding<span className={styles.ellipsis}>…</span>
          </Text>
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

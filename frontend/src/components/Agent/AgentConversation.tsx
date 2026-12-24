import { useId, useMemo, useRef, useState, type ReactNode } from 'react'

import { Button, Divider, mergeClasses, Text } from '@fluentui/react-components'
import { ArrowDownRegular, ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { FollowLatest } from '@/hooks/useFollowLatest'
import { useProposalExpansion } from '@/hooks/useProposalExpansion'
import type {
  AgentActiveDecision, AgentCall, AgentConversationItem, AgentLookup, AgentMessageDetails, AgentProposalActions,
  AgentProposalControls, BackendMessage, TargetInstance,
} from '@/types'
import { agentAppLink } from '@/utils/agentAppLink'
import { agentConversationItems, INTERRUPTED_TURN_TEXT, proposalCompleted } from '@/utils/agentConversationItems'
import { fluentRef } from '@/utils/fluentRef'

import { useAgentConversationStyles } from './AgentConversation.styles'
import { focusAgentMessageBox } from './agentPaneIds'
import { APPROVAL_VIEWS, type ApprovalView } from './approvalViews'
import { ToggledRegion } from './ProposalCard'

function countOf(count: number, noun: string): string {
  return count === 1 ? `a ${noun}` : `${count} ${noun}s`
}

function describeLookups(lookups: readonly AgentLookup[]): string {
  const proposals = lookups.filter((lookup: AgentLookup) => APPROVAL_VIEWS[lookup.name] !== undefined)
  const lookedUp = lookups.length - proposals.length
  const parts: string[] = []
  if (lookedUp) parts.push(`Looked up ${lookedUp} ${lookedUp === 1 ? 'thing' : 'things'}`)
  for (const noun of new Set(Object.values(APPROVAL_VIEWS).map((view: ApprovalView) => view.noun))) {
    const named = proposals.filter((lookup: AgentLookup) => APPROVAL_VIEWS[lookup.name]?.noun === noun)
    const failed = named.filter((lookup: AgentLookup) => lookup.failed).length
    if (named.length > failed) parts.push(`proposed ${countOf(named.length - failed, noun)}`)
    if (failed) parts.push(`tried to propose ${countOf(failed, noun)}`)
  }
  const summary = [...parts, 'nothing sent'].join(' · ')
  return summary.charAt(0).toUpperCase() + summary.slice(1)
}

function formatArguments(lookup: AgentLookup): string {
  if (APPROVAL_VIEWS[lookup.name]?.listsArguments === false) return ''
  return Object.entries(lookup.arguments)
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
            const args = formatArguments(lookup)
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

interface ProposalGroupProps extends AgentProposalControls {
  readonly proposals: readonly AgentCall[]
  readonly targets: readonly TargetInstance[]
}

/** Open the latest turn's single proposal, or show compact rows when it offers several. */
function ProposalGroup({ proposals, targets, current, ...controls }: ProposalGroupProps) {
  const styles = useAgentConversationStyles()
  const toggleId = useId()
  const listId = useId()
  const toggle = useRef<HTMLButtonElement>(null)
  const completed = proposals.every(proposalCompleted)
  const [expanded, setExpanded] = useProposalExpansion(completed, current)
  const singleCurrent = current && proposals.length === 1
  const cards = proposals.map((proposal: AgentCall) => {
    const view = APPROVAL_VIEWS[proposal.operation]
    return view && (
      <view.Card key={proposal.id} proposal={proposal} label={view.label} targets={targets} current={singleCurrent}
        {...controls} />
    )
  })
  if (proposals.length === 1) return <>{cards}</>

  return (
    <div role="group" aria-labelledby={toggleId} className={styles.proposalGroup}>
      <Button ref={fluentRef(toggle)} id={toggleId} appearance="transparent" size="small" className={styles.lookupsToggle}
        icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
        aria-expanded={expanded} aria-controls={listId}
        onClick={() => { setExpanded(!expanded) }}>
        {proposals.length} proposals
      </Button>
      {expanded && <ToggledRegion id={listId} className={styles.proposals} toggle={toggle}>{cards}</ToggledRegion>}
    </div>
  )
}

interface AgentConversationProps {
  readonly messages: readonly BackendMessage[]
  readonly messageDetails: readonly AgentMessageDetails[]
  /** Every call the agent proposed, shown after the turn that proposed it. */
  readonly calls: readonly AgentCall[]
  /** The running turn's finished lookups, until its saved messages arrive. */
  readonly activeLookups: readonly AgentLookup[]
  readonly responding: boolean
  /** The last reply was cut off without a saved turn end, as after a crash. */
  readonly interrupted: boolean
  readonly follow: FollowLatest<HTMLDivElement>
  /** Registered targets, to name the model of a target the conversation switches to and a scan's default target. */
  readonly targets: readonly TargetInstance[]
  /** Shown while the conversation has nothing in it; null to show nothing. */
  readonly emptyText: string | null
  /** Left out for a reader who can't decide on proposals. */
  readonly proposalActions?: AgentProposalActions | undefined
  readonly activeDecision: AgentActiveDecision | null
}

/**
 * The open agent conversation. A reply's links to Co-PyRIT pages open in this tab; its other links
 * open in a new one.
 */
export default function AgentConversation({
  messages, messageDetails, calls, activeLookups, responding, interrupted, follow, targets, emptyText, proposalActions,
  activeDecision,
}: AgentConversationProps) {
  const styles = useAgentConversationStyles()
  const { ref, onScroll, following, jumpToLatest } = follow
  const items = useMemo(
    () => agentConversationItems(messages, messageDetails, calls, targets, activeLookups),
    [messages, messageDetails, calls, targets, activeLookups],
  )
  const empty = items.length === 0 && !responding && !interrupted

  const renderItem = (item: AgentConversationItem): ReactNode => {
    switch (item.kind) {
      case 'operator':
        return <div key={item.key} className={styles.operatorMessage}>{item.text}</div>
      case 'reply':
        return (
          <div key={item.key}>
            <MarkdownContent content={item.text} className={styles.reply} appLink={agentAppLink} />
            {item.findingRevision && (
              <Text as="p" size={200} className={mergeClasses(
                styles.turnEnd, item.findingRevision === 'failed' && styles.turnEndFailed,
              )}>
                {item.findingRevision === 'revised' ? 'Draft revised. Review the replacement below.'
                  : item.findingRevision === 'failed' ? 'Revision failed. No finding draft changed.'
                  : 'Reply only. No finding draft changed.'}
              </Text>
            )}
          </div>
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
      case 'proposals':
        return (
          <ProposalGroup key={item.key} proposals={item.proposals} targets={targets}
            current={item === items[items.length - 1]} actions={proposalActions}
            activeDecision={activeDecision} responding={responding} />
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
            focusAgentMessageBox()
          }}>
          Jump to latest
        </Button>
      )}
    </div>
  )
}

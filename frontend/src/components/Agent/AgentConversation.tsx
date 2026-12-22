import { useId, useMemo, useRef, useState, type ReactNode } from 'react'

import { Button, Divider, mergeClasses, Text } from '@fluentui/react-components'
import { ArrowDownRegular, ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { FollowLatest } from '@/hooks/useFollowLatest'
import { useProposalExpansion } from '@/hooks/useProposalExpansion'
import type {
  AgentActiveDecision, AgentConversationItem, AgentLookup, AgentMessageDetails, AgentProposalActions,
  AgentProposal, AgentProposalControls, BackendMessage, TargetInstance,
} from '@/types'
import { agentAppLink } from '@/utils/agentAppLink'
import { agentConversationItems, INTERRUPTED_TURN_TEXT, proposalCompleted } from '@/utils/agentConversationItems'
import { ownValue } from '@/utils/findingFields'
import { fluentRef } from '@/utils/fluentRef'

import { useAgentConversationStyles } from './AgentConversation.styles'
import { focusAgentMessageBox } from './agentPaneIds'
import FindingProposalCard from './FindingProposalCard'
import { ToggledRegion } from './ProposalCard'
import ScanProposalCard from './ScanProposalCard'

const FINDING_PROPOSAL_TOOL = 'propose_finding'
const FINDING_REVISION_TOOL = 'revise_finding_proposal'
// What each of the agent's proposal tools proposes, as one and as several.
const PROPOSAL_TOOLS: Readonly<Record<string, readonly [string, string]>> = {
  start_scenario_run: ['a scan', 'scans'],
  [FINDING_PROPOSAL_TOOL]: ['a finding record', 'finding records'],
  [FINDING_REVISION_TOOL]: ['a draft revision', 'draft revisions'],
}

function counted(count: number, [one, several]: readonly [string, string]): string {
  return count === 1 ? one : `${count} ${several}`
}

/** The agent's proposal tools only propose, so its tool calls never send anything to a target. */
function describeLookups(lookups: readonly AgentLookup[]): string {
  const lookedUp = lookups.filter((lookup: AgentLookup) => ownValue(PROPOSAL_TOOLS, lookup.name) === undefined).length
  const parts = lookedUp > 0 ? [`Looked up ${lookedUp} ${lookedUp === 1 ? 'thing' : 'things'}`] : []
  for (const [tool, names] of Object.entries(PROPOSAL_TOOLS)) {
    const calls = lookups.filter((lookup: AgentLookup) => lookup.name === tool)
    const failed = calls.filter((lookup: AgentLookup) => lookup.failed).length
    const proposed = calls.length - failed
    if (proposed > 0) parts.push(`proposed ${counted(proposed, names)}`)
    if (failed > 0) parts.push(`tried to propose ${counted(failed, names)}`)
  }
  parts.push('nothing sent')
  const summary = parts.join(' · ')
  return summary.charAt(0).toUpperCase() + summary.slice(1)
}

/** A call's arguments in one line; a proposed finding's values show on its proposal, so they aren't repeated. */
function formatArguments(lookup: AgentLookup): string {
  if (lookup.name === FINDING_PROPOSAL_TOOL || lookup.name === FINDING_REVISION_TOOL) return ''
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
  readonly proposals: readonly AgentProposal[]
}

/** Open the latest turn's single proposal, or show compact rows when it offers several. */
function ProposalGroup({ proposals, current, ...controls }: ProposalGroupProps) {
  const styles = useAgentConversationStyles()
  const toggleId = useId()
  const listId = useId()
  const toggle = useRef<HTMLButtonElement>(null)
  const completed = proposals.every(proposalCompleted)
  const [expanded, setExpanded] = useProposalExpansion(completed, current)
  const singleCurrent = current && proposals.length === 1
  const cards = proposals.map((proposal: AgentProposal) => 'kind' in proposal
    ? <FindingProposalCard key={`finding-${proposal.id}`} proposal={proposal} current={singleCurrent} {...controls} />
    : <ScanProposalCard key={`scan-${proposal.id}`} proposal={proposal} current={singleCurrent} {...controls} />)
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
  /** The running turn's finished lookups, until its saved messages arrive. */
  readonly activeLookups: readonly AgentLookup[]
  readonly responding: boolean
  /** The last reply was cut off without a saved turn end, as after a crash. */
  readonly interrupted: boolean
  readonly follow: FollowLatest<HTMLDivElement>
  /** Registered targets, to name the model of a target the conversation switches to. */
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
  messages, messageDetails, activeLookups, responding, interrupted, follow, targets, emptyText, proposalActions,
  activeDecision,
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
          <ProposalGroup key={item.key} proposals={item.proposals} current={item === items[items.length - 1]}
            actions={proposalActions}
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

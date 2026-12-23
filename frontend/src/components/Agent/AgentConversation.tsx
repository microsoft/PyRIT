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
import { SCAN_OPERATION } from '@/utils/agentScanProposal'
import { fluentRef } from '@/utils/fluentRef'

import { useAgentConversationStyles } from './AgentConversation.styles'
import { focusAgentMessageBox } from './agentPaneIds'
import FindingProposalCard from './FindingProposalCard'
import { ToggledRegion } from './ProposalCard'
import ScanProposalCard from './ScanProposalCard'
import WriteProposalCard from './WriteProposalCard'

const FINDING_OPERATIONS = new Set(['create_operation_finding', 'update_operation_finding', 'attach_finding_evidence'])

function describeLookups(lookups: readonly AgentLookup[]): string {
  const scans = lookups.filter((lookup: AgentLookup) => lookup.name === SCAN_OPERATION)
  const failedScans = scans.filter((lookup: AgentLookup) => lookup.failed).length
  const proposedScans = scans.length - failedScans
  const findings = lookups.filter((lookup: AgentLookup) => FINDING_OPERATIONS.has(lookup.name))
  const failedFindings = findings.filter((lookup: AgentLookup) => lookup.failed).length
  const drafted = findings.length - failedFindings
  const changes = lookups.filter((lookup: AgentLookup) => (
    lookup.proposed_write && lookup.name !== SCAN_OPERATION && !FINDING_OPERATIONS.has(lookup.name)
  )).length
  const lookedUp = lookups.length - scans.length - findings.length - changes
  const parts: string[] = []
  if (lookedUp) parts.push(`Looked up ${lookedUp} ${lookedUp === 1 ? 'thing' : 'things'}`)
  if (proposedScans) parts.push(`proposed ${proposedScans === 1 ? 'a scan' : `${proposedScans} scans`}`)
  if (failedScans) parts.push(`tried to propose ${failedScans === 1 ? 'a scan' : `${failedScans} scans`}`)
  if (drafted) parts.push(`proposed ${drafted === 1 ? 'a finding record' : `${drafted} finding records`}`)
  if (failedFindings) parts.push(`tried to propose ${failedFindings === 1 ? 'a finding record' : `${failedFindings} finding records`}`)
  if (changes) parts.push(`proposed ${changes === 1 ? 'a change' : `${changes} changes`}`)
  const summary = [...parts, 'nothing sent'].join(' · ')
  return summary.charAt(0).toUpperCase() + summary.slice(1)
}

function formatArguments(lookup: AgentLookup): string {
  if (FINDING_OPERATIONS.has(lookup.name)) return ''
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
  const cards = proposals.map((proposal: AgentCall) => {
    if (proposal.operation === SCAN_OPERATION) {
      return <ScanProposalCard key={proposal.id} proposal={proposal} current={singleCurrent} {...controls} />
    }
    const { finding } = proposal.review
    if (finding) {
      return (
        <FindingProposalCard key={proposal.id} proposal={proposal} finding={finding} current={singleCurrent}
          {...controls} />
      )
    }
    return <WriteProposalCard key={proposal.id} proposal={proposal} current={singleCurrent} {...controls} />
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

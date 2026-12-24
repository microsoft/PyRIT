import { useId, useState, type ReactNode } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'
import { Link } from 'react-router'

import { useProposalExpansion } from '@/hooks/useProposalExpansion'
import type { AgentCall, AgentProposalControls, TargetInstance } from '@/types'
import { proposalCompleted, proposalPending } from '@/utils/agentConversationItems'
import { describeScanReview, scanHeadline, scanRequest } from '@/utils/agentScanProposal'
import { scenarioRunRoutePath } from '@/utils/routeParams'

import ProposalCard from './ProposalCard'
import { useProposalCardStyles } from './ProposalCard.styles'

const SCAN_HISTORY_PATH = '/scanner/history'
const KIND = 'Proposed scan'

interface ScanProposalCardProps extends AgentProposalControls {
  readonly proposal: AgentCall
  /** Registered targets, to name the default target a scan without one runs on. */
  readonly targets?: readonly TargetInstance[]
}

/**
 * A scan the agent proposed: what it runs, Start, Dismiss, and Ask for changes, and how its start went, as the
 * backend reads it. It collapses once started, dismissed, or replaced.
 */
export default function ScanProposalCard({
  proposal, targets, current, actions, activeDecision, responding,
}: ScanProposalCardProps) {
  const styles = useProposalCardStyles()
  const configurationId = useId()
  // Without an estimate the card has no resolved values to show, so it opens on the request as written.
  const [showConfiguration, setShowConfiguration] = useState(!proposal.review.estimate)
  const request = scanRequest(proposal)
  const scanId = proposal.result?.scenario_result_id
  const starting = proposal.status === 'executing'
  const [expanded, setExpanded] = useProposalExpansion(proposalCompleted(proposal), current)
  // The pressed Start keeps its place, and focus, until the scan's start is confirmed.
  const open = actions !== undefined && (proposalPending(proposal) || (starting && activeDecision?.proposalId === proposal.id))
  const headline = scanHeadline(request)

  let status: ReactNode
  if (proposal.status === 'succeeded') {
    status = scanId === undefined ? 'Started' : (
      <>Started · <Link to={scenarioRunRoutePath(scanId)}>View scan</Link></>
    )
  } else if (starting) {
    status = 'Confirming start…'
  } else if (proposal.status === 'dismissed') {
    status = 'Dismissed'
  } else if (proposal.status === 'superseded') {
    status = 'Replaced by a newer proposal'
  }

  let receipt: ReactNode = null
  if (proposal.status === 'unknown') {
    receipt = (
      <Text as="p" size={200} className={styles.note}>
        The scan may have started, but its ID wasn&apos;t recorded. Check <Link to={SCAN_HISTORY_PATH}>Scan history</Link>.
      </Text>
    )
  } else if (proposal.status === 'failed') {
    receipt = (
      <Text as="p" size={200} className={styles.error}>
        {proposal.detail ? `The scan was refused: ${proposal.detail}` : 'The scan was refused.'}
      </Text>
    )
  } else if (!actions && status === undefined) {
    receipt = <Text as="p" size={200} className={styles.note}>Not started</Text>
  }

  return (
    <ProposalCard proposal={proposal} kind={KIND} headline={headline} status={status} expanded={expanded}
      onExpandedChange={setExpanded} activeDecision={activeDecision} receipt={receipt}
      uncertainNote={(
        <Text as="p" size={200} className={styles.note}>
          <Link to={SCAN_HISTORY_PATH}>Scan history</Link> shows whether it started.
        </Text>
      )}
      decisions={open ? {
        actions, responding,
        approval: { action: 'start', label: 'Start', busyLabel: 'Starting…', approve: () => actions.start(proposal.id) },
      } : undefined}>
      <dl className={styles.details}>
        {describeScanReview(request, proposal.review, targets).map(([label, value]: readonly [string, string]) => (
          <div key={label} className={styles.row}>
            <dt className={styles.label}>{label}</dt>
            <dd className={styles.value}>{value}</dd>
          </div>
        ))}
      </dl>
      {/* The rows above show what the estimate resolved, so the request Start runs is one press away, as saved. */}
      <Button appearance="transparent" size="small" className={styles.disclosure}
        icon={showConfiguration ? <ChevronDownRegular /> : <ChevronRightRegular />}
        aria-expanded={showConfiguration} aria-controls={configurationId}
        onClick={() => { setShowConfiguration((shown: boolean) => !shown) }}>
        Full configuration
      </Button>
      {showConfiguration && (
        <pre id={configurationId} className={styles.configuration}>{JSON.stringify(request, null, 2)}</pre>
      )}
    </ProposalCard>
  )
}

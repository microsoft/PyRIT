import { useId, useState, type ReactNode } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'
import { Link } from 'react-router'

import { useProposalExpansion } from '@/hooks/useProposalExpansion'
import type { AgentProposalActionFailure, AgentProposalControls, AgentScanProposal } from '@/types'
import { proposalCompleted, proposalPending } from '@/utils/agentConversationItems'
import { describeScanEstimate, describeScanRequest, scanHeadline } from '@/utils/agentScanProposal'
import { scenarioRunRoutePath } from '@/utils/routeParams'

import ProposalCard from './ProposalCard'
import { useProposalCardStyles } from './ProposalCard.styles'

const SCAN_HISTORY_PATH = '/scanner/history'
const KIND = 'Proposed scan'

interface ScanProposalCardProps extends AgentProposalControls {
  readonly proposal: AgentScanProposal
}

/**
 * A scan the agent proposed: what it runs, Start, Dismiss, and Ask for changes, and how its start went, as the
 * backend reads it. It collapses once started, dismissed, or replaced.
 */
export default function ScanProposalCard({ proposal, current, actions, activeDecision, responding }: ScanProposalCardProps) {
  const styles = useProposalCardStyles()
  const configurationId = useId()
  const [failure, setFailure] = useState<AgentProposalActionFailure | null>(null)
  const [showConfiguration, setShowConfiguration] = useState(false)
  const { start, estimate } = proposal
  const started = start?.status === 'started'
  const dismissed = proposal.decision?.status === 'dismissed'
  const superseded = proposal.superseded_by != null
  const [expanded, setExpanded] = useProposalExpansion(proposalCompleted(proposal), current)
  const open = actions !== undefined && proposalPending(proposal)
  // The pressed button keeps focus until the read after its decision.
  const deciding = activeDecision?.proposalId === proposal.id ? activeDecision.action : null
  const busy = failure === null ? deciding : null
  const decisionsOff = responding || activeDecision !== null
  const headline = scanHeadline(proposal.request)

  const decide = async (decision: (proposalId: string) => Promise<AgentProposalActionFailure | null>): Promise<void> => {
    setFailure(null)
    setFailure(await decision(proposal.id))
  }

  let status: ReactNode
  if (started) {
    status = start.scenario_result_id === null ? 'Started' : (
      <>Started · <Link to={scenarioRunRoutePath(start.scenario_result_id)}>View scan</Link></>
    )
  } else if (dismissed) {
    status = 'Dismissed'
  } else if (superseded) {
    status = 'Replaced by a newer proposal'
  }

  // A failed decision's own detail gives the cause, so it replaces the saved state.
  let state: ReactNode = null
  if (failure !== null) {
    state = (
      <>
        <Text as="p" size={200} role="alert" className={styles.error}>{failure.detail}</Text>
        {failure.uncertain && (
          <Text as="p" size={200} className={styles.note}>
            <Link to={SCAN_HISTORY_PATH}>Scan history</Link> shows whether it started.
          </Text>
        )}
      </>
    )
  } else if (start?.status === 'starting') {
    state = (
      <Text as="p" size={200} className={styles.note}>
        The scan may have started, but its ID wasn&apos;t recorded. Check <Link to={SCAN_HISTORY_PATH}>Scan history</Link>.
      </Text>
    )
  } else if (start?.status === 'refused' && busy === null) {
    state = (
      <Text as="p" size={200} className={styles.error}>
        {start.detail ? `The scan was refused: ${start.detail}` : 'The scan was refused.'}
      </Text>
    )
  } else if (!actions && status === undefined) {
    state = <Text as="p" size={200} className={styles.note}>Not started</Text>
  }

  return (
    <ProposalCard kind={KIND} headline={headline} status={status} expanded={expanded} onExpandedChange={setExpanded}
      buttons={open ? (
        <>
          <Button appearance="primary" size="small" className={styles.button} disabled={decisionsOff}
            disabledFocusable={deciding === 'start'} onClick={() => { void decide(actions.start) }}>
            {busy === 'start' ? 'Starting…' : 'Start'}
          </Button>
          <Button size="small" className={styles.button} disabled={decisionsOff}
            disabledFocusable={deciding === 'dismiss'} onClick={() => { void decide(actions.dismiss) }}>
            {busy === 'dismiss' ? 'Dismissing…' : 'Dismiss'}
          </Button>
          <Button size="small" className={styles.button}
            onClick={() => { actions.askForChanges(proposal.id, `${KIND}: ${headline}`) }}>
            Ask for changes
          </Button>
        </>
      ) : undefined}>
      {state}
      <dl className={styles.details}>
        {describeScanRequest(proposal.request).map(([label, value]: readonly [string, string]) => (
          <div key={label} className={styles.row}>
            <dt className={styles.label}>{label}</dt>
            <dd className={styles.value}>{value}</dd>
          </div>
        ))}
        {estimate && (
          <div className={styles.row}>
            <dt className={styles.label}>Estimate</dt>
            <dd className={styles.value}>{describeScanEstimate(estimate)}</dd>
          </div>
        )}
      </dl>
      {/* The rows above elide some nested values, so the request Start runs is one press away, as saved. */}
      <Button appearance="transparent" size="small" className={styles.disclosure}
        icon={showConfiguration ? <ChevronDownRegular /> : <ChevronRightRegular />}
        aria-expanded={showConfiguration} aria-controls={configurationId}
        onClick={() => { setShowConfiguration((shown: boolean) => !shown) }}>
        Full configuration
      </Button>
      {showConfiguration && (
        <pre id={configurationId} className={styles.configuration}>{JSON.stringify(proposal.request, null, 2)}</pre>
      )}
    </ProposalCard>
  )
}

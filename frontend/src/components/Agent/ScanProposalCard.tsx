import { useId, useState, type ReactNode } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { Link } from 'react-router'

import type { AgentProposalStartFailure, AgentScanProposal, StartAgentProposal } from '@/types'
import { describeScanRequest } from '@/utils/agentScanProposal'
import { scenarioRunRoutePath } from '@/utils/routeParams'

import { useScanProposalCardStyles } from './ScanProposalCard.styles'

const SCAN_HISTORY_PATH = '/scanner/history'

interface ScanProposalCardProps {
  readonly proposal: AgentScanProposal
  /** Left out for a reader who can't start the proposal. */
  readonly onStart?: StartAgentProposal | undefined
  /** Start waits while a reply runs. */
  readonly disabled: boolean
}

/** A scan the agent proposed: what it runs, Start, and how its start went, as the backend reads it. */
export default function ScanProposalCard({ proposal, onStart, disabled }: ScanProposalCardProps) {
  const styles = useScanProposalCardStyles()
  const titleId = useId()
  const [starting, setStarting] = useState(false)
  const [failure, setFailure] = useState<AgentProposalStartFailure | null>(null)
  const { start } = proposal
  const startedScan = start?.status === 'started' ? start.scenario_result_id : null
  // A start left unfinished may have started a scan, so Start isn't offered again.
  const canStart = onStart !== undefined && startedScan === null && start?.status !== 'starting' && !failure?.final

  const startScan = async (): Promise<void> => {
    if (!onStart) return
    setStarting(true)
    setFailure(null)
    const result = await onStart(proposal.id)
    // A started scan stays Starting… until the read that records it shows it started.
    if (result === null) return
    setStarting(false)
    setFailure(result)
  }

  // One line says how the start went; a failed Start's own detail gives the cause, so it replaces the saved state.
  let state: ReactNode = null
  if (startedScan !== null) {
    state = (
      <Text size={200} className={styles.started}>
        Started · <Link to={scenarioRunRoutePath(startedScan)}>View scan</Link>
      </Text>
    )
  } else if (failure !== null) {
    state = <Text as="p" size={200} role="alert" className={styles.error}>{failure.detail}</Text>
  } else if (start?.status === 'starting') {
    state = (
      <Text size={200} className={styles.started}>
        The scan may have started, but its ID wasn't recorded. Check <Link to={SCAN_HISTORY_PATH}>Scan history</Link>.
      </Text>
    )
  } else if (start?.status === 'refused' && !starting) {
    state = (
      <Text as="p" size={200} className={styles.error}>
        {start.detail ? `The scan was refused: ${start.detail}` : 'The scan was refused.'}
      </Text>
    )
  } else if (!onStart) {
    state = <Text size={200} className={styles.started}>Not started</Text>
  }

  return (
    <section className={styles.card} aria-labelledby={titleId}>
      <h3 id={titleId} className={styles.title}>Proposed scan</h3>
      <dl className={styles.details}>
        {describeScanRequest(proposal.request).map(([label, value]: readonly [string, string]) => (
          <div key={label} className={styles.row}>
            <dt className={styles.label}>{label}</dt>
            <dd className={styles.value}>{value}</dd>
          </div>
        ))}
      </dl>
      {canStart && (
        <Button appearance="primary" size="small" className={styles.start} disabled={disabled || starting}
          onClick={() => { void startScan() }}>
          {starting ? 'Starting…' : 'Start'}
        </Button>
      )}
      {state}
    </section>
  )
}

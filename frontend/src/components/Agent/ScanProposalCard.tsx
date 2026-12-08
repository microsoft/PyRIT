import { useId, useState, type ReactNode } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { Link } from 'react-router'

import type { AgentProposalStart, AgentProposalStartFailure, AgentScanProposal } from '@/types'
import { describeScanRequest } from '@/utils/agentScanProposal'
import { scenarioRunRoutePath } from '@/utils/routeParams'

import { useScanProposalCardStyles } from './ScanProposalCard.styles'

const SCAN_HISTORY_PATH = '/scanner/history'

interface ScanProposalCardProps {
  readonly proposal: AgentScanProposal
  /** The proposal's latest start record, or null before any Start. */
  readonly start: AgentProposalStart | null
  /**
   * Starts the proposal, resolving to why the start failed or null; left out for a reader who can't start it,
   * who sees only the proposal's scenario.
   */
  readonly onStart?: ((proposalId: string) => Promise<AgentProposalStartFailure | null>) | undefined
  /** Start waits while a reply runs. */
  readonly disabled: boolean
}

/** A scan the agent proposed: what it runs, and Start, or how its start went. */
export default function ScanProposalCard({ proposal, start, onStart, disabled }: ScanProposalCardProps) {
  const styles = useScanProposalCardStyles()
  const titleId = useId()
  const [starting, setStarting] = useState(false)
  const [failure, setFailure] = useState<AgentProposalStartFailure | null>(null)
  const rows = onStart ? describeScanRequest(proposal.request) : describeScanRequest(proposal.request).slice(0, 1)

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

  let state: ReactNode
  if (start?.status === 'started' && start.scenario_result_id !== null) {
    state = <>Started · <Link to={scenarioRunRoutePath(start.scenario_result_id)}>View scan</Link></>
  } else if (start?.status === 'starting' || failure?.final) {
    state = <>The scan may have started, but its ID wasn't recorded. Check <Link to={SCAN_HISTORY_PATH}>Scan history</Link>.</>
  } else if (!onStart) {
    state = 'Not started'
  }

  return (
    <section className={styles.card} aria-labelledby={titleId}>
      <h3 id={titleId} className={styles.title}>Proposed scan</h3>
      <dl className={styles.details}>
        {rows.map(([label, value]: readonly [string, string]) => (
          <div key={label} className={styles.row}>
            <dt className={styles.label}>{label}</dt>
            <dd className={styles.value}>{value}</dd>
          </div>
        ))}
      </dl>
      {state !== undefined ? <Text size={200} className={styles.started}>{state}</Text> : (
        <Button appearance="primary" size="small" className={styles.start} disabled={disabled || starting}
          onClick={() => { void startScan() }}>
          {starting ? 'Starting…' : 'Start'}
        </Button>
      )}
      {failure !== null && start?.status !== 'started' && (
        <Text as="p" size={200} role="alert" className={styles.error}>{failure.detail}</Text>
      )}
    </section>
  )
}

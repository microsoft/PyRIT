import type { ComponentType } from 'react'

import type { AgentApprovalCardProps, AgentProposalAction } from '@/types'

import FindingProposalCard from './FindingProposalCard'
import ScanProposalCard from './ScanProposalCard'

/** How the pane shows a registered write the agent proposed. */
export interface ApprovalView {
  readonly Card: ComponentType<AgentApprovalCardProps>
  /** The owner's decision that approves the proposal. */
  readonly action: Exclude<AgentProposalAction, 'dismiss'>
  readonly label: string
  /** What a turn's tool summary calls one proposal. */
  readonly noun: string
  /** Whether a turn's tool summary lists the proposal's arguments, or leaves them to the card. */
  readonly listsArguments: boolean
}

const FINDING = { Card: FindingProposalCard, action: 'save', noun: 'finding record', listsArguments: false } as const

/** Each write the agent can propose, by operation, as the backend registers them. */
export const APPROVAL_VIEWS: Readonly<Record<string, ApprovalView>> = {
  start_scenario_run: { Card: ScanProposalCard, action: 'start', label: 'Start', noun: 'scan', listsArguments: true },
  create_operation_finding: { ...FINDING, label: 'Save finding' },
  update_operation_finding: { ...FINDING, label: 'Save changes' },
  attach_finding_evidence: { ...FINDING, label: 'Attach evidence' },
}

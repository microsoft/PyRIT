import { Text } from '@fluentui/react-components'

import { useProposalExpansion } from '@/hooks/useProposalExpansion'
import type { AgentCall, AgentProposalControls } from '@/types'
import { proposalCompleted, proposalPending } from '@/utils/agentConversationItems'

import ProposalCard from './ProposalCard'
import { useProposalCardStyles } from './ProposalCard.styles'

const KIND = 'Proposed action'

interface WriteProposalCardProps extends AgentProposalControls {
  readonly proposal: AgentCall
}

/**
 * A registered write the agent proposed, with no review of its own: its operation and saved arguments, read-only.
 * Execute runs exactly those arguments once the owner approves; nothing else can change them.
 */
export default function WriteProposalCard({ proposal, current, actions, activeDecision, responding }: WriteProposalCardProps) {
  const styles = useProposalCardStyles()
  const completed = proposalCompleted(proposal)
  const [expanded, setExpanded] = useProposalExpansion(completed, current)
  const executing = proposal.status === 'executing'
  const open = actions !== undefined
    && (proposalPending(proposal) || (executing && activeDecision?.proposalId === proposal.id))

  let status: string | undefined
  if (proposal.status === 'succeeded') status = 'Executed'
  else if (proposal.status === 'dismissed') status = 'Dismissed'
  else if (proposal.status === 'superseded') status = 'Replaced by a newer proposal'
  else if (executing) status = 'Confirming action…'
  else if (proposal.status === 'unknown') status = 'May have executed'
  else if (proposal.status === 'failed') status = 'Refused'

  let receipt: string | null = null
  if (proposal.status === 'unknown') {
    receipt = 'The outcome is unknown. Check the destination before asking again.'
  } else if (proposal.status === 'failed') {
    receipt = proposal.detail ? `The action was refused: ${proposal.detail}` : 'The action was refused.'
  } else if (!actions && !completed && !executing) {
    receipt = 'Not executed'
  }

  return (
    <ProposalCard proposal={proposal} kind={KIND} headline={proposal.operation} status={status} expanded={expanded}
      onExpandedChange={setExpanded} activeDecision={activeDecision}
      receipt={receipt !== null && <Text as="p" size={200} className={styles.note}>{receipt}</Text>}
      decisions={open ? {
        actions, responding,
        approval: {
          action: 'execute', label: 'Execute', busyLabel: 'Executing…', approve: () => actions.execute(proposal.id),
        },
      } : undefined}>
      <Text as="h4" className={styles.sectionTitle}>Arguments</Text>
      <pre className={styles.configuration}>{JSON.stringify(proposal.arguments, null, 2)}</pre>
    </ProposalCard>
  )
}

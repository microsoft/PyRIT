import { useCallback, useId, useRef, useState, type ReactNode, type RefObject } from 'react'

import { Button, Text } from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import type {
  AgentActiveDecision, AgentCall, AgentProposalAction, AgentProposalActionFailure, AgentProposalActions,
} from '@/types'
import { proposalCompleted } from '@/utils/agentConversationItems'
import { fluentRef } from '@/utils/fluentRef'

import { useProposalCardStyles } from './ProposalCard.styles'

interface ToggledRegionProps {
  readonly id?: string
  readonly className: string
  /** The button that shows the region. */
  readonly toggle: RefObject<HTMLElement | null>
  readonly children: ReactNode
}

/**
 * A region its toggle shows. A decision can remove it, or the button pressed for it, while it holds focus, so focus
 * then moves to the toggle, or to an enclosing region's when this toggle leaves too. Focus moved elsewhere stays.
 */
export function ToggledRegion({ id, className, toggle, children }: ToggledRegionProps) {
  const returnFocus = useCallback((region: HTMLDivElement) => () => {
    if (!region.contains(document.activeElement)) return
    // The cleanup runs before the region leaves the page, so focus moves once it has gone.
    queueMicrotask(() => {
      if (document.activeElement === document.body) toggle.current?.focus()
    })
  }, [toggle])
  return <div id={id} className={className} ref={returnFocus}>{children}</div>
}

interface ProposalApproval {
  readonly action: Exclude<AgentProposalAction, 'dismiss'>
  readonly label: string
  readonly busyLabel: string
  /**
   * What holds approval apart from another decision: a review the owner hasn't finished, or a proposal refused as
   * stale, which the button keeps focus for, since only a revision clears it.
   */
  readonly held?: 'review' | 'stale' | undefined
  readonly approve: () => Promise<AgentProposalActionFailure | null>
}

interface ProposalDecisions {
  readonly actions: AgentProposalActions
  readonly responding: boolean
  readonly approval: ProposalApproval
}

interface ProposalCardProps {
  readonly proposal: AgentCall
  /** What the proposal does, such as "New finding". */
  readonly kind: string
  readonly headline: string
  /** Shown beside the headline, collapsed or not. */
  readonly meta?: ReactNode
  /** How the proposal ended, or what it waits on, beside the headline. */
  readonly status?: ReactNode
  readonly expanded: boolean
  readonly onExpandedChange: (expanded: boolean) => void
  readonly activeDecision: AgentActiveDecision | null
  /** The owner's decisions, above the details, while the proposal is pending; left out for other readers. */
  readonly decisions?: ProposalDecisions | undefined
  /** The proposal's recorded outcome, or what it waits on; a newer failure, or a retry in flight, replaces it. */
  readonly receipt?: ReactNode
  /** Where to check after a failure that the backend may have acted on anyway. */
  readonly uncertainNote?: ReactNode
  /** The details, rendered only while expanded. */
  readonly children: ReactNode
}

/**
 * One proposal as a compact row that expands, from its own button only, to its details and the owner's decisions:
 * approve, Dismiss, and Ask for changes. A failed decision shows until the proposal's records reach a newer result,
 * or, when the backend may have acted, until the read after it finishes with one.
 */
export default function ProposalCard({
  proposal, kind, headline, meta, status, expanded, onExpandedChange, activeDecision, decisions, receipt, uncertainNote,
  children,
}: ProposalCardProps) {
  const styles = useProposalCardStyles()
  const headlineId = useId()
  const bodyId = useId()
  const toggle = useRef<HTMLButtonElement>(null)
  const [failed, setFailed] = useState<AgentProposalActionFailure | null>(null)
  // The pressed button keeps focus until the read after its decision.
  const deciding = activeDecision?.proposalId === proposal.id ? activeDecision.action : null
  const failure = proposalCompleted(proposal) || proposal.status === 'unknown'
    || (failed?.uncertain && deciding === null && proposal.status === 'failed')
    ? null : failed
  const busy = failure === null ? deciding : null

  const decide = async (decision: () => Promise<AgentProposalActionFailure | null>): Promise<void> => {
    setFailed(null)
    setFailed(await decision())
  }

  let buttons: ReactNode = null
  if (decisions !== undefined) {
    const { actions, responding, approval } = decisions
    const decisionsOff = responding || activeDecision !== null
    const approvalOff = decisionsOff || approval.held !== undefined
    buttons = (
      <>
        <Button appearance="primary" size="small" className={styles.button} disabled={approvalOff}
          disabledFocusable={deciding === approval.action || approval.held === 'stale'}
          onClick={() => { if (!approvalOff) void decide(approval.approve) }}>
          {busy === approval.action ? approval.busyLabel : approval.label}
        </Button>
        <Button size="small" className={styles.button} disabled={decisionsOff}
          disabledFocusable={deciding === 'dismiss'} onClick={() => { void decide(() => actions.dismiss(proposal.id)) }}>
          {busy === 'dismiss' ? 'Dismissing…' : 'Dismiss'}
        </Button>
        <Button size="small" className={styles.button} disabled={deciding !== null}
          onClick={() => { actions.askForChanges(proposal.id, `${kind}: ${headline}`) }}>
          Ask for changes
        </Button>
      </>
    )
  }

  let outcome: ReactNode = receipt
  if (failure !== null) {
    outcome = (
      <>
        <Text as="p" size={200} role="alert" className={styles.error}>{failure.detail}</Text>
        {failure.uncertain && uncertainNote}
      </>
    )
  } else if (buttons !== null && busy !== null) {
    outcome = null
  }

  return (
    <div role="group" aria-labelledby={headlineId} className={styles.card}>
      <div className={styles.summary}>
        <Button ref={fluentRef(toggle)} appearance="transparent" size="small" className={styles.toggle}
          icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
          aria-expanded={expanded} aria-controls={bodyId}
          onClick={() => { onExpandedChange(!expanded) }}>
          <span id={headlineId} className={styles.headline}>
            <span className={styles.kind}>{kind}:</span> {headline}
          </span>
        </Button>
        {meta !== undefined && <span className={styles.meta}>{meta}</span>}
        {status !== undefined && <span className={styles.status}>{status}</span>}
      </div>
      {expanded && (
        <ToggledRegion id={bodyId} className={styles.body} toggle={toggle}>
          {buttons !== null && <ToggledRegion className={styles.actions} toggle={toggle}>{buttons}</ToggledRegion>}
          {outcome}
          {children}
        </ToggledRegion>
      )}
    </div>
  )
}

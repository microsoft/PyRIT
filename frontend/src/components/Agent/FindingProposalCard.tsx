import { useState, type ReactNode } from 'react'

import {
  Badge, Button, Field, Input, MessageBar, MessageBarActions, MessageBarBody, MessageBarTitle, Spinner, Switch, Text,
} from '@fluentui/react-components'
import { Link } from 'react-router'

import { FindingFieldList } from '@/components/Operations/FindingFieldInput'
import FindingSeverityBadge from '@/components/Operations/FindingSeverityBadge'
import { useAgentPane } from '@/hooks/useAgentPane'
import { useFindingFields } from '@/hooks/useFindingFields'
import { useProposalExpansion } from '@/hooks/useProposalExpansion'
import type {
  AgentApprovalCardProps, AgentFindingReview, AgentFindingValues, AgentProposalActionFailure, AgentProposalActions,
} from '@/types'
import { proposalCompleted, proposalPending } from '@/utils/agentConversationItems'
import {
  findingChanges, findingValueLines, removedFields, reviewValues, withoutFields, type FindingValueChange,
  type FindingValueLine,
} from '@/utils/agentFindingProposal'
import { filledFindingValues, ownValue, sameFindingValues, withFieldChanges } from '@/utils/findingFields'
import { attackRoutePath } from '@/utils/routeParams'

import ProposalCard from './ProposalCard'
import { useProposalCardStyles } from './ProposalCard.styles'

type ProposalKind = AgentFindingReview['kind']

const KINDS: Readonly<Record<ProposalKind, string>> = {
  create: 'New finding', update: 'Edit finding', attach: 'Attach evidence',
}
const NOT_SET = 'Not set'
const DEMONSTRATED_HINT = 'Turn on only if you demonstrated this finding.'
const CHECK_OPERATION = 'Check the finding in its Operation.'
const NO_BLANK_OTHER: Readonly<Record<string, boolean>> = {}

interface ValueListProps {
  readonly title: string
  readonly lines: ReadonlyArray<FindingValueLine | FindingValueChange>
}

function ValueList({ title, lines }: ValueListProps) {
  const styles = useProposalCardStyles()
  return (
    <>
      <Text as="h4" className={styles.sectionTitle}>{title}</Text>
      <dl className={styles.details}>
        {lines.map((line: FindingValueLine | FindingValueChange) => (
          <div key={line.key} className={styles.row}>
            <dt className={styles.label}>{line.label}</dt>
            {'value' in line ? <dd className={styles.value}>{line.value}</dd> : (
              <dd className={styles.change}>
                <span className={styles.value}>
                  <span className={styles.label}>Previous: </span>{line.previous ?? NOT_SET}
                </span>
                <span className={styles.value}>
                  <span className={styles.label}>Proposed: </span>{line.proposed ?? NOT_SET}
                </span>
              </dd>
            )}
          </div>
        ))}
      </dl>
    </>
  )
}

interface FindingReviewCardProps extends AgentApprovalCardProps {
  /** The finding record the call writes. */
  readonly finding: AgentFindingReview
}

/** A finding record the agent proposed; nothing for a call that holds no finding to review. */
export default function FindingProposalCard({ proposal, ...props }: AgentApprovalCardProps) {
  const { finding } = proposal.review
  return finding ? <FindingReviewCard proposal={proposal} finding={finding} {...props} /> : null
}

/** Edits live in the pane until a conversation read confirms a save or dismissal. */
function FindingReviewCard({
  proposal, finding, label, current, actions, activeDecision, responding,
}: FindingReviewCardProps) {
  const styles = useProposalCardStyles()
  const { findingDrafts, setFindingDraft } = useAgentPane()
  // Whether each field shows Other with blank text, which leaves its value '' just like Not set.
  const [blankOther, setBlankOther] = useState(NO_BLANK_OTHER)
  const { kind } = finding
  const saved = proposal.status === 'succeeded'
  const completed = proposalCompleted(proposal)
  const [expanded, setExpanded] = useProposalExpansion(completed, current)
  const locked = activeDecision?.proposalId === proposal.id
  const saving = proposal.status === 'executing'
  const open = actions !== undefined && (proposalPending(proposal) || (saving && locked))
  const { fields, error: fieldsError, retry } = useFindingFields(finding.operation_id, expanded || open)
  const stored = ownValue(findingDrafts, proposal.id)
  const proposed = reviewValues(finding)
  const draft = stored?.values ?? proposed
  const conflict = stored?.conflict ?? null
  const edited = stored !== undefined && !sameFindingValues(stored.values, proposed)
  const editable = open && kind !== 'attach'
  // The Other text box lives in the field inputs, so its blank text holds Save only while they show.
  if (!(expanded && editable && fields !== null) && blankOther !== NO_BLANK_OTHER) setBlankOther(NO_BLANK_OTHER)
  const reviewed = kind === 'attach' || (fields !== null && draft.title.trim() !== '' && draft.severity.trim() !== ''
    && !Object.values(blankOther).some(Boolean))
  const shown = saved ? proposal.result?.values ?? finding.values : open ? draft : finding.values
  const headline = shown.title
  const changes = kind === 'update' && finding.previous !== null
    ? findingChanges(finding.previous, finding.values, fields) : []
  const removed = fields === null ? [] : removedFields(finding, draft, fields)
  const operationPath = `/operations/${encodeURIComponent(finding.operation_id)}`

  const edit = (values: AgentFindingValues): void => { setFindingDraft(proposal.id, { values, conflict }) }

  // The conversation's next read shows a decision's outcome and forgets the edits it settled.
  const save = async (saveValues: AgentProposalActions['save']): Promise<AgentProposalActionFailure | null> => {
    const result = await saveValues(
      proposal.id, kind === 'attach' ? null : withoutFields(filledFindingValues(draft), removed),
    )
    if (!result?.conflict) return result
    // The finding changed since the proposal, so saving it again can't succeed; the agent proposes it anew.
    setFindingDraft(proposal.id, { values: draft, conflict: result.detail })
    return null
  }

  let status: string | undefined
  if (saved) status = 'Saved'
  else if (proposal.status === 'dismissed') status = 'Dismissed'
  else if (proposal.status === 'superseded') status = 'Replaced by a newer proposal'
  else if (saving) status = 'Confirming save…'
  else if (proposal.status === 'unknown') status = 'May have saved'
  else if (conflict !== null) status = 'Finding changed'
  else if (proposal.status === 'failed') status = 'Refused'
  else if (edited) status = 'Unsaved edits'

  let meta: ReactNode = null
  if (kind === 'create') {
    meta = fields !== null ? <FindingSeverityBadge fields={fields} severity={shown.severity} />
      : <Badge appearance="tint" color="subtle">{shown.severity}</Badge>
  } else if (kind === 'update') {
    meta = changes.length > 0
      ? `Changes: ${changes.map((change: FindingValueChange) => change.label).join(', ')}` : 'No changes'
  }

  let values: ReactNode = null
  if (editable) {
    values = (
      <div className={styles.editor}>
        <Field label="Title" required>
          <Input className={styles.input} value={draft.title} disabled={locked} autoComplete="off"
            onChange={(_, data) => { edit({ ...draft, title: data.value }) }} />
        </Field>
        {fields === null ? (
          fieldsError ? (
            <MessageBar intent="error" layout="multiline">
              <MessageBarBody>{fieldsError}</MessageBarBody>
              <MessageBarActions>
                <Button className={styles.button} onClick={retry}>Retry</Button>
              </MessageBarActions>
            </MessageBar>
          ) : <Spinner size="tiny" label="Loading finding fields…" />
        ) : (
          <>
            <FindingFieldList fields={fields} values={draft} disabled={locked}
              heading={{ as: 'h4', className: styles.sectionTitle }}
              onChange={(changed: Record<string, string>) => { edit(withFieldChanges(draft, changed)) }}
              onOtherBlankChange={(key: string, blank: boolean) => {
                setBlankOther((current: Readonly<Record<string, boolean>>) => ({ ...current, [key]: blank }))
              }} />
            {removed.length > 0 && (
              <Text as="p" size={200} className={styles.note}>
                No longer configured, so not saved: {removed.join(', ')}
              </Text>
            )}
          </>
        )}
        <Field hint={DEMONSTRATED_HINT}>
          <Switch label="Demonstrated" checked={draft.demonstrated} disabled={locked}
            onChange={(_, data) => { edit({ ...draft, demonstrated: data.checked }) }} />
        </Field>
      </div>
    )
  } else if (saved || kind !== 'update') {
    values = (
      <ValueList title={saved ? 'Saved values' : kind === 'attach' ? 'Finding' : 'Proposed values'}
        lines={findingValueLines(shown, fields)} />
    )
  }

  let receipt: string | null = null
  if (proposal.status === 'unknown') {
    receipt = `Saving may not have finished. ${CHECK_OPERATION}`
  } else if (proposal.status === 'failed') {
    receipt = proposal.detail ? `The last save was refused: ${proposal.detail}` : 'The last save was refused.'
  } else if (!actions && !completed) {
    receipt = 'Not saved'
  }

  return (
    <ProposalCard proposal={proposal} kind={KINDS[kind]} headline={headline} expanded={expanded}
      onExpandedChange={setExpanded}
      meta={(
        <>
          <Link to={operationPath} aria-label={`Operation: ${finding.operation_name}`}>{finding.operation_name}</Link>
          {meta !== null && <> · {meta}</>}
        </>
      )}
      status={status} activeDecision={activeDecision}
      receipt={receipt !== null && <Text as="p" size={200} className={styles.note}>{receipt}</Text>}
      uncertainNote={<Text as="p" size={200} className={styles.note}>{CHECK_OPERATION}</Text>}
      decisions={open ? {
        actions, responding,
        approval: {
          action: 'save', label, busyLabel: 'Saving…',
          held: conflict !== null ? 'stale' : reviewed ? undefined : 'review',
          approve: () => save(actions.save),
        },
      } : undefined}>
      {open && conflict !== null && (
        <MessageBar intent="warning" layout="multiline">
          <MessageBarBody>
            <MessageBarTitle>The finding changed since the agent proposed this</MessageBarTitle>
            {conflict} Your values stay here. Ask for changes to have the agent propose it again from the latest finding.
          </MessageBarBody>
        </MessageBar>
      )}
      {finding.attack_result_id !== null && (
        <dl className={styles.details}>
          <div className={styles.row}>
            <dt className={styles.label}>Evidence</dt>
            <dd className={styles.value}>
              <Link to={attackRoutePath(finding.attack_result_id)}>Attack {finding.attack_result_id}</Link>
            </dd>
          </div>
        </dl>
      )}
      {changes.length > 0 && <ValueList title="Proposed changes" lines={changes} />}
      {values}
      {stored !== undefined && !open && !saved && (
        <ValueList title="Your unsaved values" lines={findingValueLines(stored.values, fields)} />
      )}
    </ProposalCard>
  )
}

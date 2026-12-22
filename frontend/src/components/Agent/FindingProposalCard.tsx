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
import type { AgentFindingProposal, AgentFindingValues, AgentProposalActionFailure, AgentProposalControls } from '@/types'
import { proposalCompleted, proposalPending } from '@/utils/agentConversationItems'
import {
  findingChanges, findingValueLines, reviewValues, type FindingValueChange, type FindingValueLine,
} from '@/utils/agentFindingProposal'
import { filledFindingValues, ownValue, sameFindingValues, withFieldChanges } from '@/utils/findingFields'
import { attackRoutePath } from '@/utils/routeParams'

import ProposalCard from './ProposalCard'
import { useProposalCardStyles } from './ProposalCard.styles'

type ProposalKind = AgentFindingProposal['kind']

const KINDS: Readonly<Record<ProposalKind, string>> = {
  create: 'New finding', update: 'Edit finding', attach: 'Attach evidence',
}
const SAVE_LABELS: Readonly<Record<ProposalKind, string>> = {
  create: 'Save finding', update: 'Save changes', attach: 'Attach evidence',
}
const NOT_SET = 'Not set'
const DEMONSTRATED_HINT = 'Turn on only if you demonstrated this finding.'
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

interface FindingProposalCardProps extends AgentProposalControls {
  readonly proposal: AgentFindingProposal
}

/** Edits live in the pane until a conversation read confirms a save or dismissal. */
export default function FindingProposalCard({
  proposal, current, actions, activeDecision, responding,
}: FindingProposalCardProps) {
  const styles = useProposalCardStyles()
  const { findingDrafts, setFindingDraft } = useAgentPane()
  const [failure, setFailure] = useState<AgentProposalActionFailure | null>(null)
  // Whether each field shows Other with blank text, which leaves its value '' just like Not set.
  const [blankOther, setBlankOther] = useState(NO_BLANK_OTHER)
  const { kind, decision = null } = proposal
  const saved = decision?.status === 'saved'
  const completed = proposalCompleted(proposal)
  const [expanded, setExpanded] = useProposalExpansion(completed, current)
  const open = actions !== undefined && proposalPending(proposal)
  const { fields, error: fieldsError, retry } = useFindingFields(proposal.operation_id, expanded || open)
  const stored = ownValue(findingDrafts, proposal.id)
  const proposed = reviewValues(proposal)
  const draft = stored?.values ?? proposed
  const conflict = stored?.conflict ?? null
  const edited = stored !== undefined && !sameFindingValues(stored.values, proposed)
  // Keep focus on the pressed button while waiting, even if a stale edit leaves Save unavailable.
  const deciding = activeDecision?.proposalId === proposal.id ? activeDecision.action : null
  const busy = failure === null ? deciding : null
  const decisionsOff = responding || activeDecision !== null
  const editable = open && kind !== 'attach'
  // The Other text box lives in the field inputs, so its blank text holds Save only while they show.
  if (!(expanded && editable && fields !== null) && blankOther !== NO_BLANK_OTHER) setBlankOther(NO_BLANK_OTHER)
  const reviewed = kind === 'attach' || (fields !== null && draft.title.trim() !== '' && draft.severity.trim() !== ''
    && !Object.values(blankOther).some(Boolean))
  const canSave = !decisionsOff && conflict === null && reviewed
  const shown = saved ? decision.values ?? proposal.values : open ? draft : proposal.values
  const headline = shown.title
  const changes = kind === 'update' && proposal.previous !== null
    ? findingChanges(proposal.previous, proposal.values, fields) : []
  const label = `${KINDS[kind]}: ${headline}`
  const operationPath = `/operations/${encodeURIComponent(proposal.operation_id)}`

  const edit = (values: AgentFindingValues): void => { setFindingDraft(proposal.id, { values, conflict }) }

  // The conversation's next read shows a decision's outcome and forgets the edits it settled.
  const save = async (): Promise<void> => {
    if (!actions || !canSave) return
    setFailure(null)
    const result = await actions.save(proposal.id, kind === 'attach' ? null : filledFindingValues(draft))
    if (result?.conflict) {
      // The finding changed since the proposal, so saving it again can't succeed; the agent proposes it anew.
      setFindingDraft(proposal.id, { values: draft, conflict: result.detail })
    } else {
      setFailure(result)
    }
  }

  const dismiss = async (): Promise<void> => {
    if (!actions) return
    setFailure(null)
    setFailure(await actions.dismiss(proposal.id))
  }

  const askForChanges = (): void => { actions?.askForChanges(proposal.id, label) }

  let status: string | undefined
  if (saved) status = 'Saved'
  else if (decision?.status === 'dismissed') status = 'Dismissed'
  else if (proposal.superseded_by != null) status = 'Replaced by a newer proposal'
  else if (decision?.status === 'saving') status = 'May have saved'
  else if (conflict !== null) status = 'Finding changed'
  else if (decision?.status === 'refused') status = 'Refused'
  else if (edited) status = 'Unsaved edits'

  let meta: ReactNode = null
  if (kind === 'create') {
    meta = fields !== null ? <FindingSeverityBadge fields={fields} severity={shown.severity} />
      : <Badge appearance="tint" color="subtle">{shown.severity}</Badge>
  } else if (kind === 'update') {
    meta = changes.length > 0
      ? `Changes: ${changes.map((change: FindingValueChange) => change.label).join(', ')}` : 'No changes'
  }

  const saving = busy === 'save'

  let values: ReactNode = null
  if (editable) {
    values = (
      <div className={styles.editor}>
        <Field label="Title" required>
          <Input className={styles.input} value={draft.title} disabled={saving} autoComplete="off"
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
          <FindingFieldList fields={fields} values={draft} disabled={saving}
            heading={{ as: 'h4', className: styles.sectionTitle }}
            onChange={(changed: Record<string, string>) => { edit(withFieldChanges(draft, changed)) }}
            onOtherBlankChange={(key: string, blank: boolean) => {
              setBlankOther((current: Readonly<Record<string, boolean>>) => ({ ...current, [key]: blank }))
            }} />
        )}
        <Field hint={DEMONSTRATED_HINT}>
          <Switch label="Demonstrated" checked={draft.demonstrated} disabled={saving}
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

  let note: ReactNode = null
  if (decision?.status === 'saving') {
    note = 'Saving may not have finished. Check the finding in its Operation.'
  } else if (decision?.status === 'refused' && busy === null) {
    note = 'The last save was refused.'
  } else if (!actions && !completed) {
    note = 'Not saved'
  }

  return (
    <ProposalCard kind={KINDS[kind]} headline={headline} expanded={expanded} onExpandedChange={setExpanded}
      meta={(
        <>
          <Link to={operationPath} aria-label={`Operation: ${proposal.operation_name}`}>{proposal.operation_name}</Link>
          {meta !== null && <> · {meta}</>}
        </>
      )}
      status={status}
      buttons={open ? (
        <>
          <Button appearance="primary" size="small" className={styles.button} disabled={!canSave}
            disabledFocusable={deciding === 'save' || conflict !== null} onClick={() => { void save() }}>
            {saving ? 'Saving…' : SAVE_LABELS[kind]}
          </Button>
          <Button size="small" className={styles.button} disabled={decisionsOff}
            disabledFocusable={deciding === 'dismiss'} onClick={() => { void dismiss() }}>
            {busy === 'dismiss' ? 'Dismissing…' : 'Dismiss'}
          </Button>
          <Button size="small" className={styles.button} onClick={askForChanges}>Ask for changes</Button>
        </>
      ) : undefined}>
      {note !== null && <Text as="p" size={200} className={styles.note}>{note}</Text>}
      {open && conflict !== null && (
        <MessageBar intent="warning" layout="multiline">
          <MessageBarBody>
            <MessageBarTitle>The finding changed since the agent proposed this</MessageBarTitle>
            {conflict} Your values stay here. Ask for changes to have the agent propose it again from the latest finding.
          </MessageBarBody>
        </MessageBar>
      )}
      {failure !== null && <Text as="p" size={200} role="alert" className={styles.error}>{failure.detail}</Text>}
      {proposal.attack_result_id !== null && (
        <dl className={styles.details}>
          <div className={styles.row}>
            <dt className={styles.label}>Evidence</dt>
            <dd className={styles.value}>
              <Link to={attackRoutePath(proposal.attack_result_id)}>Attack {proposal.attack_result_id}</Link>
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

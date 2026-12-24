import type {
  AgentCall, AgentFindingDraft, AgentFindingReview, AgentFindingValues, FindingField, FindingFields,
} from '@/types'
import { proposalPending } from '@/utils/agentConversationItems'
import { choiceLevels, filled, findOption, levelOptions, ownValue, SEVERITY_KEY } from '@/utils/findingFields'

// Title and Demonstrated aren't fields, so their keys can't match a configured one.
const TITLE_KEY = ':title'
const DEMONSTRATED_KEY = ':demonstrated'
// Problem type the backend records on a finding save refused because the finding changed since the agent proposed it.
const STALE_FINDING_PROBLEM_TYPE = '/errors/stale-finding'

/** One labelled value of a finding. */
export interface FindingValueLine {
  readonly key: string
  readonly label: string
  readonly value: string
}

/** A value an edit changes; null on the side that leaves it out. */
export interface FindingValueChange {
  readonly key: string
  readonly label: string
  readonly previous: string | null
  readonly proposed: string | null
}

/** Show configured fields in order, followed by any remaining values under their stored keys. */
export function findingValueLines(values: AgentFindingValues, fields: FindingFields | null): FindingValueLine[] {
  const lines = [{ key: TITLE_KEY, label: 'Title', value: values.title }]
  const all = { ...values.field_values, [SEVERITY_KEY]: values.severity }
  const unused = new Set([SEVERITY_KEY, ...Object.keys(values.field_values)])
  for (const slot of fields === null ? [] : [fields.severity, ...fields.fields]) {
    for (const [depth, { key, label }] of choiceLevels(slot).entries()) {
      unused.delete(key)
      const value = filled(ownValue(all, key))
      if (value === null) continue
      const option = slot.type === 'choice' ? findOption(levelOptions(slot, all, depth), value) : undefined
      lines.push({ key, label, value: option?.label ?? value })
    }
  }
  for (const key of unused) {
    const value = filled(ownValue(all, key))
    if (value !== null) lines.push({ key, label: key === SEVERITY_KEY ? 'Severity' : key, value })
  }
  lines.push({ key: DEMONSTRATED_KEY, label: 'Demonstrated', value: values.demonstrated ? 'Yes' : 'No' })
  return lines
}

/** The values an edit changes, in the order the proposed values list them, then the values it clears. */
export function findingChanges(
  previous: AgentFindingValues, proposed: AgentFindingValues, fields: FindingFields | null,
): FindingValueChange[] {
  const before = new Map(findingValueLines(previous, fields).map((line: FindingValueLine) => [line.key, line]))
  const after = findingValueLines(proposed, fields)
  const kept = new Set(after.map((line: FindingValueLine) => line.key))
  return [
    ...after
      .filter((line: FindingValueLine) => before.get(line.key)?.value !== line.value)
      .map(({ key, label, value }: FindingValueLine) => ({ key, label, previous: before.get(key)?.value ?? null, proposed: value })),
    ...[...before.values()]
      .filter((line: FindingValueLine) => !kept.has(line.key))
      .map(({ key, label, value }: FindingValueLine) => ({ key, label, previous: value, proposed: null })),
  ]
}

/**
 * The fields the values set that are no longer configured, whether the agent or the owner set them. Saving leaves them
 * out, unless the finding has the same value saved.
 */
export function removedFields(finding: AgentFindingReview, values: AgentFindingValues, fields: FindingFields): string[] {
  const configured = new Set([fields.severity, ...fields.fields].flatMap(
    (field: FindingField) => choiceLevels(field).map((level: { key: string }) => level.key),
  ))
  const saved = finding.previous?.field_values ?? {}
  return Object.entries(values.field_values)
    .filter(([key, value]: [string, string]) => (
      filled(value) !== null && !configured.has(key) && ownValue(saved, key) !== value
    ))
    .map(([key]: [string, string]) => key)
}

/** The values without the given fields. */
export function withoutFields(values: AgentFindingValues, keys: readonly string[]): AgentFindingValues {
  const dropped = new Set(keys)
  return {
    ...values,
    field_values: Object.fromEntries(
      Object.entries(values.field_values).filter(([key]: [string, string]) => !dropped.has(key)),
    ),
  }
}

/** What the owner reviews before saving: the agent's values, except that only a person marks a new finding demonstrated. */
export function reviewValues(finding: AgentFindingReview): AgentFindingValues {
  return finding.kind === 'create' ? { ...finding.values, demonstrated: false } : finding.values
}

/**
 * Start each open finding revision from the owner's unsaved edits of the proposal it revises, unless it has edits of
 * its own: a value the revision kept as the agent had proposed it keeps the owner's edit, and a value it changed is the
 * agent's.
 */
export function carryFindingEdits(
  drafts: Readonly<Record<string, AgentFindingDraft>>, calls: readonly AgentCall[],
): Readonly<Record<string, AgentFindingDraft>> {
  const byId = new Map(calls.map((call: AgentCall) => [call.id, call]))
  let carried = drafts
  for (const call of calls) {
    const revised = call.revises_proposal_id === null ? undefined : byId.get(call.revises_proposal_id)
    const edited = revised === undefined ? undefined : ownValue(carried, revised.id)
    const revision = call.review.finding
    const original = revised?.review.finding
    if (!proposalPending(call) || !revision || !original || !edited || ownValue(carried, call.id)) continue
    const values = keptEdits(reviewValues(original), edited.values, reviewValues(revision))
    carried = { ...carried, [call.id]: { values, conflict: null } }
  }
  return carried
}

function keptEdits(
  proposed: AgentFindingValues, edited: AgentFindingValues, revised: AgentFindingValues,
): AgentFindingValues {
  const field = (values: AgentFindingValues, key: string): string | null => filled(ownValue(values.field_values, key))
  const keys = new Set([proposed, edited, revised].flatMap((values: AgentFindingValues) => Object.keys(values.field_values)))
  const fieldValues: Record<string, string> = {}
  for (const key of keys) {
    const value = field(revised, key) === field(proposed, key) ? field(edited, key) : field(revised, key)
    if (value !== null) fieldValues[key] = value
  }
  return {
    title: revised.title === proposed.title ? edited.title : revised.title,
    severity: revised.severity === proposed.severity ? edited.severity : revised.severity,
    demonstrated: revised.demonstrated === proposed.demonstrated ? edited.demonstrated : revised.demonstrated,
    field_values: fieldValues,
  }
}

/** Whether the backend refused saving a proposed finding record because its finding changed since the proposal. */
export function refusedAsStale(call: AgentCall): boolean {
  return call.status === 'failed' && call.result?.problem_type === STALE_FINDING_PROBLEM_TYPE
}

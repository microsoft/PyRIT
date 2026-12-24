import type { AgentCall, AgentFindingReview, AgentFindingValues, FindingFields } from '@/types'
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

/** What the owner reviews before saving: the agent's values, except that only a person marks a new finding demonstrated. */
export function reviewValues(finding: AgentFindingReview): AgentFindingValues {
  return finding.kind === 'create' ? { ...finding.values, demonstrated: false } : finding.values
}

/** Whether the backend refused saving a proposed finding record because its finding changed since the proposal. */
export function refusedAsStale(call: AgentCall): boolean {
  return call.status === 'failed' && call.result?.problem_type === STALE_FINDING_PROBLEM_TYPE
}

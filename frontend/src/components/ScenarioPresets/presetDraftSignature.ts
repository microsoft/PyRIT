import type { ScenarioConfigFormState } from '@/components/Scenarios/scenarioConfigForm'
import type { SeedGroupQuery } from '@/types'

/** The editor's state, reduced to what an edit can change. */
export interface PresetDraft {
  name: string
  description: string
  showInScanner: boolean
  objectiveScorer: string | null
  scenarioName: string
  config: ScenarioConfigFormState | null
}

/**
 * One string per draft meaning, so the leave guard can ask whether two drafts differ.
 *
 * The draft a preset loads as and the draft the controls write can describe one selection
 * in different shapes. The API returns every field of a stored preset with each unset one
 * spelled out, the controls write only what the operator touched and in the order it was
 * touched, and the selectors append in click order. So the comparison ignores key order,
 * compares techniques, datasets and filter values as selections, and reads an unset field
 * as unset however it is spelled. A value is never folded away: a pinned dataset, a maximum
 * or a filter always reads as an edit.
 */
export function presetDraftSignature(draft: PresetDraft): string {
  const { config } = draft
  return JSON.stringify(sortedKeys({
    ...draft,
    config: config && {
      ...config,
      techniques: [...config.techniques].sort(),
      seed_groups: canonicalSeedGroupQuery(config.seed_groups),
    },
  }))
}

/** The same value with the keys of every object in sorted order. A list keeps its order, because a list can be an ordered one. */
function sortedKeys(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sortedKeys)
  }
  if (value !== null && typeof value === 'object') {
    const sorted: [string, unknown][] = Object.entries(value as Record<string, unknown>)
      .sort(([first], [second]) => first.localeCompare(second))
      .map(([key, nested]) => [key, sortedKeys(nested)])
    return Object.fromEntries(sorted)
  }
  return value
}

/** The query with nothing unset left in it, and with its selections in a fixed order. */
function canonicalSeedGroupQuery(query: SeedGroupQuery): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(query)
      // Unset: left out, or `null` as the API returns it.
      .filter(([, value]) => value != null)
      // An empty dataset list is no selection; an empty filter is one, because it turns the default filter off.
      .filter(([key, value]) => key !== 'dataset_names' || (value as string[]).length > 0)
      .map(([key, value]) => [key, Array.isArray(value) ? [...(value as string[])].sort() : value]),
  )
}

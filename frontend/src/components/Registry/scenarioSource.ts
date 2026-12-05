import type { SuiteScenarioSource } from '@/hooks/useScenarioSuiteMutations'
import type { ScenarioPresetResponse } from '@/types'

const ISSUE_HINT = 'Fix this scenario with Edit, or delete it, before adding it to a preset.'
const UNAVAILABLE_HINT = "This scenario isn't available in this deployment, so it can't be added to a preset. Edit shows why, or delete it."

/**
 * Why a saved scenario configuration can't be added to a preset, or null when it can. One with
 * issues would make its preset need attention, which hides the preset from the Scanner; the
 * editor can't fix a scenario this deployment doesn't register, so that one can only be deleted.
 */
export function addBlockedReason(item: ScenarioPresetResponse): string | null {
  if (item.issues.length === 0) return null
  return item.issues.some((issue) => issue.field === 'scenario_name') ? UNAVAILABLE_HINT : ISSUE_HINT
}

/** The dialog's choice, kept for both kinds so switching back restores the earlier pick. */
export interface ScenarioSourceDraft {
  readonly kind: SuiteScenarioSource['kind']
  readonly scenarioName: string
  readonly presetName: string
}

export const EMPTY_SOURCE: ScenarioSourceDraft = { kind: 'new', scenarioName: '', presetName: '' }

/** The source to add, or null until the operator has picked one. */
export function sourceOf(draft: ScenarioSourceDraft): SuiteScenarioSource | null {
  if (draft.kind === 'new') return draft.scenarioName ? { kind: 'new', scenarioName: draft.scenarioName } : null
  return draft.presetName ? { kind: 'saved', presetName: draft.presetName } : null
}

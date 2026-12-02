import type { SuiteScenarioSource } from '@/hooks/useScenarioSuiteMutations'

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

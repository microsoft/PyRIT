import type { SuiteScenarioSource } from '@/hooks/useScenarioSuiteMutations'
import type { ScenarioPresetResponse } from '@/types'

/**
 * Where the reason shows: on the saved scenario's own row, which has Edit and Delete, or in the
 * New preset and Add scenario pickers, which don't.
 */
export type AddBlockedContext = 'row' | 'picker'

const BLOCKED_HINTS: Record<AddBlockedContext, { readonly issues: string; readonly unavailable: string }> = {
  row: {
    issues: 'Fix this scenario with Edit, or delete it, before adding it to a preset.',
    unavailable:
      "This scenario isn't available in this deployment, so it can't be added to a preset. Edit shows why, or delete it.",
  },
  picker: {
    issues: 'It has issues. Fix it with Edit in the Registry first.',
    unavailable: "Its scenario isn't available in this deployment, so it can't be added.",
  },
}

/**
 * Why a saved scenario configuration can't be added to a preset, or null when it can. One with
 * issues would make its preset need attention, which hides the preset from the Scanner; the
 * editor can't fix a scenario this deployment doesn't register, so that one can only be deleted.
 */
export function addBlockedReason(item: ScenarioPresetResponse, context: AddBlockedContext): string | null {
  if (item.issues.length === 0) return null
  const hints = BLOCKED_HINTS[context]
  return item.issues.some((issue) => issue.field === 'scenario_name') ? hints.unavailable : hints.issues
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

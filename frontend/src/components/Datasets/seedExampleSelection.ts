import type { DatasetExampleSelection } from '@/types'

/**
 * The one logical example chosen for a later chat import.
 * Multi-select is a later milestone and must not concatenate independent examples.
 */
export interface SeedExampleChoice {
  readonly selectionKey: string
  readonly exampleId: string
}

export function singleSeedExampleChoice(selectionKey: string, exampleId: string): SeedExampleChoice {
  return { selectionKey, exampleId }
}

/** The most examples one exact selection can name, the backend's MAX_ITEMS. Larger selections error, never truncate. */
export const MAX_EXAMPLE_SELECTION_ITEMS = 100

/**
 * Why an exact selection can't be sent, or null. The backend decides the rest, such as stale content or a
 * duplicate under another key for the same dataset; this only catches what the selection itself shows.
 */
export function exampleSelectionProblem(selection: DatasetExampleSelection): string | null {
  const count = selection.examples.length
  if (count === 0) return 'Select at least one example.'
  if (count > MAX_EXAMPLE_SELECTION_ITEMS) {
    return 'Select at most ' + MAX_EXAMPLE_SELECTION_ITEMS + ' examples; ' + count + ' are selected.'
  }
  const identities = new Set(selection.examples.map((example) => JSON.stringify([example.selection_key, example.example_id])))
  return identities.size === count ? null : 'The same example is selected more than once.'
}

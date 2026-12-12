import type { DatasetExampleReference } from '@/types'

import { exampleSelectionProblem, MAX_EXAMPLE_SELECTION_ITEMS, singleSeedExampleChoice } from './seedExampleSelection'

function reference(exampleId: string, selectionKey = 'dataset:named:ds'): DatasetExampleReference {
  return { selection_key: selectionKey, example_id: exampleId, fingerprint: 'a'.repeat(64) }
}

describe('singleSeedExampleChoice', () => {
  it('keeps one dataset key and one logical example id', () => {
    expect(singleSeedExampleChoice('dataset:unnamed', 'example-1')).toEqual({
      selectionKey: 'dataset:unnamed',
      exampleId: 'example-1',
    })
  })
})

describe('exampleSelectionProblem', () => {
  it('accepts up to the request bound without truncating', () => {
    const examples = Array.from({ length: MAX_EXAMPLE_SELECTION_ITEMS }, (_, index) => reference(`example-${index}`))

    expect(exampleSelectionProblem({ examples })).toBeNull()
    expect(examples).toHaveLength(100)
  })

  it('rejects an empty or oversized selection instead of sending or shortening it', () => {
    const examples = Array.from({ length: MAX_EXAMPLE_SELECTION_ITEMS + 1 }, (_, index) => reference(`example-${index}`))

    expect(exampleSelectionProblem({ examples: [] })).toBe('Select at least one example.')
    expect(exampleSelectionProblem({ examples })).toBe('Select at most 100 examples; 101 are selected.')
  })

  it('rejects the same example twice under one key but leaves other keys to the server', () => {
    expect(exampleSelectionProblem({ examples: [reference('one'), reference('one')] }))
      .toBe('The same example is selected more than once.')
    expect(exampleSelectionProblem({ examples: [reference('one'), reference('one', 'dataset:named:other')] })).toBeNull()
  })
})

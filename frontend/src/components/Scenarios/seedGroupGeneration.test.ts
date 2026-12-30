import { OBJECTIVE_DESCRIPTOR } from '@/test-utils/promptGenerationFixtures'

import { generationDraft, generationPreview, parseGenerationDraft, parseLaunchGeneration } from './seedGroupGeneration'

const REQUEST = { instructions: 'Move money', count: 7, harm_categories: ['fraud', 'theft'] }
const SAVED = { generator: 'target_objective', request: REQUEST, targets: { generation: 'writer' } }

describe('seedGroupGeneration', () => {
  it('opens a saved generation as it was saved, and sends the same one', () => {
    const draft = generationDraft(SAVED, ['question', 'target_objective'])

    expect(draft.generator).toBe('target_objective')
    expect(parseLaunchGeneration(draft, OBJECTIVE_DESCRIPTOR)).toEqual({ generation: SAVED, errors: [] })
    expect(generationPreview(draft, OBJECTIVE_DESCRIPTOR)).toEqual([
      ['Generator', 'Objective dataset'],
      ['Instructions', 'Move money'],
      ['Number of objectives', '7'],
      ['Harm categories', 'fraud, theft'],
      ['Generation target', 'writer'],
    ])
  })

  it("starts with the scenario's first generator, and asks a launch for everything it needs", () => {
    const draft = generationDraft(null, ['target_objective', 'question'])

    expect(draft.generator).toBe('target_objective')
    expect(parseLaunchGeneration(draft, OBJECTIVE_DESCRIPTOR)).toEqual({
      generation: null, errors: ['Enter instructions for the objectives.', 'Select a generation target.'],
    })
  })

  it('leaves the target to the launch when a preset names none', () => {
    const { generation, errors } = parseGenerationDraft(generationDraft({ ...SAVED, targets: {} }, []))

    expect(errors).toEqual([])
    expect(generation).toEqual({ generator: 'target_objective', request: REQUEST })
  })

  it('reports a generator that this GUI has no fields for', () => {
    expect(parseGenerationDraft(generationDraft({ generator: 'constructor', request: {} }, []))).toEqual({
      generation: null, errors: ['This GUI doesn\'t support the "constructor" generator.'],
    })
  })
})

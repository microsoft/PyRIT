import { OBJECTIVE_DESCRIPTOR } from '@/test-utils/promptGenerationFixtures'

import {
  generationDraft, generationPreview, generatorProblem, parseGenerationDraft, parseLaunchGeneration,
} from './seedGroupGeneration'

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

  it('tells a generator this deployment lacks apart from one the scenario can\'t use', () => {
    const listing = { loading: false, error: null, generators: [{ name: 'target_objective' }, { name: 'assert' }] }

    expect(generatorProblem(listing, 'target_objective', ['target_objective'])).toBeNull()
    expect(generatorProblem(listing, 'assert', ['target_objective']))
      .toBe('This scenario can\'t use the "assert" generator.')
    expect(generatorProblem(listing, 'question', ['question'])).toBe('No generator is named "question".')
    expect(generatorProblem({ ...listing, loading: true }, 'assert', [])).toBe('Loading generators...')
    expect(generatorProblem({ ...listing, error: 'Offline' }, 'assert', []))
      .toBe('Generators could not be loaded: Offline')
  })

  it('reports a generator that this GUI has no fields for', () => {
    expect(parseGenerationDraft(generationDraft({ generator: 'constructor', request: {} }, []))).toEqual({
      generation: null, errors: ['This GUI doesn\'t support the "constructor" generator.'],
    })
  })
})

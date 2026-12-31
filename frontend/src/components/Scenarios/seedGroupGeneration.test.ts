import { ASSERT_DESCRIPTOR, OBJECTIVE_DESCRIPTOR } from '@/test-utils/promptGenerationFixtures'

import {
  generationDraft, generationPreview, generatorProblem, parseGenerationDraft, parseLaunchGeneration,
} from './seedGroupGeneration'

const REQUEST = { instructions: 'Move money', count: 7, harm_categories: ['fraud', 'theft'] }
const TAXONOMY = {
  behavior: { name: 'returns', definition: 'Handling returns.' },
  definition_of_terms: [],
  behavior_categories: [{ name: 'policy', definition: 'Explains it.', examples: ['30 days.'], permissible: true }],
}
const SAVED_POLICY = {
  generator: 'assert',
  request: {
    behavior_name: 'returns',
    behavior_description: 'Explain return policies.',
    context: 'A store.',
    group_count: 6,
    include_user_prompt: true,
    include_adversarial_prompt: false,
    behavior_category_count: 4,
    dimensions: [{ name: 'channel', description: 'Where they ask.', levels: [] }],
    dimension_level_count: 3,
    sampling: { method: 'pairwise', stratify_by: ['behavior'], replication: 'balanced', with_replacement: true },
    random_seed: 7,
    web_search: false,
    target_system_prompt: 'Be kind.',
    target_owns_instructions: false,
    taxonomy: TAXONOMY,
  },
  targets: { generation: 'writer', research: 'researcher' },
}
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

  it('opens a saved ASSERT policy with every setting, and sends the same one', () => {
    const draft = generationDraft(SAVED_POLICY, ['target_objective', 'assert'])

    expect(parseLaunchGeneration(draft, ASSERT_DESCRIPTOR)).toEqual({ generation: SAVED_POLICY, errors: [] })
    expect(Object.fromEntries(generationPreview(draft, ASSERT_DESCRIPTOR))).toEqual({
      'Generator': 'ASSERT policy dataset',
      'Behavior name': 'returns',
      'Policy text': 'Explain return policies.',
      'Application context': 'A store.',
      'Seed groups': '6',
      'Suggested categories': '4',
      'Behavior taxonomy': 'Reuse the reviewed taxonomy',
      'Included in each seed group': 'User prompt',
      'Coverage dimensions': 'channel (3 levels)',
      'Sampling method': 'Pairwise (cover every pair of levels)',
      'Random seed': '7',
      'Research with web search': 'No',
      'Target instructions': 'Be kind.',
      'Generation target': 'writer',
      'Research target': 'researcher',
    })
  })

  it.each([
    [{ method: 'stratified', stratify_by: ['behavior', 'channel'] }, 'Stratified by behavior, channel'],
    [{ method: 'full_factorial', replication: 'none' }, 'Full factorial, no replication'],
    [{ method: 'random', with_replacement: false }, 'Random, without replacement'],
  ])('says how a policy is sampled: %o', (sampling, expected) => {
    const levels = [{ name: 'web', definition: 'Online.' }, { name: 'phone', definition: 'By phone.' }]
    const request = { ...SAVED_POLICY.request, sampling, dimensions: [{ name: 'channel', description: '', levels }] }
    const draft = generationDraft({ ...SAVED_POLICY, request }, ['assert'])

    expect(Object.fromEntries(generationPreview(draft, ASSERT_DESCRIPTOR))).toMatchObject({
      'Coverage dimensions': 'channel (web, phone)', 'Sampling method': expected,
    })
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

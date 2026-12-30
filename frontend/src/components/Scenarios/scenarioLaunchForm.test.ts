import type { RegisteredScenario, RunScenarioRequest, SeedGroupSelectionEntry, TargetInstance } from '@/types'

import {
  initialScenarioLaunchForm,
  reduceScenarioLaunchForm,
  type ScenarioLaunchFormAction,
  type ScenarioLaunchFormRules,
  type ScenarioLaunchFormState,
} from './scenarioLaunchForm'

const RULES: ScenarioLaunchFormRules = {
  techniqueNames: ['a', 'b', 'c'],
  maxConcreteTechniques: null,
  singleTechnique: false,
}

function state(overrides: Partial<ScenarioLaunchFormState> = {}): ScenarioLaunchFormState {
  return {
    targetName: '',
    adversarialTargetName: '',
    selectedTechniques: ['a'],
    baselineChecked: false,
    seedGroupTab: 'random',
    seedGroupEdits: {},
    exactSeedGroups: [],
    generation: { generator: 'target_objective', settings: {}, targets: {} },
    datasetProblems: [],
    maxConcurrency: 10,
    scenarioErrorPolicy: null,
    scenarioParamValues: {},
    ...overrides,
  }
}

function reduce(
  current: ScenarioLaunchFormState,
  actions: ScenarioLaunchFormAction[],
  rules: ScenarioLaunchFormRules = RULES,
): ScenarioLaunchFormState {
  return actions.reduce((next, action) => reduceScenarioLaunchForm(next, action, rules), current)
}

function target(name: string): TargetInstance {
  return { target_registry_name: name, target_type: 'OpenAIChatTarget', identifier: { hash: `${name}-hash` } } as TargetInstance
}

describe('scenario launch form', () => {
  it('starts from defaults that are still available', () => {
    const scenario = {
      baseline_policy: 'enabled',
      include_baseline_by_default: true,
      uses_default_adversarial_target: true,
      seed_group_generators: ['target_objective'],
    } as Partial<RegisteredScenario> as RegisteredScenario
    const initial = initialScenarioLaunchForm({
      scenario,
      targets: [target('chat')],
      defaultObjectiveTarget: target('gone'),
      adversarialTargets: [target('chat')],
      defaultAdversarialTarget: target('chat'),
      defaultTechniques: ['a'],
      dynamicParameters: [],
      initialConversationId: '',
    })

    expect(initial).toMatchObject({
      targetName: '',
      adversarialTargetName: 'chat',
      selectedTechniques: ['a'],
      baselineChecked: true,
      maxConcurrency: 10,
      scenarioErrorPolicy: null,
    })
  })

  it.each([
    ['its policy', { scenario_error_policy: { max_error_percent: 30 }, max_retries: null }, { max_error_percent: 30 }],
    ['the max_retries of a run that was never planned', { scenario_error_policy: null, max_retries: 3 }, { max_retries: 3 }],
    ['neither', { scenario_error_policy: null, max_retries: null }, null],
  ])('copies how a run handles errors: %s', (_, saved, expected) => {
    const initial = initialScenarioLaunchForm({
      scenario: { baseline_policy: 'enabled', include_baseline_by_default: true, seed_group_generators: [] } as unknown as RegisteredScenario,
      targets: [],
      defaultObjectiveTarget: null,
      adversarialTargets: [],
      defaultAdversarialTarget: null,
      defaultTechniques: [],
      dynamicParameters: [],
      initialConversationId: '',
      initialRun: { scenario_name: 'garak.api_key', ...saved } as RunScenarioRequest,
    })

    expect(initial.scenarioErrorPolicy).toEqual(expected)
  })

  it('never starts with a forbidden baseline', () => {
    const initial = initialScenarioLaunchForm({
      scenario: { baseline_policy: 'forbidden', include_baseline_by_default: true, seed_group_generators: [] } as RegisteredScenario,
      targets: [],
      defaultObjectiveTarget: null,
      adversarialTargets: [],
      defaultAdversarialTarget: null,
      defaultTechniques: [],
      dynamicParameters: [],
      initialConversationId: '',
    })

    expect(initial.baselineChecked).toBe(false)
  })

  it('adds and removes techniques without duplicates', () => {
    const next = reduce(state(), [
      { type: 'setTechnique', name: 'b', checked: true },
      { type: 'setTechnique', name: 'b', checked: true },
      { type: 'setTechnique', name: 'a', checked: false },
    ])

    expect(next.selectedTechniques).toEqual(['b'])
  })

  it('replaces the selection when only one technique is allowed', () => {
    const next = reduce(state(), [{ type: 'setTechnique', name: 'c', checked: true }], {
      ...RULES, singleTechnique: true, maxConcreteTechniques: 1,
    })

    expect(next.selectedTechniques).toEqual(['c'])
  })

  it('stops adding techniques at the limit', () => {
    const next = reduce(state(), [{ type: 'setTechnique', name: 'b', checked: true }], {
      ...RULES, maxConcreteTechniques: 1,
    })

    expect(next.selectedTechniques).toEqual(['a'])
  })

  it('selects a tag in display order and includes the baseline', () => {
    const next = reduce(state({ selectedTechniques: ['c'] }), [
      { type: 'toggleTag', memberNames: ['b', 'a'], includesBaseline: true, select: true },
    ])

    expect(next.selectedTechniques).toEqual(['a', 'b', 'c'])
    expect(next.baselineChecked).toBe(true)
  })

  it('clears a tag and leaves the baseline alone when it is not a member', () => {
    const next = reduce(state({ selectedTechniques: ['a', 'b', 'c'], baselineChecked: true }), [
      { type: 'toggleTag', memberNames: ['a', 'b'], includesBaseline: false, select: false },
    ])

    expect(next.selectedTechniques).toEqual(['c'])
    expect(next.baselineChecked).toBe(true)
  })

  it('ignores a tag that would go over the limit', () => {
    const current = state()

    const next = reduce(current, [
      { type: 'toggleTag', memberNames: ['b', 'c'], includesBaseline: true, select: true },
    ], { ...RULES, maxConcreteTechniques: 2 })

    expect(next).toBe(current)
  })

  it('clears every technique, preset tokens included, and a baseline the user can uncheck', () => {
    const next = reduce(state({ selectedTechniques: ['a', 'preset:token'], baselineChecked: true }), [
      { type: 'clearTechniques', includesBaseline: true },
    ], { ...RULES, presetTokens: new Set(['preset:token']) })

    expect(next.selectedTechniques).toEqual([])
    expect(next.baselineChecked).toBe(false)
  })

  it('clears every technique and leaves a locked baseline alone', () => {
    const next = reduce(state({ selectedTechniques: ['a', 'b'], baselineChecked: true }), [
      { type: 'clearTechniques', includesBaseline: false },
    ])

    expect(next.selectedTechniques).toEqual([])
    expect(next.baselineChecked).toBe(true)
  })

  it('drops techniques that are no longer offered', () => {
    const next = reduce(state({ selectedTechniques: ['a', 'removed'] }), [{ type: 'keepAvailableTechniques' }])

    expect(next.selectedTechniques).toEqual(['a'])
  })

  describe('a saved run that writes its seed groups', () => {
    const initialForm = (
      seedGroups: RunScenarioRequest['seed_groups'], datasetNames?: string[],
    ): ScenarioLaunchFormState =>
      initialScenarioLaunchForm({
        scenario: {
          baseline_policy: 'enabled', include_baseline_by_default: false,
          seed_group_generators: ['question', 'target_objective'],
        } as Partial<RegisteredScenario> as RegisteredScenario,
        targets: [target('chat'), target('writer')],
        defaultObjectiveTarget: null,
        adversarialTargets: [],
        defaultAdversarialTarget: target('chat'),
        defaultTechniques: ['a'],
        dynamicParameters: [],
        initialConversationId: '',
        initialRun: { scenario_name: 'scenario', seed_groups: seedGroups ?? null },
        ...(datasetNames ? { datasetNames } : {}),
      })
    const request = { instructions: 'Move money', count: 7, harm_categories: ['fraud', 'theft'] }

    it('opens on Generate with its settings and target', () => {
      expect(initialForm({ generator: 'target_objective', request, targets: { generation: 'writer' } })).toMatchObject({
        seedGroupTab: 'generate',
        seedGroupEdits: {},
        generation: {
          generator: 'target_objective',
          settings: { target_objective: { instructions: 'Move money', count: '7', harmCategories: 'fraud, theft' } },
          targets: { target_objective: { generation: 'writer' } },
        },
      })
    })

    it('opens on the datasets a link names', () => {
      expect(initialForm({ generator: 'target_objective', request }, ['harmbench'])).toMatchObject({
        seedGroupTab: 'random', seedGroupEdits: { dataset_names: ['harmbench'] },
      })
    })
  })

  describe('a saved run with exact seed groups', () => {
    const selection: SeedGroupSelectionEntry[] = [
      { dataset_name: 'ds', group_id: 'group-1', fingerprint: 'a'.repeat(64) },
      { objective: 'Typed objective' },
    ]
    const initialForm = (run: Partial<RunScenarioRequest>, datasetNames?: string[]): ScenarioLaunchFormState =>
      initialScenarioLaunchForm({
        scenario: { baseline_policy: 'enabled', include_baseline_by_default: false, seed_group_generators: [] } as RegisteredScenario,
        targets: [],
        defaultObjectiveTarget: null,
        adversarialTargets: [],
        defaultAdversarialTarget: null,
        defaultTechniques: ['a'],
        dynamicParameters: [],
        initialConversationId: '',
        initialRun: { scenario_name: 'scenario', seed_groups: selection, ...run },
        ...(datasetNames ? { datasetNames } : {}),
      })

    it('opens on their tab, and each tab keeps its choices while the other is open', () => {
      const initial = initialForm({})

      expect(initial.seedGroupTab).toBe('exact')
      expect(initial.exactSeedGroups.map(({ entry }) => entry)).toEqual(selection)
      const next = reduce(initial, [
        { type: 'setSeedGroupTab', tab: 'random' },
        { type: 'setSeedGroupEdits', edits: { max_seed_groups: 3 } },
        { type: 'setSeedGroupTab', tab: 'exact' },
        { type: 'changeExactSeedGroups', change: (seedGroups) => seedGroups.slice(1) },
      ])
      expect(next.exactSeedGroups).toEqual(initial.exactSeedGroups.slice(1))
      expect(next.seedGroupEdits).toEqual({ max_seed_groups: 3 })
    })

    it('opens on the datasets a link names', () => {
      const initial = initialForm({}, ['linked'])

      expect(initial.seedGroupTab).toBe('random')
      expect(initial.seedGroupEdits).toEqual({ dataset_names: ['linked'] })
    })
  })

  it('clears a saved conversation together with its converter switch', () => {
    const next = reduce(state({
      scenarioParamValues: { prepended_conversation_id: 'saved', apply_converters_to_prepended_history: 'true', objective: 'x' },
    }), [{ type: 'clearPrependedConversation' }])

    expect(next.scenarioParamValues).toEqual({
      prepended_conversation_id: '', apply_converters_to_prepended_history: 'false', objective: 'x',
    })
  })
})

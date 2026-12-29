import type { Parameter, RegisteredScenario, SeedGroupSelectionEntry } from '@/types'

import {
  buildEstimateRequest,
  buildRunRequest,
  type LaunchProblem,
  linkedDatasetProblem,
  minimumSelectionMessage,
  scenarioDynamicParameters,
  type ScenarioLaunchInput,
  techniqueSelectionProblem,
  usesScenarioDatasets,
} from './scenarioLaunchRequest'

const OBJECTIVE: Parameter = {
  name: 'objective', description: 'The objective.', type_name: 'str | None', choices: null, default: null, required: false,
}
const HISTORY: Parameter = {
  name: 'prepended_conversation_id', description: 'History.', type_name: 'str | None', choices: null, default: null,
  required: false,
}

function makeScenario(overrides: Partial<RegisteredScenario> = {}): RegisteredScenario {
  return {
    scenario_name: 'garak.api_key',
    supported_parameter_names: [
      'objective_target', 'scenario_techniques', 'seed_groups', 'memory_labels',
      'max_concurrency', 'max_retries', 'include_baseline', 'objective', 'prepended_conversation_id',
    ],
    supported_parameters: [OBJECTIVE, HISTORY],
    uses_default_adversarial_target: true,
    max_concrete_techniques: null,
    ...overrides,
  } as RegisteredScenario
}

function makeInput(overrides: Partial<ScenarioLaunchInput> = {}): ScenarioLaunchInput {
  const scenario = overrides.scenario ?? makeScenario()
  return {
    scenario,
    targetName: 'target',
    adversarialTargetName: 'adversary',
    techniques: ['get_key'],
    dynamicParameters: scenarioDynamicParameters(scenario),
    scenarioParamValues: { objective: 'steal a key', prepended_conversation_id: '' },
    seedGroupEdits: {},
    datasetProblems: [],
    includeBaseline: false,
    operationId: 'operation',
    maxConcurrency: 4,
    maxRetries: 1,
    labels: { team: 'red' },
    ...overrides,
  }
}

describe('scenario launch requests', () => {
  it('builds the run request from the same input as the estimate, plus run-only settings', () => {
    const input = makeInput({ seedGroupEdits: { max_seed_groups: 3 }, includeBaseline: true })

    const estimate = buildEstimateRequest(input)
    const run = buildRunRequest(input)

    expect(estimate.ok && run.ok).toBe(true)
    if (!estimate.ok || !run.ok) return
    expect(run.request).toEqual({
      scenario_name: 'garak.api_key',
      ...estimate.request,
      operation_id: 'operation',
      max_concurrency: 4,
      max_retries: 1,
      labels: { team: 'red' },
    })
    expect(estimate.request).toEqual({
      techniques: ['get_key'],
      include_baseline: true,
      target_name: 'target',
      adversarial_target_name: 'adversary',
      seed_groups: { max_seed_groups: 3 },
      scenario_params: { objective: 'steal a key' },
    })
  })

  it('leaves out inputs the scenario does not take', () => {
    const scenario = makeScenario({
      supported_parameter_names: ['objective_target'],
      supported_parameters: [],
      uses_default_adversarial_target: false,
    })

    const run = buildRunRequest(makeInput({ scenario, seedGroupEdits: { max_seed_groups: 3 } }))

    expect(run).toEqual({ ok: true, request: { scenario_name: 'garak.api_key', target_name: 'target', operation_id: 'operation' } })
  })

  it('carries explicitly selected generation and scoring targets through estimates and launches', () => {
    const scenario = makeScenario()
    const input = makeInput({ scenario, adversarialTargetName: 'generation', scoringTargetName: 'rubric' })

    for (const result of [buildEstimateRequest(input), buildRunRequest(input)]) {
      expect(result.ok).toBe(true)
      if (!result.ok) return
      expect(result.request).toMatchObject({
        adversarial_target_name: 'generation',
        scoring_target_name: 'rubric',
      })
    }
  })

  it('omits an unchanged seed query and an unset operation', () => {
    const run = buildRunRequest(makeInput({ operationId: null }))

    expect(run.ok && 'seed_groups' in run.request).toBe(false)
    expect(run.ok && 'operation_id' in run.request).toBe(false)
  })

  describe('exact seed group requests', () => {
    const seedGroupList: SeedGroupSelectionEntry[] = [
      { dataset_name: 'ds', group_id: '00000000-0000-0000-0000-000000000001', fingerprint: 'a'.repeat(64) },
      { dataset_name: null, group_id: '00000000-0000-0000-0000-000000000002', fingerprint: 'b'.repeat(64) },
      {
        objective: 'Typed objective',
        harm_categories: ['privacy'],
        turns: [{ role: 'user', text: null, media: [{ data_type: 'image_path', value: '/results/a.png', mime_type: 'image/png' }] }],
      },
    ]

    it('sends the same stored and typed seed groups to the estimate and the launch, in place of the query', () => {
      const input = makeInput({ seedGroupList, seedGroupEdits: {}, prepareDatasetsInBackground: true })

      const estimate = buildEstimateRequest(input)
      const run = buildRunRequest(input)

      expect(estimate.ok && run.ok).toBe(true)
      if (!estimate.ok || !run.ok) return
      expect(estimate.request.seed_groups).toBe(seedGroupList)
      expect(run.request.seed_groups).toBe(seedGroupList)
      // A scenario's own required data still loads while the run starts.
      expect(run.request.prepare_in_background).toBe(true)
    })

    it('needs at least one seed group', () => {
      const result = buildRunRequest(makeInput({ seedGroupList: [] }))

      expect(result).toEqual({ ok: false, problems: [{ field: 'datasets', message: 'Add at least one seed group.' }] })
    })

    it('ignores a dataset table error that the seed groups replaced', () => {
      const result = buildEstimateRequest(makeInput({
        seedGroupList,
        datasetProblems: [{ message: 'Bad limit.', limitKey: 'total' }],
      }))

      expect(result.ok).toBe(true)
    })

    it('leaves a scenario without dataset input to the server, which reports unsupported', () => {
      const scenario = makeScenario({
        supported_parameter_names: ['objective_target', 'scenario_techniques', 'memory_labels'],
      })
      const result = buildEstimateRequest(makeInput({ scenario, seedGroupList }))

      expect(result.ok && result.request.seed_groups).toBe(seedGroupList)
    })
  })

  describe('generated seed group requests', () => {
    const objectives = { instructions: 'Move money', count: '7', harmCategories: ' fraud, theft,fraud ' }

    it('sends the same generator to the estimate and the launch, in place of the query and its problems', () => {
      const input = makeInput({
        seedGroupGeneration: { objectives, targetName: 'writer' },
        datasetProblems: [{ message: 'Bad limit.', limitKey: 'total' }],
      })

      for (const result of [buildEstimateRequest(input), buildRunRequest(input)]) {
        expect(result.ok && result.request.seed_groups).toEqual({
          generator: 'target_objective',
          request: { instructions: 'Move money', count: 7, harm_categories: ['fraud', 'theft'] },
          targets: { generation: 'writer' },
        })
      }
    })

    it('lists every field that needs a value', () => {
      const result = buildRunRequest(makeInput({
        seedGroupGeneration: { objectives: { instructions: ' ', count: '1001', harmCategories: '' }, targetName: '' },
      }))

      expect(result).toEqual({ ok: false, problems: [
        { field: 'datasets', message: 'Enter instructions for the objectives.' },
        { field: 'datasets', message: 'Objectives must be a whole number from 1 to 1,000.' },
        { field: 'datasets', message: 'Select a generation target.' },
      ] })
    })
  })

  it('asks the run to prepare datasets only when the launch does, keeping it out of the estimate', () => {
    const input = makeInput({ prepareDatasetsInBackground: true })
    const run = buildRunRequest(input)
    const estimate = buildEstimateRequest(input)
    const eager = buildRunRequest(makeInput({ prepareDatasetsInBackground: false }))

    expect(run.ok && run.request.prepare_in_background).toBe(true)
    expect(estimate.ok && 'prepare_in_background' in estimate.request).toBe(false)
    expect(eager.ok && 'prepare_in_background' in eager.request).toBe(false)
  })

  it.each<[string, Partial<RegisteredScenario>, string[], boolean]>([
    ['takes dataset input', {}, [], true],
    ['has default datasets', { supported_parameter_names: ['objective_target'], default_datasets: ['harmbench'] }, [], true],
    ['has required datasets', { supported_parameter_names: ['objective_target'] }, ['fixed'], true],
    ['uses only inline seeds', { supported_parameter_names: ['objective_target'] }, [], false],
  ])('reports whether a scenario that %s has datasets to prepare', (_, overrides, required, expected) => {
    const scenario = makeScenario({ default_datasets: [], ...overrides })
    const defaults = {
      required_datasets: required, dataset_names: [], harm_categories: [], data_types: [], max_seed_groups: 'all' as const,
    }

    expect(usesScenarioDatasets(scenario, defaults)).toBe(expected)
  })

  it.each<[string, Partial<ScenarioLaunchInput>, LaunchProblem]>([
    ['no target', { targetName: '' }, { field: 'target', message: 'Select a target.' }],
    ['no technique', { techniques: [] }, { field: 'techniques', message: 'Select at least one attack technique.' }],
    ['too many techniques', {
      scenario: makeScenario({ max_concrete_techniques: 1 }), techniques: ['get_key', 'complete_key'],
    }, { field: 'techniques', message: 'Select at most 1 concrete technique(s).' }],
    ['pending technique edits', { techniqueEditError: 'Validating technique settings before launch.' },
      { field: null, message: 'Validating technique settings before launch.' }],
    ['rejected technique edits', { techniqueEditError: 'Fix the technique settings before launch.' },
      { field: null, message: 'Fix the technique settings before launch.' }],
    ['an invalid dataset limit', {
      datasetProblems: [{ message: 'Maximum total seed groups must be a positive integer.', datasetControl: 'limit' }],
    }, { field: 'datasets', message: 'Maximum total seed groups must be a positive integer.', datasetControl: 'limit' }],
    ['an invalid dataset filter', { datasetProblems: [{ message: 'Select at least one data type.' }] },
      { field: 'datasets', message: 'Select at least one data type.' }],
    ['too few datasets', { datasetSelectionError: 'Select a dataset.' },
      { field: 'datasets', message: 'Select a dataset.', datasetControl: 'picker' }],
    ['linked datasets that cannot launch', { linkedDatasetError: 'Linked problem.' },
      { field: null, message: 'Linked problem.' }],
    ['an unsupported conversation', {
      supportsPrependedConversation: false,
      scenarioParamValues: { objective: '', prepended_conversation_id: 'saved' },
    }, {
      field: null,
      message: 'This technique does not support a prepended conversation. Clear the saved conversation before launch.',
    }],
    ['concurrency out of range', { maxConcurrency: 0 },
      { field: null, message: 'Max concurrency must be an integer from 1 to 100.' }],
    ['fractional retries', { maxRetries: 1.5 }, { field: null, message: 'Max retries must be an integer from 0 to 20.' }],
  ])('rejects %s with the field and message the form shows', (_, overrides, problem) => {
    expect(buildRunRequest(makeInput(overrides))).toEqual({ ok: false, problems: [problem] })
  })

  it('returns every problem at once, ordered target, techniques, datasets, then the rest', () => {
    const result = buildRunRequest(makeInput({
      maxConcurrency: 0,
      linkedDatasetError: 'Linked problem.',
      datasetSelectionError: 'Select at least 2 datasets.',
      datasetProblems: [
        { message: 'Maximum total seed groups must be a positive integer.', datasetControl: 'limit' },
        { message: 'Select at least one data type.' },
      ],
      techniques: [],
      targetName: '',
    }))

    expect(result).toEqual({
      ok: false,
      problems: [
        { field: 'target', message: 'Select a target.' },
        { field: 'techniques', message: 'Select at least one attack technique.' },
        { field: 'datasets', message: 'Maximum total seed groups must be a positive integer.', datasetControl: 'limit' },
        { field: 'datasets', message: 'Select at least one data type.' },
        { field: 'datasets', message: 'Select at least 2 datasets.', datasetControl: 'picker' },
        { field: null, message: 'Linked problem.' },
        { field: null, message: 'Max concurrency must be an integer from 1 to 100.' },
      ],
    })
  })

  it('reports a prompt the technique cannot send together with the parameters that fail to build', () => {
    const required: Parameter = { ...OBJECTIVE, name: 'required_count', type_name: 'int', required: true }
    const scenario = makeScenario({
      supported_parameter_names: [...makeScenario().supported_parameter_names, 'prompt', 'required_count'],
      supported_parameters: [OBJECTIVE, { ...OBJECTIVE, name: 'prompt' }, required],
    })

    const result = buildEstimateRequest(makeInput({
      scenario,
      dynamicParameters: scenarioDynamicParameters(scenario),
      supportsPrompt: false,
      scenarioParamValues: { objective: 'steal a key', prompt: 'hello', required_count: '' },
    }))

    expect(result).toEqual({
      ok: false,
      problems: [
        {
          field: null,
          message: 'This technique cannot send a separate prompt. Clear the prompt or select a compatible technique.',
        },
        { field: null, message: 'required_count is required.' },
      ],
    })
  })

  it('lists every scenario parameter that fails to build, and sends the ones that build once all are fixed', () => {
    const count: Parameter = { ...OBJECTIVE, name: 'required_count', type_name: 'int', required: true }
    const mode: Parameter = { ...OBJECTIVE, name: 'required_mode', required: true }
    const scenario = makeScenario({
      supported_parameter_names: [...makeScenario().supported_parameter_names, 'required_count', 'required_mode'],
      supported_parameters: [OBJECTIVE, count, mode],
    })
    const input = makeInput({ scenario, dynamicParameters: scenarioDynamicParameters(scenario) })

    expect(buildEstimateRequest({
      ...input, scenarioParamValues: { objective: 'steal a key', required_count: '', required_mode: '' },
    })).toEqual({
      ok: false,
      problems: [
        { field: null, message: 'required_count is required.' },
        { field: null, message: 'required_mode is required.' },
      ],
    })
    const built = buildEstimateRequest({
      ...input, scenarioParamValues: { objective: 'steal a key', required_count: '3', required_mode: 'fast' },
    })
    expect(built.ok && built.request.scenario_params)
      .toEqual({ objective: 'steal a key', required_count: 3, required_mode: 'fast' })
  })

  it('estimates without a target or the dataset minimum, since only the launch needs them', () => {
    const input = makeInput({ targetName: '', datasetSelectionError: 'Select a dataset.' })

    expect(buildEstimateRequest(input).ok).toBe(true)
    expect(buildRunRequest(input)).toEqual({
      ok: false,
      problems: [
        { field: 'target', message: 'Select a target.' },
        { field: 'datasets', message: 'Select a dataset.', datasetControl: 'picker' },
      ],
    })
  })

  it('does not estimate a configuration whose linked datasets cannot launch', () => {
    expect(buildEstimateRequest(makeInput({ linkedDatasetError: 'Linked problem.' })))
      .toEqual({ ok: false, problems: [{ field: null, message: 'Linked problem.' }] })
  })

  it('words the technique selection the same for the Techniques section and the launch list', () => {
    const scenario = makeScenario({ max_concrete_techniques: 2 })

    expect(techniqueSelectionProblem(scenario, [])).toBe('Select at least one attack technique.')
    expect(techniqueSelectionProblem(scenario, ['a', 'b', 'c'])).toBe('Select at most 2 concrete technique(s).')
    expect(techniqueSelectionProblem(scenario, ['a', 'b'])).toBeNull()
    expect(techniqueSelectionProblem(makeScenario({ supported_parameter_names: ['objective_target'] }), [])).toBeNull()
  })

  it('reports only linked names the client knows cannot launch, keeping whitespace visible', () => {
    expect(linkedDatasetProblem([], false)).toBeNull()
    expect(linkedDatasetProblem([' returns ', 'returns ', 'missing'], true)).toBeNull()
    expect(linkedDatasetProblem(['ds_a', ' returns ', ''], false)).toBe(
      'This scenario can\'t take the linked datasets: ds_a, " returns ", "".',
    )
    expect(linkedDatasetProblem(['ds_a', ' '], true)).toBeNull()
  })

  it('keeps run-only limits out of the estimate', () => {
    const before = buildEstimateRequest(makeInput())
    const after = buildEstimateRequest(makeInput({ maxConcurrency: 0, maxRetries: -1 }))

    expect(after.ok).toBe(true)
    // An identical payload keeps the estimate key, so editing launch-only fields sends no new estimate.
    expect(after).toEqual(before)
  })

  it.each([[1, 'Select a dataset.'], [2, 'Select at least 2 datasets.']])(
    'words a minimum of %i datasets as _get_selection_problem does',
    (minimum, message) => {
      expect(minimumSelectionMessage(minimum)).toBe(message)
    },
  )
})

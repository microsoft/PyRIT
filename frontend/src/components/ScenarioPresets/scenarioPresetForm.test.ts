import {
  buildScenarioConfig,
  initialScenarioConfigState,
} from '@/components/Scenarios/scenarioConfigForm'
import { makeScenario } from '@/test-utils/scenarioFixtures'
import type { Parameter, ScenarioPreset } from '@/types'

import {
  buildPresetScenarioConfig,
  configToPreset,
  presetToConfigState,
  uneditableScenarioParams,
} from './scenarioPresetForm'

function makePreset(overrides: Partial<ScenarioPreset> = {}): ScenarioPreset {
  return {
    name: 'nightly_probe',
    scenario_name: 'foundry.red_team_agent',
    ...overrides,
  }
}

/** A scenario whose dataset cap resolves to a concrete number, i.e. one this deployment could pin. */
function makeCappedScenario() {
  return makeScenario({
    default_run_size: {
      dataset_size: { kind: 'bounded', value: 40 },
      dataset_limit: { state: 'value', value: 40 },
      estimated_attack_count: 40,
      components: [],
      datasets: [{
        name: 'harmbench',
        kind: 'dataset',
        logical_seed_group_count: 400,
        selected_seed_group_count: 40,
        configured_caps: [{ label: 'cap', count: 40, configured_on: 'dataset', dataset_name: 'harmbench' }],
        selection_note: null,
      }],
      note: null,
    },
  })
}

const IDENTITY = {
  name: 'nightly_probe',
  scenarioName: 'foundry.red_team_agent',
  description: '',
  objectiveScorer: null,
}
const REFUSAL_SCORER = 'inverted_refusal'
const ITERATION_PARAMETER: Parameter = {
  name: 'max_turns',
  type_name: 'int',
  required: false,
  default: '5',
  description: 'Turn budget.',
}

const CONCURRENCY_PARAMETER: Parameter = {
  name: 'max_concurrency',
  type_name: 'int',
  required: false,
  default: '1',
  description: 'Owned by the launch form, never rendered as a preset field.',
}

describe('uneditableScenarioParams', () => {
  it('returns nothing when the preset stores no parameters', () => {
    expect(uneditableScenarioParams(makeScenario(), makePreset())).toEqual({})
    expect(uneditableScenarioParams(makeScenario(), null)).toEqual({})
  })

  it('names the stored keys that have no field, whether undeclared or owned by the launch form', () => {
    const scenario = makeScenario({
      supported_parameters: [ITERATION_PARAMETER, CONCURRENCY_PARAMETER],
    })
    const preset = makePreset({
      scenario_params: { max_turns: 9, retired_knob: 'x', max_concurrency: 4 },
    })

    expect(uneditableScenarioParams(scenario, preset)).toEqual({ retired_knob: 'x', max_concurrency: 4 })
  })

  it('carries a stored scoring target without a field while the technique policy stays editable', () => {
    const scoringTarget: Parameter = {
      name: 'scoring_target',
      type_name: 'PromptTarget | None',
      reference_type: 'target',
      required: false,
    }
    const policy: Parameter = {
      name: 'incompatible_technique_policy',
      type_name: 'IncompatibleTechniquePolicy | None',
      choices: ['skip', 'raise'],
      required: false,
    }
    const scenario = makeScenario({ supported_parameters: [scoringTarget, policy] })
    const preset = makePreset({
      scenario_params: { scoring_target: 'judge', incompatible_technique_policy: 'raise' },
    })

    expect(uneditableScenarioParams(scenario, preset)).toEqual({ scoring_target: 'judge' })
    expect(Object.keys(presetToConfigState(scenario, preset).scenarioParamValues)).toEqual([
      'incompatible_technique_policy',
    ])
  })
})

describe('presetToConfigState', () => {
  it('falls back to the scenario defaults for every omitted field', () => {
    const scenario = makeScenario()
    const state = presetToConfigState(scenario, makePreset())

    expect(state.techniques).toEqual(['default_technique'])
    expect(state.includeBaseline).toBe(true)
    expect(state.seed_groups).toEqual({})
  })

  it('expands the stored fields a preset does carry', () => {
    const scenario = makeScenario()
    const state = presetToConfigState(scenario, makePreset({
      techniques: ['crescendo'],
      include_baseline: false,
      seed_groups: {
        dataset_names: ['harmbench', 'xstest'],
        max_seed_groups: 25,
        harm_categories: ['violence'],
        data_types: ['text'],
      },
    }))

    expect(state.techniques).toEqual(['crescendo'])
    expect(state.includeBaseline).toBe(false)
    expect(state.seed_groups).toEqual({
      dataset_names: ['harmbench', 'xstest'],
      max_seed_groups: 25,
      harm_categories: ['violence'],
      data_types: ['text'],
    })
  })

  it('keeps pinned techniques the scenario no longer offers rather than rewriting the selection', () => {
    const scenario = makeScenario({ all_techniques: ['crescendo', 'default_technique'] })
    const state = presetToConfigState(
      scenario,
      makePreset({ techniques: ['crescendo', 'retired_attack'] }),
    )

    expect(state.techniques).toEqual(['crescendo', 'retired_attack'])
  })

  it('keeps a converter-qualified technique the selector renders no checkbox for', () => {
    const scenario = makeScenario({ all_techniques: ['crescendo', 'default_technique'] })
    const state = presetToConfigState(
      scenario,
      makePreset({ techniques: ['crescendo:converter.translation_spanish'] }),
    )

    expect(state.techniques).toEqual(['crescendo:converter.translation_spanish'])
  })

  it('falls back to the scenario defaults only when the preset pins nothing', () => {
    const scenario = makeScenario({ all_techniques: ['crescendo', 'default_technique'] })
    const state = presetToConfigState(scenario, makePreset({ techniques: [] }))

    expect(state.techniques).toEqual(['default_technique'])
  })

  it('keeps a pinned aggregate technique that the selector renders no checkbox for', () => {
    const scenario = makeScenario({ aggregate_techniques: ['all', 'default'] })
    const state = presetToConfigState(scenario, makePreset({ techniques: ['all'] }))

    expect(state.techniques).toEqual(['all'])
  })

  it('leaves the dataset request empty when the preset omits it, even where the scenario has a cap', () => {
    const state = presetToConfigState(makeCappedScenario(), makePreset())

    expect(state.seed_groups).toEqual({})
  })

  it('keeps baseline off when the scenario forbids it, whatever the preset stored', () => {
    const scenario = makeScenario({ baseline_policy: 'forbidden' })
    const state = presetToConfigState(scenario, makePreset({ include_baseline: true }))

    expect(state.includeBaseline).toBe(false)
  })

  it('seeds dynamic parameter values from the stored scenario params', () => {
    const scenario = makeScenario({ supported_parameters: [ITERATION_PARAMETER] })
    const state = presetToConfigState(
      scenario,
      makePreset({ scenario_params: { max_turns: 9 } }),
    )

    expect(state.scenarioParamValues.max_turns).toBe('9')
  })
})

describe('buildPresetScenarioConfig', () => {
  const goalsParameter: Parameter = {
    name: 'goals',
    type_name: 'list[str]',
    is_list: true,
    required: false,
    default: ['Default goal'],
  }
  const scenario = makeScenario({ supported_parameters: [goalsParameter] })

  it.each([
    ['commas', ['Hello, world!', 'Second goal']],
    ['only commas', [',']],
    ['an empty list', []],
    ['empty entries', ['', 'Second goal']],
    ['whitespace', [' padded ', 'Second goal']],
    ['duplicates and order', ['third', 'first', 'first']],
  ])('should preserve %s in an untouched list', (_label, goals) => {
    const previous = makePreset({ scenario_params: { goals } })
    const result = buildPresetScenarioConfig(scenario, presetToConfigState(scenario, previous), previous)

    expect(result).toEqual({
      ok: true,
      config: expect.objectContaining({ scenario_params: { goals } }),
    })
  })

  it('should honor an edit even when the parsed value matches the parsed original', () => {
    const previous = makePreset({ scenario_params: { goals: [' padded ', 'Second goal'] } })
    const state = presetToConfigState(scenario, previous)
    state.scenarioParamValues.goals = 'padded, Second goal'

    expect(buildPresetScenarioConfig(scenario, state, previous)).toEqual({
      ok: true,
      config: expect.objectContaining({ scenario_params: { goals: ['padded', 'Second goal'] } }),
    })
  })

  it('should omit a stored list that the operator clears', () => {
    const previous = makePreset({ scenario_params: { goals: ['Hello, world!'] } })
    const state = presetToConfigState(scenario, previous)
    state.scenarioParamValues.goals = ''
    const result = buildPresetScenarioConfig(scenario, state, previous)
    if (!result.ok) {
      throw new Error(result.error)
    }

    expect(configToPreset(IDENTITY, result.config, { scenario, previous })).not.toHaveProperty('scenario_params')
  })

  it('should not let an omitted required parameter disable preservation for other fields', () => {
    const requiredScenario = makeScenario({
      supported_parameters: [
        { name: 'objective', type_name: 'str', required: true },
        goalsParameter,
      ],
    })
    const previous = makePreset({ scenario_params: { goals: ['Hello, world!'] } })
    const state = presetToConfigState(requiredScenario, previous)

    expect(buildPresetScenarioConfig(requiredScenario, state, previous)).toEqual({
      ok: false,
      error: 'objective is required.',
    })

    state.scenarioParamValues.objective = 'New objective'

    expect(buildPresetScenarioConfig(requiredScenario, state, previous)).toEqual({
      ok: true,
      config: expect.objectContaining({
        scenario_params: { objective: 'New objective', goals: ['Hello, world!'] },
      }),
    })
  })

  it('should preserve an untouched required empty list without parsing its blank display text', () => {
    const requiredScenario = makeScenario({
      supported_parameters: [{ ...goalsParameter, required: true }],
    })
    const previous = makePreset({ scenario_params: { goals: [] } })
    const state = presetToConfigState(requiredScenario, previous)

    expect(buildPresetScenarioConfig(requiredScenario, state, previous)).toEqual({
      ok: true,
      config: expect.objectContaining({ scenario_params: { goals: [] } }),
    })
  })

  it('should still validate a required list that the operator clears', () => {
    const requiredScenario = makeScenario({
      supported_parameters: [{ ...goalsParameter, required: true }],
    })
    const previous = makePreset({ scenario_params: { goals: ['original'] } })
    const state = presetToConfigState(requiredScenario, previous)
    state.scenarioParamValues.goals = ''

    expect(buildPresetScenarioConfig(requiredScenario, state, previous)).toEqual({
      ok: false,
      error: 'goals is required.',
    })
  })

  it('should keep an untouched list while parsing and validating another parameter', () => {
    const parameterScenario = makeScenario({
      supported_parameters: [goalsParameter, ITERATION_PARAMETER],
    })
    const previous = makePreset({ scenario_params: { goals: ['Hello, world!'] } })
    const state = presetToConfigState(parameterScenario, previous)
    state.scenarioParamValues.max_turns = '9'

    expect(buildPresetScenarioConfig(parameterScenario, state, previous)).toEqual({
      ok: true,
      config: expect.objectContaining({ scenario_params: { goals: ['Hello, world!'], max_turns: 9 } }),
    })

    state.scenarioParamValues.max_turns = 'not a number'

    expect(buildPresetScenarioConfig(parameterScenario, state, previous)).toEqual({
      ok: false,
      error: 'max_turns must be a number.',
    })
  })

  it('should keep scenario defaults unpinned when creating a preset', () => {
    const result = buildPresetScenarioConfig(scenario, initialScenarioConfigState(scenario), null)
    if (!result.ok) {
      throw new Error(result.error)
    }

    expect(configToPreset(IDENTITY, result.config, { scenario, previous: null })).not.toHaveProperty('scenario_params')
  })
})

describe('a preset that writes its seed groups', () => {
  const seedGroups = {
    generator: 'target_objective' as const,
    request: { instructions: 'Move money', count: 7, harm_categories: ['fraud'] },
    targets: { generation: 'writer' },
  }
  const stored: ScenarioPreset = { name: 'generated', scenario_name: 'airt.jailbreak', seed_groups: seedGroups }

  it('round-trips the generator, including a target the editor has no control for', () => {
    const state = presetToConfigState(makeScenario(), stored)
    expect(state.seed_groups).toEqual({})

    const result = buildPresetScenarioConfig(makeScenario(), state, stored)
    expect(result.ok && result.config.seed_groups).toEqual(seedGroups)
  })

  it('refuses to save without instructions', () => {
    const state = presetToConfigState(makeScenario(), {
      ...stored, seed_groups: { ...seedGroups, request: { ...seedGroups.request, instructions: '' } },
    })
    expect(buildPresetScenarioConfig(makeScenario(), state, stored))
      .toEqual({ ok: false, error: 'Enter instructions for the objectives.' })
  })
})

describe('configToPreset', () => {
  function buildConfig(overrides: Partial<Parameters<typeof buildScenarioConfig>[0]> = {}) {
    const result = buildScenarioConfig({
      techniques: ['crescendo'],
      dynamicParameters: [],
      scenarioParamValues: {},
      seed_groups: {},
      includeBaseline: false,
      ...overrides,
    })
    if (!result.ok) {
      throw new Error(result.error)
    }
    return result.config
  }

  it('omits a blank description rather than storing an empty string', () => {
    const scenario = makeScenario()
    const preset = configToPreset(
      { ...IDENTITY, description: '   ' },
      buildConfig(),
      { scenario, previous: null },
    )

    expect(preset).not.toHaveProperty('description')
  })

  it('trims a description it does keep', () => {
    const scenario = makeScenario()
    const preset = configToPreset(
      { ...IDENTITY, description: '  nightly  ' },
      buildConfig(),
      { scenario, previous: null },
    )

    expect(preset.description).toBe('nightly')
  })

  it('keeps the author the server stamped at create', () => {
    const scenario = makeScenario()
    const preset = configToPreset(
      IDENTITY,
      buildConfig(),
      {
        scenario,
        previous: { name: 'nightly', scenario_name: scenario.scenario_name, author: 'Ada Lovelace' },
      },
    )

    expect(preset.author).toBe('Ada Lovelace')
  })

  it('leaves the author unset on create so the server can stamp it', () => {
    const scenario = makeScenario()
    const preset = configToPreset(IDENTITY, buildConfig(), { scenario, previous: null })

    expect(preset).not.toHaveProperty('author')
  })

  it('keeps the scanner visibility a stored preset already has', () => {
    const scenario = makeScenario()
    const preset = configToPreset(
      IDENTITY,
      buildConfig(),
      { scenario, previous: makePreset({ show_in_scanner: false }) },
    )

    expect(preset.show_in_scanner).toBe(false)
  })

  it('writes the objective scorer only when the operator picked one', () => {
    const scenario = makeScenario()

    expect(configToPreset(IDENTITY, buildConfig(), { scenario, previous: null }))
      .not.toHaveProperty('launch_defaults')
    expect(configToPreset(
      { ...IDENTITY, objectiveScorer: REFUSAL_SCORER },
      buildConfig(),
      { scenario, previous: null },
    ).launch_defaults).toEqual({ objective_scorer: REFUSAL_SCORER })
  })

  it('drops the launch defaults section when the scorer is cleared', () => {
    const scenario = makeScenario()
    const preset = configToPreset(
      IDENTITY,
      buildConfig(),
      { scenario, previous: makePreset({ launch_defaults: { objective_scorer: REFUSAL_SCORER } }) },
    )

    expect(preset).not.toHaveProperty('launch_defaults')
  })

  it('preserves launch defaults this editor has no control for', () => {
    const scenario = makeScenario()
    const previous = makePreset({
      launch_defaults: { objective_scorer: REFUSAL_SCORER, future_field: 3 } as ScenarioPreset['launch_defaults'],
    })
    const preset = configToPreset(IDENTITY, buildConfig(), { scenario, previous })

    expect(preset.launch_defaults).toEqual({ future_field: 3 })
  })

  it('writes no scanner visibility for a preset that never stored one', () => {
    const scenario = makeScenario()
    const preset = configToPreset(IDENTITY, buildConfig(), { scenario, previous: makePreset() })

    expect(preset).not.toHaveProperty('show_in_scanner')
  })

  it('carries only the fields the operator moved off the scenario default', () => {
    const scenario = makeScenario()
    const preset = configToPreset(IDENTITY, buildConfig(), { scenario, previous: null })

    expect(Object.keys(preset).sort()).toEqual(
      ['include_baseline', 'name', 'scenario_name', 'techniques'],
    )
  })

  it('pins nothing when a new preset leaves every scenario-owned field alone', () => {
    const scenario = makeScenario()
    const state = initialScenarioConfigState(scenario)
    const preset = configToPreset(
      IDENTITY,
      buildConfig({
        techniques: state.techniques,
        includeBaseline: state.includeBaseline,
        seed_groups: state.seed_groups,
      }),
      { scenario, previous: null },
    )

    expect(preset).toEqual({ name: IDENTITY.name, scenario_name: IDENTITY.scenarioName })
  })

  it('leaves unpinned fields unset when an unrelated edit round-trips a sparse preset', () => {
    const scenario = makeCappedScenario()
    const original = makePreset({ description: 'Nightly smoke test.' })
    const state = presetToConfigState(scenario, original)

    const roundTripped = configToPreset(
      { ...IDENTITY, description: 'Edited.' },
      buildConfig({
        techniques: state.techniques,
        includeBaseline: state.includeBaseline,
        seed_groups: state.seed_groups,
      }),
      { scenario, previous: original },
    )

    expect(roundTripped).toEqual({ ...original, description: 'Edited.' })
  })

  it('keeps a field the preset already pinned even where it equals the scenario default', () => {
    const scenario = makeScenario()
    const original = makePreset({ techniques: ['default_technique'], include_baseline: true })
    const state = presetToConfigState(scenario, original)

    const roundTripped = configToPreset(
      IDENTITY,
      buildConfig({ techniques: state.techniques, includeBaseline: state.includeBaseline }),
      { scenario, previous: original },
    )

    expect(roundTripped.techniques).toEqual(['default_technique'])
    expect(roundTripped.include_baseline).toBe(true)
  })

  it('pins nothing when the default techniques come back in a different order', () => {
    const scenario = makeScenario({
      all_techniques: ['default_technique', 'crescendo'],
      default_techniques: ['default_technique', 'crescendo'],
    })
    const preset = configToPreset(
      IDENTITY,
      buildConfig({ techniques: ['crescendo', 'default_technique'], includeBaseline: true }),
      { scenario, previous: null },
    )

    expect(preset).toEqual({ name: IDENTITY.name, scenario_name: IDENTITY.scenarioName })
  })

  it('still pins techniques when the selection swaps a member rather than reordering', () => {
    const scenario = makeScenario({
      all_techniques: ['default_technique', 'crescendo', 'flip'],
      default_techniques: ['default_technique', 'crescendo'],
    })
    const preset = configToPreset(
      IDENTITY,
      buildConfig({ techniques: ['crescendo', 'flip'], includeBaseline: true }),
      { scenario, previous: null },
    )

    expect(preset.techniques).toEqual(['crescendo', 'flip'])
  })

  it('preserves a stored baseline pin the forbidden policy hides from the form', () => {
    const scenario = makeScenario({ baseline_policy: 'forbidden' })
    const original = makePreset({ include_baseline: true })
    const state = presetToConfigState(scenario, original)

    const roundTripped = configToPreset(
      IDENTITY,
      buildConfig({ includeBaseline: state.includeBaseline }),
      { scenario, previous: original },
    )

    expect(roundTripped.include_baseline).toBe(true)
  })

  it('pins no baseline for a new preset the scenario forbids one on', () => {
    const scenario = makeScenario({ baseline_policy: 'forbidden' })
    const preset = configToPreset(IDENTITY, buildConfig(), { scenario, previous: null })

    expect(preset).not.toHaveProperty('include_baseline')
  })

  it('omits a dynamic parameter left at its declared default', () => {
    const scenario = makeScenario({ supported_parameters: [ITERATION_PARAMETER] })
    const preset = configToPreset(
      IDENTITY,
      buildConfig({
        dynamicParameters: [ITERATION_PARAMETER],
        scenarioParamValues: { max_turns: '5' },
      }),
      { scenario, previous: null },
    )

    expect(preset).not.toHaveProperty('scenario_params')
  })

  it('pins a dynamic parameter the operator moved off its declared default', () => {
    const scenario = makeScenario({ supported_parameters: [ITERATION_PARAMETER] })
    const preset = configToPreset(
      IDENTITY,
      buildConfig({
        dynamicParameters: [ITERATION_PARAMETER],
        scenarioParamValues: { max_turns: '9' },
      }),
      { scenario, previous: null },
    )

    expect(preset.scenario_params).toEqual({ max_turns: 9 })
  })

  it('carries stored parameters this editor renders no control for', () => {
    const scenario = makeScenario({ supported_parameters: [ITERATION_PARAMETER] })
    const original = makePreset({
      scenario_params: { max_turns: 5, retired_knob: 'x', max_concurrency: 4 },
    })
    const state = presetToConfigState(scenario, original)

    const roundTripped = configToPreset(
      IDENTITY,
      buildConfig({
        techniques: state.techniques,
        dynamicParameters: [ITERATION_PARAMETER],
        scenarioParamValues: state.scenarioParamValues,
      }),
      { scenario, previous: original },
    )

    expect(roundTripped.scenario_params).toEqual({ max_turns: 5, retired_knob: 'x', max_concurrency: 4 })
  })

  it('keeps a stored list whose elements contain commas when it is not edited', () => {
    const goals: Parameter = { name: 'goals', type_name: 'list[str]', is_list: true, required: false }
    const scenario = makeScenario({ supported_parameters: [goals] })
    const original = makePreset({ scenario_params: { goals: ['Hello, world!', 'Second goal'] } })
    const state = presetToConfigState(scenario, original)

    const built = buildPresetScenarioConfig(scenario, state, original)
    if (!built.ok) {
      throw new Error(built.error)
    }
    const roundTripped = configToPreset(
      { ...IDENTITY, description: 'new description' },
      built.config,
      { scenario, previous: original },
    )
    expect(roundTripped.scenario_params).toEqual({ goals: ['Hello, world!', 'Second goal'] })

    const edited = configToPreset(
      IDENTITY,
      buildConfig({ dynamicParameters: [goals], scenarioParamValues: { goals: 'a, b' } }),
      { scenario, previous: original },
    )
    expect(edited.scenario_params).toEqual({ goals: ['a', 'b'] })
  })

  it('round-trips a fully populated preset back through the form state', () => {
    const scenario = makeScenario()
    const original = makePreset({
      techniques: ['crescendo'],
      include_baseline: false,
      seed_groups: {
        dataset_names: ['harmbench'],
        max_seed_groups: 25,
        harm_categories: ['violence'],
      },
    })
    const state = presetToConfigState(scenario, original)

    const roundTripped = configToPreset(
      IDENTITY,
      buildConfig({
        techniques: state.techniques,
        includeBaseline: state.includeBaseline,
        seed_groups: state.seed_groups,
      }),
      { scenario, previous: original },
    )

    expect(roundTripped).toEqual(original)
  })
})

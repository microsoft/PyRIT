import { makeScenario } from '@/test-utils/scenarioFixtures'
import type { ScenarioDatasetSettings, SeedGroupQuery } from '@/types'

import {
  datasetHasProvider, datasetNameWithOrigin, datasetSize, datasetsNeedingImport, datasetTotalLimit,
  queriedDatasetNames, scenarioDatasetDefaults,
} from './datasetPresentation'

const SETTINGS: ScenarioDatasetSettings = {
  required_datasets: [], dataset_names: ['stored', 'fresh'], harm_categories: [], data_types: [], max_seed_groups: 'all',
}

const DATASET = {
  name: 'sample', dataset_name: 'sample', loaded: true, provider_available: false,
  seed_group_count: 1, seed_pieces: 1, objectives: 1, objective_rows: 1, prompt_rows: 0, attached_prompts: null,
  seed_types: ['objective' as const], modalities: [], harm_categories: [], has_unlabeled_harm_categories: false,
}

describe('datasetTotalLimit', () => {
  it.each<[SeedGroupQuery, number | 'all']>([
    [{}, 5],
    [{ max_seed_groups: null }, 5],
    [{ max_seed_groups: 3 }, 3],
    [{ max_seed_groups: 'all' }, 'all'],
  ])('resolves %j against the current defaults', (query: SeedGroupQuery, expected: number | 'all') => {
    expect(datasetTotalLimit(query, { ...SETTINGS, max_seed_groups: 5 })).toBe(expected)
  })
})

describe('queriedDatasetNames', () => {
  const settings = { ...SETTINGS, required_datasets: ['required'] }

  it.each<[SeedGroupQuery, string[]]>([
    [{}, ['required', 'stored', 'fresh']],
    [{ dataset_names: null }, ['required', 'stored', 'fresh']],
    [{ dataset_names: ['other', 'required'] }, ['required', 'other']],
    [{ dataset_names: [] }, ['required']],
  ])('reads the required datasets and those of %j', (query: SeedGroupQuery, expected: string[]) => {
    expect(queriedDatasetNames(query, settings)).toEqual(expected)
  })
})

describe('scenarioDatasetDefaults', () => {
  const listed = { ...SETTINGS, required_datasets: ['python_names', 'rust_names'] }
  const unsized = makeScenario({ dataset_defaults: listed })
  const estimateThatReads = (required: string[]) => ({
    ...unsized.default_run_size, dataset_defaults: listed, effective_datasets: { ...SETTINGS, required_datasets: required },
  })
  const scenario = { ...unsized, default_run_size: estimateThatReads(['rust_names']) }

  it('requires what the estimated run reads, or else what the default run does', () => {
    expect(scenarioDatasetDefaults(scenario, estimateThatReads(['python_names'])))
      .toEqual({ ...SETTINGS, required_datasets: ['python_names'] })
    expect(scenarioDatasetDefaults(scenario)).toEqual({ ...SETTINGS, required_datasets: ['rust_names'] })
  })

  it('requires everything the scenario lists when no run says what it reads', () => {
    expect(scenarioDatasetDefaults(unsized)).toEqual(listed)
  })
})

describe('datasetNameWithOrigin', () => {
  it.each([
    ['local', 'Local files'], ['remote', 'Remote provider'], ['generated', 'Generated'], ['user', 'User'],
  ])('displays recorded %s origin with the catalog label', (origin, label) => {
    expect(datasetNameWithOrigin('sample', { ...DATASET, origins: [origin] })).toBe(`sample (${label})`)
  })
  it('does not guess the origin of an unloaded dataset', () => {
    expect(datasetNameWithOrigin('sample', undefined)).toBe('sample (Unknown)')
  })
})

describe('datasetSize', () => {
  it('counts a loaded dataset in seed groups', () => {
    expect(datasetSize(DATASET)).toBe('1 seed group')
    expect(datasetSize({ ...DATASET, seed_group_count: 1200 })).toBe('1,200 seed groups')
  })

  it('says whether a dataset without a count is loaded', () => {
    expect(datasetSize({ ...DATASET, seed_group_count: null })).toBe('Loaded')
    expect(datasetSize({ ...DATASET, loaded: false })).toBe('Not loaded')
    expect(datasetSize(undefined)).toBe('Not loaded')
  })
})

describe('datasetsNeedingImport', () => {
  it('names the datasets that are neither stored nor provided, once the listing is ready', () => {
    const missing = { ...DATASET, name: 'missing', loaded: false }
    const provided = { ...DATASET, name: 'provided', loaded: false, provider_available: true }
    const names = ['sample', 'missing', 'provided', 'unlisted']

    expect(datasetsNeedingImport(names, [DATASET, missing, provided], true)).toEqual(['missing', 'unlisted'])
    expect(datasetsNeedingImport(names, [DATASET, missing, provided], false)).toEqual([])
    expect(datasetHasProvider(provided)).toBe(true)
  })
})

import type { ScenarioDatasetRequest, ScenarioDatasetSettings } from '@/types'

import {
  datasetCanRefresh, datasetLoadingChoice, datasetNameWithOrigin, datasetRegenerates, datasetSize, datasetTotalLimit,
  withScanLevelLoading,
} from './datasetPresentation'

const SETTINGS: ScenarioDatasetSettings = {
  sources: [
    { name: 'stored', max_size: 5, fetch: 'if_missing', configured_provider: false },
    { name: 'fresh', max_size: 5, fetch: 'always', configured_provider: true },
  ],
  max_per_dataset: 5, max_total: 'all', fetch: 'if_missing', filters: {},
}

describe('datasetTotalLimit', () => {
  it.each<[ScenarioDatasetRequest, number | 'all']>([
    [{}, 5],
    [{ max_total: null }, 5],
    [{ max_total: 'default' }, 5],
    [{ max_total: 3 }, 3],
    [{ max_total: 'all' }, 'all'],
  ])('resolves %j against the current defaults', (request: ScenarioDatasetRequest, expected: number | 'all') => {
    expect(datasetTotalLimit(request, { ...SETTINGS, max_total: 5 })).toBe(expected)
  })
})

describe('datasetNameWithOrigin', () => {
  it.each([
    ['local', 'Local files'], ['remote', 'Remote provider'], ['generated', 'Generated'], ['user', 'User'],
  ])('displays recorded %s origin with the catalog label', (origin, label) => {
    expect(datasetNameWithOrigin('sample', {
      name: 'sample', dataset_name: 'sample', loaded: true, provider_available: false,
      origins: [origin], seed_group_count: 1, seed_pieces: 1, objectives: 1, objective_rows: 1, prompt_rows: 0,
      attached_prompts: null, seed_types: ['objective'], modalities: [], harm_categories: [],
      has_unlabeled_harm_categories: false,
    })).toBe(`sample (${label})`)
  })
  it('does not guess the origin of an unloaded dataset', () => {
    expect(datasetNameWithOrigin('sample', undefined)).toBe('sample (Unknown)')
  })
})

describe('datasetSize', () => {
  const dataset = {
    name: 'sample', dataset_name: 'sample', loaded: true, provider_available: false,
    seed_group_count: 1, seed_pieces: 1, objectives: 1, objective_rows: 1, prompt_rows: 0, attached_prompts: null,
    seed_types: ['objective' as const], modalities: [], harm_categories: [], has_unlabeled_harm_categories: false,
  }
  it('counts a loaded dataset in seed groups without a limit', () => {
    expect(datasetSize(dataset, 'all')).toBe('1 seed group')
    expect(datasetSize({ ...dataset, seed_group_count: 1200 }, 'all')).toBe('1,200 seed groups')
  })
})

describe('datasetLoadingChoice', () => {
  it.each<[ScenarioDatasetRequest, 'if_missing' | 'always']>([
    [{}, 'if_missing'],
    [{ fetch: null }, 'if_missing'],
    [{ fetch: 'default' }, 'if_missing'],
    [{ fetch: 'never' }, 'if_missing'],
    [{ fetch: 'if_missing' }, 'if_missing'],
    [{ sources: [{ name: 'fresh', fetch: 'always' }] }, 'if_missing'],
    [{ fetch: 'always' }, 'always'],
  ])('shows %j as %s', (request: ScenarioDatasetRequest, expected: 'if_missing' | 'always') => {
    expect(datasetLoadingChoice(request, SETTINGS)).toBe(expected)
  })

  it.each<[ScenarioDatasetRequest, 'if_missing' | 'always']>([
    [{}, 'always'],
    [{ fetch: null }, 'always'],
    [{ fetch: 'default' }, 'always'],
    [{ fetch: 'if_missing' }, 'if_missing'],
    [{ fetch: 'never' }, 'if_missing'],
  ])('shows %j under a scenario default of always as %s', (request: ScenarioDatasetRequest, expected: 'if_missing' | 'always') => {
    expect(datasetLoadingChoice(request, { ...SETTINGS, fetch: 'always' })).toBe(expected)
  })
})

describe('withScanLevelLoading', () => {
  it('drops per-source policies and reads never as Cached, keeping every other setting', () => {
    expect(withScanLevelLoading({
      fetch: 'never', max_total: 3, filters: { harm_categories: ['hate'] },
      sources: [{ name: 'stored', fetch: 'never', max_size: 2 }, { name: 'fresh', fetch: 'always' }],
    })).toEqual({
      fetch: 'if_missing', max_total: 3, filters: { harm_categories: ['hate'] },
      sources: [{ name: 'stored', max_size: 2 }, { name: 'fresh' }],
    })
  })

  it.each<ScenarioDatasetRequest>([
    {}, { fetch: 'always' }, { fetch: 'if_missing' }, { fetch: null, sources: null }, { fetch: 'default' },
  ])('keeps %j unchanged', (request: ScenarioDatasetRequest) => {
    expect(withScanLevelLoading(request)).toEqual(request)
  })
})

describe('datasetCanRefresh', () => {
  const dataset = {
    name: 'sample', dataset_name: 'sample', loaded: true, provider_available: false,
    seed_group_count: 1, seed_pieces: 1, objectives: 1, objective_rows: 1, prompt_rows: 0, attached_prompts: null,
    seed_types: ['objective' as const], modalities: [], harm_categories: [], has_unlabeled_harm_categories: false,
  }
  it('needs a registered or configured provider, or saved generation settings', () => {
    expect(datasetCanRefresh(dataset, SETTINGS.sources[0])).toBe(false)
    expect(datasetCanRefresh(undefined, undefined)).toBe(false)
    expect(datasetCanRefresh({ ...dataset, provider_available: true }, SETTINGS.sources[0])).toBe(true)
    expect(datasetCanRefresh(undefined, SETTINGS.sources[1])).toBe(true)
    expect(datasetCanRefresh({ ...dataset, regeneration_available: true }, SETTINGS.sources[0])).toBe(true)
  })

  it('regenerates only a dataset that no provider downloads', () => {
    const generated = { ...dataset, regeneration_available: true }
    expect(datasetRegenerates(generated, SETTINGS.sources[0])).toBe(true)
    expect(datasetRegenerates(dataset, SETTINGS.sources[0])).toBe(false)
    expect(datasetRegenerates({ ...generated, provider_available: true }, SETTINGS.sources[0])).toBe(false)
    expect(datasetRegenerates(generated, SETTINGS.sources[1])).toBe(false)
  })
})

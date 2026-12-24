import type { ScenarioDatasetRequest, ScenarioDatasetSettings } from '@/types'

import {
  datasetHasProvider, datasetNameWithOrigin, datasetSize, datasetTotalLimit,
} from './datasetPresentation'

const SETTINGS: ScenarioDatasetSettings = {
  sources: [
    { name: 'stored', max_size: 5, configured_provider: false },
    { name: 'fresh', max_size: 5, configured_provider: true },
  ],
  max_per_dataset: 5, max_total: 'all', filters: {},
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

describe('datasetHasProvider', () => {
  const dataset = {
    name: 'sample', dataset_name: 'sample', loaded: true, provider_available: false,
    seed_group_count: 1, seed_pieces: 1, objectives: 1, objective_rows: 1, prompt_rows: 0, attached_prompts: null,
    seed_types: ['objective' as const], modalities: [], harm_categories: [], has_unlabeled_harm_categories: false,
  }
  it('takes a registered or configured provider', () => {
    expect(datasetHasProvider(dataset, SETTINGS.sources[0])).toBe(false)
    expect(datasetHasProvider(undefined, undefined)).toBe(false)
    expect(datasetHasProvider({ ...dataset, provider_available: true }, SETTINGS.sources[0])).toBe(true)
    expect(datasetHasProvider(undefined, SETTINGS.sources[1])).toBe(true)
  })
})

import type { ScenarioConfigFormState } from '@/components/Scenarios/scenarioConfigForm'
import type { SeedGroupQuery } from '@/types'

import { presetDraftSignature, type PresetDraft } from './presetDraftSignature'

type ConfigPatch = Partial<ScenarioConfigFormState>
type DraftPatch = Partial<Omit<PresetDraft, 'config'>> & { config?: ConfigPatch | null }

const CLEAN: ScenarioConfigFormState = {
  techniques: ['crescendo'],
  includeBaseline: false,
  seed_groups: {},
  generation: null,
  scenarioParamValues: {},
}

function makeDraft({ config, ...identity }: DraftPatch = {}): PresetDraft {
  return {
    name: 'nightly_probe',
    description: 'Nightly smoke test.',
    showInScanner: true,
    objectiveScorer: null,
    scenarioName: 'foundry.red_team_agent',
    ...identity,
    config: config === null ? null : { ...CLEAN, ...config },
  }
}

function makeRequest(seedGroups: SeedGroupQuery): PresetDraft {
  return makeDraft({ config: { seed_groups: seedGroups } })
}

/** What the API returns for a preset that pinned two datasets: every field is present, each unset one as `null`. */
const RETURNED_NAMES = ['harmbench', 'xstest']
const RETURNED: SeedGroupQuery = {
  dataset_names: RETURNED_NAMES,
  harm_categories: null,
  data_types: null,
  max_seed_groups: null,
}

describe('presetDraftSignature', () => {
  describe('reads the same selection as the same draft', () => {
    it.each<[string, SeedGroupQuery, SeedGroupQuery]>([
      ['datasets in another order', RETURNED, { ...RETURNED, dataset_names: ['xstest', 'harmbench'] }],
      ['a total reset to the default', RETURNED, { dataset_names: RETURNED_NAMES }],
      ['a total typed again after a reset', { ...RETURNED, max_seed_groups: 20 },
        { dataset_names: RETURNED_NAMES, max_seed_groups: 20 }],
      ['a total that is null or left out', { max_seed_groups: null }, {}],
      ['no datasets, as an empty list or left out', { dataset_names: [], max_seed_groups: 20 }, { max_seed_groups: 20 }],
      ['no filters, as null or left out',
        { dataset_names: RETURNED_NAMES, harm_categories: null, data_types: null }, { dataset_names: RETURNED_NAMES }],
      ['filter values in another order',
        { data_types: ['text'], harm_categories: ['violence', 'hate'] },
        { harm_categories: ['hate', 'violence'], data_types: ['text'] }],
      ['query keys in another order',
        { max_seed_groups: 20, harm_categories: ['hate'], dataset_names: RETURNED_NAMES },
        { dataset_names: RETURNED_NAMES, max_seed_groups: 20, harm_categories: ['hate'] }],
    ])('%s', (_label, left, right) => {
      expect(presetDraftSignature(makeRequest(left))).toBe(presetDraftSignature(makeRequest(right)))
    })

    it.each<[string, DraftPatch, DraftPatch]>([
      ['techniques in another order', { config: { techniques: ['judge', 'crescendo'] } },
        { config: { techniques: ['crescendo', 'judge'] } }],
      ['parameter fields in another order',
        { config: { scenarioParamValues: { retries: '2', attempts: '3' } } },
        { config: { scenarioParamValues: { attempts: '3', retries: '2' } } }],
    ])('%s', (_label, left, right) => {
      expect(presetDraftSignature(makeDraft(left))).toBe(presetDraftSignature(makeDraft(right)))
    })
  })

  describe('reads a different selection as an edit', () => {
    it.each<[string, SeedGroupQuery, SeedGroupQuery]>([
      ['a pinned dataset', { dataset_names: ['harmbench'] }, {}],
      ['another dataset', { dataset_names: ['xstest'] }, { dataset_names: ['harmbench'] }],
      ['a total', { max_seed_groups: 20 }, {}],
      ['all available against the default', { max_seed_groups: 'all' }, {}],
      ['a filter', { harm_categories: ['hate'] }, {}],
      ['a filter value removed', { harm_categories: ['hate'] }, { harm_categories: ['hate', 'violence'] }],
      ['an empty filter list, which overrides a default subset', { harm_categories: [] }, {}],
    ])('%s', (_label, left, right) => {
      expect(presetDraftSignature(makeRequest(left))).not.toBe(presetDraftSignature(makeRequest(right)))
    })

    it.each<[string, DraftPatch, DraftPatch]>([
      ['a technique', { config: { techniques: ['crescendo', 'judge'] } }, { config: { techniques: ['crescendo'] } }],
      ['an ordered parameter list',
        { config: { scenarioParamValues: { tags: ['b', 'a'] } } }, { config: { scenarioParamValues: { tags: ['a', 'b'] } } }],
      ['a parameter', { config: { scenarioParamValues: { attempts: '3' } } },
        { config: { scenarioParamValues: { attempts: '5' } } }],
      ['the baseline', { config: { includeBaseline: true } }, { config: { includeBaseline: false } }],
      ['no configuration against one', { config: null }, {}],
      ['the name', { name: 'other' }, {}],
      ['the description', { description: 'Other.' }, {}],
      ['the scanner switch', { showInScanner: false }, {}],
      ['the scenario', { scenarioName: 'other' }, {}],
    ])('%s', (_label, left, right) => {
      expect(presetDraftSignature(makeDraft(left))).not.toBe(presetDraftSignature(makeDraft(right)))
    })
  })
})

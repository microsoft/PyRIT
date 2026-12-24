import type { AgentScanEstimate, ScenarioDatasetSettings } from '@/types'

import { describeScanEstimate, describeScanReview } from './agentScanProposal'

const BASE = { scenario_name: 'airt.jailbreak', target_name: 'chat' }
const DATASETS: ScenarioDatasetSettings = { sources: [], max_per_dataset: 'all', max_total: 'all', filters: {} }
const ESTIMATE: AgentScanEstimate = {
  status: 'exact', estimated_attack_count: 4, effective_datasets: DATASETS,
  components: [
    { label: 'crescendo', count: 2, is_baseline: false, note: null },
    { label: 'Baseline', count: 2, is_baseline: true, note: null },
  ],
}

describe('describeScanReview', () => {
  it('should show only the scenario and target when there is no estimate to read', () => {
    expect(describeScanReview({ scenario_name: 'airt.jailbreak' })).toEqual([
      ['Scenario', 'airt.jailbreak'],
      ['Target', 'Not set'],
    ])
  })

  it('should show the other roles and the Operation the request names', () => {
    const request = {
      ...BASE, adversarial_target_name: 'red', scoring_target_name: 'judge-chat', operation_id: 'op-1',
      objective_scorer: { registry_name: 'refusal', identifier_hash: 'h' },
    }

    expect(describeScanReview(request).slice(2)).toEqual([
      ['Adversarial target', 'red'],
      ['Scoring target', 'judge-chat'],
      ['Objective scorer', 'refusal'],
      ['Operation', 'op-1'],
    ])
  })

  it('should show what the estimate resolved: each unit that runs, the objectives, and the count', () => {
    expect(describeScanReview(BASE, { estimate: ESTIMATE, max_concurrency: 10 })).toEqual([
      ['Scenario', 'airt.jailbreak'],
      ['Target', 'chat'],
      ['Runs', 'crescendo: 2 + Baseline: 2'],
      ['Objectives', 'All · 10 at a time'],
      ['Estimate', '4 attacks'],
    ])
  })

  it('should show resolved dataset limits, filters, and parameters that differ from the defaults', () => {
    const estimate: AgentScanEstimate = {
      ...ESTIMATE,
      effective_datasets: {
        sources: [
          { name: 'harmbench', max_size: 5, configured_provider: false },
          { name: 'stored', max_size: 'all', configured_provider: false },
        ],
        max_per_dataset: 3, max_total: 6, filters: { harm_categories: ['cyber', 'fraud'] },
      },
      effective_parameters: { max_turns: 4 },
    }

    const rows = describeScanReview({ ...BASE, max_concurrency: 2 }, { estimate, max_concurrency: 10 })

    expect(rows).toContainEqual(['Datasets', 'harmbench (at most 5), stored'])
    expect(rows).toContainEqual(['Objectives', '3 per dataset · 6 in total · 2 at a time'])
    expect(rows).toContainEqual(['Dataset filters', 'harm_categories: cyber, fraud'])
    expect(rows).toContainEqual(['Scenario parameters', 'max_turns: 4'])
  })
})

describe('describeScanEstimate', () => {
  const estimate = (overrides: Partial<AgentScanEstimate>): AgentScanEstimate =>
    ({ status: 'ready', estimated_attack_count: null, ...overrides })

  it.each([
    ['an exact count', estimate({ status: 'exact', estimated_attack_count: 1 }), '1 attack'],
    ['an approximate count', estimate({ status: 'approximate', estimated_attack_count: 1 }), 'About 1 attack'],
    ['a count within a range, with a note', estimate({
      estimated_attack_count: 12, minimum_attack_count: 10, maximum_attack_count: 20, note: 'Datasets fetch on start',
    }), 'About 12 attacks (10–20) · Datasets fetch on start'],
    ['only a range', estimate({ minimum_attack_count: 4, maximum_attack_count: 8 }), '4–8 attacks'],
    ['no count', estimate({ status: 'unavailable' }), 'Not estimated (unavailable)'],
  ])('should describe %s', (_case: string, value: AgentScanEstimate, text: string) => {
    expect(describeScanEstimate(value)).toBe(text)
  })
})

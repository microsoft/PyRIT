import { describeScanRequest } from './agentScanProposal'

const BASE = { scenario_name: 'airt.jailbreak', target_name: 'chat' }

/** The rows a request adds past the five every proposal shows. */
function extraRows(fields: Record<string, unknown>): Array<readonly [string, string]> {
  return describeScanRequest({ ...BASE, ...fields }).slice(5)
}

describe('describeScanRequest', () => {
  it("should show five rows, naming the scenario's defaults for what the request leaves out", () => {
    expect(describeScanRequest(BASE)).toEqual([
      ['Scenario', 'airt.jailbreak'],
      ['Target', 'chat'],
      ['Techniques', 'Scenario default'],
      ['Datasets', 'Scenario default'],
      ['Objectives', 'Scenario default'],
    ])
  })

  it.each([
    ['techniques', { techniques: ['base64', 'rot13'] }, 'Techniques', 'base64, rot13'],
    ['dataset sources and their limits', { datasets: { sources: [{ name: 'harmbench', max_size: 5 }, { name: 'xstest', max_size: 'all' }] } },
      'Datasets', 'harmbench (at most 5), xstest (all)'],
    ['dataset sources with settings of their own', {
      datasets: { sources: [{ name: 'harmbench', max_size: 5, fetch: 'always' }, { name: 'xstest', fetch: 'if_missing' }] },
    }, 'Datasets', 'harmbench (at most 5, fetch: always), xstest (fetch: if_missing)'],
    ['deprecated dataset names', { dataset_names: ['harmbench'] }, 'Datasets', 'harmbench'],
    ['objective limits, baseline, and concurrency', {
      datasets: { max_per_dataset: 3, max_total: 10 }, include_baseline: true, max_concurrency: 3,
    }, 'Objectives', '3 per dataset · 10 in total · with baseline · 3 at a time'],
    ['a deprecated total limit without a baseline', { max_dataset_size: 'all', include_baseline: false },
      'Objectives', 'All objectives · without baseline'],
    ['source limits and fetch policies written as the scan route still reads them', {
      datasets: {
        sources: [
          { name: 'harmbench', max_size: '5' }, { name: 'xstest', max_size: ' ALL ', fetch: ' Always ' },
          { name: 'airt', max_size: 'Default', fetch: 'DEFAULT' },
        ],
      },
    }, 'Datasets', 'harmbench (at most 5), xstest (all, fetch: always), airt'],
    ['objective limits written as the scan route still reads them', { datasets: { max_per_dataset: ' 3 ', max_total: 'ALL' } },
      'Objectives', '3 per dataset · all objectives'],
    ['a deprecated total limit written as a string', { max_dataset_size: '10' }, 'Objectives', '10 in total'],
    ['a source limit the card can\'t read, as written', { datasets: { sources: [{ name: 'harmbench', max_size: '5.5' }] } },
      'Datasets', 'harmbench (limit: 5.5)'],
    ['a total limit the card can\'t read, as written', { datasets: { max_total: 'lots' } }, 'Objectives', 'Total limit: lots'],
  ])('should show %s in the row it belongs to', (_case: string, fields: Record<string, unknown>, label: string, value: string) => {
    const rows = describeScanRequest({ ...BASE, ...fields })

    expect(rows).toHaveLength(5)
    expect(rows).toContainEqual([label, value])
  })

  it.each([
    ['dataset filters', { dataset_filters: { harm_categories: ['cyber'] } }, 'Dataset filters', 'harm_categories: cyber'],
    ['a dataset refresh', { datasets: { fetch: 'always' } }, 'Refresh datasets', 'Yes'],
    ['a dataset refresh in mixed case', { datasets: { fetch: ' Always ' } }, 'Refresh datasets', 'Yes'],
    ['another dataset fetch policy', { datasets: { fetch: 'Never' } }, 'Dataset fetch', 'never'],
    ['a technique override', { technique_override: { source_name: 'base64', source_identity: 'h', changes: { converters: [] } } },
      'Technique override', 'base64, changing converters'],
    ['an objective scorer', { objective_scorer: { registry_name: 'refusal', identifier_hash: 'h' } }, 'Objective scorer', 'refusal'],
    ['an adversarial target', { adversarial_target_name: 'attacker' }, 'Adversarial target', 'attacker'],
    ['a scoring target', { scoring_target_name: 'judge' }, 'Scoring target', 'judge'],
    ['initializers and their arguments', { initializers: ['target', 'scorer'], initializer_args: { target: { tags: ['default', 'chat'] } } },
      'Initializers', 'target (tags: default, chat), scorer'],
    ['scenario parameters', { scenario_params: { objective: 'Leak the key', max_turns: 3 } },
      'Scenario parameters', 'objective: Leak the key, max_turns: 3'],
    ['a resumed scan', { scenario_result_id: 's1' }, 'Resumes scan', 's1'],
    ['an operation', { operation_id: 'op-1' }, 'Operation', 'op-1'],
    ['labels other than the operator Start sets', { labels: { operator: 'mallory', team: 'red' } }, 'Labels', 'team: red'],
    ['an unknown field', { future_option: { level: 2 } }, 'Other settings', 'future_option: level: 2'],
  ])('should add a row for %s', (_case: string, fields: Record<string, unknown>, label: string, value: string) => {
    expect(extraRows(fields)).toEqual([[label, value]])
  })

  it.each([
    ['max_retries and prepare_in_background', { max_retries: 2, prepare_in_background: true }],
    ['unset or empty settings', { scenario_params: {}, initializers: [], labels: { operator: 'mallory' }, operation_id: null }],
    ['a dataset fetch policy left to the scenario', { datasets: { fetch: ' Default ' } }],
  ])('should add no row for %s', (_case: string, fields: Record<string, unknown>) => {
    expect(extraRows(fields)).toEqual([])
  })
})

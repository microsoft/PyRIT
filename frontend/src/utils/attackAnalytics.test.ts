import { ANALYTICS_NIGHTLY_ID } from '@/test-utils/analyticsFixtures'
import type { AttackAnalyticsFilter, AttackAnalyticsViewState } from '@/types'

import {
  DEFAULT_ANALYTICS_VIEW, analyticsDateRangeError, analyticsDimensionKey, analyticsFiltersKey, analyticsLegacyOperationLabel,
  analyticsOptionLabel, analyticsOptionLabelKey,
  analyticsQuery, analyticsQueryKey, analyticsStatisticsLabel, analyticsSuccessCountsLabel, analyticsValueKey, analyticsValueLabel, analyticsViewError,
  analyticsViewFromLocation, analyticsViewFromSearchParams, analyticsViewToHash, analyticsViewToSearchParams,
  appendAnalyticsDrilldown, formatAnalyticsCount, formatAnalyticsPercent, withoutAnalyticsOperationIdLabels,
} from './attackAnalytics'

describe('attack analytics view state', () => {
  const converters: AttackAnalyticsFilter = {
    dimension: { name: 'converter_type', converter_direction: 'response' },
    values: [{ kind: 'value', value: 'ConverterA' }, { kind: 'value', value: 'ConverterB' }],
    match_mode: 'any',
  }

  it('should start with every saved result, grouped by operation and default heatmap dimensions', () => {
    const restored = analyticsViewFromSearchParams(new URLSearchParams())
    expect(restored).toEqual({ view: DEFAULT_ANALYTICS_VIEW, error: null })
    expect(analyticsQuery(restored.view)).toEqual({
      filters: DEFAULT_ANALYTICS_VIEW.filters,
      group_by: { name: 'operation' }, compare_by: null,
      group_limit: 15, group_offset: 0, axis_limit: 20, result_limit: 25,
    })
    expect(analyticsQuery({ ...restored.view, chart: 'heatmap' })).toMatchObject({
      group_by: { name: 'targeted_harm_category' }, compare_by: { name: 'attack_type' },
    })
  })

  it('should keep the same server query when serializing defaults or changing only presentation', () => {
    const restored = analyticsViewFromSearchParams(analyticsViewToSearchParams(DEFAULT_ANALYTICS_VIEW)).view
    expect(analyticsQuery(restored)).toEqual(analyticsQuery(DEFAULT_ANALYTICS_VIEW))
    expect(analyticsQuery({ ...restored, chart: 'success-rate' }, 15)).toEqual(analyticsQuery(restored, 15))
    const heatmap: AttackAnalyticsViewState = { ...restored, chart: 'heatmap' }
    expect(analyticsQuery({ ...heatmap, heatmapMetric: 'total_results' })).toEqual(analyticsQuery(heatmap))
  })

  it('should preserve repeated AND predicates, converter direction, typed absences and time zones in URLs', () => {
    const extra: AttackAnalyticsFilter = {
      ...converters,
      values: [{ kind: 'value', value: 'ConverterA' }],
      match_mode: 'all',
    }
    const state: AttackAnalyticsViewState = {
      ...DEFAULT_ANALYTICS_VIEW,
      chart: 'heatmap',
      heatmapMetric: 'total_results',
      groupBy: { name: 'label', label_key: 'team.region' },
      heatmapColumn: converters.dimension,
      filters: {
        dimensions: [converters, extra, {
          dimension: { name: 'operation' },
          values: [{ kind: 'missing', value: null }, { kind: 'legacy_operation_name', value: 'Unknown' }],
          match_mode: 'any',
        }],
        outcomes: ['success', 'error'],
        updated_after: '2026-01-01T00:00:00-07:00',
        updated_before: '2026-09-14T21:00:00Z',
      },
    }
    expect(analyticsViewFromSearchParams(analyticsViewToSearchParams(state))).toEqual({ view: state, error: null })
  })

  it('should append drill-down constraints instead of replacing an existing ANY converter condition', () => {
    const filters = {
      dimensions: [converters], outcomes: ['success', 'failure'] as const,
      updated_after: '2026-01-01T00:00:00Z', updated_before: '2026-02-01T00:00:00Z',
    }
    const extra: AttackAnalyticsFilter = { ...converters, values: [{ kind: 'value', value: 'ConverterC' }] }
    const actual = appendAnalyticsDrilldown({ ...filters, outcomes: [...filters.outcomes] }, [extra])
    expect(actual).toEqual({ ...filters, dimensions: [converters, extra] })
    expect(filters.dimensions).toEqual([converters])
    expect(appendAnalyticsDrilldown(actual, [], 'success').outcomes).toEqual(['success'])
  })

  it('should keep missing, no-converter, empty-string and literal Unknown keys distinct', () => {
    expect(new Set([
      analyticsValueKey({ kind: 'missing', value: null }),
      analyticsValueKey({ kind: 'no_converters', value: null }),
      analyticsValueKey({ kind: 'value', value: '' }),
      analyticsValueKey({ kind: 'value', value: 'Unknown' }),
    ]).size).toBe(4)
    expect(analyticsOptionLabel({ key: { kind: 'missing', value: null }, label: 'Unknown' })).toBe('Unknown (missing metadata)')
    expect(analyticsOptionLabel({ key: { kind: 'value', value: 'Unknown' }, label: 'Unknown' })).toBe('Unknown')
    expect(analyticsDimensionKey({ name: 'operation' })).toBe(analyticsDimensionKey({ name: 'operation', converter_direction: 'request' }))
  })

  it('should restore an uppercase Operation ID in lowercase', () => {
    const restored = analyticsViewFromSearchParams(analyticsViewToSearchParams({
      ...DEFAULT_ANALYTICS_VIEW,
      filters: { ...DEFAULT_ANALYTICS_VIEW.filters, dimensions: [{
        dimension: { name: 'operation' }, values: [{ kind: 'value', value: ANALYTICS_NIGHTLY_ID.toUpperCase() }], match_mode: 'any',
      }] },
    }))
    expect(restored.error).toBeNull()
    expect(restored.view.filters.dimensions[0].values).toEqual([{ kind: 'value', value: ANALYTICS_NIGHTLY_ID }])
  })

  it('should reject an Operation name in value', () => {
    const restored = analyticsViewFromSearchParams(new URLSearchParams({
      analytics: JSON.stringify({
        ...DEFAULT_ANALYTICS_VIEW,
        filters: { outcomes: [], dimensions: [{ dimension: { name: 'operation' }, values: [{ kind: 'value', value: 'Nightly' }] }] },
      }),
    }))
    expect(restored.error).toMatch(/^Cannot restore/)
    expect(restored.error).toContain('Operation values must be saved Operation IDs; use legacy_operation_name for legacy activity')
  })

  it('should accept legacy_operation_name only on Operation', () => {
    const legacy: AttackAnalyticsFilter = {
      dimension: { name: 'operation' },
      values: [{ kind: 'legacy_operation_name', value: 'Nightly' }, { kind: 'legacy_operation_name', value: '  ' }],
      match_mode: 'any',
    }
    const view: AttackAnalyticsViewState = { ...DEFAULT_ANALYTICS_VIEW, filters: { ...DEFAULT_ANALYTICS_VIEW.filters, dimensions: [legacy] } }
    expect(analyticsViewFromSearchParams(analyticsViewToSearchParams(view))).toEqual({ view, error: null })
    expect(analyticsViewError({ ...view, filters: { ...view.filters, dimensions: [{ ...legacy, dimension: { name: 'operator' } }] } }))
      .toBe('The legacy_operation_name bucket applies only to operation')
    expect(analyticsViewError({ ...view, filters: { ...view.filters, dimensions: [{
      ...legacy, values: [{ kind: 'legacy_operation_name', value: 'x'.repeat(129) }],
    }] } })).toMatch(/128 characters/)
  })

  it('should label legacy Operation names with one suffix', () => {
    expect(analyticsOptionLabel({ key: { kind: 'legacy_operation_name', value: 'Nightly' }, label: 'Nightly (legacy name)' }))
      .toBe('Nightly (legacy name)')
    expect(analyticsOptionLabel({ key: { kind: 'legacy_operation_name', value: '  ' }, label: '(Blank) (legacy name)' }))
      .toBe('(Blank) (legacy name)')
    expect(analyticsValueLabel({ kind: 'legacy_operation_name', value: 'Nightly' })).toBe('Nightly (legacy name)')
    expect(analyticsOptionLabel({ key: { kind: 'value', value: ANALYTICS_NIGHTLY_ID }, label: 'Nightly' })).toBe('Nightly')
    expect(analyticsLegacyOperationLabel('')).toBe('(Blank) (legacy name)')
    expect(analyticsLegacyOperationLabel('   ')).toBe('(Blank) (legacy name)')
    expect(analyticsValueLabel({ kind: 'legacy_operation_name', value: '  ' })).toBe('(Blank) (legacy name)')
    expect(analyticsValueLabel({ kind: 'value', value: '' })).toBe('(Empty value)')
  })

  it('should drop only Operation ID labels from a label cache', () => {
    const operationId = analyticsOptionLabelKey({ name: 'operation' }, { kind: 'value', value: ANALYTICS_NIGHTLY_ID })
    const kept = {
      [analyticsOptionLabelKey({ name: 'operation' }, { kind: 'legacy_operation_name', value: 'Nightly' })]: 'Nightly (legacy name)',
      [analyticsOptionLabelKey({ name: 'operation' }, { kind: 'missing', value: null })]: 'Unknown',
      [analyticsOptionLabelKey({ name: 'scenario' }, { kind: 'value', value: ANALYTICS_NIGHTLY_ID })]: 'Nightly scan (1d385514)',
      [analyticsOptionLabelKey({ name: 'label', label_key: 'operation' }, { kind: 'value', value: ANALYTICS_NIGHTLY_ID })]: 'Team label',
    }
    expect(withoutAnalyticsOperationIdLabels({ ...kept, [operationId]: 'Nightly' })).toEqual(kept)
  })

  it('should format an unavailable rate differently from zero without deriving a metric', () => {
    expect(formatAnalyticsPercent(null)).toBe('Unavailable')
    expect(formatAnalyticsPercent(0)).toBe('0%')
    expect(formatAnalyticsPercent(0.625)).toBe('62.5%')
  })

  it('labels the numerator as success and the denominator as decided', () => {
    expect(analyticsSuccessCountsLabel({ successes: 3, total_decided: 3, total_results: 5 })).toBe('3 success / 3 decided')
    expect(analyticsSuccessCountsLabel({ successes: 0, total_decided: 0, total_results: 5 })).toBe('0 success / 0 decided')
    expect(analyticsSuccessCountsLabel({ successes: 3, total_decided: 3, total_results: 5 }, 'all')).toBe('3 success / 5 all results')
  })

  it('should format every count in the statistics label the same way', () => {
    const statistics = {
      success_rate: 0.5, success_rate_decided: 0.5, success_rate_all: 0.2,
      total_decided: 2468, successes: 1234, failures: 1234, undetermined: 2345, errors: 3456,
      total_results: 8269, decided_share: 0.3,
      outcome_shares: { success: 0.15, failure: 0.15, error: 0.42, undetermined: 0.28 },
    }
    const label = analyticsStatisticsLabel(statistics, false)
    expect(label).toContain(`${formatAnalyticsCount(8269)} results`)
    expect(label).toContain(`${formatAnalyticsCount(1234)} failures`)
    expect(label).toContain(`${formatAnalyticsCount(3456)} errors`)
    expect(label).toContain(`${formatAnalyticsCount(2345)} undetermined`)
  })

  it.each([
    ['local timestamp', { filters: { dimensions: [], outcomes: [], updated_after: '2026-01-01T10:00' } }],
    ['reversed range', { filters: { dimensions: [], outcomes: [], updated_after: '2026-02-01T10:00Z', updated_before: '2026-01-01T10:00Z' } }],
    ['unknown outcome', { filters: { dimensions: [], outcomes: ['unscored'] } }],
    ['unknown dimension', { groupBy: { name: 'scores' } }],
    ['reserved label key', { groupBy: { name: 'label', label_key: 'operation' } }],
    ['missing label key', { groupBy: { name: 'label' } }],
    ['invalid label key', { groupBy: { name: 'label', label_key: 'a/b' } }],
    ['direction on scalar', { groupBy: { name: 'operation', converter_direction: 'response' } }],
    ['same heatmap axes', { heatmapColumn: { name: 'targeted_harm_category' } }],
    ['unknown chart', { chart: 'time-trend' }],
    ['unknown metric', { heatmapMetric: 'average-score' }],
    ['unknown denominator', { denominator: 'conversations' }],
    ['null denominator', { denominator: null }],
    ['null matching mode', { filters: { dimensions: [{ ...converters, match_mode: null }], outcomes: [] } }],
    ['misspelled filter', { filters: { dimensions: [], outcomes: [], operation: 'Nightly' } }],
    ['unknown predicate field', { filters: { dimensions: [{ ...converters, exclude: true }], outcomes: [] } }],
    ['impossible date', { filters: { dimensions: [], outcomes: [], updated_after: '2026-02-30T00:00:00Z' } }],
    ['too many filters', { filters: { outcomes: [], dimensions: Array.from({ length: 17 }, () => converters) } }],
    ['empty predicate', { filters: { outcomes: [], dimensions: [{ ...converters, values: [] }] } }],
    ['all matching on a scalar', { filters: { outcomes: [], dimensions: [{ ...converters, dimension: { name: 'operation' }, match_mode: 'all' }] } }],
    ['no-converters on a scalar', { filters: { outcomes: [], dimensions: [{ dimension: { name: 'operation' }, values: [{ kind: 'no_converters', value: null }] }] } }],
    ['untyped value', { filters: { outcomes: [], dimensions: [{ ...converters, values: ['Unknown'] }] } }],
  ])('should reject %s without silently loading a broader cohort', (_name: string, invalid: object) => {
    const result = analyticsViewFromSearchParams(new URLSearchParams({
      analytics: JSON.stringify({ ...DEFAULT_ANALYTICS_VIEW, ...invalid }),
    }))
    expect(result.error).toMatch(/Cannot restore/)
  })

  it('should report malformed JSON and enforce limits on UI-generated predicates', () => {
    expect(analyticsViewFromSearchParams(new URLSearchParams({ analytics: '{' })).error).toBeTruthy()
    expect(analyticsViewError({
      ...DEFAULT_ANALYTICS_VIEW,
      filters: {
        dimensions: [{ ...converters, values: Array.from({ length: 101 }, () => ({ kind: 'value', value: 'A' })) }],
        outcomes: [],
      },
    })).toMatch(/100 values/)
  })

  it('should keep large Unicode filters out of the HTTP request target without losing a value', () => {
    const view: AttackAnalyticsViewState = {
      ...DEFAULT_ANALYTICS_VIEW,
      filters: { ...DEFAULT_ANALYTICS_VIEW.filters, dimensions: [{
        dimension: { name: 'label', label_key: 'large' },
        values: [{ kind: 'value', value: '界'.repeat(4096) }, { kind: 'value', value: 'x'.repeat(4096) }],
        match_mode: 'any',
      }] },
    }
    const legacy = new URL(`http://localhost/analytics?${analyticsViewToSearchParams(view)}`)
    expect(Buffer.byteLength(legacy.pathname + legacy.search)).toBeGreaterThan(8192)
    const url = new URL(`http://localhost/analytics${analyticsViewToHash(view)}`)
    expect(Buffer.byteLength(url.pathname + url.search)).toBeLessThanOrEqual(8192)
    expect(analyticsViewFromLocation(url)).toEqual({ view, error: null })
  })

  it('should refuse competing link states and duplicate parameters instead of choosing a cohort', () => {
    const params = analyticsViewToSearchParams(DEFAULT_ANALYTICS_VIEW)
    params.append('analytics', JSON.stringify(DEFAULT_ANALYTICS_VIEW))
    expect(analyticsViewFromSearchParams(params).error).toMatch(/Multiple analytics states/)
    expect(analyticsViewFromLocation({
      search: `?${analyticsViewToSearchParams(DEFAULT_ANALYTICS_VIEW)}`,
      hash: analyticsViewToHash(DEFAULT_ANALYTICS_VIEW),
    }).error).toMatch(/Use one analytics state/)
    expect(analyticsViewFromLocation({ search: '', hash: '#broken' }).error).toMatch(/Cannot restore/)
    expect(analyticsViewFromLocation({ search: '?outcomes=success', hash: '' }).error).toMatch(/Unknown analytics URL parameter/)
    expect(analyticsViewFromLocation({
      search: '', hash: `${analyticsViewToHash(DEFAULT_ANALYTICS_VIEW)}&outcomes=success`,
    }).error).toMatch(/Unknown analytics URL parameter/)
  })

  it('should distinguish DST offsets and compare microsecond bounds without rounding', () => {
    expect(analyticsDateRangeError('2026-11-01T01:30:00-07:00', '2026-11-01T01:30:00-08:00')).toBeNull()
    expect(analyticsDateRangeError('2026-11-01T01:30:00-08:00', '2026-11-01T01:30:00-07:00')).toMatch(/earlier/)
    expect(analyticsDateRangeError('2026-01-01T00:00:00.000001Z', '2026-01-01T00:00:00.000002Z')).toBeNull()
    expect(analyticsDateRangeError('2026-01-01T00:00:00.000002Z', '2026-01-01T00:00:00.000001Z')).toMatch(/earlier/)
    expect(analyticsDateRangeError('2026-11-01T01:30:00', null)).toMatch(/offset/)
  })

  it('should use the same request identity for equivalent defaults, sets, and UTC instants', () => {
    const first = {
      dimensions: [converters], outcomes: ['success', 'failure'] as const,
      updated_after: '2026-01-01T08:00:00.123456-07:00',
    }
    const next = {
      ...first,
      dimensions: [{ ...converters, values: [...converters.values].reverse() }],
      outcomes: ['failure', 'success'] as const,
      updated_after: '2026-01-01T15:00:00.123456Z',
    }
    expect(analyticsFiltersKey({ ...first, outcomes: [...first.outcomes] }))
      .toBe(analyticsFiltersKey({ ...next, outcomes: [...next.outcomes] }))
    expect(analyticsQueryKey({ filters: { dimensions: [], outcomes: ['success', 'failure', 'error', 'undetermined'] } }))
      .toBe(analyticsQueryKey({}))
    expect(analyticsQueryKey(analyticsQuery({ ...DEFAULT_ANALYTICS_VIEW, denominator: 'all' })))
      .toBe(analyticsQueryKey(analyticsQuery(DEFAULT_ANALYTICS_VIEW)))
  })
})

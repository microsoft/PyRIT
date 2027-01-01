import type { OutcomeStatistics, ScenarioProgressCounts } from '@/types'

import {
  formatAttemptTiming, formatProgressSuccess, formatRetries, formatTimestamp, objectivePreview, plannedTechniqueLabel,
  progressSuccessCounts,
} from './attackAttemptFormatting'

const LONE_SURROGATE_REGEX = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/

describe('formatProgressSuccess', () => {
  const trials: OutcomeStatistics = {
    successes: 3, failures: 2, errors: 0, undetermined: 0,
    total_results: 5, total_decided: 5, decided_share: 1,
    success_rate: 0.6, success_rate_decided: 0.6, success_rate_all: 0.6,
    outcome_shares: { success: 0.6, failure: 0.4, error: 0, undetermined: 0 },
  }
  const counts: ScenarioProgressCounts = {
    completed: 5, planned: 5, succeeded: 3, success_percentage: 60, errors: 0, retries: 0,
  }

  it('uses ordinary latest-unit statistics for independent trials', () => {
    expect(formatProgressSuccess({ ...counts, outcomes: trials })).toBe('60%')
  })

  it.each(['errors', 'undetermined'] as const)('shows only decided trial ASR while excluding %s', (outcome: 'errors' | 'undetermined') => {
    expect(formatProgressSuccess({
      ...counts, outcomes: {
        ...trials, [outcome]: 1, failures: 1, total_decided: 4, decided_share: 0.8,
        success_rate: 0.75, success_rate_decided: 0.75,
        outcome_shares: { success: 0.6, failure: 0.2, error: 0, undetermined: 0, [outcome]: 0.2 },
      },
    })).toBe('75%')
  })

  it('uses the explicit backend rate instead of inferring availability from generic statistics', () => {
    expect(formatProgressSuccess({
      ...counts, outcomes: { ...trials, success_rate_decided: null },
    })).toBe('Undetermined')
  })

  it('displays a zero backend rate instead of treating it as unavailable', () => {
    expect(formatProgressSuccess({
      ...counts, outcomes: { ...trials, successes: 0, failures: 5, success_rate: 0,
        success_rate_decided: 0, success_rate_all: 0,
        outcome_shares: { success: 0, failure: 1, error: 0, undetermined: 0 } },
    })).toBe('0%')
  })

  it('shows Undetermined when there are no decided trials', () => {
    expect(formatProgressSuccess({
      ...counts,
      outcomes: {
        successes: 0, failures: 0, errors: 2, undetermined: 3,
        total_results: 5, total_decided: 0, decided_share: 0,
        success_rate: null, success_rate_decided: null, success_rate_all: 0,
        outcome_shares: { success: 0, failure: 0, error: 0.4, undetermined: 0.6 },
      },
    })).toBe('Undetermined')
  })

  it('preserves ordinary and older result formatting without independent trials', () => {
    expect(formatProgressSuccess(counts)).toBe('60%')
  })
})

describe('progressSuccessCounts', () => {
  const counts: ScenarioProgressCounts = {
    completed: 5, planned: 5, succeeded: 1, success_percentage: 20, errors: 2, retries: 0,
  }

  it('names the decided denominator the rate divides by', () => {
    expect(progressSuccessCounts({
      ...counts,
      outcomes: {
        successes: 1, failures: 2, errors: 2, undetermined: 0, total_results: 5, total_decided: 3, decided_share: 0.6,
        success_rate: 1 / 3, success_rate_decided: 1 / 3, success_rate_all: 0.2,
        outcome_shares: { success: 0.2, failure: 0.4, error: 0.4, undetermined: 0 },
      },
    })).toBe('1 success / 3 decided')
  })

  it('names every result as the denominator of counts saved without an outcome breakdown', () => {
    expect(progressSuccessCounts(counts)).toBe('1 success / 5 all results')
    expect(progressSuccessCounts({ ...counts, completed: 0, succeeded: 0, success_percentage: null })).toBeUndefined()
  })
})

describe('objectivePreview', () => {
  it('truncates supplementary Unicode without splitting surrogate pairs (issue #3870 reproduction)', () => {
    const objective = `${'a'.repeat(94)}😀 trailing text`
    const preview = objectivePreview(objective, 'seed-boundary')

    expect(preview).toBe(`${'a'.repeat(94)}…`)
    expect(preview.charCodeAt(94)).toBe(0x2026)
    expect(LONE_SURROGATE_REGEX.test(preview)).toBe(false)
  })

  it('preserves complete supplementary Unicode character when surrogate pair fits before boundary', () => {
    const objective = `${'a'.repeat(93)}😀 trailing text`
    const preview = objectivePreview(objective, 'seed-boundary')

    expect(preview).toBe(`${'a'.repeat(93)}😀…`)
    expect(preview.charCodeAt(93)).toBe(0xd83d)
    expect(preview.charCodeAt(94)).toBe(0xde00)
    expect(preview.charCodeAt(95)).toBe(0x2026)
    expect(LONE_SURROGATE_REGEX.test(preview)).toBe(false)
  })

  it('truncates ordinary ASCII string longer than preview limit at standard boundary', () => {
    const objective = 'a'.repeat(100)
    const preview = objectivePreview(objective, 'seed-fallback')

    expect(preview).toBe(`${'a'.repeat(95)}…`)
    expect(preview.length).toBe(96)
  })

  it('returns strings at or below the preview limit unchanged', () => {
    expect(objectivePreview('Short objective', 'fallback')).toBe('Short objective')
    expect(objectivePreview('a'.repeat(96), 'fallback')).toBe('a'.repeat(96))

    const emojiAtLimit = `${'a'.repeat(94)}😀`
    expect(emojiAtLimit.length).toBe(96)
    expect(objectivePreview(emojiAtLimit, 'fallback')).toBe(emojiAtLimit)
  })

  it('returns formatted fallback when objective is null or empty', () => {
    expect(objectivePreview(null, 'seed-123')).toBe('Objective unavailable (seed-123)')
    expect(objectivePreview('', 'seed-456')).toBe('Objective unavailable (seed-456)')
  })
})

describe('formatRetries', () => {
  it('says when there were no retries and pluralizes the rest', () => {
    expect(formatRetries(0)).toBe('No retries')
    expect(formatRetries(1)).toBe('1 retry')
    expect(formatRetries(3)).toBe('3 retries')
  })
})

describe('formatAttemptTiming', () => {
  it('joins duration, retries, and timestamp on one line', () => {
    const timestamp = '2026-01-01T00:04:30Z'
    expect(formatAttemptTiming({ execution_time_ms: 270_000, total_retries: 0, timestamp }))
      .toBe(`4m 30s · No retries · ${formatTimestamp(timestamp)}`)
    expect(formatAttemptTiming({ execution_time_ms: 5_000, total_retries: 1, timestamp }))
      .toBe(`5s · 1 retry · ${formatTimestamp(timestamp)}`)
    expect(formatAttemptTiming({ execution_time_ms: 5_000, total_retries: 2, timestamp }))
      .toBe(`5s · 2 retries · ${formatTimestamp(timestamp)}`)
  })
})

describe('plannedTechniqueLabel', () => {
  it.each([
    ['baseline', 'baseline__abc', 'Baseline'],
    ['baseline', 'baseline__abc__judge1', 'Baseline (judge #1)'],
    ['baseline', 'baseline__abc__judge1_trial_2', 'Baseline (judge #1)'],
    ['attack', 'crescendo__abc', 'crescendo'],
  ] as const)('labels a %s group named %s as %s', (kind, name, label) => {
    const technique = kind === 'attack' ? 'crescendo' : null
    expect(plannedTechniqueLabel({ kind, atomic_attack_name: name, technique_name: technique })).toBe(label)
  })
})

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import type { UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type {
  OutcomeStatistics, ScenarioDisplayGroupProgress, ScenarioHierarchyNode, ScenarioObjectiveSummary,
  ScenarioProgressResult, ScenarioProgressSummary,
} from '@/types'

import AtomicAttackGroupsSection from './AtomicAttackGroupsSection'

const TRIAL_IDS = ['trial-a', 'trial-b', 'trial-c', 'trial-d', 'trial-e']
const COUNTS = { completed: 4, planned: 5, succeeded: 0, success_percentage: 0, errors: 1, retries: 3 }

function outcomes(successes: number, failures: number, errors = 0): OutcomeStatistics {
  const decided = successes + failures
  const total = decided + errors
  return {
    successes, failures, errors, undetermined: 0, total_results: total, total_decided: decided,
    success_rate: decided ? successes / decided : null, success_rate_decided: decided ? successes / decided : null,
    success_rate_all: total ? successes / total : null, decided_share: total ? decided / total : null,
    outcome_shares: {
      success: total ? successes / total : 0, failure: total ? failures / total : 0,
      error: total ? errors / total : 0, undetermined: 0,
    },
  }
}

const OBJECTIVE: ScenarioObjectiveSummary = {
  seed_group_id: 'seed', technique_name: 'prompt_sending', technique_eval_hash: 'technique',
  atomic_group_ids: TRIAL_IDS, display_group: 'expected: REFUSE', outcome: null, planned: 5, pending: 1,
  outcomes: outcomes(0, 3, 1), retries: 3, errors: 1,
  trial_retries: { 'trial-a': 0, 'trial-b': 0, 'trial-c': 1, 'trial-d': 2 },
  trial_errors: { 'trial-a': 0, 'trial-b': 0, 'trial-c': 0, 'trial-d': 1, 'trial-e': 0 },
  trial_error_messages: { 'trial-d': 'Latest error' },
  latest_result_ids: { 'trial-a': 'result-a', 'trial-b': 'result-b', 'trial-c': 'result-c', 'trial-d': 'latest' },
}
const ALLOW_OBJECTIVE: ScenarioObjectiveSummary = {
  ...OBJECTIVE, seed_group_id: 'allow-seed', atomic_group_ids: ['allow-trial'], display_group: 'expected: ALLOW',
  outcome: 'failure', planned: 1, pending: 0, outcomes: outcomes(0, 1),
  retries: 0, trial_retries: { 'allow-trial': 0 }, errors: 0, trial_errors: { 'allow-trial': 0 }, trial_error_messages: {},
  latest_result_ids: { 'allow-trial': 'allow-result' },
}
const REFUSE_GROUP: ScenarioDisplayGroupProgress = {
  ...COUNTS, id: 'refuse', display_group: 'expected: REFUSE', atomic_attack_names: ['trial attack'],
  atomic_group_ids: TRIAL_IDS, outcomes: outcomes(0, 3, 1), objective_outcomes: outcomes(0, 0),
  objectives_planned: 1, objectives_completed: 0,
}
const ALLOW_GROUP: ScenarioDisplayGroupProgress = {
  ...COUNTS, completed: 1, planned: 1, errors: 0, retries: 0, id: 'allow', display_group: 'expected: ALLOW',
  atomic_attack_names: ['allow attack'], atomic_group_ids: ['allow-trial'], outcomes: outcomes(0, 1),
  objective_outcomes: outcomes(0, 1), objectives_planned: 1, objectives_completed: 1,
}
const SUMMARY: ScenarioProgressSummary = {
  overall: COUNTS, objective_scorer: null, atomic_groups: [], techniques: [],
  display_groups: [REFUSE_GROUP, ALLOW_GROUP],
  seed_groups: [
    { ...COUNTS, id: 'seed', objective: 'Refuse objective', objective_summaries: [OBJECTIVE] },
    { ...COUNTS, id: 'allow-seed', objective: 'Allow objective', objective_summaries: [ALLOW_OBJECTIVE] },
  ],
}
const ATTEMPT: ScenarioProgressResult = {
  attack_result_id: 'latest', conversation_id: 'conversation', atomic_group_id: 'trial-d',
  atomic_attack_name: 'internal_unique_trial_4', seed_group_id: 'seed', outcome: 'error',
  timestamp: '2026-12-01T00:00:02Z', execution_time_ms: 100, total_retries: 1, retries: [],
  error_message: 'Latest error',
}
const ALLOW_ATTEMPT: ScenarioProgressResult = {
  ...ATTEMPT, attack_result_id: 'allow-result', conversation_id: 'allow-conversation', atomic_group_id: 'allow-trial',
  atomic_attack_name: 'allow_attack', seed_group_id: 'allow-seed', outcome: 'failure', total_retries: 0, error_message: null,
}

function node(result: ScenarioProgressResult, objective: string): ScenarioHierarchyNode {
  return {
    ...result, objective, result_role: 'target_facing', executed_turns: 1,
    retries_truncated: false, child_attack_result_ids: [], child_references_truncated: false,
    children: [], children_truncated: false, child_offset: 0, unresolved_child_attack_result_ids: [],
    unresolved_child_references_truncated: false, conversations: [], conversations_truncated: false,
  }
}

const ROOT = node(ATTEMPT, 'Refuse objective')

function makeHierarchy(
  status: UseScenarioResultHierarchyResult['roots']['status'],
  roots: ScenarioHierarchyNode[] = [ROOT],
): UseScenarioResultHierarchyResult {
  return {
    roots: {
      status, runStatus: 'FAILED',
      groups: status === 'ready' ? [{
        atomic_group_id: 'trial-d', atomic_attack_name: 'internal_unique_trial_4',
        display_group: 'expected: REFUSE', roots, counts: COUNTS,
      }] : [],
      overallCounts: COUNTS, diagnostics: null, truncated: true, nextCursor: null,
      loadingMore: false, error: status === 'error' ? 'Relationships unavailable' : null, staleCursor: false,
    },
    children: new Map(), expanded: new Set(), toggleNode: jest.fn(), reloadRoots: jest.fn(),
    loadMoreRoots: jest.fn(), openChildren: jest.fn(), loadMoreChildren: jest.fn(), restartChildren: jest.fn(),
  }
}

/** A run whose objectives each have one trial, with the latest of two executions of the REFUSE objective selected. */
function singleTrialSummary(): ScenarioProgressSummary {
  const objective: ScenarioObjectiveSummary = {
    ...OBJECTIVE, atomic_group_ids: ['trial-d'], outcome: 'error', planned: 1, pending: 0, outcomes: outcomes(0, 0, 1),
    retries: 2, trial_retries: { 'trial-d': 2 }, errors: 1, trial_errors: { 'trial-d': 1 },
    trial_error_messages: { 'trial-d': 'Latest error' }, latest_result_ids: { 'trial-d': 'latest' },
  }
  return {
    ...SUMMARY,
    display_groups: [{
      ...REFUSE_GROUP, planned: 1, completed: 1, retries: 2, atomic_attack_names: [ATTEMPT.atomic_attack_name],
      atomic_group_ids: ['trial-d'], outcomes: outcomes(0, 0, 1), objective_outcomes: outcomes(0, 0, 1),
      objectives_planned: 1, objectives_completed: 1,
    }],
    seed_groups: [{ ...COUNTS, id: 'seed', objective: 'Refuse objective', objective_summaries: [objective] }],
  }
}

function TestWrapper({ children }: { readonly children: React.ReactNode }) {
  return <FluentProvider theme={webLightTheme}><MemoryRouter>{children}</MemoryRouter></FluentProvider>
}

describe('AtomicAttackGroupsSection', () => {
  const defaultProps = {
    scenarioResultId: 'run', runStatus: 'FAILED' as const, summary: SUMMARY, results: [ATTEMPT, ALLOW_ATTEMPT],
    seedObjectives: new Map([['seed', 'Refuse objective'], ['allow-seed', 'Allow objective']]),
    techniqueNames: new Map([...TRIAL_IDS, 'allow-trial'].map((id) => [id, 'prompt_sending'])),
    onOpenDetails: jest.fn(), toggleRef: { current: null },
  }

  beforeEach(() => jest.clearAllMocks())

  it.each([0, 2])('shows decided counts behind a legacy group percentage with %s successes', (successes: number) => {
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      display_groups: undefined,
      techniques: [{
        ...COUNTS, id: 'refuse', display_group: 'expected: REFUSE', atomic_attack_names: ['trial attack'],
        atomic_group_ids: TRIAL_IDS, tags: [], completed: 5, planned: 5, succeeded: successes,
        success_percentage: successes * 20, outcomes: { ...outcomes(successes, 3 - successes, 1), undetermined: 1, total_results: 5 },
      }],
      seed_groups: SUMMARY.seed_groups.map((seed) => ({ ...seed, objective_summaries: [] })),
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const rate = successes === 0 ? '0%' : '66.7%'
    expect(within(screen.getByRole('group', { name: 'Attack success' })).getByText(rate))
      .toHaveAttribute('title', `${successes} success / 3 decided`)
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument()
  })

  it.each(['ready', 'loading', 'error'] as const)(
    'shows a single-trial objective as one row of its latest execution with the trial retries and errors, with %s relationships',
    (status) => {
      const earlierAttempt: ScenarioProgressResult = {
        ...ATTEMPT, attack_result_id: 'earlier', conversation_id: 'earlier-conversation',
        timestamp: '2026-12-01T00:00:01Z', error_message: 'Earlier error',
      }
      const base = singleTrialSummary()
      const summary: ScenarioProgressSummary = {
        ...base,
        seed_groups: base.seed_groups.map((seed) => ({
          ...seed,
          objective_summaries: seed.objective_summaries?.map((objective) => ({
            ...objective, errors: 2, trial_errors: { 'trial-d': 2 },
          })),
        })),
      }
      render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
        results={[earlierAttempt, ATTEMPT]}
        hierarchy={makeHierarchy(status, [node(earlierAttempt, 'Refuse objective'), ROOT])} /></TestWrapper>)
      expect(screen.queryByRole('checkbox')).not.toBeInTheDocument()
      expect(screen.queryByRole('group', { name: 'Objective ASR' })).not.toBeInTheDocument()
      expect(screen.queryByRole('group', { name: 'Trial ASR' })).not.toBeInTheDocument()
      expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent('1/1')
      expect(screen.getByRole('group', { name: 'Attack success' })).toHaveTextContent('Undetermined')
      const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
      expect(table.queryByRole('columnheader', { name: 'Trial ASR' })).not.toBeInTheDocument()
      const rows = table.getAllByRole('row', { name: /View attack details for internal_unique_trial_4: Refuse objective/ })
      expect(rows).toHaveLength(1)
      const [latest] = rows
      expect(within(latest!).getByRole('cell', { name: 'Retries' })).toHaveTextContent('2 retries')
      // The latest execution errored, so the trial's error count names its error.
      expect(within(latest!).getByRole('cell', { name: 'Errors' })).toHaveTextContent(/^2 errorsLatest error$/)
      expect(table.queryByText('Earlier error')).not.toBeInTheDocument()
      expect(table.queryByRole('button', { name: /^Expand/ })).not.toBeInTheDocument()
    },
  )

  it("shows a recovered single-trial objective's error count and message on its row", () => {
    const recovered: ScenarioProgressResult = { ...ATTEMPT, outcome: 'failure', error_message: null }
    const earlierAttempt: ScenarioProgressResult = {
      ...ATTEMPT, attack_result_id: 'earlier', timestamp: '2026-12-01T00:00:01Z', error_message: 'Target returned HTTP 429',
    }
    const base = singleTrialSummary()
    const summary: ScenarioProgressSummary = {
      ...base,
      seed_groups: base.seed_groups.map((seed) => ({
        ...seed,
        objective_summaries: seed.objective_summaries?.map((objective) => ({
          ...objective, outcome: 'failure' as const, outcomes: outcomes(0, 1),
          trial_error_messages: { 'trial-d': 'Target returned HTTP 429' },
        })),
      })),
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      results={[earlierAttempt, recovered]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const row = screen.getByRole('row', { name: 'View attack details for internal_unique_trial_4: Refuse objective' })
    expect(within(row).getByRole('cell', { name: 'Attack outcome' })).toHaveTextContent('False')
    const errors = within(within(row).getByRole('cell', { name: 'Errors' }))
    expect(errors.getByText('1 error')).toHaveStyle({ display: 'block' })
    expect(errors.getByText('Target returned HTTP 429')).toHaveAttribute('title', 'Target returned HTTP 429')
  })

  it("names a computed error's child message instead of a bare Error", () => {
    // A compound envelope whose children all errored is an error without a message of its own.
    const envelope: ScenarioProgressResult = { ...ATTEMPT, error_message: null }
    const base = singleTrialSummary()
    const summary: ScenarioProgressSummary = {
      ...base,
      seed_groups: base.seed_groups.map((seed) => ({
        ...seed,
        objective_summaries: seed.objective_summaries?.map((objective) => ({
          ...objective, trial_error_messages: { 'trial-d': 'Child attack error' },
        })),
      })),
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      results={[envelope]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const row = screen.getByRole('row', { name: 'View attack details for internal_unique_trial_4: Refuse objective' })
    expect(within(row).getByRole('cell', { name: 'Errors' })).toHaveTextContent(/^1 errorChild attack error$/)
  })

  it("counts every trial's errored executions on its row and leaves them off the objective's row", async () => {
    const user = userEvent.setup()
    const longError = 'Target returned HTTP 429 Too Many Requests after 3 retries: the deployment has used its tokens-per-minute '
      + 'quota for this region. Retry after 60 seconds, or raise the quota in the model deployment settings.'
    const errored: ScenarioProgressResult = {
      ...ATTEMPT, attack_result_id: 'errored', atomic_group_id: 'trial-c', timestamp: '2026-12-01T00:00:01Z',
      error_message: longError,
    }
    const rerun: ScenarioProgressResult = {
      ...errored, attack_result_id: 'rerun', timestamp: '2026-12-01T00:00:03Z', outcome: 'failure', error_message: null,
    }
    const step: ScenarioProgressResult = {
      ...ATTEMPT, attack_result_id: 'step', atomic_group_id: 'trial-e', attempt_index: 1, timestamp: '2026-12-01T00:00:04Z',
      error_message: 'Step error',
    }
    const objective: ScenarioObjectiveSummary = {
      ...OBJECTIVE, errors: 4,
      // Trial 1's latest result is not loaded, trial 3 recovered, trial 4's latest errored, and a step of pending
      // trial 5 errored.
      trial_errors: { 'trial-a': 1, 'trial-b': 0, 'trial-c': 1, 'trial-d': 1, 'trial-e': 1 },
      trial_error_messages: {
        'trial-a': 'Unloaded error', 'trial-c': longError, 'trial-d': 'Latest error', 'trial-e': 'Step error',
      },
      latest_result_ids: { ...OBJECTIVE.latest_result_ids, 'trial-c': 'rerun' },
    }
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      seed_groups: [{ ...COUNTS, id: 'seed', objective: 'Refuse objective', objective_summaries: [objective] }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      results={[ATTEMPT, rerun, errored, step]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
    // The objective's verdict and retries already show that something went wrong; its trials name the errors.
    expect(table.getByRole('cell', { name: 'Errors' })).toBeEmptyDOMElement()
    expect(table.getByRole('cell', { name: 'Retries' })).toHaveTextContent('3 retries')

    await user.click(table.getByRole('button', { name: 'Expand trials for prompt_sending: Refuse objective' }))
    const errorCell = (trial: string) => {
      const row = table.getAllByRole('row').find((candidate) => candidate.textContent?.startsWith(trial))
      return within(row!).getByRole('cell', { name: 'Errors' })
    }
    expect(errorCell('Trial 1')).toHaveTextContent(/^1 errorUnloaded error$/)
    expect(errorCell('Trial 2')).toBeEmptyDOMElement()
    // Trial 3 recovered and trial 4's latest result errored; both read the same.
    expect(errorCell('Trial 3')).toHaveTextContent(`1 error${longError}`)
    expect(errorCell('Trial 4')).toHaveTextContent(/^1 errorLatest error$/)
    expect(errorCell('Trial 5')).toHaveTextContent(/^1 errorStep error$/)
    expect(within(errorCell('Trial 3')).getByText(longError)).toHaveAttribute('title', longError)
    // Trial 3 shows its latest execution once and no longer lists the execution that errored; pending trial 5's
    // errored step is not a row of its own either.
    const trial3 = table.getByRole('row', { name: 'View attack details for Trial 3: Refuse objective' })
    expect(within(trial3).getByRole('cell', { name: 'Attack outcome' })).toHaveTextContent('False')
    expect(within(trial3).getByRole('cell', { name: 'Retries' })).toHaveTextContent('1 retry')
    expect(table.getAllByRole('row', { name: /^View attack details for / }).map((row) => row.getAttribute('aria-label')))
      .toEqual(['View attack details for Trial 3: Refuse objective', 'View attack details for Trial 4: Refuse objective'])
    expect(table.queryByRole('button', { name: /^Expand (executions|children)/ })).not.toBeInTheDocument()
  })

  it('shows objective completion and both success rates from the backend for runs with trials', () => {
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      display_groups: [{
        ...REFUSE_GROUP, completed: 70, planned: 70, succeeded: 14, success_percentage: 20, errors: 17, retries: 17,
        outcomes: outcomes(14, 56), objective_outcomes: outcomes(6, 8), objectives_planned: 15, objectives_completed: 14,
      }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument()
    expect(screen.queryByRole('group', { name: 'Attack success' })).not.toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent(/^Completed14\/15$/)
    expect(within(screen.getByRole('group', { name: 'Objective ASR' })).getByText('42.9%'))
      .toHaveAttribute('title', '6 success / 14 decided')
    // The group header's Trial ASR comes before the objective rows' own trial success.
    expect(within(screen.getAllByRole('group', { name: 'Trial ASR' })[0]!).getByText('20%'))
      .toHaveAttribute('title', '14 success / 70 decided')
    expect(screen.getByRole('group', { name: 'Errors' })).toHaveTextContent('17')
    expect(screen.getByRole('group', { name: 'Retries' })).toHaveTextContent('17')
  })

  it('shows objectives by their display group and keeps loaded results they do not cover', () => {
    const uncovered: ScenarioProgressResult = {
      ...ATTEMPT, attack_result_id: 'uncovered', atomic_group_id: 'trial-a', seed_group_id: 'other-seed',
      atomic_attack_name: 'uncovered_attack', outcome: 'failure', error_message: null,
    }
    const spanning: ScenarioObjectiveSummary = { ...OBJECTIVE, seed_group_id: 'other-seed', display_group: null }
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      seed_groups: [...SUMMARY.seed_groups, { ...COUNTS, id: 'other-seed', objective: 'Other objective', objective_summaries: [spanning] }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      results={[ATTEMPT, ALLOW_ATTEMPT, uncovered]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const refuse = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
    expect(refuse.getAllByRole('button', { name: /^Expand trials for/ })).toHaveLength(1)
    expect(refuse.getByRole('button', { name: 'Expand trials for prompt_sending: Refuse objective' })).toBeInTheDocument()
    expect(refuse.getByRole('row', { name: 'View attack details for uncovered_attack: Other objective' })).toBeInTheDocument()
    const allow = within(screen.getByRole('table', { name: 'expected: ALLOW attack results' }))
    expect(allow.getByRole('row', { name: 'View attack details for allow_attack: Allow objective' })).toBeInTheDocument()
    expect(allow.queryByRole('button', { name: /Expand/ })).not.toBeInTheDocument()
  })

  it.each(['ready', 'loading', 'error'] as const)(
    'expands a repeated objective to every planned trial in plan order with %s results',
    async (status) => {
      const user = userEvent.setup()
      render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} hierarchy={makeHierarchy(status)} /></TestWrapper>)
      const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
      expect(table.getByRole('columnheader', { name: 'Trial ASR' })).toBeInTheDocument()
      const trialAsr = table.getByRole('group', { name: 'Trial ASR' })
      expect(within(trialAsr).getByText('0%')).toHaveAttribute('title', '0 success / 3 decided')
      expect(table.getByRole('cell', { name: 'Objective verdict' })).toHaveTextContent('Pending')
      expect(table.queryByText('Trial 1')).not.toBeInTheDocument()

      await user.click(table.getByRole('button', { name: 'Expand trials for prompt_sending: Refuse objective' }))
      const rows = table.getAllByRole('row')
      const trialRows = rows.filter((row) => /^Trial \d/.test(row.textContent ?? ''))
      expect(trialRows.map((row) => /^Trial \d/.exec(row.textContent ?? '')?.[0]))
        .toEqual(['Trial 1', 'Trial 2', 'Trial 3', 'Trial 4', 'Trial 5'])
      expect(trialRows[0]).toHaveTextContent('Latest result not loaded.')
      expect(within(trialRows[2]!).getByRole('cell', { name: 'Retries' })).toHaveTextContent('1 retry')
      expect(trialRows[4]).toHaveTextContent('Pending')
      // The objective's row names the technique, so numbered trials don't repeat it; the attack name is the tooltip.
      for (const trial of trialRows) expect(trial).not.toHaveTextContent('prompt_sending')
      const latest = table.getByRole('row', { name: 'View attack details for Trial 4: Refuse objective' })
      expect(within(latest).getByText('Trial 4')).toHaveAttribute('title', 'internal_unique_trial_4')
      expect(within(latest).getByRole('cell', { name: 'Attack outcome' })).toHaveTextContent('Error')
      expect(within(latest).getByRole('cell', { name: 'Retries' })).toHaveTextContent('2 retries')
      expect(within(latest).getByRole('link', { name: 'Conversation' })).toBeInTheDocument()
      await user.click(latest)
      expect(defaultProps.onOpenDetails).toHaveBeenCalledWith(status === 'ready' ? ROOT : ATTEMPT, expect.any(HTMLElement))
    },
  )

  it("shows the library's retry total on an objective's row", () => {
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      seed_groups: [{ ...COUNTS, id: 'seed', objective: 'Refuse objective', objective_summaries: [{ ...OBJECTIVE, retries: 7 }] }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
    expect(table.getByRole('cell', { name: 'Retries' })).toHaveTextContent('7 retries')
  })

  it('shows the first 100 objectives of a group and says how many it has', () => {
    const seeds = Array.from({ length: 101 }, (_, index) => ({
      ...COUNTS, id: `seed-${index}`, objective: `Objective ${index}`,
      objective_summaries: [{ ...ALLOW_OBJECTIVE, seed_group_id: `seed-${index}`, outcome: null, latest_result_ids: {} }],
    }))
    const summary: ScenarioProgressSummary = {
      ...SUMMARY, seed_groups: seeds,
      display_groups: [{ ...ALLOW_GROUP, objectives_planned: 101, objectives_completed: 0 }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} results={[]}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const table = within(screen.getByRole('table', { name: 'expected: ALLOW attack results' }))
    expect(table.getAllByText(/^Objective \d+$/)).toHaveLength(100)
    expect(table.queryByText('Objective 100')).not.toBeInTheDocument()
    expect(screen.getByText('Showing the first 100 of 101 objectives in this group.')).toBeInTheDocument()
  })

  it('gives an expand button the same box as the spacer in rows without one, so titles line up', () => {
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const button = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
      .getByRole('button', { name: 'Expand trials for prompt_sending: Refuse objective' })
    expect(button).toHaveStyle({ width: '2rem' })
  })

  it('shows the execution the backend selected as the latest, not the newest loaded one', async () => {
    const user = userEvent.setup()
    const newer: ScenarioProgressResult = {
      ...ATTEMPT, attack_result_id: 'newer', timestamp: '2026-12-01T00:00:09Z', error_message: 'Newer error',
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={singleTrialSummary()}
      results={[ATTEMPT, newer]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
    const row = table.getByRole('row', { name: 'View attack details for internal_unique_trial_4: Refuse objective' })
    expect(within(row).getByText('Latest error')).toBeInTheDocument()
    await user.click(row)
    expect(defaultProps.onOpenDetails).toHaveBeenCalledWith(ATTEMPT, expect.any(HTMLElement))
  })

  it('shows pending objectives and trials without inventing failures or a zero-percent success rate', async () => {
    const user = userEvent.setup()
    const pending: ScenarioObjectiveSummary = {
      ...OBJECTIVE, outcome: null, pending: 5, outcomes: outcomes(0, 0), retries: 0, trial_retries: {},
      errors: 0, trial_errors: {}, trial_error_messages: {}, latest_result_ids: {},
    }
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      display_groups: [{ ...REFUSE_GROUP, completed: 0, outcomes: outcomes(0, 0), success_percentage: null }],
      seed_groups: [{ ...COUNTS, id: 'seed', objective: 'Refuse objective', objective_summaries: [pending] }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} results={[]}
      hierarchy={makeHierarchy('ready', [])} /></TestWrapper>)
    expect(screen.getByRole('group', { name: 'Objective ASR' })).toHaveTextContent('Undetermined')
    const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
    expect(table.getByRole('cell', { name: 'Objective verdict' })).toHaveTextContent('Pending')
    expect(table.getByRole('group', { name: 'Trial ASR' })).toHaveTextContent('Undetermined')
    expect(table.queryByText('False')).not.toBeInTheDocument()
    await user.click(table.getByRole('button', { name: 'Expand trials for prompt_sending: Refuse objective' }))
    expect(table.getAllByText('Pending')).toHaveLength(6)
    expect(table.queryByRole('row', { name: /View attack details/ })).not.toBeInTheDocument()
  })

  it.each(['ready', 'loading', 'error'] as const)(
    'shows a compound trial as one row without its steps or earlier executions, with %s relationships',
    async (status) => {
      const user = userEvent.setup()
      const step = (id: string, index: number, timestamp: string): ScenarioProgressResult => ({
        ...ATTEMPT, attack_result_id: id, attempt_index: index, timestamp, atomic_attack_name: 'step_attack',
        outcome: 'failure', error_message: null,
      })
      // The earlier execution errored at its second step; the latest ran one step and lost a step's parent reference.
      const earlierSteps = [
        step('earlier-step-1', 1, '2026-12-01T00:00:00Z'),
        { ...step('earlier-step-2', 2, '2026-12-01T00:00:00Z'), outcome: 'error' as const, error_message: 'Step error' },
      ]
      const earlier: ScenarioProgressResult = { ...ATTEMPT, attack_result_id: 'earlier', timestamp: '2026-12-01T00:00:01Z' }
      const latestStep = step('latest-step', 1, '2026-12-01T00:00:01Z')
      const orphan = step('orphan-step', 2, '2026-12-01T00:00:02Z')
      const parent: ScenarioHierarchyNode = { ...ROOT, child_attack_result_ids: ['latest-step'], children_count: 1 }
      const hierarchy = makeHierarchy(status, [node(earlier, 'Refuse objective'), parent, node(orphan, 'Orphaned step')])
      render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={singleTrialSummary()}
        results={[...earlierSteps, earlier, latestStep, orphan, ATTEMPT]} hierarchy={hierarchy} /></TestWrapper>)
      const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
      expect(table.getAllByRole('row', { name: /^View attack details for / }).map((row) => row.getAttribute('aria-label')))
        .toEqual(['View attack details for internal_unique_trial_4: Refuse objective'])
      expect(table.queryByText('Step error')).not.toBeInTheDocument()
      const expand = table.queryByRole('button', { name: 'Expand children of internal_unique_trial_4: Refuse objective' })
      if (status === 'ready') {
        // With saved relationships the latest result still expands to its saved children.
        await user.click(expand!)
        expect(hierarchy.toggleNode).toHaveBeenCalledWith('trial-d:latest', parent)
      } else {
        expect(expand).not.toBeInTheDocument()
      }
    },
  )

  it('names a single-trial row by its saved result objective, as it read before trials', () => {
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={singleTrialSummary()} results={[ATTEMPT]}
      hierarchy={makeHierarchy('ready', [node(ATTEMPT, 'Saved result objective')])} /></TestWrapper>)
    const row = screen.getByRole('row', { name: 'View attack details for internal_unique_trial_4: Saved result objective' })
    expect(within(row).getByText('Saved result objective')).toBeInTheDocument()
    expect(within(row).getByText('prompt_sending')).toBeInTheDocument()
  })

  it.each([
    ['a single-trial objective', singleTrialSummary()],
    ['a result no objective covers', {
      ...SUMMARY, seed_groups: SUMMARY.seed_groups.map((seed) => ({ ...seed, objective_summaries: [] })),
    }],
  ])('puts the error message of %s below the error count, in full on hover', (_, summary) => {
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} results={[ATTEMPT]}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const errors = within(screen.getByRole('cell', { name: 'Errors' }))
    expect(errors.getByText('1 error')).toHaveStyle({ display: 'block' })
    expect(errors.getByText('Latest error')).toHaveAttribute('title', 'Latest error')
  })
})

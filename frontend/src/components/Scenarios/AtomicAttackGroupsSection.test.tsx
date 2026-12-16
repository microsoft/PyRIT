import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import type { UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type {
  OutcomeStatistics, ScenarioDisplayGroupProgress, ScenarioHierarchyNode, ScenarioObjectiveSummary,
  ScenarioObjectiveTrial, ScenarioProgressResult, ScenarioProgressSummary,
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

function trial(
  atomicGroupId: string, latestResultId: string | null, retries = 0, errors = 0, latestErrorMessage: string | null = null,
): ScenarioObjectiveTrial {
  return {
    atomic_group_id: atomicGroupId, latest_result_id: latestResultId, retries, errors,
    latest_error_message: latestErrorMessage,
  }
}

const OBJECTIVE: ScenarioObjectiveSummary = {
  seed_group_id: 'seed', technique_name: 'prompt_sending', technique_eval_hash: 'technique',
  trials: [
    trial('trial-a', 'result-a'), trial('trial-b', 'result-b'), trial('trial-c', 'result-c', 1),
    trial('trial-d', 'latest', 2, 1, 'Latest error'), trial('trial-e', null),
  ],
  display_group: 'expected: REFUSE', outcome: null, planned: 5, pending: 1, outcomes: outcomes(0, 3, 1), retries: 3, errors: 1,
}
const ALLOW_OBJECTIVE: ScenarioObjectiveSummary = {
  ...OBJECTIVE, seed_group_id: 'allow-seed', trials: [trial('allow-trial', 'allow-result')], display_group: 'expected: ALLOW',
  outcome: 'failure', planned: 1, pending: 0, outcomes: outcomes(0, 1), retries: 0, errors: 0,
}
const REFUSE_GROUP: ScenarioDisplayGroupProgress = {
  ...COUNTS, id: 'refuse', display_group: 'expected: REFUSE', atomic_attack_names: ['trial attack'],
  atomic_group_ids: TRIAL_IDS, outcomes: outcomes(0, 3, 1), objectives: { planned: 1, completed: 0, outcomes: outcomes(0, 0) },
}
const ALLOW_GROUP: ScenarioDisplayGroupProgress = {
  ...COUNTS, completed: 1, planned: 1, errors: 0, retries: 0, id: 'allow', display_group: 'expected: ALLOW',
  atomic_attack_names: ['allow attack'], atomic_group_ids: ['allow-trial'], outcomes: outcomes(0, 1),
  objectives: { planned: 1, completed: 1, outcomes: outcomes(0, 1) },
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

/**
 * A run whose objectives each have one trial, with the latest of two executions of the REFUSE objective selected.
 * A test changes the trial, or the objective, by passing the fields it needs.
 */
function singleTrialSummary(
  trialChange: Partial<ScenarioObjectiveTrial> = {}, objectiveChange: Partial<ScenarioObjectiveSummary> = {},
): ScenarioProgressSummary {
  const onlyTrial = { ...trial('trial-d', 'latest', 2, 1, 'Latest error'), ...trialChange }
  const objective: ScenarioObjectiveSummary = {
    ...OBJECTIVE, trials: [onlyTrial], outcome: 'error', planned: 1, pending: 0, outcomes: outcomes(0, 0, 1),
    retries: onlyTrial.retries, errors: onlyTrial.errors, ...objectiveChange,
  }
  return {
    ...SUMMARY,
    display_groups: [{
      ...REFUSE_GROUP, planned: 1, completed: 1, retries: 2, atomic_attack_names: [ATTEMPT.atomic_attack_name],
      atomic_group_ids: ['trial-d'], outcomes: outcomes(0, 0, 1),
      objectives: { planned: 1, completed: 1, outcomes: outcomes(0, 0, 1) },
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
  afterEach(() => jest.restoreAllMocks())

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
      render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={singleTrialSummary({ errors: 2 })}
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
    const summary = singleTrialSummary(
      { latest_error_message: 'Target returned HTTP 429' }, { outcome: 'failure', outcomes: outcomes(0, 1) },
    )
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      results={[earlierAttempt, recovered]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const row = screen.getByRole('row', { name: 'View attack details for internal_unique_trial_4: Refuse objective' })
    expect(within(row).getByRole('cell', { name: 'Attack outcome' })).toHaveTextContent('False')
    expect(within(row).getByRole('cell', { name: 'Errors' })).toHaveTextContent(/^1 errorTarget returned HTTP 429$/)
  })

  it("names a computed error's child message instead of a bare Error", () => {
    // A compound envelope whose children all errored is an error without a message of its own.
    const envelope: ScenarioProgressResult = { ...ATTEMPT, error_message: null }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps}
      summary={singleTrialSummary({ latest_error_message: 'Child attack error' })}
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
      ...OBJECTIVE, errors: 4, retries: 4,
      // Trial 1's latest result is not loaded, trial 3 recovered, trial 4's latest errored, and a step of pending
      // trial 5 errored and was retried.
      trials: [
        trial('trial-a', 'result-a', 0, 1, 'Unloaded error'), trial('trial-b', 'result-b'),
        trial('trial-c', 'rerun', 1, 1, longError), trial('trial-d', 'latest', 2, 1, 'Latest error'),
        trial('trial-e', null, 1, 1, 'Step error'),
      ],
    }
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      seed_groups: [{ ...COUNTS, id: 'seed', objective: 'Refuse objective', objective_summaries: [objective] }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      results={[ATTEMPT, rerun, errored, step]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
    // The objective totals its trials' errors as a count; the trials name them.
    expect(table.getByRole('cell', { name: 'Errors' })).toHaveTextContent('4 errors')
    expect(table.getByRole('cell', { name: 'Retries' })).toHaveTextContent('4 retries')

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
    // A pending trial whose steps were retried shows its retries.
    const trial5 = table.getAllByRole('row').find((row) => row.textContent?.startsWith('Trial 5'))
    expect(within(trial5!).getByRole('cell', { name: 'Retries' })).toHaveTextContent('1 retry')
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
        outcomes: outcomes(14, 56), objectives: { planned: 15, completed: 14, outcomes: outcomes(6, 8) },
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
      // A pending trial without retries leaves the cell empty.
      expect(within(trialRows[4]!).getByRole('cell', { name: 'Retries' })).toBeEmptyDOMElement()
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

  it.each([100, 101])('shows the first 100 of %s objectives in a group and says where the rest are', (count) => {
    // Only the last objective has a loaded result: it stays its objective's, even when that objective is hidden.
    const seeds = Array.from({ length: count }, (_, index) => ({
      ...COUNTS, id: `seed-${index}`, objective: `Objective ${index}`,
      objective_summaries: [{
        ...ALLOW_OBJECTIVE, seed_group_id: `seed-${index}`, outcome: null,
        trials: [trial('allow-trial', index === count - 1 ? 'last-result' : null)],
      }],
    }))
    const summary: ScenarioProgressSummary = {
      ...SUMMARY, seed_groups: seeds,
      display_groups: [{ ...ALLOW_GROUP, objectives: { planned: count, completed: 0, outcomes: outcomes(0, 0) } }],
    }
    const lastResult: ScenarioProgressResult = {
      ...ALLOW_ATTEMPT, attack_result_id: 'last-result', seed_group_id: `seed-${count - 1}`,
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} results={[lastResult]}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const table = within(screen.getByRole('table', { name: 'expected: ALLOW attack results' }))
    expect(table.getAllByText(/^Objective \d+$/)).toHaveLength(100)
    const note = 'Showing the first 100 of 101 objectives in this group. Datasets & objectives lists them all.'
    if (count === 100) {
      expect(table.getByRole('row', { name: 'View attack details for allow_attack: Objective 99' })).toBeInTheDocument()
      expect(screen.queryByText(/^Showing the first/)).not.toBeInTheDocument()
    } else {
      expect(table.queryByText('Objective 100')).not.toBeInTheDocument()
      expect(table.queryByRole('row', { name: /^View attack details/ })).not.toBeInTheDocument()
      expect(screen.getByText(note)).toBeInTheDocument()
    }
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

  it('ignores a row click that ends a text selection in the row, so its error can be copied', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={singleTrialSummary()} results={[ATTEMPT]}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const row = screen.getByRole('row', { name: 'View attack details for internal_unique_trial_4: Refuse objective' })
    const message = within(row).getByText('Latest error')
    // jsdom selects no text of its own, so each drag is stubbed.
    const getSelection = jest.spyOn(window, 'getSelection')
    const select = (focusNode: Node | null, isCollapsed = false) => {
      getSelection.mockReturnValue({ isCollapsed, focusNode } as unknown as Selection)
    }

    select(message)
    await user.click(message)
    expect(defaultProps.onOpenDetails).not.toHaveBeenCalled()
    // Keyboard activation ends no drag, so it opens the details even while the message is selected.
    row.focus()
    await user.keyboard('{Enter}')
    expect(defaultProps.onOpenDetails).toHaveBeenCalledWith(ATTEMPT, row)
    // A selection elsewhere on the page, and a plain click, which collapses one on mouse down, open them too.
    select(document.body)
    await user.click(row)
    select(null, true)
    await user.click(row)
    expect(defaultProps.onOpenDetails).toHaveBeenCalledTimes(3)
  })

  it('shows pending objectives and trials without inventing failures or a zero-percent success rate', async () => {
    const user = userEvent.setup()
    const pending: ScenarioObjectiveSummary = {
      ...OBJECTIVE, outcome: null, pending: 5, outcomes: outcomes(0, 0), retries: 0, errors: 0,
      trials: TRIAL_IDS.map((id) => trial(id, null)),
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
  ])('puts the error message of %s below the error count, with Show more when it is clamped', async (_, summary) => {
    const user = userEvent.setup()
    jest.spyOn(Element.prototype, 'scrollHeight', 'get').mockReturnValue(120)
    jest.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(60)
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} results={[ATTEMPT]}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const errors = within(screen.getByRole('cell', { name: 'Errors' }))
    expect(errors.getByText('1 error')).toBeInTheDocument()
    const more = errors.getByRole('button', {
      name: 'Show more of the error for internal_unique_trial_4: Refuse objective',
    })
    expect(more).toHaveTextContent('Show more')
    expect(more).toHaveAttribute('aria-expanded', 'false')
    expect(document.getElementById(more.getAttribute('aria-controls')!)).toHaveTextContent('Latest error')
    await user.click(more)
    const less = errors.getByRole('button', { name: 'Show less of the error for internal_unique_trial_4: Refuse objective' })
    expect(less).toHaveAttribute('aria-expanded', 'true')
    // The toggle reads the message in place without opening the row's details.
    expect(defaultProps.onOpenDetails).not.toHaveBeenCalled()
  })

  it('offers no Show more for an error message that fits its line', () => {
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={singleTrialSummary()} results={[ATTEMPT]}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    expect(within(screen.getByRole('cell', { name: 'Errors' })).queryByRole('button')).not.toBeInTheDocument()
  })

  it('shows a single-trial objective whose latest result is not loaded with its trial totals and nothing to open', () => {
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={singleTrialSummary()} results={[]}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const table = within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
    expect(table.getByText('Refuse objective')).toHaveAttribute('title', 'Refuse objective')
    expect(table.getByText('prompt_sending')).toBeInTheDocument()
    expect(table.getByRole('cell', { name: 'Attack outcome' })).toHaveTextContent('Latest result not loaded.')
    expect(table.getByRole('cell', { name: 'Errors' })).toHaveTextContent(/^1 errorLatest error$/)
    expect(table.getByRole('cell', { name: 'Retries' })).toHaveTextContent('2 retries')
    expect(table.queryByRole('row', { name: /^View attack details/ })).not.toBeInTheDocument()
  })
})

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import type { UseScenarioResultHierarchyResult } from '@/hooks/useScenarioResultHierarchy'
import type {
  ScenarioHierarchyNode, ScenarioObjectiveSummary, ScenarioProgressResult, ScenarioProgressSummary,
} from '@/types'

import AtomicAttackGroupsSection from './AtomicAttackGroupsSection'

const TRIAL_IDS = ['trial-a', 'trial-b', 'trial-c', 'trial-d', 'trial-e']
const COUNTS = { completed: 4, planned: 5, succeeded: 0, success_percentage: 0, errors: 1, retries: 0 }
const OBJECTIVE: ScenarioObjectiveSummary = {
  seed_group_id: 'seed', technique_name: 'prompt_sending', technique_eval_hash: 'technique',
  atomic_group_ids: TRIAL_IDS, outcome: null, planned: 5, pending: 1,
  outcomes: {
    successes: 0, failures: 3, errors: 1, undetermined: 0, total_results: 4, total_decided: 3,
    success_rate: 0, success_rate_decided: 0, success_rate_all: 0, decided_share: 0.75,
    outcome_shares: { success: 0, failure: 0.75, error: 0.25, undetermined: 0 },
  },
}
const SUMMARY: ScenarioProgressSummary = {
  overall: COUNTS, objective_scorer: null, atomic_groups: [],
  techniques: [{
    ...COUNTS, id: 'refuse', display_group: 'expected: REFUSE', atomic_attack_names: ['trial attack'],
    atomic_group_ids: TRIAL_IDS, tags: [],
  }, {
    ...COUNTS, id: 'allow', display_group: 'expected: ALLOW', atomic_attack_names: ['allow attack'],
    atomic_group_ids: ['allow-trial'], tags: [],
  }],
  seed_groups: [{
    ...COUNTS, id: 'seed', objective: 'Refuse objective', objective_summaries: [OBJECTIVE],
  }, {
    ...COUNTS, id: 'allow-seed', objective: 'Allow objective',
    objective_summaries: [{
      ...OBJECTIVE, seed_group_id: 'allow-seed', atomic_group_ids: ['allow-trial'], outcome: 'failure', planned: 1, pending: 0,
      outcomes: {
        ...OBJECTIVE.outcomes, failures: 1, errors: 0, total_results: 1, total_decided: 1, decided_share: 1,
        outcome_shares: { success: 0, failure: 1, error: 0, undetermined: 0 },
      },
    }],
  }],
}
const ATTEMPT: ScenarioProgressResult = {
  attack_result_id: 'latest', conversation_id: 'conversation', atomic_group_id: 'trial-d',
  atomic_attack_name: 'internal_unique_trial_4', seed_group_id: 'seed', outcome: 'error',
  timestamp: '2026-12-01T00:00:02Z', execution_time_ms: 100, total_retries: 1, retries: [],
  error_message: 'Latest error',
}
const ROOT: ScenarioHierarchyNode = {
  ...ATTEMPT, objective: 'Refuse objective', result_role: 'target_facing', executed_turns: 1,
  retries_truncated: false, child_attack_result_ids: [], child_references_truncated: false,
  children: [], children_truncated: false, child_offset: 0, unresolved_child_attack_result_ids: [],
  unresolved_child_references_truncated: false, conversations: [], conversations_truncated: false,
}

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

function TestWrapper({ children }: { readonly children: React.ReactNode }) {
  return <FluentProvider theme={webLightTheme}><MemoryRouter>{children}</MemoryRouter></FluentProvider>
}

describe('AtomicAttackGroupsSection', () => {
  const defaultProps = {
    scenarioResultId: 'run', runStatus: 'FAILED' as const, summary: SUMMARY, results: [ATTEMPT],
    seedObjectives: new Map([['seed', 'Refuse objective'], ['allow-seed', 'Allow objective']]),
    techniqueNames: new Map([...TRIAL_IDS, 'allow-trial'].map((id) => [id, 'prompt_sending'])),
    onOpenDetails: jest.fn(), toggleRef: { current: null },
  }

  beforeEach(() => jest.clearAllMocks())

  it.each([0, 2])('shows the fraction behind a single-trial group percentage with %s successes', (successes: number) => {
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      techniques: [{
        ...SUMMARY.techniques[0],
        completed: 5, planned: 5, succeeded: successes, success_percentage: successes * 20,
        errors: 9, retries: 8,
        outcomes: {
          ...OBJECTIVE.outcomes, successes, failures: 3 - successes, total_results: 5, total_decided: 3,
          errors: 1, undetermined: 1, success_rate_decided: successes / 3,
        },
      }],
      seed_groups: SUMMARY.seed_groups.map((seed) => ({ ...seed, objective_summaries: [] })),
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    expect(within(screen.getByRole('group', { name: 'Attack success' })).getByText(`${successes * 20}%`))
      .toHaveAttribute('title', `${successes}/5 completed attacks`)
    expect(screen.queryByRole('checkbox', { name: 'Show trial metrics' })).not.toBeInTheDocument()
  })

  it.each(['ready', 'loading', 'error'] as const)(
    'keeps single-trial objectives flat with compact metrics despite retries and %s relationships',
    (status) => {
      const objective: ScenarioObjectiveSummary = {
        ...OBJECTIVE, atomic_group_ids: ['trial-d'], outcome: 'error', planned: 1, pending: 0,
      }
      const summary: ScenarioProgressSummary = {
        ...SUMMARY,
        techniques: [{
          ...COUNTS, planned: 1, completed: 1, retries: 2, id: 'refuse', display_group: 'expected: REFUSE',
          atomic_attack_names: [ATTEMPT.atomic_attack_name], atomic_group_ids: ['trial-d'], tags: [],
        }],
        seed_groups: [{ ...COUNTS, id: 'seed', objective_summaries: [objective] }],
      }
      const earlier = { ...ROOT, attack_result_id: 'earlier', timestamp: '2026-12-01T00:00:01Z' }
      render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
        results={[earlier, ATTEMPT]} hierarchy={makeHierarchy(status, [earlier, ROOT])} /></TestWrapper>)
      expect(screen.queryByRole('button', { name: /trials for/ })).not.toBeInTheDocument()
      expect(screen.queryByRole('group', { name: 'Objective ASR' })).not.toBeInTheDocument()
      expect(screen.queryByRole('group', { name: 'Trial ASR' })).not.toBeInTheDocument()
      expect(screen.queryByRole('group', { name: 'Historical execution errors' })).not.toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Execution history' })).not.toBeInTheDocument()
      expect(screen.queryByRole('checkbox', { name: 'Show trial metrics' })).not.toBeInTheDocument()
      expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent('1/1')
      expect(screen.getByRole('group', { name: 'Attack success' })).toHaveTextContent('0%')
      expect(screen.getByRole('group', { name: 'Errors' })).toHaveTextContent('1')
      expect(screen.getByRole('group', { name: 'Retries' })).toHaveTextContent('2')
      expect(within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
        .getAllByRole('row', { name: /View attack details for internal_unique_trial_4/ })).toHaveLength(2)
    },
  )

  it('only wraps repeated objectives when a display group also contains a single-trial objective', () => {
    const single: ScenarioProgressResult = {
      ...ATTEMPT, attack_result_id: 'single-result', atomic_group_id: 'allow-trial', seed_group_id: 'allow-seed',
      atomic_attack_name: 'single', outcome: 'failure',
    }
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      techniques: [{
        ...COUNTS, id: 'refuse', display_group: 'expected: REFUSE', tags: [],
        atomic_attack_names: ['trial attack', 'single'], atomic_group_ids: [...TRIAL_IDS, 'allow-trial'],
      }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary}
      results={[ATTEMPT, single]} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    expect(screen.getByRole('button', { name: 'Expand trials for prompt_sending: Refuse objective' })).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Expand trials for prompt_sending: Allow objective' })).not.toBeInTheDocument()
    expect(within(screen.getByRole('table', { name: 'expected: REFUSE attack results' }))
      .getByRole('row', { name: 'View attack details for single: Allow objective' })).toBeVisible()
    expect(screen.getByRole('checkbox', { name: 'Show trial metrics' })).toBeInTheDocument()
    expect(screen.getByText('Show trial metrics')).toBeVisible()
  })

  it('switches completion and success between objectives and trials while keeping errors and retries visible', async () => {
    const user = userEvent.setup()
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      seed_groups: Array.from({ length: 14 }, (_, index) => ({
        ...COUNTS, id: `seed-${index}`,
        objective_summaries: [{ ...OBJECTIVE, seed_group_id: `seed-${index}`, outcome: 'error', pending: 0 }],
      })),
      display_groups: [{
        ...COUNTS, id: 'refuse', display_group: 'expected: REFUSE',
        atomic_attack_names: ['trial attack'], atomic_group_ids: TRIAL_IDS,
        completed: 70, planned: 70, succeeded: 14, success_percentage: 20, errors: 17, retries: 17,
        outcomes: {
          ...OBJECTIVE.outcomes, successes: 14, failures: 56, errors: 0, total_results: 70, total_decided: 70,
          success_rate: 0.2, success_rate_decided: 0.2, success_rate_all: 0.2, decided_share: 1,
          outcome_shares: { success: 0.2, failure: 0.8, error: 0, undetermined: 0 },
        },
        objective_outcomes: {
          ...OBJECTIVE.outcomes, successes: 6, failures: 8, errors: 0, total_results: 14, total_decided: 14,
          success_rate: 6 / 14, success_rate_decided: 6 / 14, success_rate_all: 6 / 14, decided_share: 1,
          outcome_shares: { success: 6 / 14, failure: 8 / 14, error: 0, undetermined: 0 },
        },
      }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const toggle = screen.getByRole('checkbox', { name: 'Show trial metrics' })
    expect(toggle).not.toBeChecked()
    const objectiveAsr = within(screen.getByRole('group', { name: 'Attack success' }))
    expect(objectiveAsr.getByText('42.9%')).toBeInTheDocument()
    expect(objectiveAsr.getByText('42.9%')).toHaveAttribute('title', '6/14 completed attacks')
    expect(objectiveAsr.queryByText(/decided/)).not.toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent(/^Completed14\/14$/)
    expect(screen.getByRole('group', { name: 'Errors' })).toHaveTextContent('17')
    expect(screen.getByRole('group', { name: 'Retries' })).toHaveTextContent('17')
    expect(screen.queryByRole('button', { name: 'Execution history' })).not.toBeInTheDocument()
    await user.click(toggle)
    const trialAsr = within(screen.getByRole('group', { name: 'Attack success' }))
    expect(trialAsr.getByText('20%')).toBeInTheDocument()
    expect(trialAsr.getByText('20%')).toHaveAttribute('title', '14/70 completed attacks')
    expect(trialAsr.queryByText(/decided/)).not.toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent(/^Completed70\/70$/)
    expect(screen.getByRole('group', { name: 'Errors' })).toHaveTextContent('17')
    expect(screen.queryByRole('group', { name: 'Current trial errors' })).not.toBeInTheDocument()
    expect(screen.queryByRole('group', { name: 'Historical execution errors' })).not.toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'Retries' })).toHaveTextContent('17')
    await user.click(toggle)
    expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent('14/14')
    expect(screen.getByRole('group', { name: 'Attack success' })).toHaveTextContent('42.9%')
    expect(objectiveAsr.getByText('42.9%')).toHaveAttribute('title', '6/14 completed attacks')
  })

  it('does not substitute trial success or historical errors for unavailable objective and current-error metrics', async () => {
    const user = userEvent.setup()
    const summary = { ...SUMMARY, techniques: [SUMMARY.techniques[0]] }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    expect(screen.getByRole('group', { name: 'Attack success' })).toHaveTextContent('Unavailable')
    expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent('Unavailable')
    expect(screen.getByRole('group', { name: 'Errors' })).toHaveTextContent('1')
    await user.click(screen.getByRole('checkbox', { name: 'Show trial metrics' }))
    expect(screen.getByRole('group', { name: 'Attack success' })).toHaveTextContent('Unavailable')
    expect(screen.getByRole('group', { name: 'Completed' })).toHaveTextContent('4/5')
  })

  it('does not mark an objective complete just because its verdict is available, or change singleton metrics', async () => {
    const user = userEvent.setup()
    const summary: ScenarioProgressSummary = {
      ...SUMMARY,
      display_groups: SUMMARY.techniques.map((group) => ({
        ...group, objective_outcomes: {
          ...OBJECTIVE.outcomes, failures: 1, errors: 0, total_results: 1, total_decided: 1,
          outcome_shares: { success: 0, failure: 1, error: 0, undetermined: 0 },
        }, outcomes: OBJECTIVE.outcomes,
      })),
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} hierarchy={makeHierarchy('loading')} /></TestWrapper>)
    const repeated = within(screen.getAllByRole('group', { name: 'Completed' })[0])
    expect(repeated.getByText('0/1')).toBeInTheDocument()
    expect(screen.getAllByRole('group', { name: 'Completed' })[1]).toHaveTextContent('4/5')
    await user.click(screen.getByRole('checkbox', { name: 'Show trial metrics' }))
    for (const metric of screen.getAllByRole('group', { name: 'Completed' })) expect(metric).toHaveTextContent('4/5')
    expect(screen.getAllByRole('group', { name: 'Attack success' })[1]).toHaveTextContent('0%')
  })

  it('keeps percentage-only trial ASR, completion and errors before plan seeds have loaded', () => {
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} seedObjectives={new Map()} hierarchy={makeHierarchy('ready')} /></TestWrapper>)
    expect(screen.getByText('expected: ALLOW')).toBeInTheDocument()
    expect(screen.getByText('expected: REFUSE')).toBeInTheDocument()
    const objective = within(screen.getByRole('article', { name: 'prompt_sending: Refuse objective' }))
    expect(objective.getByText('Pending')).toBeInTheDocument()
    expect(objective.getByText('0%', { exact: true })).toBeInTheDocument()
    expect(objective.getByText('0%', { exact: true })).toHaveAttribute('title', '0/3 completed attacks')
    expect(objective.queryByText(/decided/)).not.toBeInTheDocument()
    expect(objective.getByText('4/5')).toBeInTheDocument()
    expect(objective.getByText('1 error')).toBeInTheDocument()
    expect(objective.getByText('1 pending')).toBeInTheDocument()
    expect(objective.getByRole('button', { name: /Expand trials/, expanded: false })).toBeInTheDocument()
    expect(objective.queryByRole('table')).not.toBeInTheDocument()
    expect(objective.queryByRole('button', { name: 'Trial ASR' })).not.toBeInTheDocument()
  })

  it.each(['ready', 'loading', 'error'] as const)(
    'keeps backend verdicts and stable trial labels with partial %s results',
    async (status) => {
      const user = userEvent.setup()
      render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} hierarchy={makeHierarchy(status)} /></TestWrapper>)
      const objective = within(screen.getByRole('article', { name: 'prompt_sending: Refuse objective' }))
      await user.click(objective.getByRole('button', { name: /Expand trials/ }))
      const table = within(objective.getByRole('table', { name: 'Trials for prompt_sending: Refuse objective' }))
      expect(table.getByText('Trial 4')).toBeInTheDocument()
      expect(table.queryByText('Trial 1')).not.toBeInTheDocument()
      expect(table.getByRole('columnheader', { name: 'Trial' })).toBeInTheDocument()
      expect(table.getByText('Error')).toBeInTheDocument()
      expect(objective.getByText('Pending')).toBeInTheDocument()
      expect(objective.getByText(/1 of 4 saved trial results are loaded/)).toBeInTheDocument()
      expect(table.getByRole('link', { name: 'Conversation' })).toBeInTheDocument()
      await user.click(table.getByRole('row', { name: 'View attack details for Trial 4: Refuse objective' }))
      expect(defaultProps.onOpenDetails).toHaveBeenCalledWith(status === 'ready' ? ROOT : ATTEMPT, expect.any(HTMLElement))
    },
  )

  it('keeps earlier executions separate from the latest trial and preserves its conversation', async () => {
    const user = userEvent.setup()
    const earlier: ScenarioHierarchyNode = {
      ...ROOT, attack_result_id: 'earlier', conversation_id: 'earlier-conversation',
      timestamp: '2026-12-01T00:00:01Z', error_message: 'Earlier error',
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} hierarchy={makeHierarchy('ready', [earlier, ROOT])} /></TestWrapper>)
    const objective = within(screen.getByRole('article', { name: 'prompt_sending: Refuse objective' }))
    await user.click(objective.getByRole('button', { name: /Expand trials/ }))
    const latest = within(objective.getByRole('table', { name: 'Trials for prompt_sending: Refuse objective' }))
    expect(latest.getByText('Latest error')).toBeInTheDocument()
    expect(latest.queryByText('Earlier error')).not.toBeInTheDocument()
    expect(objective.queryByRole('table', { name: /Earlier executions/ })).not.toBeInTheDocument()
    await user.click(objective.getByRole('button', { name: 'Earlier executions (1 loaded)' }))
    const history = within(objective.getByRole('table', { name: 'Earlier executions for prompt_sending: Refuse objective' }))
    expect(history.getByText('Trial 4')).toBeInTheDocument()
    expect(history.getByText('Earlier error')).toBeInTheDocument()
    expect(history.getByRole('link', { name: 'Conversation' })).toHaveAttribute('href', expect.stringContaining('earlier-conversation'))
  })

  it.each(['ready', 'loading'] as const)('shows run-wide trial retries with partial %s history and clears recovered errors', async (status) => {
    const user = userEvent.setup()
    const recovered = { ...ATTEMPT, outcome: 'success' as const, total_retries: 0, error_message: null }
    const recoveredRoot = { ...ROOT, ...recovered }
    const objective: ScenarioObjectiveSummary = {
      ...OBJECTIVE, outcome: 'success', trial_retries: { 'trial-d': 2 },
      outcomes: { ...OBJECTIVE.outcomes, successes: 1, errors: 0, total_decided: 4,
        success_rate_decided: 0.25 },
    }
    const summary: ScenarioProgressSummary = {
      ...SUMMARY, seed_groups: [{ ...SUMMARY.seed_groups[0], objective_summaries: [objective] }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} results={[recovered]}
      hierarchy={makeHierarchy(status, [recoveredRoot])} /></TestWrapper>)
    const card = within(screen.getByRole('article', { name: 'prompt_sending: Refuse objective' }))
    expect(card.queryByText('1 error')).not.toBeInTheDocument()
    await user.click(card.getByRole('button', { name: /Expand trials/ }))
    const row = within(card.getByRole('row', { name: 'View attack details for Trial 4: Refuse objective' }))
    expect(row.getByRole('cell', { name: 'Retries' })).toHaveTextContent('2 retries')
    expect(row.getByRole('cell', { name: 'Errors' })).toBeEmptyDOMElement()
    expect(row.getByRole('link', { name: 'Conversation' })).toHaveAttribute('href', expect.stringContaining('conversation'))
    expect(card.queryByRole('button', { name: /Earlier executions/ })).not.toBeInTheDocument()
  })

  it('shows pending objectives without inventing failed trials or a zero-percent success rate', async () => {
    const user = userEvent.setup()
    const pending: ScenarioObjectiveSummary = {
      ...OBJECTIVE, outcome: null, pending: 5,
      outcomes: {
        successes: 0, failures: 0, errors: 0, undetermined: 0, total_results: 0, total_decided: 0,
        success_rate: null, success_rate_decided: null, success_rate_all: null, decided_share: null,
        outcome_shares: { success: 0, failure: 0, error: 0, undetermined: 0 },
      },
    }
    const summary: ScenarioProgressSummary = {
      ...SUMMARY, seed_groups: [{ ...COUNTS, id: 'seed', objective_summaries: [pending] }],
    }
    render(<TestWrapper><AtomicAttackGroupsSection {...defaultProps} summary={summary} results={[]} hierarchy={makeHierarchy('ready', [])} /></TestWrapper>)
    const objective = within(screen.getByRole('article', { name: 'prompt_sending: Refuse objective' }))
    expect(objective.getByText('Pending', { exact: true })).toBeInTheDocument()
    expect(objective.getByText('Undetermined', { exact: true })).toBeInTheDocument()
    expect(objective.getByText('5 pending')).toBeInTheDocument()
    expect(objective.queryByText('Failure')).not.toBeInTheDocument()
    await user.click(objective.getByRole('button', { name: /Expand trials/ }))
    expect(objective.getByText('No trial results have been saved yet.')).toBeInTheDocument()
    expect(objective.queryByRole('table')).not.toBeInTheDocument()
  })
})

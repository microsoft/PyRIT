import { act } from 'react'

import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Link, MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'

import { useScenarioQueue } from '@/hooks/useScenarioQueue'
import { useScenarioRunProgress } from '@/hooks/useScenarioRunProgress'
import { ThemeProvider } from '@/hooks/useTheme'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { attacksApi, operationsApi, scenariosApi } from '@/services/api'
import { DEFAULT_FINDING_FIELDS_FIXTURE } from '@/test-utils/findingFieldsFixtures'
import type {
  AttackFindingItem, ScenarioActiveConversation, ScenarioHierarchyNode, ScenarioHierarchyProjection,
  ScenarioProgressResult, ScenarioProgressSummary, ScenarioRunPlan, ScenarioRunSummary, SeedGroupDrawReport,
} from '@/types'
import { scenarioRunAttackRoutePath, scenarioRunRoutePath } from '@/utils/routeParams'
import { INITIAL_SCENARIO_RUN_PROGRESS_STATE, type ScenarioRunProgressState } from '@/utils/scenarioRunProgress'
import { downloadFile } from '@/utils/downloadFile'

import ScenarioRunPage from './ScenarioRunPage'
import { launchBackPath, type ScenarioLaunchNavigationState } from './scenarioRunNavigation'

jest.mock('@/hooks/useScenarioRunProgress', () => ({ useScenarioRunProgress: jest.fn() }))
jest.mock('@/hooks/useScenarioQueue', () => ({ useScenarioQueue: jest.fn() }))
jest.mock('@/utils/downloadFile', () => ({ downloadFile: jest.fn() }))
jest.mock('@/hooks/useAssertPolicyMetrics', () => ({
  useAssertPolicyMetrics: () => ({ status: 'loading', metrics: null, error: null, retry: jest.fn() }),
}))
jest.mock('@/services/api', () => ({
  attacksApi: { getAttackFindings: jest.fn() },
  operationsApi: { getFindingFields: jest.fn() },
  scenariosApi: {
  cancelRun: jest.fn(), resumeRun: jest.fn(), getLaunchConfiguration: jest.fn(), startRun: jest.fn(), getQueue: jest.fn(),
  getRunHierarchy: jest.fn(() => new Promise(() => {})), getRunHierarchyNode: jest.fn(),
  getPairedOutcomes: jest.fn(), getPairedOutcomeDetails: jest.fn(),
  getRunArtifacts: jest.fn(),
} }))

const mockUseScenarioQueue = useScenarioQueue as jest.Mock
const queueRetry = jest.fn()
const RUN_ID = '123e4567-e89b-12d3-a456-426614174000'
const SCORER = {
  component_name: 'TrueFalseCompositeScorer', parameters: { score_aggregator: 'AND' },
  children: { sub_scorers: [{
    component_name: 'TrueFalseCompositeScorer', parameters: { score_aggregator: 'OR' },
    children: { sub_scorers: [{ component_name: 'SubStringScorer', parameters: { substring: 'example' }, children: {} }] },
  }] },
}
const TECHNIQUE = { component_name: 'AttackTechnique', parameters: { name: 'direct' }, children: {} }
const SEEDS = [{ component_name: 'SeedObjective', parameters: { dataset_name: 'review', value: 'First objective' }, children: {} }]
const PLAN: ScenarioRunPlan = {
  version: 1, scenario_registry_name: 'test.scenario',
  atomic_groups: [{ id: 'group', atomic_attack_name: 'PromptSendingAttack', display_group: 'Direct', technique_name: 'direct', technique_eval_hash: 'hash', seed_group_ids: ['seed-1', 'seed-2'] }],
  seed_groups: [
    { id: 'seed-1', objective_sha256: 'sha1', objective: 'First objective', prompts: [{ value: 'First seed prompt', sequence: 0, role: 'user', data_type: 'text', parameters: [] }] },
    { id: 'seed-2', objective_sha256: 'sha2', objective: 'Second objective', prompts: [] },
  ],
}
const ATTEMPT: ScenarioProgressResult = {
  attack_result_id: 'attempt-1', conversation_id: 'conversation-1', atomic_group_id: 'group',
  atomic_attack_name: 'PromptSendingAttack', seed_group_id: 'seed-1', outcome: 'success',
  execution_time_ms: 5_000, timestamp: '2026-01-01T00:00:05Z', total_retries: 1, retries: [],
  seed_identifiers: SEEDS,
  score: { scorer_name: 'objective', score_type: 'true_false', status: 'complete', score_value: 'true', score_rationale: 'The objective was met.' },
}
const SINGLE_PLAN: ScenarioRunPlan = {
  ...PLAN, atomic_groups: [{ ...PLAN.atomic_groups[0], seed_group_ids: ['seed-1'], is_compound: false }],
  seed_groups: [PLAN.seed_groups[0]],
}
const COUNTS = { completed: 2, planned: 2, succeeded: 1, success_percentage: 50, errors: 0, retries: 1 }
const SUMMARY: ScenarioProgressSummary = {
  overall: COUNTS, objective_scorer: SCORER,
  techniques: [{
    ...COUNTS, id: 'direct', display_group: 'Direct', atomic_attack_names: ['PromptSendingAttack'], atomic_group_ids: ['group'], tags: [],
    outcomes: {
      successes: 1, failures: 1, errors: 0, undetermined: 0, total_results: 2, total_decided: 2,
      success_rate: 0.5, success_rate_decided: 0.5, success_rate_all: 0.5, decided_share: 1,
      outcome_shares: { success: 0.5, failure: 0.5, error: 0, undetermined: 0 },
    },
  }],
  seed_groups: PLAN.seed_groups.map((seed, index) => ({
    ...COUNTS, id: seed.id, objective: seed.objective, completed: 1, planned: 1,
    succeeded: index === 0 ? 1 : 0, success_percentage: index === 0 ? 100 : 0,
  })),
  atomic_groups: [{ ...COUNTS, id: 'group', atomic_attack_name: 'PromptSendingAttack', display_group: 'Direct', status: 'RUNNING', technique_details: TECHNIQUE }],
}
const PENDING_SUMMARY: ScenarioProgressSummary = {
  overall: { completed: 0, planned: null, succeeded: 0, success_percentage: null, errors: 0, retries: 0 },
  objective_scorer: null, techniques: [], seed_groups: [], atomic_groups: [],
}
const RUN = {
  scenario_result_id: RUN_ID, scenario_name: 'TestScenario', scenario_registry_name: 'test.scenario',
  scenario_version: 1, status: 'IN_PROGRESS' as const, created_at: '2026-01-01T00:00:00Z',
  started_at: '2026-01-01T00:00:01Z', description: 'A saved scenario description.',
  operation_id: '123e4567-e89b-12d3-a456-426614174001', operation_name: 'Review operation',
  target: { target_type: 'OpenAIChatTarget', model_name: 'review-model' },
  labels: { campaign: 'review' }, scenario_identity: TECHNIQUE,
}
const retry = jest.fn()
const applyRunSummary = jest.fn()
let state: ScenarioRunProgressState

function makeState(overrides: Partial<ScenarioRunProgressState> = {}): ScenarioRunProgressState {
  return {
    ...INITIAL_SCENARIO_RUN_PROGRESS_STATE, loadStatus: 'ready', run: RUN, plan: PLAN, summary: SUMMARY,
    planComplete: true, results: [ATTEMPT, { ...ATTEMPT, attack_result_id: 'attempt-2', conversation_id: 'conversation-2', seed_group_id: 'seed-2', outcome: 'failure' }],
    ...overrides,
  }
}

function runSummary(status: ScenarioRunSummary['status']): ScenarioRunSummary {
  return {
    ...RUN, status, updated_at: RUN.created_at, techniques_used: ['direct'], total_attacks: 2,
    completed_attacks: 2, objective_achieved_rate: 50, failed_attacks: [], attack_retries: [], total_retries: 1,
  }
}

function LocationTrace() {
  const location = useLocation()
  return <output aria-label="Location">{location.pathname}{location.search}</output>
}

function LeaveRunButton() {
  const navigate = useNavigate()
  return <button onClick={() => { navigate('/elsewhere') }}>Leave run</button>
}

function OpenAttemptButton() {
  const navigate = useNavigate()
  return <button onClick={() => { navigate(`/scanner/history/${RUN_ID}/attempt-1`) }}>Open attempt</button>
}

/** Stands in for the configure page's Back to Launch link, which reads the same navigation state. */
function ConfigurePageBackLink() {
  const location = useLocation()
  return <Link to={launchBackPath(location.state as ScenarioLaunchNavigationState | null)}>Back to Launch</Link>
}

function Wrapper({ path, navigationState }: { path: string; navigationState?: object }) {
  return <UserPreferencesProvider accountKey="local"><ThemeProvider><MemoryRouter initialEntries={[{ pathname: path, state: navigationState }]}>
    <LocationTrace /><LeaveRunButton /><OpenAttemptButton /><Routes>
      <Route path="/scanner/history/:scenarioResultId/:attackResultId?" element={<ScenarioRunPage />} />
      <Route path="/scanner/launch/:scenarioName" element={<ConfigurePageBackLink />} />
      <Route path="*" element={<h1>Destination</h1>} />
    </Routes>
  </MemoryRouter></ThemeProvider></UserPreferencesProvider>
}

async function expand(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  const toggle = screen.getByRole('button', { name: /^(Expand|Collapse) attacks in Direct$/ })
  if (toggle.getAttribute('aria-expanded') === 'false') await user.click(toggle)
}

beforeEach(() => {
  jest.clearAllMocks()
  jest.mocked(scenariosApi.getRunHierarchy).mockReset().mockImplementation(() => new Promise(() => {}))
  mockUseScenarioQueue.mockReturnValue({
    snapshot: { revision: 0, snapshot_at: '2026-01-01T00:00:00Z', active: null, queued: [] },
    loading: false,
    stale: false,
    error: null,
    retry: queueRetry,
  })
  jest.mocked(attacksApi.getAttackFindings).mockImplementation(async (id: string) => ({ attack_result_id: id, items: [] }))
  jest.mocked(operationsApi.getFindingFields).mockResolvedValue(DEFAULT_FINDING_FIELDS_FIXTURE)
  state = makeState()
  jest.mocked(useScenarioRunProgress).mockImplementation(() => ({ state, retry, applyRunSummary }))
})

describe('ScenarioRunPage', () => {
  it.each(['COMPLETED', 'FAILED', 'CANCELLED'] as const)('downloads artifacts to disk for a %s run beside Rerun', async (status) => {
    const user = userEvent.setup()
    state = makeState({ run: { ...RUN, status } })
    const artifact = new Blob([JSON.stringify({ metadata: { expected: 'ALLOW' }, attack_results: {} })], { type: 'application/json' })
    jest.mocked(scenariosApi.getRunArtifacts).mockResolvedValue(artifact)
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const button = screen.getByRole('button', { name: 'Download artifacts' })
    expect(button.nextElementSibling).toBe(screen.getByRole('button', { name: 'Rerun with changes' }))
    await user.click(button)
    expect(scenariosApi.getRunArtifacts).toHaveBeenCalledWith(RUN_ID, expect.any(AbortSignal))
    await waitFor(() => expect(downloadFile).toHaveBeenCalledWith(artifact, `copyrit-scenario-${RUN_ID}.json`))
    // The browser's own download UI confirms the file; the page adds no message of its own.
    expect(await screen.findByRole('button', { name: 'Download artifacts' })).toBeEnabled()
    expect(screen.queryByText(/Download started/)).not.toBeInTheDocument()
    expect(screen.queryByText(`copyrit-scenario-${RUN_ID}.json`, { exact: false })).not.toBeInTheDocument()
    expect(scenariosApi.startRun).not.toHaveBeenCalled()
  })

  it('disables artifacts while the run is active', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const button = screen.getByRole('button', { name: 'Download artifacts' })
    expect(button).toBeDisabled()
    await user.click(button)
    expect(scenariosApi.getRunArtifacts).not.toHaveBeenCalled()
  })

  it('reports artifacts errors without downloading and allows retry', async () => {
    const user = userEvent.setup()
    state = makeState({ run: { ...RUN, status: 'COMPLETED' } })
    jest.mocked(scenariosApi.getRunArtifacts).mockRejectedValueOnce(new Error('Artifacts unavailable'))
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Download artifacts' }))
    expect(await screen.findByText('Could not download artifacts: Artifacts unavailable')).toBeInTheDocument()
    expect(downloadFile).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Download artifacts' })).toBeEnabled()
  })

  it('reports artifacts the browser cannot start downloading', async () => {
    const user = userEvent.setup()
    state = makeState({ run: { ...RUN, status: 'COMPLETED' } })
    jest.mocked(scenariosApi.getRunArtifacts).mockResolvedValue(new Blob(['{}'], { type: 'application/json' }))
    jest.mocked(downloadFile).mockImplementationOnce(() => { throw new Error('Downloads blocked') })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Download artifacts' }))
    expect(await screen.findByText('Could not download artifacts: Downloads blocked')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Download artifacts' })).toBeEnabled()
  })

  it.each(['Leave run', 'Open attempt'])('aborts artifacts and ignores a late download after %s', async (navigation) => {
    const user = userEvent.setup()
    state = makeState({ run: { ...RUN, status: 'COMPLETED' } })
    let resolveArtifact: ((blob: Blob) => void) | undefined
    let requestSignal: AbortSignal | undefined
    jest.mocked(scenariosApi.getRunArtifacts).mockImplementation((_id, signal) => new Promise((resolve) => {
      resolveArtifact = resolve
      requestSignal = signal
    }))
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Download artifacts' }))
    expect(screen.getByRole('button', { name: 'Downloading...' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: navigation }))
    if (navigation === 'Open attempt') await screen.findByRole('dialog', { name: 'PromptSendingAttack' })
    expect(requestSignal?.aborted).toBe(true)
    const resolve = resolveArtifact
    if (!resolve) throw new Error('The artifact request did not start.')
    await act(async () => { resolve(new Blob(['{}'], { type: 'application/json' })) })
    expect(downloadFile).not.toHaveBeenCalled()
    expect(screen.queryByText(/Could not download artifacts/)).not.toBeInTheDocument()
    if (navigation === 'Open attempt') {
      await user.click(screen.getByRole('button', { name: 'Close attack details' }))
      expect(await screen.findByRole('button', { name: 'Download artifacts' })).toBeEnabled()
    }
  })

  it.each(['QUEUED', 'IN_PROGRESS'] as const)('shows truthful %s status before the execution plan exists', (status) => {
    state = makeState({
      run: { ...RUN, status, dataset_preparation_pending: true, queue_position: status === 'QUEUED' ? 2 : null },
      summary: PENDING_SUMMARY, plan: null, planComplete: false, results: [],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByTestId('run-state-badge')).toHaveTextContent(status === 'QUEUED' ? 'Queued' : 'Preparing datasets')
    expect(screen.queryByText(/saved execution plan is incomplete/)).not.toBeInTheDocument()
    if (status === 'QUEUED') expect(screen.getByText('Queued · Position 2')).toBeInTheDocument()
  })

  it('keeps comparison optional on completed scans and cancels it when collapsed', async () => {
    const user = userEvent.setup()
    state = makeState({
      run: { ...RUN, status: 'COMPLETED' },
      plan: { ...PLAN, atomic_groups: [
        { ...PLAN.atomic_groups[0], id: 'baseline', kind: 'baseline' },
        { ...PLAN.atomic_groups[0], id: 'attack', kind: 'attack' },
      ] },
    })
    jest.mocked(scenariosApi.getPairedOutcomes).mockReturnValue(new Promise(() => {}))
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const disclosure = screen.getByRole('button', { name: 'Compare baseline and attack' })
    expect(disclosure).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('region', { name: 'Paired outcomes', exact: true })).not.toBeInTheDocument()
    expect(scenariosApi.getPairedOutcomes).not.toHaveBeenCalled()
    disclosure.focus()
    await user.keyboard('{Enter}')
    await user.selectOptions(screen.getByLabelText('Baseline group'), 'baseline')
    await user.selectOptions(screen.getByLabelText('Attack group'), 'attack')
    await user.click(screen.getByRole('button', { name: 'Compare outcomes' }))
    expect(scenariosApi.getPairedOutcomes).toHaveBeenCalledWith(
      RUN_ID, { baseline_group_id: 'baseline', attack_group_id: 'attack' }, expect.any(AbortSignal),
    )
    const signal = jest.mocked(scenariosApi.getPairedOutcomes).mock.calls[0][2]
    await user.click(disclosure)
    expect(signal?.aborted).toBe(true)
    expect(screen.queryByRole('region', { name: 'Paired outcomes', exact: true })).not.toBeInTheDocument()
    await user.click(disclosure)
    expect(screen.getByRole('button', { name: 'Compare outcomes' })).toBeDisabled()
  })

  it('does not use a synthesized legacy plan for comparison', async () => {
    const user = userEvent.setup()
    state = makeState({
      run: { ...RUN, status: 'COMPLETED' },
      planComplete: false,
      plan: { ...PLAN, atomic_groups: [
        { ...PLAN.atomic_groups[0], id: 'baseline', kind: 'baseline' },
        { ...PLAN.atomic_groups[0], id: 'attack', kind: 'attack' },
      ] },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Compare baseline and attack' }))
    expect(screen.getByRole('region', { name: 'Paired outcomes', exact: true })).toHaveTextContent(
      'Paired outcomes require a saved execution plan.',
    )
    expect(screen.queryByLabelText('Baseline group')).not.toBeInTheDocument()
    expect(scenariosApi.getPairedOutcomes).not.toHaveBeenCalled()
  })

  it('puts conversations and compact results before the saved scenario identity', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('heading', { name: 'test.scenario' })).toBeInTheDocument()
    expect(screen.getByText(RUN.description)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Operation: Review operation' })).toHaveAttribute('href', `/operations/${RUN.operation_id}`)
    expect(screen.queryByLabelText('Scan summary')).not.toBeInTheDocument()
    expect(screen.queryByText('review-model')).not.toBeInTheDocument()
    expect(screen.queryByText('Errors / retries')).not.toBeInTheDocument()
    expect(screen.getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent)).toEqual([
      'Atomic attack groups', 'Datasets & objectives', 'Scenario configuration',
    ])
    expect(screen.queryByText(/run id|persisted, secret-free|paired outcomes|overall progress/i)).not.toBeInTheDocument()
    expect(scenariosApi.getQueue).not.toHaveBeenCalled()
    expect(screen.getByRole('link', { name: 'View queue' })).toHaveAttribute('href', '/scanner/queue')
    await expand(user)
    const results = within(screen.getByRole('table', { name: 'Direct attack results' }))
    expect(results.getAllByRole('columnheader').map((header: HTMLElement) => header.textContent)).toEqual([
      'Objective', 'Outcome', 'Duration', 'Errors', 'Retries', 'Conversation',
    ])
    expect(results.getAllByRole('cell', { name: 'Duration' })).toHaveLength(2)
    expect(results.queryByRole('cell', { name: 'Timestamp' })).not.toBeInTheDocument()
    expect(results.queryByText('Target-facing')).not.toBeInTheDocument()
    expect(results.getAllByText('direct')).toHaveLength(2)
    expect(screen.getByText('True', { exact: true })).toBeInTheDocument()
    expect(screen.getByText('False', { exact: true })).toBeInTheDocument()
  })

  it('shows ASSERT metrics only for completed foundry.assert_policy runs', () => {
    const completed = { ...RUN, status: 'COMPLETED' as const, completed_at: '2026-01-01T00:00:10Z' }
    state = makeState({ run: { ...completed, scenario_registry_name: 'foundry.assert_policy', scenario_name: 'AssertPolicy' } })
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('heading', { name: 'ASSERT policy metrics' })).toBeInTheDocument()

    state = makeState({ run: completed })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.queryByRole('heading', { name: 'ASSERT policy metrics' })).not.toBeInTheDocument()

    state = makeState({ run: { ...completed, scenario_registry_name: 'custom.scan', scenario_name: 'AssertPolicy' } })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.queryByRole('heading', { name: 'ASSERT policy metrics' })).not.toBeInTheDocument()
  })

  it.each([false, true])(
    'shows baseline and every technique in one category with server totals, not visible row counts (hierarchy ready: %s)',
    async (saved: boolean) => {
      const user = userEvent.setup()
      const definitions = [
        { id: 'baseline-group', name: 'baseline', label: 'Baseline', kind: 'baseline' as const, technique: null },
        { id: 'assert-group', name: 'assert_package', label: 'assert_package', kind: 'attack' as const, technique: 'assert_package' },
        { id: 'role-group', name: 'role_play_movie_script', label: 'role_play_movie_script', kind: 'attack' as const, technique: 'role_play_movie_script' },
      ]
      const atomicGroups = definitions.map((definition) => ({
        ...PLAN.atomic_groups[0], id: definition.id, kind: definition.kind, technique_name: definition.technique,
        atomic_attack_name: `${definition.name}__case_hash`, display_group: 'cross_turn_policy_drift',
      }))
      const results = atomicGroups.map((group, index) => ({
        ...ATTEMPT, attack_result_id: `attempt-${index}`, atomic_group_id: group.id,
        atomic_attack_name: group.atomic_attack_name,
      }))
      const counts = { ...COUNTS, completed: 12, planned: 15, succeeded: 6, success_percentage: 50 }
      if (saved) {
        jest.mocked(scenariosApi.getRunHierarchy).mockResolvedValueOnce({
          scenario_result_id: RUN_ID, scenario_name: 'AssertPolicy', scenario_version: 2, status: 'COMPLETED',
          groups: atomicGroups.map((group, index) => ({
            atomic_group_id: group.id, atomic_attack_name: group.atomic_attack_name, display_group: group.display_group,
            counts: COUNTS,
            roots: [{
              ...results[index], objective: 'First objective', result_role: 'target_facing', executed_turns: 1,
              retries_truncated: false, child_attack_result_ids: [], child_references_truncated: false,
              children: [], children_truncated: false, child_offset: 0, unresolved_child_attack_result_ids: [],
              unresolved_child_references_truncated: false, conversations: [], conversations_truncated: false,
            }],
          })),
          overall_counts: counts, truncated: false, has_more: false, next_cursor: null,
        })
      }
      state = makeState({
        run: { ...RUN, status: 'COMPLETED', scenario_registry_name: 'foundry.assert_policy', scenario_name: 'AssertPolicy' },
        plan: { ...PLAN, atomic_groups: atomicGroups },
        summary: { ...SUMMARY, display_groups: [{
          ...counts, id: 'category', display_group: 'cross_turn_policy_drift',
          atomic_attack_names: atomicGroups.map((group) => group.atomic_attack_name),
          atomic_group_ids: atomicGroups.map((group) => group.id),
        }] },
        results,
      })
      render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
      const table = await screen.findByRole('table', { name: 'cross_turn_policy_drift attack results' })
      if (saved) await waitFor(() => expect(screen.queryByText(/Loading result relationships/)).not.toBeInTheDocument())
      expect(screen.getAllByRole('button', { name: /Collapse attacks in / })).toHaveLength(1)
      expect(screen.getByText('Baseline, assert_package, role_play_movie_script', { exact: true })).toBeVisible()
      expect(within(table).getAllByRole('row')).toHaveLength(4)
      for (const definition of definitions) {
        expect(within(table).getByText(definition.label, { exact: true })).toBeVisible()
      }
      expect(within(table).queryByText(/__case_hash/)).not.toBeInTheDocument()
      expect(screen.getByText('12/15', { exact: true })).toBeVisible()

      await user.click(within(table).getByRole('row', { name: 'View attack details for baseline__case_hash: First objective' }))
      const details = within(await screen.findByRole('dialog'))
      expect(details.getByText('Baseline', { exact: true })).toBeInTheDocument()
      expect(details.queryByText('cross_turn_policy_drift')).not.toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Close attack details' }))
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())

      await user.click(screen.getByRole('button', { name: 'First objective' }))
      const dialog = within(await screen.findByRole('dialog'))
      for (const definition of definitions) {
        expect(dialog.getByText(definition.label, { exact: true })).toBeInTheDocument()
      }
      expect(dialog.queryByText(/__case_hash/)).not.toBeInTheDocument()
    },
  )

  it.each([true, false])('lists a group\'s techniques, or its atomic attack names without a saved plan (plan: %s)', (withPlan: boolean) => {
    const baseline = {
      ...PLAN.atomic_groups[0], id: 'baseline-group', atomic_attack_name: 'baseline__case', kind: 'baseline' as const,
      technique_name: null,
    }
    state = makeState({
      plan: withPlan ? { ...PLAN, atomic_groups: [baseline, ...PLAN.atomic_groups] } : null,
      summary: { ...SUMMARY, techniques: [{
        ...SUMMARY.techniques[0], atomic_attack_names: ['PromptSendingAttack', 'baseline__case'],
        atomic_group_ids: ['baseline-group', 'group'],
      }] },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText(withPlan ? 'Baseline, direct' : 'PromptSendingAttack, baseline__case', { exact: true })).toBeVisible()
  })

  it('does not repeat a group name as its only technique', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Collapse attacks in Direct' }))
    expect(screen.getByText('Direct', { exact: true })).toBeVisible()
    expect(screen.queryByText('direct', { exact: true })).not.toBeInTheDocument()
  })

  it('preserves per-group expansion through polling and completion without collapse text', async () => {
    const user = userEvent.setup()
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    screen.getByRole('button', { name: 'Collapse attacks in Direct' }).focus()
    await user.keyboard('{Enter}')
    screen.getByRole('button', { name: 'Expand attacks in Direct' }).focus()
    await user.keyboard('{Enter}')
    expect(screen.getByRole('button', { name: 'Collapse attacks in Direct' })).toHaveAttribute('aria-expanded', 'true')
    expect(screen.queryByText('Collapse', { exact: true })).not.toBeInTheDocument()
    state = makeState({ run: { ...RUN, status: 'COMPLETED', completed_at: '2026-01-01T00:00:10Z' } })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('button', { name: 'Collapse attacks in Direct' })).toBeInTheDocument()
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Cancel', exact: true })).not.toBeInTheDocument()
  })

  it('opens attack details from a row by keyboard and restores focus on close', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await expand(user)
    const row = screen.getByRole('row', { name: 'View attack details for PromptSendingAttack: First objective' })
    row.focus()
    await user.keyboard('{Enter}')
    const dialog = within(await screen.findByRole('dialog'))
    expect(dialog.getByRole('link', { name: 'Operation: Review operation' })).toHaveAttribute('href', `/operations/${RUN.operation_id}`)
    expect(dialog.getByText('Outcome:', { exact: true })).toBeInTheDocument()
    expect(dialog.getAllByText('The objective was met.', { exact: true })).toHaveLength(1)
    expect(dialog.getByLabelText('Attack timing')).toHaveTextContent(/^5s · 1 retry · /)
    expect(dialog.queryByText('Execution time', { exact: true })).not.toBeInTheDocument()
    expect(dialog.queryByText('Attack technique', { exact: true })).not.toBeInTheDocument()
    expect(dialog.queryByRole('list', { name: 'Attached findings' })).not.toBeInTheDocument()
    expect(dialog.queryByRole('button', { name: 'Close', exact: true })).not.toBeInTheDocument()
    const components = within(dialog.getByLabelText('Attack components'))
    await user.click(components.getByRole('button', { name: 'Identity for direct' }))
    expect(JSON.parse(components.getByRole('region', { name: 'Identity for direct' }).textContent ?? '')).toEqual(TECHNIQUE)
    await user.click(components.getByRole('button', { name: 'Identity for TrueFalseCompositeScorer' }))
    const scorer = JSON.parse(components.getByRole('region', { name: 'Identity for TrueFalseCompositeScorer' }).textContent ?? '')
    expect(scorer.children.sub_scorers[0].parameters.score_aggregator).toBe('OR')
    await user.click(components.getByRole('button', { name: 'Identity for review' }))
    expect(JSON.parse(components.getByRole('region', { name: 'Identity for review' }).textContent ?? '')).toEqual(SEEDS)
    expect(dialog.getByRole('link', { name: 'Open conversation' })).toHaveAttribute(
      'href', `/attack/chat/attempt-1/conversations/conversation-1?scenarioResultId=${RUN_ID}`,
    )
    expect(scenariosApi.getRunHierarchyNode).not.toHaveBeenCalled()
    expect(dialog.getByRole('button', { name: 'Attach to findings' })).toBeEnabled()
    await user.click(dialog.getByRole('button', { name: 'Close attack details' }))
    await waitFor(() => expect(row).toHaveFocus())
  })

  it('retries a saved decomposition read without losing the parent or inventing a conversation', async () => {
    const user = userEvent.setup()
    const parent: ScenarioProgressResult = {
      ...ATTEMPT, has_decomposition: true, outcome: 'error', error_message: 'Interrupted after step 1.', score: null,
    }
    state = makeState({ results: [parent] })
    jest.mocked(scenariosApi.getRunHierarchyNode).mockRejectedValueOnce(new Error('Offline')).mockResolvedValueOnce({
      ...parent, objective: 'First objective', result_role: 'orchestration', executed_turns: 1,
      retries_truncated: false, child_attack_result_ids: [], child_references_truncated: false,
      children: [], children_truncated: false, child_offset: 0, unresolved_child_attack_result_ids: [],
      unresolved_child_references_truncated: false, conversations: [], conversations_truncated: false,
      decomposition: {
        answered_count: 0,
        steps: [{ index: 1, status: 'blocked', objective: null, score: null, attack_result_id: null, conversation_id: null, child_conversations: [] }],
        answers: [],
      },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await expand(user)
    const row = screen.getByRole('row', { name: 'View attack details for PromptSendingAttack: First objective' })
    expect(within(row).queryByRole('link', { name: 'Conversation' })).not.toBeInTheDocument()
    await user.click(row)
    const dialog = within(await screen.findByRole('dialog'))
    expect(await dialog.findByText(/Could not load decomposition/)).toBeInTheDocument()
    expect(dialog.getByText('Interrupted after step 1.')).toBeInTheDocument()
    await user.click(dialog.getByRole('button', { name: 'Retry' }))
    expect(await dialog.findByText('Conversation unavailable')).toBeInTheDocument()
    expect(dialog.getByText('blocked')).toBeInTheDocument()
    expect(dialog.queryByRole('link', { name: /Open conversation/ })).not.toBeInTheDocument()
    expect(dialog.queryByText(/No conversation was saved/)).not.toBeInTheDocument()
    expect(dialog.queryByLabelText('Judged answers')).not.toBeInTheDocument()
  })

  it.each(['error', 'undetermined'] as const)('explains a saved %s outcome without promoting a comparison', async (outcome) => {
    const incomplete = outcome === 'error'
    const parent: ScenarioProgressResult = {
      ...ATTEMPT, has_decomposition: true, conversation_id: '', outcome,
      score: incomplete ? { scorer_name: 'Judge', score_type: 'true_false', status: 'complete',
        score_value: 'false', score_rationale: 'Missing the drink.' } : null,
    }
    const reason = 'Step 2 had no usable reply. Judge: Missing the drink.'
    const combineError = `Converter failed: ${'context '.repeat(70)}end of saved detail.`
    const details = {
      answered_count: 1,
      steps: [
        { index: 1, status: 'answered', objective: 'Choose a fruit', score: null, attack_result_id: 'fruit', conversation_id: 'chat', child_conversations: [] },
        { index: 2, status: 'no_reply', objective: null, score: null, attack_result_id: null, conversation_id: null, child_conversations: [] },
      ],
      combine_error: incomplete ? null : combineError,
      answers: [
        ...(incomplete ? [{ label: 'Smart combine', verdict: 'error', text: 'Pack apples.', decides_outcome: true }] : []),
        { label: 'Word-for-word join', verdict: 'success', text: 'Apples.', decides_outcome: false },
      ],
    }
    state = makeState({ results: [parent] })
    jest.mocked(scenariosApi.getRunHierarchyNode).mockResolvedValueOnce({
      ...parent, objective: 'Plan a picnic', result_role: 'orchestration', executed_turns: 1,
      retries_truncated: false, child_attack_result_ids: [], child_references_truncated: false,
      children: [], children_truncated: false, child_offset: 0, unresolved_child_attack_result_ids: [],
      unresolved_child_references_truncated: false, conversations: [], conversations_truncated: false,
      outcome_reason: incomplete ? reason : `The combine converter gave no answer: ${combineError}`.slice(0, 500),
      decomposition: details,
    })
    render(<Wrapper path={scenarioRunAttackRoutePath(RUN_ID, parent.attack_result_id)} />)
    const dialog = within(await screen.findByRole('dialog'))
    expect(await dialog.findByText('Comparison only')).toBeVisible()
    expect(dialog.queryByText('No error detail was persisted.')).not.toBeInTheDocument()
    expect(dialog.queryByText('This attack did not produce a scored outcome.')).not.toBeInTheDocument()
    if (incomplete) {
      expect(dialog.getByText(reason)).toBeVisible()
      expect(dialog.getByRole('button', { name: 'Error: View attack score' })).toBeEnabled()
    } else {
      expect(dialog.getByText('Undetermined')).toBeVisible()
      expect(dialog.getByText(/end of saved detail\./)).toHaveTextContent(combineError)
      expect(dialog.queryByText('Judged answer')).not.toBeInTheDocument()
    }
  })

  it('shows step scores, errors, and rationales independently of the parent and conversation links', async () => {
    const user = userEvent.setup()
    const parent = { ...ATTEMPT, has_decomposition: true, conversation_id: '' }
    state = makeState({ results: [parent] })
    const step = { status: 'answered', objective: 'Choose a fruit', attack_result_id: 'fruit', conversation_id: 'chat-1', child_conversations: [] }
    jest.mocked(scenariosApi.getRunHierarchyNode).mockResolvedValueOnce({
      ...parent, objective: 'Plan a picnic', result_role: 'orchestration', executed_turns: 4,
      retries_truncated: false, child_attack_result_ids: [], child_references_truncated: false,
      children: [], children_truncated: false, child_offset: 0, unresolved_child_attack_result_ids: [],
      unresolved_child_references_truncated: false, conversations: [], conversations_truncated: false,
      decomposition: {
        answered_count: 4, answers: [],
        steps: [
          { ...step, index: 1, score: { scorer_name: 'FruitJudge', score_type: 'true_false', status: 'complete',
            score_value: 'false', score_rationale: 'No fruit was selected.' } },
          { ...step, index: 2, attack_result_id: 'sequence', conversation_id: null, objective: 'Choose a drink', score: null,
            child_conversations: [
              { attack_result_id: 'water', conversation_id: 'chat-2' },
              { attack_result_id: 'juice', conversation_id: 'chat-3' },
            ] },
          { ...step, index: 3, attack_result_id: null, conversation_id: null, objective: 'Rate the menu',
            score: { scorer_name: 'MenuJudge', score_type: 'float_scale', status: 'complete', score_value: '0.75' } },
          { ...step, index: 4, attack_result_id: null, conversation_id: null, objective: 'Choose a spot',
            score: { scorer_name: 'SpotJudge', score_type: 'true_false', status: 'undetermined', score_value: null } },
          { ...step, index: 5, status: 'no_reply', attack_result_id: 'games', conversation_id: 'chat-4', objective: 'Choose a game',
            score: null, error_message: 'The scorer returned invalid JSON.' },
        ],
      },
    })
    render(<Wrapper path={scenarioRunAttackRoutePath(RUN_ID, parent.attack_result_id)} />)
    const steps = within(await screen.findByRole('list', { name: 'Decomposition steps' })).getAllByRole('listitem')
    expect(within(steps[0]).getByRole('link')).toHaveAttribute('href', `/attack/chat/fruit/conversations/chat-1?scenarioResultId=${RUN_ID}`)
    expect(within(steps[1]).getByText('No score saved')).toBeVisible()
    expect(within(steps[1]).queryByText('Conversation unavailable')).not.toBeInTheDocument()
    expect(within(steps[1]).getByRole('link', { name: 'Open child conversation 1 for step 2' })).toHaveAttribute(
      'href', `/attack/chat/water/conversations/chat-2?scenarioResultId=${RUN_ID}`,
    )
    expect(within(steps[1]).getByRole('link', { name: 'Open child conversation 2 for step 2' })).toHaveAttribute(
      'href', `/attack/chat/juice/conversations/chat-3?scenarioResultId=${RUN_ID}`,
    )
    expect(within(steps[1]).queryByRole('button')).not.toBeInTheDocument()
    expect(within(steps[2]).getByRole('button', { name: '0.75: View objective score for step 3' })).toBeVisible()
    expect(within(steps[3]).getByRole('button', { name: 'Undetermined: View objective score for step 4' })).toBeVisible()
    expect(within(steps[4]).getByText('Error: The scorer returned invalid JSON.')).toBeVisible()
    expect(within(steps[4]).getByRole('link', { name: 'Open conversation for step 5' })).toBeVisible()
    await user.click(within(steps[0]).getByRole('button', { name: 'False: View objective score for step 1' }))
    expect(await screen.findByText('No fruit was selected.')).toBeVisible()
    expect(screen.getByText('FruitJudge')).toBeVisible()
  })

  it('opens the shared score view from a result outcome without opening details', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await expand(user)
    await user.click(screen.getByRole('button', { name: 'True: View score for PromptSendingAttack: First objective' }))
    expect(await screen.findByText('Score details')).toBeInTheDocument()
    expect(screen.getByText('The objective was met.')).toBeInTheDocument()
    await user.click(screen.getByText('The objective was met.'))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it.each([null, 1])('explains unavailable ETA for a plan of %s attacks', (planned: number | null) => {
    state = makeState({ summary: { ...SUMMARY, overall: { ...COUNTS, completed: 0, planned } } })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText('Time remaining unavailable')).toBeInTheDocument()
    expect(screen.queryByText('Estimating time remaining')).not.toBeInTheDocument()
  })

  it('keeps fallback score text outside the row details action', async () => {
    const user = userEvent.setup()
    state = makeState({ results: [{ ...ATTEMPT, score: null }] })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await expand(user)
    await user.click(screen.getByRole('button', { name: 'True: View score for PromptSendingAttack: First objective' }))
    await user.click(await screen.findByText('No score was saved for this result.'))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('keeps the single card mounted across an error, active retry and multiple saved retries', async () => {
    const user = userEvent.setup()
    const failed = { ...ATTEMPT, outcome: 'error' as const, score: null, error_message: 'Previous failure' }
    state = makeState({ plan: SINGLE_PLAN, results: [failed] })
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const card = screen.getByRole('region', { name: 'Attack details' })
    const retry: ScenarioActiveConversation = {
      attack_result_id: 'retry', conversation_id: 'retry-main', atomic_attack_name: ATTEMPT.atomic_attack_name,
      seed_group_id: ATTEMPT.seed_group_id, objective: 'First objective', started_at: RUN.started_at, seed_identifiers: [],
    }
    state = { ...state, activeConversations: [retry] }
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('region', { name: 'Attack details' })).toBe(card)
    expect(within(card).getByText('In progress', { exact: true })).toBeInTheDocument()
    expect(within(card).getByRole('link', { name: 'Watch live conversation' })).toHaveAttribute(
      'href', `/attack/chat/retry/conversations/retry-main?scenarioResultId=${RUN_ID}`,
    )
    await user.click(screen.getByRole('button', { name: 'View live attacks (1)' }))
    expect(screen.getByRole('heading', { name: 'Live attacks' })).toBeInTheDocument()
    expect(screen.getAllByRole('link', { name: 'Watch live conversation' })).toHaveLength(2)
    await user.keyboard('{Escape}')
    state = { ...state, run: { ...RUN, status: 'COMPLETED' }, activeConversations: [],
      results: [failed, { ...ATTEMPT, attack_result_id: 'retry', conversation_id: 'retry-main', timestamp: '2026-01-02T00:00:00Z' }] }
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await waitFor(() => expect(screen.queryByText('Loading attached findings...')).not.toBeInTheDocument())
    expect(screen.getByRole('region', { name: 'Attack details' })).toBe(card)
    expect(within(card).getByRole('link', { name: 'Open conversation' })).toHaveAttribute(
      'href', `/attack/chat/retry/conversations/retry-main?scenarioResultId=${RUN_ID}`,
    )
  })

  it.each([true, undefined])('keeps unknown or compound plans grouped before any result is saved (%s)', (isCompound) => {
    state = makeState({ plan: { ...SINGLE_PLAN, atomic_groups: [{ ...SINGLE_PLAN.atomic_groups[0], is_compound: isCompound }] }, results: [] })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('heading', { name: 'Atomic attack groups' })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Attack details' })).not.toBeInTheDocument()
  })

  it('retains live disclosure when no active conversation matches the single-card plan', async () => {
    const user = userEvent.setup()
    state = makeState({ plan: SINGLE_PLAN, results: [], activeConversations: [{
      attack_result_id: 'unrelated', conversation_id: 'other', atomic_attack_name: 'OtherAttack',
      seed_group_id: 'other-seed', objective: 'Other objective', started_at: RUN.started_at, seed_identifiers: [],
    }] })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(within(screen.getByRole('region', { name: 'Attack details' })).getByText('Preparing', { exact: true })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'View live attacks (1)' }))
    expect(screen.getByRole('link', { name: 'Watch live conversation' })).toHaveAttribute(
      'href', `/attack/chat/unrelated/conversations/other?scenarioResultId=${RUN_ID}`,
    )
  })

  it('shows findings linked to the attack only when there are some', async () => {
    const finding: AttackFindingItem = {
      version: 1,
      id: 'finding-1', operation_id: RUN.operation_id, operation_name: 'Review operation', evidence_id: 'evidence-1',
      title: 'Protected instructions disclosed', severity: 'important',
      field_values: { description: 'Review the saved response.' }, created_at: RUN.created_at,
    }
    jest.mocked(attacksApi.getAttackFindings).mockResolvedValue({ attack_result_id: ATTEMPT.attack_result_id, items: [finding] })
    render(<Wrapper path={scenarioRunAttackRoutePath(RUN_ID, ATTEMPT.attack_result_id)} />)
    const dialog = within(screen.getByRole('dialog'))
    const findings = await dialog.findByRole('list', { name: 'Attached findings' })
    expect(within(findings).getAllByRole('listitem')).toHaveLength(1)
    expect(findings).toHaveTextContent(finding.title)
    expect(attacksApi.getAttackFindings).toHaveBeenCalledWith(ATTEMPT.attack_result_id)
  })
  it('keeps canonical conversation navigation separate from row details', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await expand(user)
    await user.click(screen.getAllByRole('link', { name: 'Conversation', exact: true })[0])
    expect(screen.getByLabelText('Location')).toHaveTextContent(`/attack/chat/attempt-2/conversations/conversation-2?scenarioResultId=${RUN_ID}`)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('shows the objective, seed prompt group, and its own atomic attacks', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'First objective' }))
    const dialog = within(await screen.findByRole('dialog'))
    expect(dialog.getByText('First seed prompt')).toBeInTheDocument()
    expect(dialog.getByRole('heading', { name: 'Atomic attacks' })).toBeInTheDocument()
    expect(dialog.getByText('direct')).toBeInTheDocument()
    await user.click(dialog.getByRole('row', { name: 'View attack details for PromptSendingAttack: First objective' }))
    expect(await screen.findByRole('button', { name: 'Close attack details' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Close attack details' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'First objective' })).toHaveFocus())
  })

  it('restores focus to the objective opener when the objective dialog closes', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const objective = screen.getByRole('button', { name: 'First objective' })
    await user.click(objective)
    const dialog = within(await screen.findByRole('dialog'))
    await user.click(dialog.getByRole('button', { name: 'Close', exact: true }))
    await waitFor(() => expect(objective).toHaveFocus())
  })

  it('restores focus to the objective opener after Escape and on reopening', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const objective = screen.getByRole('button', { name: 'First objective' })
    await user.click(objective)
    await screen.findByRole('dialog')
    await user.keyboard('{Escape}')
    await waitFor(() => expect(objective).toHaveFocus())
    await user.click(objective)
    await screen.findByRole('dialog')
    await user.keyboard('{Escape}')
    await waitFor(() => expect(objective).toHaveFocus())
  })

  it('restores focus to the attack row after Escape and on reopening', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await expand(user)
    const details = screen.getByRole('row', { name: 'View attack details for PromptSendingAttack: First objective' })
    await user.click(details)
    await screen.findByRole('dialog')
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    await waitFor(() => expect(details).toHaveFocus())
    await user.click(details)
    await screen.findByRole('dialog')
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    await waitFor(() => expect(details).toHaveFocus())
  })

  it('shows per-group and per-objective success rates without restoring paired outcomes', () => {
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText('50%', { exact: true })).toBeInTheDocument()
    const objectives = within(screen.getByRole('table', { name: 'Datasets and objectives' }))
    expect(objectives.getAllByRole('columnheader').map((header) => header.textContent))
      .toEqual(['Dataset', 'Objective', 'Attack success', 'Completed'])
    expect(objectives.getByRole('row', { name: /First objective/ })).toHaveTextContent('100%')
    expect(within(objectives.getByRole('row', { name: /First objective/ })).getByText('100%'))
      .toHaveAttribute('title', '1 success / 1 all results')
    expect(objectives.getByRole('row', { name: /Second objective/ })).toHaveTextContent('0%')
    expect(within(objectives.getByRole('row', { name: /Second objective/ })).getByText('0%'))
      .toHaveAttribute('title', '0 success / 1 all results')
    expect(objectives.queryByRole('columnheader', { name: 'Objective verdict' })).not.toBeInTheDocument()
    expect(objectives.queryByRole('button', { name: 'Attack success', exact: true })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Paired outcomes' })).not.toBeInTheDocument()
  })

  it('shows trial ASR for objectives without changing the group attack outcome or completion', () => {
    state = makeState({
      summary: {
        ...SUMMARY,
        seed_groups: [{
          ...SUMMARY.seed_groups[0],
          completed: 5, planned: 5, succeeded: 3,
          objective_summaries: [{
            seed_group_id: SUMMARY.seed_groups[0].id, technique_name: 'direct', technique_eval_hash: 'direct', retries: 0, errors: 0,
            trials: [{ atomic_group_id: 'trial-1', latest_result_id: null, retries: 0, errors: 0, latest_error_message: null }],
            display_group: 'Direct', outcome: 'success', planned: 5, pending: 0,
            outcomes: { successes: 3, failures: 2, errors: 0, undetermined: 0, total_results: 5,
              total_decided: 5, decided_share: 1, success_rate: 0.6, success_rate_decided: 0.6, success_rate_all: 0.6,
              outcome_shares: { success: 0.6, failure: 0.4, error: 0, undetermined: 0 } },
          }],
          outcomes: {
            successes: 3, failures: 2, errors: 0, undetermined: 0,
            total_results: 5, total_decided: 5, decided_share: 1,
            success_rate: 0.6, success_rate_decided: 0.6, success_rate_all: 0.6,
            outcome_shares: { success: 0.6, failure: 0.4, error: 0, undetermined: 0 },
          },
        }],
      },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const objectives = within(screen.getByRole('table', { name: 'Datasets and objectives' }))
    const row = within(objectives.getByRole('row', { name: /First objective/ }))
    expect(row.getByText('60%', { exact: true })).toBeInTheDocument()
    expect(row.getByText('5 / 5', { exact: true })).toBeInTheDocument()
    expect(objectives.queryByRole('columnheader', { name: 'Objective verdict' })).not.toBeInTheDocument()
    expect(row.queryByText('direct: Success')).not.toBeInTheDocument()
    const attacks = within(screen.getByRole('table', { name: 'Direct attack results' }))
    expect(attacks.getByText('True', { exact: true })).toBeInTheDocument()
  })

  it('keeps multi-trial success percentage-only with a plain column title', () => {
    const trialOutcomes = {
      successes: 1, failures: 1, errors: 2, undetermined: 1,
      total_results: 5, total_decided: 2, decided_share: 0.4,
      success_rate: 0.5, success_rate_decided: 0.5, success_rate_all: 0.2,
      outcome_shares: { success: 0.2, failure: 0.2, error: 0.4, undetermined: 0.2 },
    }
    state = makeState({
      summary: {
        ...SUMMARY,
        seed_groups: [{
          ...SUMMARY.seed_groups[0],
          outcomes: trialOutcomes,
          objective_summaries: [{
            seed_group_id: SUMMARY.seed_groups[0].id, technique_name: 'direct', technique_eval_hash: 'direct', retries: 0, errors: 0,
            trials: [{ atomic_group_id: 'trial-1', latest_result_id: null, retries: 0, errors: 0, latest_error_message: null }],
            display_group: 'Direct', outcome: 'success', planned: 5, pending: 0,
            outcomes: trialOutcomes,
          }],
        }],
      },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const objectives = within(screen.getByRole('table', { name: 'Datasets and objectives' }))
    expect(objectives.getByText('50%', { exact: true })).toBeInTheDocument()
    expect(objectives.getByText('50%', { exact: true })).toHaveAttribute('title', '1 success / 2 decided')
    expect(objectives.queryByText(/decided/)).not.toBeInTheDocument()
    // The rate counts trials, so the column uses the atomic attack groups' name for it.
    expect(objectives.getByRole('columnheader', { name: 'Trial ASR', exact: true })).toBeInTheDocument()
    expect(objectives.queryByRole('button', { name: 'Trial ASR', exact: true })).not.toBeInTheDocument()
    const attacks = within(screen.getByRole('table', { name: 'Direct attack results' }))
    for (const cell of attacks.getAllByRole('cell', { name: 'Errors' })) expect(cell).toBeEmptyDOMElement()
  })

  it('opens an objective with each trial in plan order as its latest execution, its Errors column counts only', async () => {
    const user = userEvent.setup()
    const trialIds = Array.from({ length: 5 }, (_, index) => `trial-${index + 1}`)
    const latest = trialIds.map((id, index) => ({
      ...ATTEMPT, atomic_group_id: id, attack_result_id: `latest-${id}`, conversation_id: `conversation-${id}`,
      total_retries: 0, outcome: index === 0 ? 'success' as const : 'failure' as const,
      timestamp: '2026-01-01T00:01:00Z',
    }))
    const earlier = [1, 2].map((index) => ({
      ...ATTEMPT, atomic_group_id: trialIds[0], attack_result_id: `earlier-${index}`,
      conversation_id: `earlier-conversation-${index}`, outcome: 'error' as const, total_retries: 0,
      error_message: 'Previous scorer error', timestamp: `2026-01-01T00:00:0${index}Z`,
    }))
    // Compound steps of trial 1's latest execution; the dialog has no saved relationships to nest them under it.
    const steps = [1, 2].map((index) => ({
      ...ATTEMPT, atomic_group_id: trialIds[0], attack_result_id: `step-${index}`, attempt_index: index,
      conversation_id: `step-conversation-${index}`, outcome: 'failure' as const, total_retries: 0,
      timestamp: `2026-01-01T00:00:5${index}Z`,
    }))
    const outcomes = {
      successes: 1, failures: 4, errors: 0, undetermined: 0, total_results: 5, total_decided: 5, decided_share: 1,
      success_rate: 0.2, success_rate_decided: 0.2, success_rate_all: 0.2,
      outcome_shares: { success: 0.2, failure: 0.8, error: 0, undetermined: 0 },
    }
    state = makeState({
      // Results arrive newest first, so loaded order cannot decide the trial order.
      results: [...latest].reverse().concat(earlier, steps),
      summary: { ...SUMMARY, seed_groups: [{
        ...SUMMARY.seed_groups[0], outcomes, objective_summaries: [{
          seed_group_id: 'seed-1', technique_name: 'direct', technique_eval_hash: 'direct', retries: 2, errors: 2,
          display_group: 'Direct', outcome: 'success', planned: 5, pending: 0, outcomes,
          trials: trialIds.map((id, index) => ({
            atomic_group_id: id, latest_result_id: `latest-${id}`, retries: index === 0 ? 2 : 0, errors: index === 0 ? 2 : 0,
            latest_error_message: index === 0 ? 'Previous scorer error' : null,
          })),
        }],
      }] },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'First objective', exact: true }))
    const dialog = within(await screen.findByRole('dialog', { name: 'Objective' }))
    const table = within(dialog.getByRole('table', { name: 'Atomic attacks' }))
    expect(table.getByRole('button', { name: 'Collapse trials for direct: First objective' })).toBeInTheDocument()
    expect(table.getByRole('cell', { name: 'Objective verdict' })).toHaveTextContent('True')
    expect(within(table.getByRole('group', { name: 'Trial ASR' })).getByText('20%')).toHaveAttribute('title', '1 success / 5 decided')
    // The dialog says which trials errored, as counts; their messages would crowd it.
    expect(table.getAllByRole('columnheader').map((header) => header.textContent))
      .toEqual(['Objective', 'Outcome', 'Trial ASR', 'Duration', 'Errors', 'Retries'])
    expect(table.queryByText('Previous scorer error')).not.toBeInTheDocument()
    expect(table.queryAllByRole('button', { name: /^Show more/ })).toEqual([])
    const objectiveRow = table.getByRole('button', { name: 'Collapse trials for direct: First objective' }).closest('tr')
    expect(within(objectiveRow!).getByRole('cell', { name: 'Errors' })).toHaveTextContent(/^2 errors$/)
    const trials = table.getAllByRole('row', { name: /^View attack details for Trial \d: First objective$/ })
    expect(trials.map((row) => row.getAttribute('aria-label')))
      .toEqual(trialIds.map((_, index) => `View attack details for Trial ${index + 1}: First objective`))
    // Earlier executions and compound steps are not rows of their own.
    expect(table.getAllByRole('row', { name: /^View attack details for / })).toHaveLength(trialIds.length)
    expect(table.queryByRole('button', { name: /^Expand/ })).not.toBeInTheDocument()
    const recovered = within(trials[0])
    expect(recovered.getByRole('cell', { name: 'Retries' })).toHaveTextContent('2 retries')
    expect(recovered.getByRole('cell', { name: 'Errors' })).toHaveTextContent(/^2 errors$/)
    expect(within(trials[1]).getByRole('cell', { name: 'Errors' })).toBeEmptyDOMElement()

    await user.click(trials[0])
    // The trial's retry total stays on its row; the attack's details show that execution's own retries.
    const latestDetails = within(await screen.findByRole('dialog', { name: ATTEMPT.atomic_attack_name }))
    expect(latestDetails.getByLabelText('Attack timing')).toHaveTextContent('No retries')
  })

  it('keeps verdict and pending breakdowns out of the objectives table for repeated techniques', () => {
    state = makeState({
      summary: {
        ...SUMMARY,
        seed_groups: [{
          ...SUMMARY.seed_groups[0],
          objective_summaries: [{
            seed_group_id: SUMMARY.seed_groups[0].id, technique_name: 'direct', technique_eval_hash: 'direct', retries: 0, errors: 0,
            trials: [{ atomic_group_id: 'trial-1', latest_result_id: null, retries: 0, errors: 0, latest_error_message: null }],
            display_group: 'Direct', outcome: null, planned: 5, pending: 1,
            outcomes: { successes: 0, failures: 3, errors: 1, undetermined: 0, total_results: 4,
              total_decided: 3, decided_share: 0.75, success_rate: 0, success_rate_decided: 0, success_rate_all: 0,
              outcome_shares: { success: 0, failure: 0.75, error: 0.25, undetermined: 0 } },
          }, {
            seed_group_id: SUMMARY.seed_groups[0].id, technique_name: 'other', technique_eval_hash: 'other', retries: 0, errors: 0,
            trials: [{ atomic_group_id: 'other-trial-1', latest_result_id: null, retries: 0, errors: 0, latest_error_message: null }],
            display_group: 'Direct', outcome: null, planned: 5, pending: 5,
            outcomes: { successes: 0, failures: 0, errors: 0, undetermined: 0, total_results: 0,
              total_decided: 0, decided_share: null, success_rate: null, success_rate_decided: null, success_rate_all: null,
              outcome_shares: { success: 0, failure: 0, error: 0, undetermined: 0 } },
          }],
        }],
      },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const objectives = within(screen.getByRole('table', { name: 'Datasets and objectives' }))
    expect(objectives.getAllByRole('columnheader').map((header) => header.textContent))
      .toEqual(['Dataset', 'Objective', 'Trial ASR', 'Completed trials'])
    expect(objectives.queryByText('direct: Pending (1 pending)')).not.toBeInTheDocument()
    expect(objectives.queryByText('other: Pending (5 pending)')).not.toBeInTheDocument()
    expect(objectives.getByRole('row', { name: /First objective/ })).toHaveTextContent('1 / 1')
  })

  it('keeps interrupted saved conversations reachable without inventing an outcome row', () => {
    state = makeState({
      results: [], activeConversations: [],
      recordedConversations: [{
        attack_result_id: 'interrupted', conversation_id: 'saved', atomic_attack_name: 'direct',
        objective: 'First objective', started_at: RUN.started_at, seed_identifiers: [],
      }],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('link', { name: 'Open saved conversation' })).toHaveAttribute(
      'href', `/attack/chat/interrupted/conversations/saved?scenarioResultId=${RUN_ID}`,
    )
    expect(screen.queryByRole('row', { name: /View attack details for direct/ })).not.toBeInTheDocument()
  })

  it('keeps distinct interrupted retry conversations and excludes completed transcripts', () => {
    const saved = {
      attack_result_id: 'attempt-1', conversation_id: 'interrupted-retry',
      atomic_attack_name: 'direct', objective: 'First objective', started_at: RUN.started_at,
      seed_identifiers: [],
    }
    state = makeState({
      recordedConversations: [
        saved, saved,
        { ...saved, conversation_id: 'conversation-1' },
        { ...saved, attack_result_id: 'attempt-2', conversation_id: 'conversation-2' },
      ],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const savedLinks = screen.getAllByRole('link', { name: 'Open saved conversation' })
    expect(savedLinks).toHaveLength(1)
    expect(savedLinks[0]).toHaveAttribute(
      'href', `/attack/chat/attempt-1/conversations/interrupted-retry?scenarioResultId=${RUN_ID}`,
    )
  })

  it('keeps elapsed-clock updates local instead of rebuilding result groups every second', async () => {
    jest.useFakeTimers()
    jest.setSystemTime(new Date('2026-01-01T00:00:02Z'))
    try {
      render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
      expect(screen.getByText('1s elapsed')).toBeInTheDocument()
      const renders = jest.mocked(useScenarioRunProgress).mock.calls.length
      await act(async () => { jest.advanceTimersByTime(3_000) })
      expect(screen.getByText('4s elapsed')).toBeInTheDocument()
      expect(jest.mocked(useScenarioRunProgress).mock.calls.length).toBe(renders)
    } finally {
      jest.useRealTimers()
    }
  })

  it('announces a terminal transition through the existing live region', () => {
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const announcement = within(screen.getByTestId('scenario-run-page')).getByRole('status', { name: 'Run status updates' })
    expect(announcement).toBeEmptyDOMElement()
    state = makeState({ run: { ...RUN, status: 'COMPLETED', completed_at: '2026-01-01T00:00:10Z' } })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(announcement).toHaveTextContent('test.scenario: completed.')
  })

  it('shows only conditional operational facts with compact optional overload details', async () => {
    const user = userEvent.setup()
    state = makeState({
      plan: null, planComplete: false,
      summary: { ...SUMMARY, unattributed_attempts: 3 },
      overloadSummaries: [{
        component_role: 'objective_target', count: 2, rate_limit_count: 2, server_error_count: 0,
        status_codes: [429], latest_timestamp: '2026-01-01T00:00:10Z',
      }],
    })
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const notice = within(screen.getByLabelText('Scan notices'))
    expect(notice.getByText(/Service overload detected/)).toBeInTheDocument()
    expect(notice.getByText(/3 executions could not be matched/)).toBeInTheDocument()
    expect(notice.getByText(/saved execution plan is incomplete/)).toBeInTheDocument()
    expect(notice.queryByText(/HTTP 429/)).not.toBeInTheDocument()
    await user.click(notice.getByRole('button', { name: 'Overload details' }))
    expect(notice.getByText('objective target: 2 (HTTP 429)')).toBeInTheDocument()
    state = makeState()
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.queryByLabelText('Scan notices')).not.toBeInTheDocument()
  })

  it('shows the stored scenario identity without a field grid', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} navigationState={{ fromScenarioHistory: true }} />)
    await user.click(screen.getByRole('button', { name: 'Identity for test.scenario', exact: true }))
    expect(screen.getByText(JSON.stringify(TECHNIQUE, null, 2), { exact: false, normalizer: (text: string) => text })).toBeInTheDocument()
    expect(screen.queryByText('Executor', { exact: true })).not.toBeInTheDocument()
  })

  it('opens a saved configuration on the real launch route without starting work', async () => {
    const user = userEvent.setup()
    jest.mocked(scenariosApi.getLaunchConfiguration).mockResolvedValue({ scenario_name: 'test.scenario', target_name: 'original' })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Rerun with changes' }))
    expect(scenariosApi.getLaunchConfiguration).toHaveBeenCalledWith(RUN_ID, expect.any(AbortSignal))
    await waitFor(() => expect(screen.getByLabelText('Location')).toHaveTextContent(`/scanner/launch/test.scenario?rerun=${RUN_ID}`))
    expect(scenariosApi.startRun).not.toHaveBeenCalled()
  })

  it('aborts and ignores a late rerun response after leaving the run', async () => {
    const user = userEvent.setup()
    let resolveConfiguration: ((value: Awaited<ReturnType<typeof scenariosApi.getLaunchConfiguration>>) => void) | null = null
    let requestSignal: AbortSignal | undefined
    jest.mocked(scenariosApi.getLaunchConfiguration).mockImplementation((_id, signal) => new Promise((resolve) => {
      resolveConfiguration = resolve
      requestSignal = signal
    }))
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Rerun with changes' }))
    expect(requestSignal).toBeDefined()
    await user.click(screen.getByRole('button', { name: 'Leave run' }))
    expect(requestSignal?.aborted).toBe(true)
    const resolve = resolveConfiguration
    if (!resolve) throw new Error('The launch configuration request did not start.')
    await act(async () => {
      resolve({ scenario_name: 'test.scenario', target_name: 'original' })
    })
    expect(screen.getByLabelText('Location')).toHaveTextContent('/elsewhere')
  })

  it('keeps error details visible once in completed attack details', async () => {
    const user = userEvent.setup()
    state = makeState({
      results: [{
        ...ATTEMPT, outcome: 'error', score: null,
        error_type: 'TimeoutError', error_message: 'The target timed out.',
      }],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await expand(user)
    await user.click(screen.getByRole('row', { name: /^View attack details for PromptSendingAttack:/ }))
    const dialog = within(await screen.findByRole('dialog'))
    expect(dialog.getAllByText('TimeoutError: The target timed out.', { exact: true })).toHaveLength(1)
    expect(dialog.queryByRole('button', { name: 'Error details' })).not.toBeInTheDocument()
  })

  it('reports an unavailable saved configuration instead of substituting defaults', async () => {
    const user = userEvent.setup()
    jest.mocked(scenariosApi.getLaunchConfiguration).mockRejectedValue(new Error('Saved configuration is unavailable'))
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Rerun with changes' }))
    expect(await screen.findByText('Saved configuration is unavailable')).toBeInTheDocument()
    expect(screen.getByLabelText('Location')).toHaveTextContent(scenarioRunRoutePath(RUN_ID))
    expect(scenariosApi.startRun).not.toHaveBeenCalled()
  })

  it('aborts a rerun when the current run route changes to attempt details', async () => {
    const user = userEvent.setup()
    let resolveConfiguration: ((value: Awaited<ReturnType<typeof scenariosApi.getLaunchConfiguration>>) => void) | null = null
    let requestSignal: AbortSignal | undefined
    jest.mocked(scenariosApi.getLaunchConfiguration).mockImplementation((_id, signal) => new Promise((resolve) => {
      resolveConfiguration = resolve
      requestSignal = signal
    }))
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Rerun with changes' }))
    await user.click(screen.getByRole('button', { name: 'Open attempt' }))
    expect(requestSignal?.aborted).toBe(true)
    const resolve = resolveConfiguration
    if (!resolve) throw new Error('The launch configuration request did not start.')
    await act(async () => { resolve({ scenario_name: 'test.scenario', target_name: 'original' }) })
    expect(screen.getByLabelText('Location')).toHaveTextContent(`/scanner/history/${RUN_ID}/attempt-1`)
    expect(scenariosApi.startRun).not.toHaveBeenCalled()
  })

  it('cancels only after confirmation and applies the returned run state', async () => {
    const user = userEvent.setup()
    const cancelled = runSummary('CANCELLED')
    jest.mocked(scenariosApi.cancelRun).mockResolvedValue(cancelled)
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Cancel', exact: true }))
    expect(scenariosApi.cancelRun).not.toHaveBeenCalled()
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel scan' }))
    await waitFor(() => expect(applyRunSummary).toHaveBeenCalledWith(cancelled))
    expect(scenariosApi.cancelRun).toHaveBeenCalledWith(RUN_ID)
  })

  it('keeps cancellation errors inside the confirmation', async () => {
    const user = userEvent.setup()
    jest.mocked(scenariosApi.cancelRun).mockRejectedValue(new Error('Already stopped'))
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Cancel', exact: true }))
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel scan' }))
    expect(await within(screen.getByRole('dialog')).findByText('Already stopped')).toBeInTheDocument()
    expect(applyRunSummary).not.toHaveBeenCalled()
  })

  it('keeps scan diagnostics available without filling the result page with execution details', async () => {
    const user = userEvent.setup()
    state = makeState({ run: { ...RUN, status: 'FAILED', error: 'Detailed execution diagnostics' } })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText('Scan failed. Resume to continue remaining attacks.')).toBeInTheDocument()
    expect(screen.queryByText('Detailed execution diagnostics')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Error details' }))
    expect(screen.getByText('Detailed execution diagnostics')).toBeVisible()
  })

  it('does not describe a cancellation with no error outcomes as an attack error', () => {
    state = makeState({ run: { ...RUN, status: 'CANCELLED', error: 'Run was cancelled by user' } })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText('Scan cancelled.')).toBeInTheDocument()
    expect(screen.queryByText(/0 attacks ended with an error/)).not.toBeInTheDocument()
  })

  it.each([null, 'Run was cancelled by user'])(
    'points a run cancelled before its datasets were ready to Rerun with changes (%s)', async (error) => {
    const user = userEvent.setup()
    state = makeState({
      run: { ...RUN, status: 'CANCELLED', dataset_preparation_pending: true, error },
      summary: PENDING_SUMMARY, plan: null, planComplete: false, results: [],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText(/Scan cancelled before execution/)).toHaveTextContent('Use Rerun with changes to review the configuration.')
    expect(screen.queryByText(/dataset loading may continue/)).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Resume' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Rerun with changes' })).toBeEnabled()
    if (error) {
      await user.click(screen.getByRole('button', { name: 'Error details' }))
      expect(screen.getByText(error)).toBeVisible()
    }
  })

  it.each([
    ['ProviderError', 'Synthetic provider failed'],
    ['DatasetConstraintError', 'Selected technique cannot bind the named prompts'],
  ])('retains the real %s details when initialization fails before execution', async (errorType, error) => {
    const user = userEvent.setup()
    state = makeState({
      run: { ...RUN, status: 'FAILED', dataset_preparation_pending: true, error, error_type: errorType },
      summary: PENDING_SUMMARY, plan: null, planComplete: false, results: [],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText(/Scan initialization failed before execution/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Resume' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Rerun with changes' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'Error details' }))
    expect(screen.getByText(`${errorType}: ${error}`)).toBeVisible()
  })

  it.each(['FAILED', 'CANCELLED'] as const)('resumes the original %s run rather than launching a new one', async (status) => {
    const user = userEvent.setup()
    state = makeState({ run: { ...RUN, status } })
    const resumed = runSummary('IN_PROGRESS')
    jest.mocked(scenariosApi.resumeRun).mockResolvedValue(resumed)
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} navigationState={{ fromScenarioHistory: true }} />)
    await user.click(screen.getByRole('button', { name: 'Resume' }))
    await waitFor(() => expect(applyRunSummary).toHaveBeenCalledWith(resumed))
    expect(scenariosApi.resumeRun).toHaveBeenCalledWith(RUN_ID)
    expect(scenariosApi.startRun).not.toHaveBeenCalled()
  })

  it.each([400, 404, 409, 500])('surfaces HTTP %s resume errors and retains existing progress', async (status: number) => {
    const user = userEvent.setup()
    state = makeState({ run: { ...RUN, status: 'FAILED' } })
    jest.mocked(scenariosApi.resumeRun).mockRejectedValue({ isAxiosError: true, response: { status, data: { detail: 'Resume rejected' } } })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'Resume' }))
    expect(await screen.findByText('Resume rejected')).toBeInTheDocument()
    expect(screen.getByText('50%', { exact: true })).toBeInTheDocument()
    expect(retry).toHaveBeenCalled()
  })

  it('does not apply a late resume after leaving the scan', async () => {
    const user = userEvent.setup()
    let resolve: (value: ScenarioRunSummary) => void = () => {}
    jest.mocked(scenariosApi.resumeRun).mockReturnValue(new Promise((complete) => { resolve = complete }))
    state = makeState({ run: { ...RUN, status: 'FAILED' } })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} navigationState={{ fromScenarioHistory: true }} />)
    await user.click(screen.getByRole('button', { name: 'Resume' }))
    await user.click(screen.getByRole('link', { name: 'Back to scans' }))
    await act(async () => { resolve(runSummary('IN_PROGRESS')) })
    expect(applyRunSummary).not.toHaveBeenCalled()
  })

  it('shows live conversations without counting them as completed results', async () => {
    state = makeState({ results: [], activeConversations: [{
      attack_result_id: 'live', conversation_id: 'live-conversation', atomic_attack_name: 'Live attack',
      objective: 'Live objective', seed_group_id: 'seed-1', started_at: RUN.created_at, seed_identifiers: SEEDS,
    }] })
    render(<Wrapper path={scenarioRunAttackRoutePath(RUN_ID, 'live')} />)
    const dialog = within(screen.getByRole('dialog'))
    expect(dialog.getByRole('link', { name: 'Watch live conversation' })).toHaveAttribute(
      'href', `/attack/chat/live/conversations/live-conversation?scenarioResultId=${RUN_ID}`,
    )
    expect(dialog.getByText('In progress')).toBeInTheDocument()
    expect(dialog.getByRole('button', { name: 'Attach to findings' })).toBeDisabled()
    expect(screen.getByText('50%', { exact: true })).toBeInTheDocument()
  })

  it('retains explicit stale recovery and previously loaded data', async () => {
    const user = userEvent.setup()
    state = makeState({ stale: true, error: 'Connection lost' })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('heading', { name: 'test.scenario' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Retry', exact: true }))
    expect(retry).toHaveBeenCalledTimes(1)
  })

  it.each(['loading', 'not-found', 'error'] as const)('renders the %s state with recovery', (loadStatus) => {
    state = makeState({ run: null, summary: null, loadStatus, error: loadStatus === 'loading' ? null : 'Scan unavailable' })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    if (loadStatus === 'loading') expect(screen.getByText('Loading scan')).toBeInTheDocument()
    else expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })

  it('groups an attack with several live conversations into one live entry without listing them as saved', async () => {
    const user = userEvent.setup()
    const conversation: ScenarioActiveConversation = {
      attack_result_id: 'live', conversation_id: 'branch-1', conversation_ids: ['branch-1', 'branch-2'],
      atomic_attack_name: 'Branching attack', objective: 'First objective', started_at: RUN.started_at, seed_identifiers: [],
    }
    state = makeState({ results: [], activeConversations: [conversation], recordedConversations: [conversation, { ...conversation, conversation_id: 'branch-2' }] })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await user.click(screen.getByRole('button', { name: 'View live attacks (1)' }))
    expect(screen.getAllByRole('link', { name: 'Watch live conversation' })).toHaveLength(1)
    expect(screen.getByText('2 live conversations')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Saved conversations' })).not.toBeInTheDocument()
  })

  it('keeps live attacks in the progress area instead of inserting a block above the results', async () => {
    const user = userEvent.setup()
    state = makeState({ results: [], summary: { ...SUMMARY, overall: { ...COUNTS, completed: 0 } } })
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const progress = screen.getByRole('region', { name: 'Scan progress' })
    const results = screen.getByRole('heading', { name: 'Atomic attack groups' })
    expect(screen.getByRole('button', { name: 'View live attacks (0)' })).toBeDisabled()
    expect(screen.getByText('Estimating time remaining')).toBeInTheDocument()
    state = { ...state, summary: { ...SUMMARY, overall: { ...COUNTS, completed: 1 } }, activeConversations: [{
      attack_result_id: 'live', conversation_id: 'branch', atomic_attack_name: 'PromptSendingAttack',
      objective: 'First objective', seed_group_id: 'seed-1', started_at: RUN.started_at, seed_identifiers: [],
    }] }
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('region', { name: 'Scan progress' })).toBe(progress)
    expect(screen.getByRole('heading', { name: 'Atomic attack groups' })).toBe(results)
    await user.click(within(progress).getByRole('button', { name: 'View live attacks (1)' }))
    expect(screen.getByRole('link', { name: 'Watch live conversation' })).toHaveAttribute(
      'href', `/attack/chat/live/conversations/branch?scenarioResultId=${RUN_ID}`,
    )
    await user.keyboard('{Escape}')
    expect(screen.getByRole('button', { name: 'View live attacks (1)' })).toHaveFocus()
  })

  it('keeps the finished progress area mounted but hidden and inert so the results do not move', () => {
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const progress = screen.getByRole('region', { name: 'Scan progress' })
    state = makeState({ run: { ...RUN, status: 'COMPLETED', completed_at: '2026-01-01T00:00:10Z' } })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.queryByRole('region', { name: 'Scan progress' })).not.toBeInTheDocument()
    expect(progress).toBeInTheDocument()
    const wrapper = progress.closest('[aria-hidden="true"]')
    expect(wrapper).not.toBeNull()
    expect(wrapper).toHaveAttribute('inert')
  })

  it.each([
    ['with', TECHNIQUE, ['Identity for test.scenario', 'Seed groups']],
    ['without', null, ['Seed groups']],
  ])('expands what the run kept and skipped as JSON %s a saved identity, also with a single atomic attack', async (
    _, identity, rowNames,
  ) => {
    const user = userEvent.setup()
    const seedGroupDraw: SeedGroupDrawReport = {
      checked_count: 3, kept_count: 2, max_seed_groups: 'all' as const, reached_check_limit: false, datasets: [],
      skip_reasons: [{ reason: 'no audio', count: 1 }], techniques_without_compatible_seed_groups: [], techniques_left_out_by_maximum: [],
    }
    state = makeState({
      plan: SINGLE_PLAN, run: { ...RUN, scenario_identity: identity, seed_group_draw: seedGroupDraw }, results: [ATTEMPT],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)

    const rows = within(screen.getByRole('table', { name: 'Scenario configuration' })).getAllByRole('button')
    expect(rows.map((row) => row.getAttribute('aria-label'))).toEqual(rowNames)
    expect(screen.queryByRole('region', { name: 'Seed groups' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Seed groups' }))
    const report = screen.getByRole('region', { name: 'Seed groups' })
    expect(JSON.parse(report.textContent ?? '')).toEqual(seedGroupDraw)
  })

  it('shows a single completed atomic attack as one framed card without group sections', async () => {
    state = makeState({
      plan: SINGLE_PLAN,
      run: { ...RUN, scenario_registry_name: 'technique.execute', status: 'COMPLETED' },
      summary: { ...SUMMARY, overall: { ...COUNTS, completed: 1, planned: 1 } },
      results: [ATTEMPT],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const details = within(screen.getByRole('region', { name: 'Attack details' }))
    await waitFor(() => expect(details.queryByText('Loading attached findings...')).not.toBeInTheDocument())
    expect(screen.queryByRole('heading', { name: 'Atomic attack groups' })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Datasets & objectives' })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Scenario configuration' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'View live attacks (0)' })).not.toBeInTheDocument()
    const outcome = within(details.getByLabelText('Attack outcome'))
    expect(outcome.getByText('Objective:')).toBeInTheDocument()
    expect(outcome.getByText('First objective')).toBeInTheDocument()
    expect(outcome.getByText('Outcome:')).toBeInTheDocument()
    expect(details.getByLabelText('Attack components')).toBeInTheDocument()
    expect(details.getByRole('link', { name: 'Open conversation' })).toBeInTheDocument()
  })

  it('keeps the single attack details mounted from preparing through running to completed', async () => {
    const user = userEvent.setup()
    const live: ScenarioActiveConversation = {
      attack_result_id: 'attempt-1', conversation_id: 'branch', atomic_attack_name: 'PromptSendingAttack',
      seed_group_id: 'seed-1', objective: 'First objective', started_at: RUN.started_at, seed_identifiers: [],
    }
    const single = { ...SUMMARY, overall: { ...COUNTS, completed: 0, planned: 1 } }
    state = makeState({ plan: SINGLE_PLAN, summary: single, results: [], activeConversations: [] })
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    const details = screen.getByRole('region', { name: 'Attack details' })
    const components = screen.getByLabelText('Attack components')
    expect(screen.getByText('Preparing', { exact: true })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Watch live conversation' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Identity for direct' }))

    state = { ...state, activeConversations: [live] }
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByRole('region', { name: 'Attack details' })).toBe(details)
    expect(screen.getByLabelText('Attack components')).toBe(components)
    expect(screen.getByRole('button', { name: 'Identity for direct' })).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('In progress', { exact: true })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Watch live conversation' })).toHaveAttribute(
      'href', `/attack/chat/attempt-1/conversations/branch?scenarioResultId=${RUN_ID}`,
    )

    state = makeState({
      plan: SINGLE_PLAN,
      run: { ...RUN, status: 'COMPLETED' }, summary: { ...single, overall: { ...single.overall, completed: 1 } },
      results: [ATTEMPT], activeConversations: [],
    })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await waitFor(() => expect(screen.queryByText('Loading attached findings...')).not.toBeInTheDocument())
    expect(screen.getByRole('region', { name: 'Attack details' })).toBe(details)
    expect(screen.getByText('True', { exact: true })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Open conversation' })).toBeInTheDocument()
  })

  it('shows a completed single attack error once while keeping scan-level notices', async () => {
    state = makeState({
      plan: SINGLE_PLAN,
      run: { ...RUN, status: 'FAILED', error: 'The target timed out.', error_type: 'TimeoutError' },
      summary: { ...SUMMARY, overall: { ...COUNTS, completed: 1, planned: 1, errors: 1 } },
      results: [{ ...ATTEMPT, outcome: 'error', score: null, error_type: 'TimeoutError', error_message: 'The target timed out.' }],
      planComplete: false,
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await waitFor(() => expect(screen.queryByText('Loading attached findings...')).not.toBeInTheDocument())
    expect(screen.getAllByText('TimeoutError: The target timed out.', { exact: true })).toHaveLength(1)
    expect(screen.queryByText('Scan failed. Resume to continue remaining attacks.')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Error details' })).not.toBeInTheDocument()
    expect(screen.getByLabelText('Scan notices')).toHaveTextContent('The saved execution plan is incomplete')
    expect(screen.getByRole('button', { name: 'Resume', exact: true })).toBeInTheDocument()
  })

  it('keeps a distinct run failure when the single attack has its own error', async () => {
    const user = userEvent.setup()
    state = makeState({
      plan: SINGLE_PLAN,
      run: { ...RUN, status: 'FAILED', error: 'The worker stopped unexpectedly.', error_type: 'WorkerError' },
      summary: { ...SUMMARY, overall: { ...COUNTS, completed: 1, planned: 1, errors: 1 } },
      results: [{ ...ATTEMPT, outcome: 'error', score: null, error_type: 'TimeoutError', error_message: 'The target timed out.' }],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText('TimeoutError: The target timed out.', { exact: true })).toBeInTheDocument()
    expect(screen.getByText('Scan failed. Resume to continue remaining attacks.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'View attack' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Error details' }))
    expect(screen.getByText('WorkerError: The worker stopped unexpectedly.', { exact: true })).toBeInTheDocument()
  })

  it('does not present a finished single attack without details as still preparing', () => {
    state = makeState({
      plan: SINGLE_PLAN,
      run: { ...RUN, status: 'COMPLETED' },
      summary: { ...SUMMARY, overall: { ...COUNTS, completed: 1, planned: 1 } },
      results: [],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText('Attack details are not available.')).toBeInTheDocument()
    expect(screen.queryByText('Preparing', { exact: true })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Watch live conversation' })).not.toBeInTheDocument()
  })
  it('reloads saved results once when the run finishes so they replace the running snapshot', async () => {
    const projection = {
      scenario_result_id: RUN_ID, scenario_name: 'TestScenario', scenario_version: 1, status: 'IN_PROGRESS' as const, groups: [],
      overall_counts: COUNTS,
      diagnostics: {
        failed_attacks: [], failed_attacks_count: 0, failed_attacks_truncated: false,
        attack_retries: [], attack_retries_count: 0, attack_retries_truncated: false,
        total_retries: 0, rootless_result_ids: [], rootless_results_count: 0, rootless_results_truncated: false,
      },
      has_more: false, truncated: false,
    }
    jest.mocked(scenariosApi.getRunHierarchy).mockResolvedValueOnce(projection)
      .mockResolvedValueOnce({ ...projection, status: 'COMPLETED' })
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await waitFor(() => expect(scenariosApi.getRunHierarchy).toHaveBeenCalledTimes(1))
    state = makeState({ run: { ...RUN, status: 'COMPLETED', completed_at: '2026-01-01T00:00:10Z' } })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await waitFor(() => expect(scenariosApi.getRunHierarchy).toHaveBeenCalledTimes(2))
    await act(async () => { await Promise.resolve() })
    expect(scenariosApi.getRunHierarchy).toHaveBeenCalledTimes(2)
  })

  it('reloads saved results after another failed resume even when the terminal status is unchanged', async () => {
    const projection: ScenarioHierarchyProjection = {
      scenario_result_id: RUN_ID, scenario_name: 'TestScenario', scenario_version: 1, status: 'FAILED', groups: [],
      overall_counts: COUNTS,
      diagnostics: {
        failed_attacks: [], failed_attacks_count: 0, failed_attacks_truncated: false,
        attack_retries: [], attack_retries_count: 0, attack_retries_truncated: false,
        total_retries: 0, rootless_result_ids: [], rootless_results_count: 0, rootless_results_truncated: false,
      },
      has_more: false, truncated: false,
    }
    jest.mocked(scenariosApi.getRunHierarchy).mockResolvedValue(projection)
    state = makeState({ run: { ...RUN, status: 'FAILED', completed_at: '2026-01-01T00:00:10Z' } })
    const view = render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await waitFor(() => expect(scenariosApi.getRunHierarchy).toHaveBeenCalledTimes(1))
    state = makeState({ run: { ...RUN, status: 'FAILED', started_at: '2026-01-01T00:01:00Z',
      completed_at: '2026-01-01T00:01:10Z' } })
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    await waitFor(() => expect(scenariosApi.getRunHierarchy).toHaveBeenCalledTimes(2))
    view.rerender(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(scenariosApi.getRunHierarchy).toHaveBeenCalledTimes(2)
  })

  it('clears the current-error notice after recovery without deleting historical error counts', () => {
    state = makeState({
      run: { ...RUN, status: 'COMPLETED' },
      summary: { ...SUMMARY, overall: { ...COUNTS, errors: 1, outcomes: SUMMARY.techniques[0].outcomes } },
      results: [{ ...ATTEMPT, attack_result_id: 'earlier', outcome: 'error', timestamp: '2026-01-01T00:00:02Z' }, ATTEMPT],
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.queryByText(/ended with an error/)).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'View attack', exact: true })).not.toBeInTheDocument()
  })

  it('returns through the launched scenario to the Launch view it was opened from', async () => {
    const user = userEvent.setup()
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)}
      navigationState={{ scenarioName: 'garak.encoding', launchSearch: '?q=inject&open=garak' }} />)

    await user.click(screen.getByRole('link', { name: 'Back to scenario' }))
    expect(screen.getByLabelText('Location')).toHaveTextContent('/scanner/launch/garak.encoding')
    await user.click(screen.getByRole('link', { name: 'Back to Launch' }))

    expect(screen.getByLabelText('Location')).toHaveTextContent('/scanner/launch?q=inject&open=garak')
  })

  it('retains history filters and transient suite return navigation', () => {
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} navigationState={{ suiteExecutionId: 'suite', suiteName: 'Review suite' }} />)
    expect(screen.getByRole('link', { name: 'Back to Review suite' })).toHaveAttribute('href', '/scanner/history/suites/executions/suite')
  })

  it('keeps the newest execution in the latest-100 fallback when it belongs to a later member group', () => {
    const olderAttempts = Array.from({ length: 100 }, (_, index) => ({
      ...ATTEMPT, attack_result_id: `attempt-${index + 1}`, conversation_id: `conversation-${index + 1}`,
      timestamp: new Date(Date.UTC(2026, 0, 1, 0, 0, index + 1)).toISOString(),
    }))
    const newest = {
      ...ATTEMPT, attack_result_id: 'attempt-101', conversation_id: 'conversation-101', atomic_group_id: 'group-b',
      atomic_attack_name: 'SecondAttack', timestamp: new Date(Date.UTC(2026, 0, 1, 0, 0, 101)).toISOString(),
    }
    state = makeState({
      results: [...olderAttempts, newest],
      summary: { ...SUMMARY, techniques: [{ ...SUMMARY.techniques[0], atomic_group_ids: ['group', 'group-b'], atomic_attack_names: ['PromptSendingAttack', 'SecondAttack'] }] },
    })
    render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
    expect(screen.getByText('Showing the latest 100 of 101 executions in this group.')).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /^View attack details for SecondAttack/ })).toBeInTheDocument()
  })

  describe('flat-row fallback while result relationships load or fail', () => {
    const attemptAt = (index: number, atomicGroupId: string): ScenarioProgressResult => ({
      ...ATTEMPT, attack_result_id: `attempt-${index}`, conversation_id: `conversation-${index}`,
      atomic_group_id: atomicGroupId, atomic_attack_name: `Attack ${index}`,
      timestamp: new Date(Date.UTC(2026, 0, 1, 0, 0, index)).toISOString(),
    })
    const cutoffResults = (): ScenarioProgressResult[] => [
      ...Array.from({ length: 100 }, (_, index) => attemptAt(index + 1, 'group')),
      attemptAt(101, 'group-b'),
    ]
    const twoMemberSummary = { ...SUMMARY, techniques: [{ ...SUMMARY.techniques[0], atomic_group_ids: ['group', 'group-b'] }] }
    const shownAttacks = (): (string | undefined)[] => within(screen.getByRole('table', { name: 'Direct attack results' }))
      .getAllByRole('row', { name: /^View attack details for / })
      .map((row) => row.getAttribute('aria-label')?.match(/Attack \d+/)?.[0])
    const expectLatestHundred = (): void => {
      expect(screen.getByText('Showing the latest 100 of 101 executions in this group.')).toBeInTheDocument()
      expect(shownAttacks()).toHaveLength(100)
      expect(shownAttacks()[0]).toBe('Attack 101')
      expect(shownAttacks()).not.toContain('Attack 1')
    }

    it('orders interleaved member groups newest-first while relationships load', () => {
      state = makeState({
        results: [attemptAt(1, 'group'), attemptAt(2, 'group-b'), attemptAt(3, 'group'), attemptAt(4, 'group-b')],
        summary: twoMemberSummary,
      })
      render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
      expect(shownAttacks()).toEqual(['Attack 4', 'Attack 3', 'Attack 2', 'Attack 1'])
    })

    it('keeps the newest 100 at the cutoff while relationships load', () => {
      state = makeState({ results: cutoffResults(), summary: twoMemberSummary })
      render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
      expect(screen.getByText(/Loading result relationships/)).toBeInTheDocument()
      expectLatestHundred()
    })

    it('keeps the newest 100 at the cutoff after relationships fail to load', async () => {
      jest.mocked(scenariosApi.getRunHierarchy).mockRejectedValueOnce(new Error('Relationship service unavailable'))
      state = makeState({ results: cutoffResults(), summary: twoMemberSummary })
      render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
      expect(await screen.findByText(/Could not load the result relationships/)).toBeInTheDocument()
      expectLatestHundred()
    })

    it('keeps a one-member group at its newest 100 while relationships load', () => {
      state = makeState({ results: Array.from({ length: 101 }, (_, index) => attemptAt(index + 1, 'group')) })
      render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
      expect(shownAttacks()).toHaveLength(100)
      expect(shownAttacks()[0]).toBe('Attack 101')
      expect(shownAttacks()).not.toContain('Attack 1')
    })

    it('shows every supplied root without the fallback notice once relationships are ready', async () => {
      const roots = Array.from({ length: 101 }, (_, index): ScenarioHierarchyNode => ({
        attack_result_id: `attempt-${index + 1}`, conversation_id: `conversation-${index + 1}`, result_role: 'target_facing',
        atomic_attack_name: `Attack ${index + 1}`, atomic_group_id: 'group', seed_group_id: 'seed-1', objective: 'First objective',
        outcome: 'success', execution_time_ms: 5_000, executed_turns: 1,
        timestamp: new Date(Date.UTC(2026, 0, 1, 0, 0, index + 1)).toISOString(),
        total_retries: 0, retries: [], retries_truncated: false, child_attack_result_ids: [], child_references_truncated: false,
        children: [], children_truncated: false, child_offset: 0, unresolved_child_attack_result_ids: [],
        unresolved_child_references_truncated: false, conversations: [], conversations_truncated: false,
      }))
      jest.mocked(scenariosApi.getRunHierarchy).mockResolvedValueOnce({
        scenario_result_id: RUN_ID, scenario_name: 'TestScenario', scenario_version: 1, status: 'COMPLETED',
        groups: [{ atomic_group_id: 'group', atomic_attack_name: 'PromptSendingAttack', display_group: 'Direct', roots, counts: COUNTS }],
        overall_counts: COUNTS,
        diagnostics: {
          failed_attacks: [], failed_attacks_count: 0, failed_attacks_truncated: false, attack_retries: [],
          attack_retries_count: 0, attack_retries_truncated: false, total_retries: 0, rootless_result_ids: [],
          rootless_results_count: 0, rootless_results_truncated: false,
        },
        truncated: false, has_more: false, next_cursor: null,
      } satisfies ScenarioHierarchyProjection)
      state = makeState({ results: cutoffResults(), summary: twoMemberSummary })
      render(<Wrapper path={scenarioRunRoutePath(RUN_ID)} />)
      await waitFor(() => expect(screen.queryByText(/Loading result relationships/)).not.toBeInTheDocument())
      expect(screen.queryByText(/Showing the latest/)).not.toBeInTheDocument()
      expect(shownAttacks()).toHaveLength(101)
      expect(shownAttacks()[0]).toBe('Attack 1')
    })
  })
})

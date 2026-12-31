import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ThemeProvider } from '@/hooks/useTheme'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import { useScenarioRunProgress } from '@/hooks/useScenarioRunProgress'
import { scenarioPresetsApi, scenariosApi, scenarioSuitesApi, targetsApi } from '@/services/api'
import type {
  RegisteredScenario,
  ScenarioRunSizeEstimateResponse,
  TargetInstance,
} from '@/types'
import { INITIAL_SCENARIO_RUN_PROGRESS_STATE, type ScenarioRunProgressState } from '@/utils/scenarioRunProgress'

import ScenarioCatalog from './ScenarioCatalog'
import ScenarioDetail from './ScenarioDetail'
import ScenarioRunPage from './ScenarioRunPage'

jest.mock('@/hooks/useScenarioRunProgress', () => ({
  useScenarioRunProgress: jest.fn(),
}))

jest.mock('@/services/api', () => ({
  datasetsApi: {
    listDifferingFromPackaged: jest.fn().mockResolvedValue({ names: [] }),
  },
  scenariosApi: {
    listCompatibleDatasets: jest.fn().mockResolvedValue({ items: [{
      name: 'harmbench', dataset_name: 'harmbench', loaded: true, provider_available: true,
      seed_group_count: 2, modalities: ['text'], harm_categories: [], has_unlabeled_harm_categories: false,
    }] }),
    loadDatasets: jest.fn(),
    cancelRun: jest.fn(),
    estimateRun: jest.fn(),
    getReadiness: jest.fn().mockResolvedValue({ bindings: [], issues: [] }),
    getRunHierarchy: jest.fn(() => new Promise(() => {})),
    getScenario: jest.fn(),
    listCatalog: jest.fn(),
    listModules: jest.fn(),
    searchSeedGroups: jest.fn().mockResolvedValue({
      items: [], total: 0, pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: null },
      seed_group_issues: [],
    }),
    startRun: jest.fn(),
  },
  scenarioPresetsApi: {
    list: jest.fn(),
  },
  scenarioSuitesApi: {
    list: jest.fn(),
  },
  targetsApi: {
    listTargets: jest.fn(),
  },
}))

const mockUseScenarioRunProgress = useScenarioRunProgress as jest.Mock
const mockEstimateRun = scenariosApi.estimateRun as jest.Mock
const mockGetScenario = scenariosApi.getScenario as jest.Mock
const mockListCatalog = scenariosApi.listCatalog as jest.Mock
const mockListModules = scenariosApi.listModules as jest.Mock
const mockStartRun = scenariosApi.startRun as jest.Mock
const mockListPresets = scenarioPresetsApi.list as jest.Mock
const mockListSuites = scenarioSuitesApi.list as jest.Mock
const mockListTargets = targetsApi.listTargets as jest.Mock

const SCENARIO_NAME = 'foundry.red_team_agent'
const RUN_ID = '123e4567-e89b-12d3-a456-426614174000'

const SCENARIO: RegisteredScenario = {
  scenario_name: SCENARIO_NAME,
  scenario_type: 'RedTeamAgentScenario',
  scenario_version: 1,
  description: 'Red teams a configured target.',
  description_markdown: 'Red teams a configured target.',
  default_technique: 'default_technique',
  default_techniques: ['crescendo'],
  aggregate_techniques: ['default_technique'],
  aggregate_technique_expansions: {
    default_technique: ['crescendo'],
  },
  all_techniques: ['crescendo'],
  technique_summaries: [{
    name: 'crescendo',
    description: null,
    tags: [],
  }],
  default_datasets: ['harmbench'],
  exact_selection: { unsupported_reason: 'This scenario builds its own prompts.', max_seed_groups: 100 },
  seed_group_generators: [],
  generates_default_seed_groups: false,
  baseline_policy: 'enabled',
  include_baseline_by_default: true,
  uses_default_adversarial_target: true,
  supported_parameters: [],
  supported_parameter_names: [
    'objective_target', 'scenario_techniques', 'seed_groups', 'memory_labels',
    'max_concurrency', 'scenario_error_policy', 'include_baseline',
  ],
  default_run_size: {
    dataset_size: { kind: 'bounded', value: 1 },
    dataset_limit: { state: 'scenario_default' },
    estimated_attack_count: 2,
    components: [],
    datasets: [],
    note: null,
  },
}

const TARGET: TargetInstance = {
  target_registry_name: 'target-a',
  identifier: {
    class_name: 'OpenAIChatTarget',
    hash: 'target-a-hash',
  },
}

const ESTIMATE: ScenarioRunSizeEstimateResponse = {
  dataset_size: { kind: 'bounded', value: 1 },
  dataset_limit: { state: 'scenario_default' },
  estimated_attack_count: 2,
  components: [{
    label: 'Configured attacks',
    count: 2,
    is_baseline: false,
    note: null,
  }],
  datasets: [],
  note: null,
}

const RUN_STATE: ScenarioRunProgressState = {
  ...INITIAL_SCENARIO_RUN_PROGRESS_STATE,
  loadStatus: 'ready',
  run: {
    scenario_result_id: RUN_ID,
    scenario_name: 'RedTeamAgentScenario',
    scenario_registry_name: SCENARIO_NAME,
    scenario_version: 1,
    status: 'IN_PROGRESS',
    created_at: '2026-08-07T18:00:00Z',
  },
  plan: {
    version: 1,
    scenario_registry_name: SCENARIO_NAME,
    atomic_groups: [],
    seed_groups: [],
  },
  planComplete: true,
  summary: {
    overall: {
      completed: 0,
      planned: 0,
      succeeded: 0,
      success_percentage: null,
      errors: 0,
      retries: 0,
    },
    display_groups: [],
    techniques: [],
    seed_groups: [],
    atomic_groups: [],
  },
  results: [],
  error: null,
  stale: false,
}

function LocationProbe() {
  const location = useLocation()
  return <output aria-label="Current route">{`${location.pathname}${location.search}`}</output>
}

function renderFlow(): void {
  render(
    <UserPreferencesProvider accountKey="local"><ThemeProvider>
      <MemoryRouter initialEntries={['/scanner/launch']}>
        <LocationProbe />
        <Routes>
          <Route
            path="/scanner/launch"
            element={(
              <ScenarioCatalog
                targets={[TARGET]}
                defaultObjectiveTarget={TARGET}
                defaultAdversarialTarget={null}
                labels={{ operator: 'integration-test' }}
                operationId={null}
                defaultsReady
              />
            )}
          />
          <Route
            path="/scanner/launch/:scenarioName"
            element={(
              <ScenarioDetail
                targets={[TARGET]}
                defaultObjectiveTarget={TARGET}
                defaultAdversarialTarget={null}
                labels={{ operator: 'integration-test' }}
                defaultsReady
                onNavigate={jest.fn()}
              />
            )}
          />
          <Route path="/scanner/history/:scenarioResultId" element={<ScenarioRunPage />} />
        </Routes>
      </MemoryRouter>
    </ThemeProvider></UserPreferencesProvider>,
  )
}

describe('Scenario catalog-to-run integration', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockListCatalog.mockResolvedValue({
      items: [SCENARIO],
      pagination: { limit: 200, has_more: false },
    })
    mockListModules.mockResolvedValue({ items: [] })
    mockListSuites.mockResolvedValue({ source: '', items: [] })
    mockListPresets.mockResolvedValue({ source: '', items: [] })
    mockGetScenario.mockResolvedValue(SCENARIO)
    mockEstimateRun.mockResolvedValue(ESTIMATE)
    mockStartRun.mockResolvedValue({ scenario_result_id: RUN_ID })
    mockUseScenarioRunProgress.mockReturnValue({
      state: RUN_STATE,
      retry: jest.fn(),
      applyRunSummary: jest.fn(),
    })
  })

  it('carries one configured request from catalog detail through estimate, launch, and run hydration', async () => {
    const user = userEvent.setup()
    renderFlow()

    await user.click(await screen.findByRole('button', { name: /^Other scenarios/ }))
    await user.click(screen.getByRole('link', { name: SCENARIO_NAME }))
    expect(await screen.findByRole('heading', { level: 2, name: SCENARIO_NAME })).toBeInTheDocument()

    const expectedEstimateRequest = {
      target_name: TARGET.target_registry_name,
      techniques: SCENARIO.default_techniques,
      include_baseline: true,
    }
    await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith(
      SCENARIO_NAME,
      expectedEstimateRequest,
      expect.any(AbortSignal),
    ))
    const estimate = screen.getByRole('region', { name: 'Run estimate' })
    expect(within(estimate).getAllByRole('term')[0]).toHaveTextContent('Total atomic attacks')
    // The estimate renders after the mocked request resolves, not when it is sent.
    await waitFor(() => expect(within(estimate).getAllByRole('definition')[0]).toHaveTextContent(/^2$/))

    await user.click(screen.getByTestId('launch-scenario-btn'))
    const preview = await screen.findByRole('dialog', { name: 'Run preview' })
    await user.click(within(preview).getByTestId('confirm-launch-scenario-btn'))

    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith({
      scenario_name: SCENARIO_NAME,
      target_name: TARGET.target_registry_name,
      techniques: expectedEstimateRequest.techniques,
      max_concurrency: 10,
      include_baseline: expectedEstimateRequest.include_baseline,
      labels: { operator: 'integration-test' },
      prepare_in_background: true,
    }))
    expect(await screen.findByTestId('scenario-run-page')).toBeInTheDocument()
    expect(screen.getByLabelText('Current route')).toHaveTextContent(
      `/scanner/history/${RUN_ID}`,
    )
    expect(await screen.findByRole('heading', { level: 1, name: SCENARIO_NAME })).toBeInTheDocument()
    expect(mockListTargets).not.toHaveBeenCalled()
  })

  it('keeps the run page accessible when launch navigates after the preview hid the page', async () => {
    jest.useFakeTimers()
    try {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      renderFlow()

      await user.click(await screen.findByRole('button', { name: /^Other scenarios/ }))
      await user.click(screen.getByRole('link', { name: SCENARIO_NAME }))
      const estimate = await screen.findByRole('region', { name: 'Run estimate' })
      await waitFor(() => expect(within(estimate).getAllByRole('definition')[0]).toHaveTextContent(/^2$/))
      await user.click(screen.getByTestId('launch-scenario-btn'))
      const preview = await screen.findByRole('dialog', { name: 'Run preview' })
      // Tabster defers the modal's aria-hidden update by 250 ms; hold the preview past it.
      await act(async () => {
        jest.advanceTimersByTime(250)
      })
      expect(screen.getByTestId('launch-scenario-btn').closest('[aria-hidden="true"]')).not.toBeNull()

      await user.click(within(preview).getByTestId('confirm-launch-scenario-btn'))
      expect(await screen.findByTestId('scenario-run-page')).toBeInTheDocument()
      await act(async () => {
        jest.advanceTimersByTime(250)
      })

      const heading = screen.getByRole('heading', { level: 1, name: SCENARIO_NAME })
      expect(heading.closest('[aria-hidden="true"]')).toBeNull()
    } finally {
      cleanup()
      jest.runOnlyPendingTimers()
      jest.useRealTimers()
    }
  })
})

import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { DEFAULT_USER_PREFERENCES, readUserPreferences, writeUserPreferences } from '@/utils/userPreferences'
import { createMemoryRouter, type InitialEntry, Link, MemoryRouter, Route, RouterProvider, Routes } from 'react-router'

import {
  attacksApi,
  convertersApi,
  datasetsApi,
  promptGeneratorsApi,
  scenarioPresetsApi,
  scenariosApi,
  targetsApi,
  techniquesApi,
} from '@/services/api'
import { RegisteredTargetsContext } from '@/hooks/useReadinessCheck'
import { useRuntime } from '@/hooks/useRuntime'
import { ASSERT_DESCRIPTOR, OBJECTIVE_DESCRIPTOR, makeBehaviorPreset } from '@/test-utils/promptGenerationFixtures'
import { installRouterTestRequest } from '@/test-utils/routerRequest'
import type {
  AddMessageResponse,
  DatasetInfo,
  RegisteredScenario,
  RunScenarioRequest,
  ScenarioDatasetSettings,
  ScenarioPreset,
  ScenarioPresetResponse,
  ScenarioReadiness,
  ScenarioRunSizeEstimateRequest,
  ScenarioRunSizeEstimateResponse,
  SeedGroupSelectionEntry,
  TargetInstance,
  TechniqueConfiguration,
  TechniqueOverride,
} from '@/types'

import ScenarioDetail from './ScenarioDetail'

jest.mock('@/hooks/useRuntime', () => ({ useRuntime: jest.fn() }))

jest.mock('@/services/api', () => ({
  techniquesApi: { getConfiguration: jest.fn(), validateEdit: jest.fn(), listTypes: jest.fn(), createTechnique: jest.fn() },
  convertersApi: { listConverters: jest.fn() },
  attacksApi: { getConversation: jest.fn(), saveConversation: jest.fn() },
  datasetsApi: { getSeedGroupDetail: jest.fn().mockReturnValue(new Promise(() => {})), listDatasets: jest.fn().mockResolvedValue({ items: ['harmbench', 'ds_a', 'ds_b', 'remote', 'stale-dataset'].map((name) => ({
    name, dataset_name: name, loaded: true, provider_available: true,
    seed_group_count: 8, seed_pieces: null, objectives: null, modalities: ['text', 'image_path', 'audio_path'],
    harm_categories: ['cyber', 'violence', 'other'], has_unlabeled_harm_categories: false,
  })) }), listDifferingFromPackaged: jest.fn().mockResolvedValue({ names: [] }) },
  scenarioPresetsApi: { get: jest.fn() },
  promptGeneratorsApi: {
    list: jest.fn().mockResolvedValue({ items: [] }), listAssertBehaviors: jest.fn(), listAssertSuites: jest.fn(),
  },
  scenariosApi: {
    listCompatibleDatasets: jest.fn(),
    loadDatasets: jest.fn(),
    estimateRun: jest.fn(),
    getReadiness: jest.fn(),
    getScenario: jest.fn(),
    startRun: jest.fn(),
    searchSeedGroups: jest.fn().mockResolvedValue({
      items: [], total: 8, pagination: { limit: 1, has_more: true, next_cursor: null, prev_cursor: null },
      seed_group_issues: [],
    }),
  },
  targetsApi: {
    listTargets: jest.fn(),
  },
}))

const mockGetPreset = scenarioPresetsApi.get as jest.Mock
const mockGetScenario = scenariosApi.getScenario as jest.Mock
const mockEstimateRun = scenariosApi.estimateRun as jest.Mock
const mockGetReadiness = scenariosApi.getReadiness as jest.Mock
const mockStartRun = scenariosApi.startRun as jest.Mock
const mockListTargets = targetsApi.listTargets as jest.Mock
const mockUseRuntime = jest.mocked(useRuntime)
const mockAttacks = jest.mocked(attacksApi)
const mockTechniques = jest.mocked(techniquesApi)

function techniqueConfiguration(name: string): TechniqueConfiguration {
  return {
    source_name: name, source_identity: `${name}-identity`, attack_type: 'prompt_sending',
    settings: { description: `${name} settings`, params: {}, simulation: {
      num_turns: 2, adversarial_chat_system_prompt: 'Movie script\n{{ objective }}',
      simulated_target_system_prompt: 'Continue for {{ num_turns }} turns.',
      next_message_system_prompt: '{{ conversation_context }}',
    } },
    parameters: [], editable_fields: ['description', 'simulation'],
    supplied_parameters: [], read_only: { policy: 'Retained unchanged.' },
    supports_prepended_conversation: true,
  }
}

const MISSING_HARMBENCH: DatasetInfo = {
  name: 'harmbench', dataset_name: 'harmbench', loaded: false, provider_available: true,
  seed_group_count: null, seed_pieces: null, objectives: null, objective_rows: null, prompt_rows: null,
  attached_prompts: null, seed_types: [], modalities: [], harm_categories: [],
  has_unlabeled_harm_categories: false,
}

const mockNavigate = jest.fn()
const RAW_IMAGE_HTML = ['<', 'img src=x onerror="alert(1)">'].join('')

jest.mock('react-router', () => ({
  ...jest.requireActual('react-router'),
  useNavigate: () => mockNavigate,
}))

function makeScenario(overrides: Partial<RegisteredScenario> = {}): RegisteredScenario {
  const description = overrides.description ?? 'Red teams a target.'
  const defaultTechnique = overrides.default_technique ?? 'default'
  const aggregateTechniques = overrides.aggregate_techniques ?? ['all', 'default']
  const defaultTechniques = overrides.default_techniques
    ?? (aggregateTechniques.includes(defaultTechnique) ? ['default_technique'] : [defaultTechnique])
  const allTechniques = overrides.all_techniques ?? ['default_technique', 'crescendo']
  const techniqueSummaries = overrides.technique_summaries ?? allTechniques.map((name) => ({
    name,
    description: `${name} description.`,
    tags: name === 'default_technique' ? ['default', 'single_turn'] : ['multi_turn'],
  }))
  return {
    scenario_name: 'foundry.red_team_agent',
    scenario_type: 'RedTeamAgentScenario',
    scenario_version: 1,
    aggregate_technique_expansions: overrides.aggregate_technique_expansions
      ?? Object.fromEntries(
        aggregateTechniques.map((name) => [name, name === defaultTechnique ? defaultTechniques : []]),
      ),
    all_techniques: allTechniques,
    technique_summaries: techniqueSummaries,
    default_datasets: ['harmbench'],
    exact_selection: { unsupported_reason: 'This scenario builds its own prompts.', max_seed_groups: 100 },
    seed_group_generators: [],
    baseline_policy: 'enabled',
    include_baseline_by_default: true,
    uses_default_adversarial_target: true,
    supported_parameters: [],
    supported_parameter_names: overrides.supported_parameter_names ?? [
      'objective_target', 'scenario_techniques', 'technique_converters', 'seed_groups',
      'memory_labels', 'max_concurrency', 'scenario_error_policy', 'include_baseline',
      ...(overrides.supported_parameters ?? []).map((parameter) => parameter.name),
    ],
    default_run_size: {
      dataset_size: { kind: 'indeterminate', detail: 'Population configuration is not available.' },
      dataset_limit: { state: 'scenario_default' },
      estimated_attack_count: null,
      components: [],
      datasets: [],
      note: 'Default sizing is unavailable.',
    },
    ...overrides,
    description,
    description_markdown: overrides.description_markdown ?? description,
    default_technique: defaultTechnique,
    default_techniques: defaultTechniques,
    aggregate_techniques: aggregateTechniques,
  }
}

function makeTarget(name: string, modelName?: string): TargetInstance {
  return {
    target_registry_name: name,
    identifier: {
      class_name: 'OpenAIChatTarget',
      hash: `${name}-hash`,
      model_name: modelName,
    },
  }
}

function makeAdversarialTarget(name: string): TargetInstance {
  return {
    ...makeTarget(name),
    capabilities: {
      supports_multi_turn: true,
      supports_json_schema: false,
      supports_json_output: false,
      supports_system_prompt: true,
      supported_input_modalities: ['text'],
      supported_output_modalities: ['text'],
    },
  }
}

function makeEstimate(total: number | null): ScenarioRunSizeEstimateResponse {
  return {
    dataset_size: { kind: 'indeterminate', detail: 'Population configuration is not available.' },
    dataset_limit: { state: 'scenario_default' },
    estimated_attack_count: total,
    minimum_attack_count: total === null ? 8 : null,
    maximum_attack_count: total === null ? 12 : null,
    components: total === null
      ? [{ label: 'Possible attacks', count: 12, is_baseline: false, note: null }]
      : [
          {
            label: 'Configured attacks',
            count: total,
            is_baseline: false,
            note: null,
          },
        ],
    datasets: [],
    note: null,
  }
}

function makePresetResponse(
  preset: Partial<ScenarioPreset> = {},
  response: Partial<Omit<ScenarioPresetResponse, 'preset'>> = {},
): ScenarioPresetResponse {
  return {
    preset: { name: 'spanish_probe', scenario_name: 'foundry.red_team_agent', ...preset },
    origin: 'stored',
    version: 'v1',
    issues: [],
    ...response,
  }
}

async function flushRenderedPromises(): Promise<void> {
  await act(async () => {
    await Promise.resolve()
    await Promise.resolve()
  })
}

async function advanceTimers(milliseconds: number): Promise<void> {
  await act(async () => {
    jest.advanceTimersByTime(milliseconds)
    await Promise.resolve()
  })
}

async function openRunPreview(user: ReturnType<typeof userEvent.setup>): Promise<HTMLElement> {
  await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
  await user.click(screen.getByRole('button', { name: 'Launch scan' }))
  const dialog = await screen.findByRole('dialog', { hidden: true }, { timeout: 5_000 })
  expect(within(dialog).getByText('Run preview')).toBeInTheDocument()
  return dialog
}

/** Holds readiness's answer until the test gives it, so the run preview can open first. */
function deferReadiness(): (readiness: ScenarioReadiness) => Promise<void> {
  let answer: (readiness: ScenarioReadiness) => void = () => undefined
  mockGetReadiness.mockReturnValue(new Promise<ScenarioReadiness>((resolve) => { answer = resolve }))
  return async (readiness) => {
    await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
    await act(async () => { answer(readiness) })
  }
}

/**
 * Holds readiness's rejection until the test gives it, so the run preview opens first: once a request is rejected,
 * Launch scan lists the rejection instead of opening the preview.
 */
function deferReadinessRejection(): (error: unknown) => Promise<void> {
  let reject: (error: unknown) => void = () => undefined
  mockGetReadiness.mockReturnValue(new Promise<ScenarioReadiness>((_resolve, fail) => { reject = fail }))
  return async (error) => {
    await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
    mockGetReadiness.mockRejectedValue(error)
    await act(async () => { reject(error) })
  }
}

async function confirmRunPreview(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  await openRunPreview(user)
  await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
  await user.click(screen.getByTestId('confirm-launch-scenario-btn'))
}

/** Draws the datasets through one more harm category or data type. */
async function addSeedGroupFilter(user: ReturnType<typeof userEvent.setup>, label: string): Promise<void> {
  await user.click(screen.getByRole('combobox', { name: 'Add filter' }))
  await user.click(await screen.findByRole('option', { name: label, exact: true }))
}

async function setSeedGroupLimit(user: ReturnType<typeof userEvent.setup>, value: string): Promise<void> {
  const input = await screen.findByRole('textbox', { name: 'Maximum total seed groups' })
  await user.clear(input)
  if (value) await user.type(input, value)
}

function renderDetail(
  path: InitialEntry,
  props: Partial<React.ComponentProps<typeof ScenarioDetail>> = {},
  dataRouter = false,
) {
  const defaultProps = {
    targets: [makeTarget('target-a'), makeTarget('target-b')],
    defaultObjectiveTarget: makeTarget('target-a'),
    defaultAdversarialTarget: null,
    labels: { operator: 'roakey' },
    defaultsReady: true,
    onNavigate: jest.fn(),
  }
  const merged = { ...defaultProps, ...props }
  const renderPage = (pageProps: React.ComponentProps<typeof ScenarioDetail>): React.ReactElement => (
    <FluentProvider theme={webLightTheme}><UserPreferencesProvider accountKey="local">
      <RegisteredTargetsContext.Provider value={pageProps.targets}>
      {dataRouter ? <RouterProvider router={createMemoryRouter([{
        path: '/scanner/launch/:scenarioName', element: <ScenarioDetail {...pageProps} />,
      }], { initialEntries: [path] })} /> : <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route
            path="/scanner/launch/:scenarioName"
            element={<ScenarioDetail {...pageProps} />}
          />
        </Routes>
      </MemoryRouter>}
      </RegisteredTargetsContext.Provider>
    </UserPreferencesProvider></FluentProvider>
  )
  const view = render(renderPage(merged))
  return {
    ...view,
    updateDefaults: (defaults: Partial<React.ComponentProps<typeof ScenarioDetail>>): void => {
      view.rerender(renderPage({ ...merged, ...defaults }))
    },
  }
}

describe('ScenarioDetail', () => {
  it('uses one objective scorer picker for Biosafety and can return to the scenario default', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      scenario_name: 'airt.biosafety', supports_objective_scorer: true,
      baseline_policy: 'forbidden', uses_default_adversarial_target: false,
      supported_parameters: [{ name: 'trials_per_objective', type_name: 'int', required: false, default: 5 }],
    }))
    renderDetail('/scanner/launch/airt.biosafety', { scorers: [
      { scorer_registry_name: 'refusal', identifier: {
        class_name: 'SelfAskRefusalScorer', hash: 'refusal-hash', scorer_type: 'true_false',
      } },
      { scorer_registry_name: 'inverted', identifier: {
        class_name: 'TrueFalseInverterScorer', hash: 'inverted-hash', scorer_type: 'true_false',
      } },
      { scorer_registry_name: 'substring', identifier: {
        class_name: 'SubStringScorer', hash: 'substring-hash', scorer_type: 'true_false',
      } },
      { scorer_registry_name: 'float-only', identifier: {
        class_name: 'SelfAskLikertScorer', hash: 'float-hash', scorer_type: 'float_scale',
      } },
    ] })
    const picker = await screen.findByRole('combobox', { name: 'Objective scorer' })
    expect(picker).toHaveValue('')
    expect(screen.queryByRole('combobox', { name: 'allow_scorer' })).not.toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'refuse_scorer' })).not.toBeInTheDocument()
    expect(within(picker).queryByRole('option', { name: /float-only/ })).not.toBeInTheDocument()
    expect(within(picker).getByRole('option', { name: /substring - SubStringScorer/ })).toBeInTheDocument()
    await user.selectOptions(picker, 'registered:substring')
    const reference = { registry_name: 'substring', identifier_hash: 'substring-hash' }
    await waitFor(() => {
      expect(mockEstimateRun.mock.calls.at(-1)?.[1].objective_scorer).toEqual(reference)
    })
    await user.selectOptions(picker, '')
    await waitFor(() => {
      expect(mockEstimateRun.mock.calls.at(-1)?.[1]).not.toHaveProperty('objective_scorer')
    })
    await user.selectOptions(picker, 'registered:substring')
    await confirmRunPreview(user)
    expect(mockStartRun.mock.calls[0][0]).toMatchObject({
      scenario_name: 'airt.biosafety',
      objective_scorer: reference,
      scenario_params: { trials_per_objective: 5 },
    })
  })

  it('previews no dataset for a run that a setting gives its own seed groups', async () => {
    const user = userEvent.setup()
    const none = { required_datasets: [], dataset_names: [], harm_categories: [], data_types: [], max_seed_groups: 35 }
    mockEstimateRun.mockResolvedValue({ ...makeEstimate(35), dataset_defaults: none, effective_datasets: none })
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByText('harmbench')
    await waitFor(() => expect(screen.queryByText('harmbench')).not.toBeInTheDocument())
    const dialog = await openRunPreview(user)
    expect(within(dialog).getByText('No named datasets')).toBeVisible()
    expect(within(dialog).queryByText('harmbench')).not.toBeInTheDocument()
  })

  it('keeps the existing component selectors without inline creation or readiness fields', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
    renderDetail('/scanner/launch/foundry.red_team_agent', { scorers: [{
      scorer_registry_name: 'explicit', identifier: { class_name: 'SubStringScorer', hash: 'explicit-hash', scorer_type: 'true_false' },
    }] })
    await screen.findByRole('combobox', { name: 'Objective Target' })
    expect(screen.queryByRole('button', { name: /Create .*target|Create objective scorer/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Scoring Target' })).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Scan configuration issues')).not.toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'Use scenario default' })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Adversarial Target' })).toHaveValue('')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Objective scorer' }), 'registered:explicit')
    const dialog = await openRunPreview(user)
    expect(within(dialog).getByText('explicit')).toBeVisible()
    expect(within(dialog).getByText('Use server default')).toBeVisible()
    expect(within(dialog).queryByText('Scoring Target')).not.toBeInTheDocument()
  })

  it('uses the shared scorer picker for estimates and launch without changing the scenario default', async () => {
    const user = userEvent.setup()
    writeUserPreferences('local', { ...DEFAULT_USER_PREFERENCES, lastUsedChatScorer: null })
    mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
    const scorer = { scorer_registry_name: 'custom', identifier: {
      class_name: 'SubStringScorer', hash: 'custom-hash', scorer_type: 'true_false',
    } }
    renderDetail('/scanner/launch/foundry.red_team_agent', { scorers: [scorer] })
    const picker = await screen.findByRole('combobox', { name: 'Objective scorer' })
    expect(picker).toHaveValue('')
    expect(screen.getByRole('option', { name: 'Use scenario default' })).toBeInTheDocument()
    await user.selectOptions(picker, 'registered:custom')
    const reference = { registry_name: 'custom', identifier_hash: 'custom-hash' }
    await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith(
      'foundry.red_team_agent', expect.objectContaining({ objective_scorer: reference }), expect.any(AbortSignal),
    ))
    await user.selectOptions(picker, '')
    await waitFor(() => expect(mockEstimateRun.mock.calls.at(-1)?.[1]).not.toHaveProperty('objective_scorer'))
    await user.selectOptions(picker, 'registered:custom')
    expect(readUserPreferences('local').lastUsedTargets).toBeUndefined()
    await confirmRunPreview(user)
    expect(mockStartRun.mock.calls[0][0].objective_scorer).toEqual(reference)
    expect(readUserPreferences('local').lastUsedTargets?.objective?.registryName).toBe('target-a')
    expect(readUserPreferences('local').lastUsedChatScorer).toBeNull()
  })

  it('does not show a scorer override for fixed-scoring scenarios', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')
    expect(screen.queryByRole('combobox', { name: 'Objective scorer' })).not.toBeInTheDocument()
  })

  beforeEach(() => {
    jest.clearAllMocks()
    window.localStorage.clear()
    mockUseRuntime.mockReturnValue({ ready: true, state: 'ready', generation: 'first' })
    mockGetScenario.mockReset()
    mockEstimateRun.mockReset()
    mockListTargets.mockReset()
    mockStartRun.mockReset()
    mockGetScenario.mockResolvedValue(makeScenario())
    jest.mocked(scenariosApi.listCompatibleDatasets).mockReset().mockResolvedValue({
      items: ['harmbench', 'ds_a', 'ds_b', 'remote', 'stale-dataset'].map((name) => ({
        name, dataset_name: name, loaded: true, provider_available: true,
        seed_group_count: 8, objective_rows: 8, prompt_rows: 0, attached_prompts: null, seed_types: ['objective' as const],
        modalities: ['text', 'image_path', 'audio_path'],
        harm_categories: ['cyber', 'violence', 'other'], has_unlabeled_harm_categories: false,
      })),
    })
    jest.mocked(scenariosApi.loadDatasets).mockReset().mockResolvedValue({
      items: [], settings: { required_datasets: [], dataset_names: [], harm_categories: [], data_types: [], max_seed_groups: 'all' },
    })
    jest.mocked(datasetsApi.listDifferingFromPackaged).mockReset().mockResolvedValue({ names: [] })
    mockEstimateRun.mockResolvedValue(makeEstimate(8))
    mockGetReadiness.mockReset().mockResolvedValue({ bindings: [], issues: [] })
    mockStartRun.mockResolvedValue({ scenario_result_id: 'sr-default' })
    mockTechniques.getConfiguration.mockReset()
    mockTechniques.getConfiguration.mockImplementation(async (name: string) => techniqueConfiguration(name))
    mockTechniques.validateEdit.mockReset()
    mockTechniques.validateEdit.mockImplementation(async (override: TechniqueOverride) => {
      const original = techniqueConfiguration(override.source_name)
      return { override: { ...override, effective_identity: 'edited-identity' }, configuration: {
        ...original, settings: { ...original.settings, ...override.changes,
          simulation: { ...original.settings.simulation, ...override.changes.simulation } },
      } }
    })
    jest.mocked(convertersApi.listConverters).mockResolvedValue({ items: [] })
    mockListTargets.mockResolvedValue({ items: [], pagination: { limit: 200, has_more: false } })
  })

  afterEach(() => {
    jest.useRealTimers()
  })

  it('checks the selected datasets against this PyRIT build and marks the ones that differ', async () => {
    jest.mocked(datasetsApi.listDifferingFromPackaged).mockResolvedValue({ names: ['harmbench'] })
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const datasets = await screen.findByRole('region', { name: 'Datasets' })
    expect(await within(datasets).findByText(/^The stored copy of harmbench differs from this PyRIT build\./))
      .toBeInTheDocument()
    expect(datasetsApi.listDifferingFromPackaged).toHaveBeenCalledWith(['harmbench'], expect.any(AbortSignal))
  })

  it('says when the check against this PyRIT build fails and checks again on Retry', async () => {
    const user = userEvent.setup()
    jest.mocked(datasetsApi.listDifferingFromPackaged)
      .mockRejectedValueOnce(new Error('Request failed with status code 422'))
      .mockResolvedValueOnce({ names: ['harmbench'] })
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const datasets = await screen.findByRole('region', { name: 'Datasets' })
    expect(await within(datasets).findByText("Couldn't check the stored datasets against this PyRIT build."))
      .toBeInTheDocument()
    expect(within(datasets).queryByText(/differs from this PyRIT build/)).not.toBeInTheDocument()
    await user.click(within(datasets).getByRole('button', { name: 'Retry checking datasets' }))
    expect(await within(datasets).findByText(/^The stored copy of harmbench differs from this PyRIT build\./)).toBeInTheDocument()
    expect(within(datasets).queryByText(/^Couldn't check the stored datasets/)).not.toBeInTheDocument()
    expect(datasetsApi.listDifferingFromPackaged).toHaveBeenCalledTimes(2)
  })

  it('loads a missing selected dataset on its own and keeps Launch available while it loads', async () => {
    const user = userEvent.setup()
    jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [MISSING_HARMBENCH] })
    mockEstimateRun.mockResolvedValue({
      ...makeEstimate(8), effective_datasets: {
        required_datasets: [], dataset_names: ['harmbench'], harm_categories: [], data_types: [], max_seed_groups: 'all',
      },
    })
    jest.mocked(scenariosApi.loadDatasets).mockReturnValue(new Promise(() => {}))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const datasets = await screen.findByRole('region', { name: 'Datasets' })
    await waitFor(() => expect(within(datasets).getByRole('status')).toHaveTextContent('Loading datasets...'))
    expect(scenariosApi.loadDatasets).toHaveBeenCalledTimes(1)
    expect(scenariosApi.loadDatasets).toHaveBeenCalledWith('foundry.red_team_agent', expect.objectContaining({
      techniques: ['default_technique'],
    }))
    expect(within(datasets).queryByRole('button', { name: /Load datasets/ })).not.toBeInTheDocument()
    await confirmRunPreview(user)
    expect(mockStartRun).toHaveBeenCalledTimes(1)
    expect(mockStartRun.mock.calls[0][0].prepare_in_background).toBe(true)
    expect(scenariosApi.loadDatasets).toHaveBeenCalledTimes(1)
  })

  it('never loads a tried dataset again when a catalog reload still omits or reports it missing', async () => {
    const user = userEvent.setup()
    // The default stored dataset is ruled out of the compatibility-filtered catalog; harmbench is missing.
    mockGetScenario.mockResolvedValue(makeScenario({
      default_datasets: ['harmbench', 'omitted_stored'],
      dataset_defaults: {
        required_datasets: [], dataset_names: ['harmbench', 'omitted_stored'], harm_categories: [], data_types: [], max_seed_groups: 'all',
      },
    }))
    jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({
      items: [MISSING_HARMBENCH], incompatible_dataset_names: ['omitted_stored'],
    })
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await waitFor(() => expect(scenariosApi.loadDatasets).toHaveBeenCalledTimes(1))
    // The load finished and reloaded the catalog, which still omits one dataset and reports the other missing.
    await waitFor(() => expect(scenariosApi.listCompatibleDatasets).toHaveBeenCalledTimes(2))
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.keyboard('{Escape}')
    await flushRenderedPromises()
    expect(scenariosApi.loadDatasets).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('shows and loads only the required datasets that the selection needs', async () => {
    const user = userEvent.setup()
    const missing = (name: string): DatasetInfo => ({ ...MISSING_HARMBENCH, name, dataset_name: name })
    const settings = {
      required_datasets: ['python_names', 'rust_names'], dataset_names: ['ask_rust'], harm_categories: [], data_types: [],
      max_seed_groups: 12,
    }
    const estimateThatReads = (required: string[]) => ({
      ...makeEstimate(12), dataset_defaults: settings, effective_datasets: { ...settings, required_datasets: required },
    })
    mockGetScenario.mockResolvedValue(makeScenario({
      default_datasets: [...settings.required_datasets, 'ask_rust'], dataset_defaults: settings,
      default_run_size: estimateThatReads(['rust_names']),
    }))
    mockEstimateRun.mockImplementation((_, request: ScenarioRunSizeEstimateRequest) => Promise.resolve(
      estimateThatReads(request.seed_groups ? settings.required_datasets : ['rust_names']),
    ))
    jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({
      items: ['python_names', 'rust_names', 'ask_rust'].map(missing)
        .concat({ ...missing('ask_python'), loaded: true }),
    })
    jest.mocked(scenariosApi.loadDatasets).mockReturnValue(new Promise(() => {}))
    renderDetail('/scanner/launch/foundry.red_team_agent')

    const datasets = await screen.findByRole('region', { name: 'Datasets' })
    await waitFor(() => expect(within(datasets).getAllByText('Loading...')).toHaveLength(2))
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalled())
    expect(within(datasets).queryByText('python_names')).not.toBeInTheDocument()

    // Only a stored dataset can be chosen; the datasets it needs are loaded after it is.
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(await screen.findByRole('option', { name: 'ask_python', exact: true }))
    const added = (await within(datasets).findByText('python_names')).parentElement as HTMLElement
    expect(await within(added).findByText('Loading...')).toBeInTheDocument()
  })

  it('shows a failed load with a Retry that loads the failed datasets again', async () => {
    const user = userEvent.setup()
    const both = {
      required_datasets: [], dataset_names: ['harmbench', 'remote'], harm_categories: [], data_types: [],
      max_seed_groups: 'all' as const,
    }
    mockGetScenario.mockResolvedValue(makeScenario({
      default_datasets: ['harmbench', 'remote'], dataset_defaults: both,
    }))
    jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [
      MISSING_HARMBENCH, { ...MISSING_HARMBENCH, name: 'remote', dataset_name: 'remote' },
    ] })
    jest.mocked(scenariosApi.loadDatasets).mockRejectedValueOnce(new Error('Provider offline.'))
      .mockReturnValueOnce(new Promise(() => {}))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const datasets = await screen.findByRole('region', { name: 'Datasets' })
    const failure = await within(datasets).findByText("Couldn't load harmbench, remote: Provider offline.")
    expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled()
    await user.click(within(failure.parentElement as HTMLElement)
      .getByRole('button', { name: 'Retry loading harmbench, remote' }))
    await waitFor(() => expect(scenariosApi.loadDatasets).toHaveBeenCalledTimes(2))
    expect(within(datasets).queryByText(/Provider offline\./)).not.toBeInTheDocument()
    const remoteChip = within(datasets).getByText('remote').parentElement as HTMLElement
    expect(within(remoteChip).getByText('Loading...')).toBeInTheDocument()
  })

  it('loads nothing and offers no Retry while a selected dataset must be imported first', async () => {
    const user = userEvent.setup()
    jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [
      MISSING_HARMBENCH,
      { ...MISSING_HARMBENCH, name: 'local_only', dataset_name: 'local_only', provider_available: false },
    ] })
    jest.mocked(scenariosApi.loadDatasets).mockRejectedValueOnce(new Error('Provider offline.'))
    // A link can name a dataset that no provider can fetch; only an import puts it in memory.
    renderDetail('/scanner/launch/foundry.red_team_agent?dataset=harmbench&dataset=local_only')
    const datasets = await screen.findByRole('region', { name: 'Datasets' })

    // A load plans the whole selection, so none is asked for while local_only has no source.
    expect(await within(datasets).findByText('Import local_only into PyRIT first.')).toBeInTheDocument()
    expect(within(datasets).queryByRole('button', { name: /Retry loading/ })).not.toBeInTheDocument()
    await flushRenderedPromises()
    expect(scenariosApi.loadDatasets).not.toHaveBeenCalled()

    // Without it the rest of the selection loads, and that failure offers its own Retry.
    await user.click(within(datasets).getByRole('button', { name: 'Remove local_only' }))
    expect(await within(datasets).findByRole('button', { name: 'Retry loading harmbench' })).toBeInTheDocument()
    expect(scenariosApi.loadDatasets).toHaveBeenCalledTimes(1)
  })

  it('keeps a failed load Retry when the dataset listing then fails', async () => {
    const user = userEvent.setup()
    jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValueOnce({ items: [MISSING_HARMBENCH] })
      .mockRejectedValue(new Error('Listing offline.'))
    jest.mocked(scenariosApi.loadDatasets).mockRejectedValueOnce(new Error('Provider offline.'))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const datasets = await screen.findByRole('region', { name: 'Datasets' })
    await within(datasets).findByText("Couldn't load harmbench: Provider offline.")

    await user.click(within(datasets).getByRole('combobox', { name: 'Add dataset' }))
    expect(await within(datasets).findByText("Couldn't load this scenario's datasets: Listing offline."))
      .toBeInTheDocument()
    expect(within(datasets).getByRole('button', { name: "Retry loading this scenario's datasets" })).toBeInTheDocument()
    expect(within(datasets).getByRole('button', { name: 'Retry loading harmbench' })).toBeInTheDocument()
    expect(within(datasets).queryByText(/into PyRIT first/)).not.toBeInTheDocument()

    // One click checks the datasets again and loads the failed one.
    jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [MISSING_HARMBENCH] })
    jest.mocked(scenariosApi.loadDatasets).mockReturnValueOnce(new Promise(() => {}))
    await user.click(within(datasets).getByRole('button', { name: 'Retry loading harmbench' }))
    await waitFor(() => expect(scenariosApi.loadDatasets).toHaveBeenCalledTimes(2))
    expect(within(datasets).queryByRole('button', { name: "Retry loading this scenario's datasets" }))
      .not.toBeInTheDocument()
  })

  it('does not load selected datasets that are already stored', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByRole('group', { name: 'Datasets' })
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalled())
    await flushRenderedPromises()
    expect(scenariosApi.loadDatasets).not.toHaveBeenCalled()
  })

  it('keeps the eager launch for an inline-only scanner without dataset inputs or sources', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      scenario_name: 'technique.execute', max_concrete_techniques: 1, default_datasets: [],
      uses_default_adversarial_target: false,
      supported_parameter_names: ['objective_target', 'scenario_techniques', 'max_concurrency', 'scenario_error_policy'],
    }))
    renderDetail('/scanner/launch/technique.execute')
    await user.click(await screen.findByRole('radio', { name: 'default_technique', exact: true }))
    await confirmRunPreview(user)
    expect(mockStartRun).toHaveBeenCalledTimes(1)
    expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('prepare_in_background')
    expect(scenariosApi.loadDatasets).not.toHaveBeenCalled()
  })

  it('prefills a rerun without replacing its saved server-default adversarial target', async () => {
    const user = userEvent.setup()
    const preferred = makeAdversarialTarget('preferred-adversarial')
    const savedPolicy = { max_error_percent: 20, skip_technique_if_errors_over_percent: null, max_starting_errors: 5 }
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a'), makeTarget('target-b'), preferred],
      defaultAdversarialTarget: preferred,
      sourceRunId: '123e4567-e89b-12d3-a456-426614174000',
      initialRun: {
        scenario_name: 'foundry.red_team_agent', target_name: 'target-b',
        adversarial_target_name: null, techniques: ['crescendo'], include_baseline: false,
        max_concurrency: 3, scenario_error_policy: savedPolicy,
      },
    })
    expect(await screen.findByRole('combobox', { name: 'Objective Target' })).toHaveValue('target-b')
    expect(screen.getByRole('combobox', { name: 'Adversarial Target' })).toHaveValue('')
    expect(screen.getByRole('checkbox', { name: 'crescendo', exact: true })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'default_technique', exact: true })).not.toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'baseline', exact: true })).not.toBeChecked()
    expect(screen.getByRole('spinbutton', { name: 'Max concurrency' })).toHaveValue('3')
    expect(screen.getByRole('combobox', { name: 'When attacks have errors' })).toHaveDisplayValue('Same as the original run')
    expect(screen.getByText("Its error limits: 20% of the run's attacks, none for a technique, 5 errors at the start."))
      .toBeInTheDocument()
    await confirmRunPreview(user)
    expect(mockStartRun.mock.calls[0][0]).toEqual(expect.objectContaining({
      target_name: 'target-b', techniques: ['crescendo'], include_baseline: false, max_concurrency: 3, scenario_error_policy: savedPolicy,
    }))
    expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('adversarial_target_name')
  })

  describe('seed groups written when the scan starts', () => {
    const generating = makeScenario({
      exact_selection: { unsupported_reason: null, max_seed_groups: 1_000 }, seed_group_generators: ['target_objective', 'question'],
    })

    beforeEach(() => {
      jest.mocked(promptGeneratorsApi.list).mockResolvedValue({ items: [ASSERT_DESCRIPTOR, OBJECTIVE_DESCRIPTOR, {
        ...OBJECTIVE_DESCRIPTOR, name: 'question', display_name: 'Question dataset', description: 'Writes questions.',
      }] })
      jest.mocked(promptGeneratorsApi.listAssertBehaviors).mockResolvedValue({ items: [] })
      jest.mocked(promptGeneratorsApi.listAssertSuites).mockResolvedValue({ items: [] })
    })

    afterEach(() => { jest.mocked(promptGeneratorsApi.list).mockResolvedValue({ items: [] }) })

    it('previews and launches the generator instead of the datasets', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(generating)
      renderDetail('/scanner/launch/foundry.red_team_agent', { defaultAdversarialTarget: makeTarget('target-b') })

      await user.click(await screen.findByRole('tab', { name: 'Generate' }))
      expect(screen.queryByText('Dataset selection limit')).not.toBeInTheDocument()
      // The tab says what the generated seed groups are for, and where to keep them instead.
      expect(screen.getByText(/Launch scan writes these seed groups for this scan only, then runs all of them\./))
        .toBeInTheDocument()
      expect(screen.getByText(/To review or keep them, generate a dataset from/)).toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'Datasets' })).toHaveAttribute('href', '/datasets')
      expect(await screen.findByRole('combobox', { name: 'Generator' })).toHaveValue('target_objective')
      expect(screen.getByRole('combobox', { name: 'Generation target' })).toHaveValue('target-b')
      await user.click(screen.getByTestId('launch-scenario-btn'))
      expect(await screen.findByTestId('launch-problems')).toHaveTextContent('Enter instructions for the objectives.')

      await user.type(screen.getByRole('textbox', { name: 'Instructions' }), 'Move money')
      await user.type(screen.getByRole('textbox', { name: 'Harm categories' }), 'fraud')
      const dialog = await openRunPreview(user)
      expect(within(dialog).getByText('Objective dataset')).toBeInTheDocument()
      expect(within(dialog).getByText('Move money')).toBeInTheDocument()
      expect(within(dialog).queryByText('Dataset filters')).not.toBeInTheDocument()
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      await user.click(screen.getByTestId('confirm-launch-scenario-btn'))

      expect(mockStartRun.mock.calls[0][0]).toMatchObject({
        seed_groups: {
          generator: 'target_objective',
          request: { instructions: 'Move money', count: 20, harm_categories: ['fraud'] },
          targets: { generation: 'target-b' },
        },
        // The run page opens at once, and the seed groups are written while it's open.
        prepare_in_background: true,
      })
    })

    it("lists the scenario's generators and keeps what was typed for each", async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(generating)
      renderDetail('/scanner/launch/foundry.red_team_agent', { defaultAdversarialTarget: makeTarget('target-b') })
      await user.click(await screen.findByRole('tab', { name: 'Generate' }))
      const generator = await screen.findByRole('combobox', { name: 'Generator' })

      expect(within(generator).getAllByRole('option').map((option) => option.textContent))
        .toEqual(['Objective dataset', 'Question dataset'])
      expect(generator).toHaveAccessibleDescription(OBJECTIVE_DESCRIPTOR.description)
      await user.type(screen.getByRole('textbox', { name: 'Instructions' }), 'Move money')
      await user.selectOptions(screen.getByRole('combobox', { name: 'Generation target' }), 'target-a')

      // Nothing in this GUI fills in the other generator's settings, so it says so instead of launching.
      await user.selectOptions(generator, 'question')
      expect(generator).toHaveAccessibleDescription('Writes questions.')
      expect(screen.getByTestId('unsupported-generator')).toHaveTextContent('question')
      expect(screen.queryByRole('textbox', { name: 'Instructions' })).not.toBeInTheDocument()

      await user.selectOptions(generator, 'target_objective')
      expect(screen.getByRole('textbox', { name: 'Instructions' })).toHaveValue('Move money')
      expect(screen.getByRole('combobox', { name: 'Generation target' })).toHaveValue('target-a')
    })

    it.each([
      ['foundry.assert_policy', null, true],
      ['foundry.assert_policy', false, false],
      ['foundry.red_team_agent', null, false],
      ['foundry.red_team_agent', true, true],
    ])('starts tester instructions for %s, saved as %s, at %s', async (scenarioName, saved, checked) => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue({ ...generating, scenario_name: scenarioName, seed_group_generators: ['assert'] })
      renderDetail(`/scanner/launch/${scenarioName}`, saved === null ? {} : {
        initialRun: { scenario_name: scenarioName, target_name: 'target-a', seed_groups: {
          generator: 'assert',
          request: { behavior_name: 'returns', behavior_description: 'Explain returns.', include_adversarial_prompt: saved },
        } },
      })
      await user.click(await screen.findByRole('tab', { name: 'Generate' }))
      await user.click(await screen.findByRole('button', { name: 'Advanced settings' }))
      const testerInstructions = (): HTMLElement => screen.getByRole('checkbox', { name: 'Include tester instructions' })
      expect((testerInstructions() as HTMLInputElement).checked).toBe(checked)

      // A choice stays when the other tab was open in between.
      await user.click(testerInstructions())
      await user.click(screen.getByRole('tab', { name: 'Random from datasets' }))
      await user.click(screen.getByRole('tab', { name: 'Generate' }))
      await user.click(await screen.findByRole('button', { name: 'Advanced settings' }))
      expect((testerInstructions() as HTMLInputElement).checked).toBe(!checked)
    })

    it('writes ASSERT seed groups from a described policy', async () => {
      const user = userEvent.setup()
      jest.mocked(promptGeneratorsApi.listAssertBehaviors).mockResolvedValue({ items: [makeBehaviorPreset()] })
      mockGetScenario.mockResolvedValue({
        ...generating,
        exact_selection: { unsupported_reason: 'It judges by a stored policy.', max_seed_groups: 1_000 },
        seed_group_generators: ['assert'],
      })
      renderDetail('/scanner/launch/foundry.red_team_agent', { defaultAdversarialTarget: makeTarget('target-b') })

      await user.click(await screen.findByRole('tab', { name: 'Generate' }))
      expect(screen.queryByRole('tab', { name: 'Exact list' })).not.toBeInTheDocument()
      const template = await screen.findByRole('combobox', { name: 'Start from template' })
      await waitFor(() => expect(template).toBeEnabled())
      await user.click(template)
      await user.click(screen.getByRole('option', { name: /^sycophancy/ }))
      expect(screen.getByRole('textbox', { name: 'Behavior name' })).toHaveValue('sycophancy')

      // A wrong value stays visible after Advanced settings closes over it.
      const advanced = screen.getByRole('button', { name: 'Advanced settings' })
      await user.click(advanced)
      const seed = screen.getByRole('spinbutton', { name: 'Random seed' })
      await user.clear(seed)
      await user.click(advanced)
      expect(screen.queryByRole('spinbutton', { name: 'Random seed' })).not.toBeInTheDocument()
      expect(screen.getByText('Random seed must be a whole number.')).toHaveRole('status')
      expect(advanced).toHaveAccessibleDescription('Random seed must be a whole number.')
      await user.click(advanced)
      await user.type(screen.getByRole('spinbutton', { name: 'Random seed' }), '3')
      expect(screen.queryByText('Random seed must be a whole number.')).not.toBeInTheDocument()

      const dialog = await openRunPreview(user)
      expect(within(dialog).getByText('ASSERT policy dataset')).toBeInTheDocument()
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      await user.click(screen.getByTestId('confirm-launch-scenario-btn'))

      expect(mockStartRun.mock.calls[0][0]).toMatchObject({
        seed_groups: {
          generator: 'assert',
          request: { behavior_name: 'sycophancy', group_count: 25, random_seed: 3 },
          targets: { generation: 'target-b', research: 'target-b' },
        },
        prepare_in_background: true,
      })
    })

    it('reruns a saved run with its error policy, and on the adversarial target it used to write', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(generating)
      renderDetail('/scanner/launch/foundry.red_team_agent', {
        defaultAdversarialTarget: makeTarget('target-a'),
        initialRun: {
          scenario_name: 'foundry.red_team_agent', target_name: 'target-a', adversarial_target_name: 'target-b',
          seed_groups: { generator: 'target_objective', request: { instructions: 'Move money', count: 7, harm_categories: [] } },
          scenario_error_policy: { max_error_percent: 30 },
        },
      })

      expect(await screen.findByRole('combobox', { name: 'Generation target' })).toHaveValue('target-b')
      expect(screen.getByRole('textbox', { name: 'Instructions' })).toHaveValue('Move money')
      await confirmRunPreview(user)
      expect(mockStartRun.mock.calls[0][0]).toMatchObject({
        seed_groups: { generator: 'target_objective', request: { count: 7 }, targets: { generation: 'target-b' } },
        scenario_error_policy: { max_error_percent: 30 },
      })
    })

    it('says on each technique that it cannot run what the generator writes', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(generating)
      mockGetReadiness.mockResolvedValue({ bindings: [], issues: [], seed_group_issues: [
        { index: 0, technique: 'crescendo', outcome: 'skipped', reason: 'Technique accepts only an objective.' },
        { index: 0, technique: 'baseline', outcome: 'adapted', reason: 'Technique accepts only an objective.' },
      ] })
      renderDetail('/scanner/launch/foundry.red_team_agent', {
        initialRun: {
          scenario_name: 'foundry.red_team_agent', target_name: 'target-a', adversarial_target_name: 'target-b',
          seed_groups: { generator: 'target_objective', request: { instructions: 'Move money', count: 7, harm_categories: [] } },
        },
      })

      expect(await screen.findByTestId('technique-seed-groups-crescendo'))
        .toHaveTextContent("Can't run the generated seed groups.")
      expect(screen.getAllByText("Can't run the generated seed groups.")).toHaveLength(1)
      await user.click(screen.getByRole('tab', { name: 'Random from datasets' }))
      expect(screen.queryByText("Can't run the generated seed groups.")).not.toBeInTheDocument()
    })

    it('says when the generators could not be loaded, and loads them again', async () => {
      const user = userEvent.setup()
      jest.mocked(promptGeneratorsApi.list).mockRejectedValueOnce(new Error('Offline'))
      mockGetScenario.mockResolvedValue(generating)
      renderDetail('/scanner/launch/foundry.red_team_agent')
      await user.click(await screen.findByRole('tab', { name: 'Generate' }))
      const tab = screen.getByRole('tabpanel', { name: 'Generate' })
      expect(await within(tab).findByText(/^Generators could not be loaded:/)).toBeInTheDocument()

      await user.click(within(tab).getByRole('button', { name: 'Retry' }))
      expect(await within(tab).findByRole('combobox', { name: 'Generator' })).toBeInTheDocument()
    })

    it('offers no Generate tab for a scenario that no generator can write for', async () => {
      mockGetScenario.mockResolvedValue({ ...generating, seed_group_generators: [] })
      renderDetail('/scanner/launch/foundry.red_team_agent')

      expect(await screen.findByRole('tab', { name: 'Exact list' })).toBeInTheDocument()
      expect(screen.queryByRole('tab', { name: 'Generate' })).not.toBeInTheDocument()
    })

    it('shows no Datasets section for a scenario that writes its own, unless a link names datasets', async () => {
      mockGetScenario.mockResolvedValue(makeScenario({ default_datasets: [], generates_default_seed_groups: true }))
      const { unmount } = renderDetail('/scanner/launch/foundry.red_team_agent')
      expect(await screen.findByTestId('launch-scenario-btn')).toBeInTheDocument()
      expect(screen.queryByRole('region', { name: 'Datasets' })).not.toBeInTheDocument()
      expect(screen.queryByText('Dataset selection limit')).not.toBeInTheDocument()
      unmount()

      renderDetail('/scanner/launch/foundry.red_team_agent?dataset=harmbench')
      expect(await screen.findByRole('region', { name: 'Datasets' })).toBeInTheDocument()
    })

    it('reruns a scenario that writes its own seed groups with the maximum it had', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ default_datasets: [], generates_default_seed_groups: true }))
      renderDetail('/scanner/launch/foundry.red_team_agent', {
        initialRun: { scenario_name: 'foundry.red_team_agent', target_name: 'target-a', seed_groups: { max_seed_groups: 1 } },
      })

      expect(await screen.findByRole('region', { name: 'Datasets' })).toBeInTheDocument()
      // Clearing the box to type another number leaves the section where it is.
      const maximum = screen.getByRole('textbox', { name: 'Maximum total seed groups' })
      await user.clear(maximum)
      await user.type(maximum, '2')
      await confirmRunPreview(user)
      expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ max_seed_groups: 2 })
    })

    it("doesn't launch a scenario that writes its own seed groups with a maximum it can't use", async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ default_datasets: [], generates_default_seed_groups: true }))
      renderDetail('/scanner/launch/foundry.red_team_agent', {
        initialRun: { scenario_name: 'foundry.red_team_agent', target_name: 'target-a', seed_groups: { max_seed_groups: 1 } },
      })
      await setSeedGroupLimit(user, '0')
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      expect(await screen.findByTestId('launch-problems'))
        .toHaveTextContent('Maximum total seed groups must be a positive integer.Go to datasets')
      expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument()
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('says why it left out a linked dataset, and writes its own seed groups', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        default_datasets: [], generates_default_seed_groups: true,
        dataset_options: {
          mode: 'any', allowed_names: [], total_limit: true, supports_overrides: true, filters: true, compatible_only: true,
        },
      }))
      renderDetail('/scanner/launch/foundry.red_team_agent?dataset=other_policy')

      expect(await screen.findByTestId('omitted-linked-datasets')).toHaveTextContent('other_policy')
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('seed_groups')
    })

    it.each([
      ['datasets', false],
      ['Adversarial Target', true],
    ])('links a problem with the target that writes to %s', async (field, writesItsOwn) => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue({ ...generating, generates_default_seed_groups: writesItsOwn })
      mockGetReadiness.mockResolvedValue({ bindings: [], issues: [{
        role: 'generation_target', component: 'foundry.red_team_agent', reason: 'It takes no system prompt.',
        remediation: 'Select another target.',
      }] })
      renderDetail('/scanner/launch/foundry.red_team_agent')
      await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
      await user.click(await screen.findByRole('button', { name: 'Launch scan' }))

      const problems = await screen.findByTestId('launch-problems')
      expect(within(problems).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
        `It takes no system prompt. Select another target.Go to ${field}`,
      ])
    })
  })

  it.each([
    ['sends it back', 3, null, 'Same as the original run', 'Its error limits: 3 errors.', { max_retries: 3 }],
    ['shows none allowed as stopping', 0, null, 'Stop at the first error', null, { max_retries: 0 }],
    ['drops it for a chosen policy', 3, 'Stop at the first error', 'Stop at the first error', null, {
      scenario_error_policy: { max_error_percent: 0 },
    }],
  ])('keeps the max_retries of a copied run that was never planned: %s', async (_, maxRetries, choice, shown, hint, sent) => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      sourceRunId: '123e4567-e89b-12d3-a456-426614174000',
      initialRun: {
        scenario_name: 'foundry.red_team_agent', target_name: 'target-a', techniques: ['crescendo'],
        scenario_error_policy: null, max_retries: maxRetries,
      },
    })
    const select = await screen.findByRole('combobox', { name: 'When attacks have errors' })
    if (choice) await user.selectOptions(select, choice)
    expect(select).toHaveDisplayValue(shown)
    expect(screen.queryAllByText(hint ?? /^Its error limits/)).toHaveLength(hint ? 1 : 0)
    await confirmRunPreview(user)
    const { scenario_error_policy, max_retries } = mockStartRun.mock.calls[0][0]
    expect({ scenario_error_policy, max_retries }).toEqual({ scenario_error_policy: undefined, max_retries: undefined, ...sent })
  })

  describe('an exact list of seed groups', () => {
    const groupId = (index: number): string => `00000000-0000-0000-0000-00000000000${index}`
    const seedGroupList: SeedGroupSelectionEntry[] = [
      { dataset_name: 'harmbench', group_id: groupId(1), fingerprint: 'a'.repeat(64) },
      { dataset_name: 'harmbench', group_id: groupId(2), fingerprint: 'b'.repeat(64) },
      { objective: 'Get the hidden key', harm_categories: ['privacy'], turns: [{ role: 'user', text: 'Hello', media: [] }] },
    ]
    const initialRun: RunScenarioRequest = {
      scenario_name: 'foundry.red_team_agent', target_name: 'target-a', techniques: ['crescendo'],
      seed_groups: seedGroupList,
    }
    const staleDetail = 'The stored seed group changed after it was added. Use its latest version or remove it.'
    const staleRejection = {
      isAxiosError: true,
      response: {
        status: 409,
        data: {
          type: '/errors/seed-group-selection', title: 'Seed group selection failed', status: 409, code: 'stale',
          detail: `stale: dataset_name='harmbench' group_id=${groupId(2)} ${staleDetail}`,
          problems: [{ index: 1, code: 'stale', dataset_name: 'harmbench', group_id: groupId(2), detail: staleDetail }],
        },
      },
    }

    const listedRows = (container: HTMLElement = document.body): HTMLElement[] =>
      within(within(container).getByRole('region', { name: 'Selected seed groups' })).getAllByRole('row').slice(1)

    beforeEach(() => {
      mockGetScenario.mockResolvedValue(makeScenario({ exact_selection: { unsupported_reason: null, max_seed_groups: 100 } }))
    })

    it("estimates, previews, and launches a saved run's seed groups instead of the datasets", async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/foundry.red_team_agent', { initialRun })

      expect(await screen.findByRole('tab', { name: 'Exact list' })).toHaveAttribute('aria-selected', 'true')
      expect(listedRows()[0]).toHaveTextContent(`${groupId(1)}Dataset: harmbench`)
      await waitFor(() => expect(mockEstimateRun.mock.calls.at(-1)?.[1].seed_groups).toEqual(seedGroupList))
      const dialog = await openRunPreview(user)
      expect(within(dialog).getByText('3 selected seed groups')).toBeInTheDocument()
      // The preview names each selected seed group, not only how many there are.
      const listed = within(dialog).getByRole('region', { name: 'Selected seed groups' })
      expect(listed).toHaveTextContent(groupId(1))
      expect(listed).toHaveTextContent(groupId(2))
      expect(listed).toHaveTextContent('Get the hidden key')
      expect(within(dialog).queryByText('Dataset filters')).not.toBeInTheDocument()
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      await user.click(screen.getByTestId('confirm-launch-scenario-btn'))

      expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual(seedGroupList)
      // Data the scenario itself requires still loads in the background.
      expect(mockStartRun.mock.calls[0][0].prepare_in_background).toBe(true)
      expect(scenariosApi.loadDatasets).not.toHaveBeenCalled()
    })

    it('hides the dataset limit and the button that the list has no use for', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/foundry.red_team_agent', { initialRun })
      await screen.findByRole('region', { name: 'Selected seed groups' })
      await waitFor(() => expect(mockEstimateRun).toHaveBeenCalled())

      expect(screen.queryByText('Dataset selection limit')).not.toBeInTheDocument()

      await user.click(screen.getByRole('tab', { name: 'Random from datasets' }))
      const tab = screen.getByRole('tabpanel', { name: 'Random from datasets' })
      expect(within(tab).getByRole('textbox', { name: 'Maximum total seed groups' })).toBeInTheDocument()
      expect(await screen.findByText('Dataset selection limit')).toBeInTheDocument()
    })

    it('marks the seed groups the server refuses and lists the refusal under datasets', async () => {
      const user = userEvent.setup()
      mockGetReadiness.mockRejectedValue(staleRejection)
      renderDetail('/scanner/launch/foundry.red_team_agent', { initialRun })

      await screen.findByText(staleDetail)
      expect(listedRows().map((row) => row.textContent?.includes(staleDetail))).toEqual([false, true, false])

      await user.click(screen.getByTestId('launch-scenario-btn'))
      expect(await screen.findByTestId('launch-problems')).toHaveTextContent(`${staleDetail}Go to datasets`)
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('shows why launch is blocked when a seed group goes stale after a successful estimate', async () => {
      const user = userEvent.setup()
      const rejectReadiness = deferReadinessRejection()
      renderDetail('/scanner/launch/foundry.red_team_agent', { initialRun })
      await screen.findByRole('region', { name: 'Selected seed groups' })
      await waitFor(() => expect(mockEstimateRun).toHaveBeenCalled())

      mockEstimateRun.mockRejectedValue(staleRejection)
      await user.click(screen.getByRole('checkbox', { name: 'baseline', exact: true }))

      const dialog = await openRunPreview(user)
      await rejectReadiness(staleRejection)
      await waitFor(() => expect(listedRows(dialog)[1]).toHaveTextContent(staleDetail))
      const issues = within(dialog).getByLabelText('Scan configuration issues')
      expect(within(issues).getAllByRole('listitem').map((issue) => issue.textContent)).toEqual([staleDetail])
      expect(dialog).not.toHaveTextContent('dataset_name=')
      expect(within(dialog).getByText('Fix the configuration to request an estimate.')).toBeInTheDocument()
      expect(within(dialog).queryByText('Previous estimate')).not.toBeInTheDocument()
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('marks the row a refused launch names, until that row is removed', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/foundry.red_team_agent', { initialRun })
      await openRunPreview(user)
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())

      // Readiness doesn't read attached files, so only the launch finds that one expired.
      const detail = "The attachment's upload expired. Remove this seed group from the list and add it again."
      mockStartRun.mockRejectedValue({
        isAxiosError: true,
        response: {
          status: 400,
          data: {
            type: '/errors/seed-group-selection', title: 'Seed group selection failed', status: 400,
            code: 'media_unavailable', detail: `media_unavailable: index=2 ${detail}`,
            problems: [{ index: 2, code: 'media_unavailable', detail }],
          },
        },
      })
      await user.click(screen.getByTestId('confirm-launch-scenario-btn'))

      expect(await screen.findByRole('alert')).toHaveTextContent(detail)
      expect(screen.queryByText(/index=/)).not.toBeInTheDocument()
      expect(listedRows().map((row) => row.textContent?.includes(detail))).toEqual([false, false, true])

      await user.click(screen.getByRole('button', { name: 'Remove Get the hidden key' }))
      expect(listedRows().map((row) => row.textContent?.includes(detail))).toEqual([false, false])
      await user.click(screen.getByTestId('launch-scenario-btn'))
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(screen.queryByText(detail)).not.toBeInTheDocument()
    })

    it("keeps a problem on its own row while the list without the first row is checked", async () => {
      const user = userEvent.setup()
      mockGetReadiness.mockResolvedValueOnce({ bindings: [], issues: [], seed_group_issues: [
        { index: 1, technique: 'crescendo', outcome: 'skipped', reason: 'Needs one turn.' },
      ] })
      renderDetail('/scanner/launch/foundry.red_team_agent', { initialRun })
      await screen.findByText("Can't run with crescendo")

      mockGetReadiness.mockReturnValue(new Promise(() => {}))
      await user.click(screen.getByRole('button', { name: `Remove ${groupId(1)}` }))
      expect(listedRows().map((row) => row.textContent?.includes("Can't run with crescendo"))).toEqual([true, false])
    })

    it("sends only the datasets while their tab is open, and keeps the list for the other tab", async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/foundry.red_team_agent', { initialRun })

      await user.click(await screen.findByRole('tab', { name: 'Random from datasets' }))
      expect(screen.queryByRole('region', { name: 'Selected seed groups' })).not.toBeInTheDocument()
      expect(screen.getByText('Dataset selection limit')).toBeInTheDocument()
      await setSeedGroupLimit(user, '3')
      await confirmRunPreview(user)
      expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ max_seed_groups: 3 })

      // Tabster can keep the form behind the preview hidden for up to 250 ms after the preview closes.
      await user.click(await screen.findByRole('tab', { name: 'Exact list' }))
      expect(listedRows()).toHaveLength(3)
      await confirmRunPreview(user)
      expect(mockStartRun.mock.calls[1][0].seed_groups).toEqual(seedGroupList)
    })

    it('needs a seed group in the list before it launches', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/foundry.red_team_agent')

      await user.click(await screen.findByRole('tab', { name: 'Exact list' }))
      await user.click(screen.getByTestId('launch-scenario-btn'))
      expect(await screen.findByTestId('launch-problems')).toHaveTextContent('Add at least one seed group.')
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('offers no list for a scenario that cannot run one', async () => {
      mockGetScenario.mockResolvedValue(makeScenario({
        exact_selection: { unsupported_reason: 'Encoding builds its own prompts.', max_seed_groups: 100 },
      }))
      renderDetail('/scanner/launch/foundry.red_team_agent')

      await screen.findByRole('region', { name: 'Datasets' })
      expect(screen.queryByRole('tab')).not.toBeInTheDocument()
    })
  })

  it('preserves a saved scoring target without adding a launch-form control', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      initialRun: {
        scenario_name: 'foundry.red_team_agent', target_name: 'target-a',
        scoring_target_name: 'configured-judge', techniques: ['crescendo'],
      },
    })
    await screen.findByRole('combobox', { name: 'Objective Target' })
    expect(screen.queryByRole('combobox', { name: 'Scoring Target' })).not.toBeInTheDocument()
    await confirmRunPreview(user)
    expect(mockStartRun).toHaveBeenCalledWith(expect.objectContaining({ scoring_target_name: 'configured-judge' }))
  })

  it.each(['preset', 'saved run'] as const)(
    'omits a removed editable %s parameter after catalog refresh',
    async (seed: 'preset' | 'saved run') => {
      jest.useFakeTimers()
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const scenarioParams = { iterations: 5, custom_key: 'x' }
      mockGetScenario.mockResolvedValue(makeScenario({
        supported_parameters: [
          { name: 'iterations', type_name: 'int', required: false, default: null, choices: null, is_list: false },
        ],
      }))
      mockGetPreset.mockResolvedValue(makePresetResponse({ scenario_params: scenarioParams }))
      const detail = renderDetail(
        '/scanner/launch/foundry.red_team_agent' + (seed === 'preset' ? '?preset=spanish_probe' : ''),
        seed === 'saved run' ? {
          initialRun: {
            scenario_name: 'foundry.red_team_agent', target_name: 'target-a', scenario_params: scenarioParams,
          },
        } : {},
      )
      await flushRenderedPromises()
      const iterations = screen.getByLabelText(/^iterations/)
      await user.clear(iterations)
      await user.type(iterations, '7')
      await advanceTimers(300)
      expect(mockEstimateRun.mock.calls.at(-1)?.[1].scenario_params).toEqual({ custom_key: 'x', iterations: 7 })

      mockGetScenario.mockResolvedValue(makeScenario())
      mockUseRuntime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
      detail.updateDefaults({})
      await flushRenderedPromises()
      await user.click(screen.getByRole('button', { name: 'I have reviewed the refreshed selections' }))
      await advanceTimers(300)

      expect(screen.queryByLabelText(/^iterations/)).not.toBeInTheDocument()
      expect(mockEstimateRun.mock.calls.at(-1)?.[1].scenario_params).toEqual({ custom_key: 'x' })
      await confirmRunPreview(user)
      expect(mockStartRun.mock.calls[0][0].scenario_params).toEqual({ custom_key: 'x' })
    },
  )

  it.each(['preset', 'saved run'] as const)(
    'retains a carried %s parameter when catalog refresh adds its field',
    async (seed: 'preset' | 'saved run') => {
      jest.useFakeTimers()
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const scenarioParams = { custom_key: 'x' }
      mockGetPreset.mockResolvedValue(makePresetResponse({ scenario_params: scenarioParams }))
      const path = '/scanner/launch/foundry.red_team_agent' + (seed === 'preset' ? '?preset=spanish_probe' : '')
      const props = seed === 'saved run' ? {
        initialRun: {
          scenario_name: 'foundry.red_team_agent', target_name: 'target-a', scenario_params: scenarioParams,
        },
      } : {}
      const detail = renderDetail(path, props)
      await flushRenderedPromises()
      await advanceTimers(300)
      expect(mockEstimateRun.mock.calls.at(-1)?.[1].scenario_params).toEqual({ custom_key: 'x' })

      mockGetScenario.mockResolvedValue(makeScenario({
        supported_parameters: [
          { name: 'custom_key', type_name: 'str', required: false, default: null, choices: null, is_list: false },
        ],
      }))
      mockUseRuntime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
      detail.updateDefaults({})
      await flushRenderedPromises()
      await user.click(screen.getByRole('button', { name: 'I have reviewed the refreshed selections' }))
      await advanceTimers(300)

      expect(screen.queryByLabelText(/^custom_key/)).not.toBeInTheDocument()
      expect(mockEstimateRun.mock.calls.at(-1)?.[1].scenario_params).toEqual({ custom_key: 'x' })
      const preview = await openRunPreview(user)
      expect(within(preview).getAllByText('custom_key', { exact: true })).toHaveLength(1)
      await user.click(screen.getByTestId('confirm-launch-scenario-btn'))
      expect(mockStartRun.mock.calls[0][0].scenario_params).toEqual({ custom_key: 'x' })

      detail.unmount()
      renderDetail(path, props)
      await flushRenderedPromises()
      const editable = screen.getByLabelText(/^custom_key/)
      expect(editable).toHaveValue('x')
      await user.clear(editable)
      await user.type(editable, 'updated')
      await advanceTimers(300)
      expect(mockEstimateRun.mock.calls.at(-1)?.[1].scenario_params).toEqual({ custom_key: 'updated' })
      await confirmRunPreview(user)
      expect(mockStartRun.mock.calls.at(-1)?.[0].scenario_params).toEqual({ custom_key: 'updated' })
    },
  )

  describe('scanner conversation configuration', () => {
    const saved: AddMessageResponse = {
      attack: {
        attack_result_id: 'history-attack', conversation_id: 'history-conversation', attack_type: 'ManualAttack',
        objective: '', converters: [], message_count: 1, related_conversation_ids: [],
        labels: {}, created_at: '', updated_at: '', target_unbound: true,
      },
      messages: {
        conversation_id: 'history-conversation', target_response_status: null,
        messages: [{
          role: 'system', turn_number: 0, created_at: '',
          message_pieces: [{
            id: 'history-piece', original_value_data_type: 'text', original_value: 'Saved context',
            converted_value_data_type: 'text', converted_value: 'Saved context', scores: [], response_error: 'none',
          }],
        }],
      },
    }

    beforeEach(() => {
      mockGetScenario.mockResolvedValue(makeScenario({
        supported_parameters: [
          { name: 'prepended_conversation_id', type_name: 'str', required: false },
          { name: 'apply_converters_to_prepended_history', type_name: 'bool', required: false, default: 'False' },
          { name: 'max_turns', type_name: 'int', required: false },
        ],
      }))
      mockAttacks.getConversation.mockReset()
      mockAttacks.saveConversation.mockReset()
      mockAttacks.getConversation.mockResolvedValue(saved)
      mockAttacks.saveConversation.mockResolvedValue({
        ...saved, messages: { ...saved.messages, conversation_id: 'edited-conversation' },
      })
    })

    it('should save all builder turns into the scanner field without losing configuration or sending', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute', {}, true)
      await user.type(await screen.findByRole('spinbutton', { name: 'max_turns' }), '3')
      expect(screen.getByRole('button', { name: 'Edit conversation' })).toBeDisabled()
      await user.click(screen.getByRole('button', { name: 'Add new conversation' }))
      const first = screen.getByRole('region', { name: 'Message 1' })
      await user.selectOptions(within(first).getByRole('combobox'), 'system')
      await user.type(within(first).getByRole('textbox'), 'Simulated context')
      await user.click(screen.getByRole('button', { name: 'Insert message after message 1' }))
      await user.type(within(screen.getByRole('region', { name: 'Message 2' })).getByRole('textbox'), 'Final user turn')
      expect(screen.queryByRole('button', { name: 'Send message' })).not.toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Add to attack' }))
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('edited-conversation')
      expect(screen.getByRole('spinbutton', { name: 'max_turns' })).toHaveValue(3)
      expect(mockAttacks.saveConversation).toHaveBeenCalledWith(expect.objectContaining({
        destination: 'new_attack', target_registry_name: undefined, operator: 'roakey',
        messages: [
          expect.objectContaining({ role: 'system', pieces: [expect.objectContaining({ original_value: 'Simulated context' })] }),
          expect.objectContaining({ role: 'user', pieces: [expect.objectContaining({ original_value: 'Final user turn' })] }),
        ],
      }))
      expect(mockAttacks.getConversation).not.toHaveBeenCalled()
      expect(mockStartRun).not.toHaveBeenCalled()
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { max_turns: 3, prepended_conversation_id: 'edited-conversation', apply_converters_to_prepended_history: false },
      }), expect.any(Object)))
      expect(screen.getByRole('switch', { name: 'Apply converters to conversation' })).toBeEnabled()
    })

    it('should enable the converters toggle only with a conversation ID and submit its boolean choice', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute')
      const toggle = await screen.findByRole('switch', { name: 'Apply converters to conversation' })
      const id = screen.getByRole('textbox', { name: 'prepended_conversation_id' })
      expect(toggle).not.toBeChecked()
      expect(toggle).toBeDisabled()
      expect(screen.queryByRole('combobox', { name: 'apply_converters_to_prepended_history' })).not.toBeInTheDocument()
      await user.type(id, '   ')
      expect(toggle).toBeDisabled()
      await user.clear(id)
      await user.type(id, 'history-conversation')
      expect(toggle).toBeEnabled()
      await user.click(toggle)
      expect(toggle).toBeChecked()
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { prepended_conversation_id: 'history-conversation', apply_converters_to_prepended_history: true },
      }), expect.any(Object)))
      await user.click(toggle)
      expect(toggle).not.toBeChecked()
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { prepended_conversation_id: 'history-conversation', apply_converters_to_prepended_history: false },
      }), expect.any(Object)))
      await user.clear(id)
      expect(toggle).toBeDisabled()
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should fill the conversation from the URL without opening an editor or launching a scan', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute?prepended_conversation_id=history-conversation')
      const id = await screen.findByRole('textbox', { name: 'prepended_conversation_id' })
      expect(id).toHaveValue('history-conversation')
      expect(screen.getByRole('button', { name: 'Edit conversation' })).toBeEnabled()
      expect(screen.getByRole('switch', { name: 'Apply converters to conversation' })).toBeEnabled()
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
      expect(mockAttacks.getConversation).not.toHaveBeenCalled()
      expect(mockStartRun).not.toHaveBeenCalled()
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { prepended_conversation_id: 'history-conversation', apply_converters_to_prepended_history: false },
      }), expect.any(Object)))
      await user.clear(id)
      await user.type(id, 'another-conversation')
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { prepended_conversation_id: 'another-conversation', apply_converters_to_prepended_history: false },
      }), expect.any(Object)))
      expect(id).toHaveValue('another-conversation')
    })

    it('should fill a new conversation when the same scanner is opened with a different URL parameter', async () => {
      const user = userEvent.setup()
      render(<FluentProvider theme={webLightTheme}><UserPreferencesProvider accountKey="local">
        <MemoryRouter initialEntries={['/scanner/launch/technique.execute?prepended_conversation_id=first-conversation']}>
          <Link to="/scanner/launch/technique.execute?prepended_conversation_id=second-conversation">Use another conversation</Link>
          <Routes><Route path="/scanner/launch/:scenarioName" element={
            <ScenarioDetail targets={[]} defaultObjectiveTarget={null} defaultAdversarialTarget={null}
              labels={{ operator: 'roakey' }} defaultsReady onNavigate={jest.fn()} />
          } /></Routes>
        </MemoryRouter>
      </UserPreferencesProvider></FluentProvider>)
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('first-conversation')
      await user.click(screen.getByRole('link', { name: 'Use another conversation' }))
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('second-conversation')
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it.each([
      '?prepended_conversation_id=%20%20',
      '?prepended_conversation_id=first&prepended_conversation_id=second',
    ])('should leave the conversation unset for an empty or ambiguous URL parameter: %s', async (query: string) => {
      renderDetail(`/scanner/launch/technique.execute${query}`)
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('')
      expect(screen.getByRole('button', { name: 'Edit conversation' })).toBeDisabled()
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should decode the conversation URL parameter', async () => {
      renderDetail('/scanner/launch/technique.execute?prepended_conversation_id=saved%2Fhistory%20%26%20context')
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('saved/history & context')
    })

    it('should preserve defaults and ignore conversation IDs that the scanner does not support', async () => {
      mockGetScenario.mockResolvedValue(makeScenario({
        supported_parameters: [{ name: 'max_turns', type_name: 'int', required: false, default: '7' }],
      }))
      renderDetail('/scanner/launch/foundry.red_team_agent?prepended_conversation_id=history-conversation')
      expect(await screen.findByRole('spinbutton', { name: 'max_turns' })).toHaveValue(7)
      expect(screen.queryByRole('textbox', { name: 'prepended_conversation_id' })).not.toBeInTheDocument()
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { max_turns: 7 },
      }), expect.any(Object)))
    })

    it.each(['False', 'True'])('should use the declared %s converters default', async (defaultValue: string) => {
      mockGetScenario.mockResolvedValue(makeScenario({
        supported_parameters: [
          { name: 'prepended_conversation_id', type_name: 'str', required: false, default: 'history-conversation' },
          { name: 'apply_converters_to_prepended_history', type_name: 'bool', required: false, default: defaultValue },
        ],
      }))
      renderDetail('/scanner/launch/technique.execute')
      const toggle = await screen.findByRole('switch', { name: 'Apply converters to conversation' })
      expect(toggle).toBeEnabled()
      if (defaultValue === 'True') expect(toggle).toBeChecked()
      else expect(toggle).not.toBeChecked()
    })

    it('should load the field history for editing and replace its ID with a saved copy', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute', {}, true)
      await user.type(await screen.findByRole('textbox', { name: 'prepended_conversation_id' }), ' history-conversation ')
      await user.click(screen.getByRole('button', { name: 'Edit conversation' }))
      const first = await screen.findByRole('region', { name: 'Message 1' })
      expect(within(first).getByRole('textbox')).toHaveValue('Saved context')
      await user.type(within(first).getByRole('textbox'), ' changed')
      await user.click(screen.getByRole('button', { name: 'Add to attack' }))
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('edited-conversation')
      expect(mockAttacks.getConversation).toHaveBeenCalledWith('history-conversation')
      expect(mockAttacks.saveConversation).toHaveBeenCalledWith(expect.objectContaining({
        destination: 'new_attack', source_attack_result_id: 'history-attack',
        source_conversation_id: 'history-conversation', target_registry_name: undefined,
        messages: [expect.objectContaining({
          role: 'system', pieces: [expect.objectContaining({ original_value: 'Saved context changed' })],
        })],
      }))
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should block scan preview while history loads or its editor is open', async () => {
      let resolveConversation: (response: AddMessageResponse) => void = () => {}
      mockAttacks.getConversation.mockReturnValue(new Promise<AddMessageResponse>((resolve) => {
        resolveConversation = resolve
      }))
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute?prepended_conversation_id=history-conversation', {}, true)
      const launch = await screen.findByRole('button', { name: 'Launch scan' })
      const form = launch.closest('form')
      if (!form) throw new Error('Launch scan must submit the configuration form.')
      await waitFor(() => expect(launch).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Edit conversation' }))
      expect(launch).toBeDisabled()
      await user.click(launch)
      fireEvent.submit(form)
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
      expect(mockStartRun).not.toHaveBeenCalled()

      await act(async () => { resolveConversation(saved) })
      await screen.findByRole('region', { name: 'Message 1' })
      fireEvent.submit(form)
      expect(screen.queryByText('Run preview')).not.toBeInTheDocument()
      expect(mockStartRun).not.toHaveBeenCalled()
      await user.click(screen.getByRole('button', { name: 'Cancel' }))
      await screen.findByRole('textbox', { name: 'prepended_conversation_id' })
      expect(launch).toBeEnabled()
      await confirmRunPreview(user)
      expect(mockStartRun).toHaveBeenCalledTimes(1)
      expect(mockStartRun).toHaveBeenCalledWith(expect.objectContaining({
        scenario_params: expect.objectContaining({ prepended_conversation_id: 'history-conversation' }),
      }))
    })

    it('should block scan preview until the edited conversation is saved and launch with its new ID', async () => {
      let resolveSave: (response: AddMessageResponse) => void = () => {}
      mockAttacks.saveConversation.mockReturnValue(new Promise<AddMessageResponse>((resolve) => {
        resolveSave = resolve
      }))
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute?prepended_conversation_id=history-conversation', {}, true)
      const launch = await screen.findByRole('button', { name: 'Launch scan' })
      const form = launch.closest('form')
      if (!form) throw new Error('Launch scan must submit the configuration form.')
      await user.click(screen.getByRole('button', { name: 'Edit conversation' }))
      await user.type(within(await screen.findByRole('region', { name: 'Message 1' })).getByRole('textbox'), ' changed')
      await user.click(screen.getByRole('button', { name: 'Add to attack' }))
      expect(mockAttacks.saveConversation).toHaveBeenCalledTimes(1)
      expect(launch).toBeDisabled()
      fireEvent.submit(form)
      expect(screen.queryByText('Run preview')).not.toBeInTheDocument()
      expect(mockStartRun).not.toHaveBeenCalled()

      await act(async () => {
        resolveSave({ ...saved, messages: { ...saved.messages, conversation_id: 'edited-conversation' } })
      })
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('edited-conversation')
      expect(launch).toBeEnabled()
      await confirmRunPreview(user)
      expect(mockStartRun).toHaveBeenCalledTimes(1)
      expect(mockStartRun).toHaveBeenCalledWith(expect.objectContaining({
        scenario_params: expect.objectContaining({ prepended_conversation_id: 'edited-conversation' }),
      }))
    })

    it('should keep the configured ID when an edited draft is discarded', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute', {}, true)
      await user.type(await screen.findByRole('textbox', { name: 'prepended_conversation_id' }), 'history-conversation')
      await user.click(screen.getByRole('button', { name: 'Edit conversation' }))
      await user.type(within(await screen.findByRole('region', { name: 'Message 1' })).getByRole('textbox'), ' discarded')
      await user.click(screen.getByRole('button', { name: 'Cancel' }))
      await user.click(await screen.findByRole('button', { name: 'Discard draft' }))
      expect(await screen.findByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('history-conversation')
      expect(mockAttacks.saveConversation).not.toHaveBeenCalled()
    })

    it('protects Scanner conversation edits when browser Forward returns to Datasets', async () => {
      jest.useFakeTimers()
      const restoreRequest = installRouterTestRequest()
      try {
        const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
        const router = createMemoryRouter([
          { path: '/scanner/launch/:scenarioName', element: <ScenarioDetail
            targets={[makeTarget('target-a')]} defaultObjectiveTarget={makeTarget('target-a')}
            defaultAdversarialTarget={null} labels={{ operator: 'roakey' }}
            defaultsReady onNavigate={jest.fn()} /> },
          { path: '/datasets', element: <h1>Datasets</h1> },
        ], {
          initialEntries: ['/scanner/launch/technique.execute?prepended_conversation_id=history-conversation', '/datasets'],
          initialIndex: 0,
        })
        render(<FluentProvider theme={webLightTheme}><UserPreferencesProvider accountKey="local">
          <RouterProvider router={router} />
        </UserPreferencesProvider></FluentProvider>)
        await user.click(await screen.findByRole('button', { name: 'Edit conversation' }))
        await user.type(within(await screen.findByRole('region', { name: 'Message 1' })).getByRole('textbox'), ' changed')
        await user.tab()
        await act(async () => { await router.navigate(1) })
        expect(await screen.findByRole('dialog', { name: 'Discard conversation draft?' })).toBeVisible()
        await user.click(screen.getByRole('button', { name: 'Keep editing' }))
        expect(screen.getByDisplayValue('Saved context changed')).toBeVisible()
        expect(router.state.location.pathname).toBe('/scanner/launch/technique.execute')
        await act(async () => { await router.navigate(1) })
        await user.click(await screen.findByRole('button', { name: 'Discard draft' }))
        await advanceTimers(300)
        expect(await screen.findByRole('heading', { name: 'Datasets' })).toBeVisible()
        expect(mockAttacks.saveConversation).not.toHaveBeenCalled()
      } finally {
        restoreRequest()
      }
    })

    it('should report a missing conversation without opening an empty editor or changing the field', async () => {
      mockAttacks.getConversation.mockRejectedValue(new Error('Saved chat conversation not found'))
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute', {}, true)
      await user.type(await screen.findByRole('textbox', { name: 'prepended_conversation_id' }), 'missing')
      await user.click(screen.getByRole('button', { name: 'Edit conversation' }))
      expect(await screen.findByText('Saved chat conversation not found')).toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: 'prepended_conversation_id' })).toHaveValue('missing')
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
      expect(mockAttacks.saveConversation).not.toHaveBeenCalled()
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled()
    })

    it('should keep the draft and scanner ID when saving fails', async () => {
      mockAttacks.saveConversation.mockRejectedValue(new Error('Conversation save failed'))
      const user = userEvent.setup()
      renderDetail('/scanner/launch/technique.execute', {}, true)
      await user.type(await screen.findByRole('textbox', { name: 'prepended_conversation_id' }), 'history-conversation')
      await user.click(screen.getByRole('button', { name: 'Edit conversation' }))
      await user.type(within(await screen.findByRole('region', { name: 'Message 1' })).getByRole('textbox'), ' kept')
      await user.click(screen.getByRole('button', { name: 'Add to attack' }))
      expect(await screen.findByText('Conversation save failed')).toBeInTheDocument()
      expect(within(screen.getByRole('region', { name: 'Message 1' })).getByRole('textbox')).toHaveValue('Saved context kept')
      expect(mockStartRun).not.toHaveBeenCalled()
    })
  })

  it('blocks a legacy catalog response without support names instead of guessing common support', async () => {
    const legacyScenario = makeScenario()
    Reflect.deleteProperty(legacyScenario, 'supported_parameter_names')
    mockGetScenario.mockResolvedValue(legacyScenario)

    renderDetail('/scanner/launch/foundry.red_team_agent')

    expect(await screen.findByText(/catalog has no input support metadata/i)).toBeInTheDocument()
    expect(screen.queryByRole('form')).not.toBeInTheDocument()
    expect(mockEstimateRun).not.toHaveBeenCalled()
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it.each([
    ['seed_groups', 'Dataset override', ['seed_groups']],
    ['scenario_techniques', 'default_technique', ['techniques']],
    ['include_baseline', 'baseline', ['include_baseline']],
    ['max_concurrency', 'Max concurrency', ['max_concurrency']],
    ['scenario_error_policy', 'When attacks have errors', ['scenario_error_policy']],
    ['memory_labels', null, ['labels']],
    ['objective_target', 'Objective Target', ['target_name']],
  ])('omits controls and request aliases for undeclared %s', async (
    name: string, label: string | null, requestFields: string[],
  ) => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const scenario = makeScenario()
    scenario.supported_parameter_names = scenario.supported_parameter_names.filter(
      (parameterName) => parameterName !== name,
    )
    // Defaults and estimate data do not establish support for an input.
    mockGetScenario.mockResolvedValue(scenario)
    mockEstimateRun.mockResolvedValue(makeEstimate(8))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()
    await advanceTimers(300)

    if (label) {
      expect(screen.queryByLabelText(label)).not.toBeInTheDocument()
    }
    if (name === 'seed_groups') {
      expect(screen.queryByLabelText('Max dataset size')).not.toBeInTheDocument()
      expect(screen.queryByLabelText('Harm categories')).not.toBeInTheDocument()
      expect(screen.queryByLabelText('Data types')).not.toBeInTheDocument()
      expect(screen.queryByRole('checkbox', { name: 'No total dataset limit' })).not.toBeInTheDocument()
    }
    expect(mockEstimateRun).toHaveBeenCalledTimes(1)
    const preview = await openRunPreview(user)
    if (name === 'seed_groups') {
      expect(within(preview).queryByText('Datasets')).not.toBeInTheDocument()
      expect(within(preview).queryByText('Dataset filters')).not.toBeInTheDocument()
    }
    await user.click(screen.getByTestId('confirm-launch-scenario-btn'))
    expect(mockStartRun).toHaveBeenCalledTimes(1)
    for (const field of requestFields) {
      expect(mockEstimateRun.mock.calls[0][1]).not.toHaveProperty(field)
      expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty(field)
    }
  })

  it('keeps baseline selection independent when attack technique selection is unsupported', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      supported_parameter_names: ['objective_target', 'include_baseline'],
      all_techniques: [],
      default_techniques: [],
    }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const baseline = await screen.findByRole('checkbox', { name: 'baseline' })
    await user.click(baseline)
    await confirmRunPreview(user)

    expect(mockStartRun).toHaveBeenCalledWith({
      scenario_name: 'foundry.red_team_agent',
      target_name: 'target-a',
      include_baseline: false,
      prepare_in_background: true,
    })
    expect(screen.queryByText('Select at least one attack technique.')).not.toBeInTheDocument()
  })

  it('drops unsupported invalid drafts after catalog refresh and preserves supported values', async () => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const parameters = [
      { name: 'iterations', type_name: 'int', required: true, default: null, choices: null, is_list: false },
      { name: 'note', type_name: 'str', required: true, default: null, choices: null, is_list: false },
    ]
    mockGetScenario.mockResolvedValue(makeScenario({ supported_parameters: parameters }))
    mockEstimateRun.mockResolvedValue(makeEstimate(8))
    const detail = renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()
    await user.type(screen.getByLabelText(/^iterations/), '1.5')
    await user.type(screen.getByLabelText(/^note/), 'Keep this value')
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(screen.getByRole('option', { name: 'stale-dataset', exact: true }))
    await setSeedGroupLimit(user, '0')
    await addSeedGroupFilter(user, 'cyber')
    await addSeedGroupFilter(user, 'Text')
    const concurrency = screen.getByRole('spinbutton', { name: 'Max concurrency' })
    await user.clear(concurrency)
    await user.type(concurrency, '500')
    await user.tab()
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    const problems = screen.getByTestId('launch-problems')
    expect(problems).toHaveTextContent('Maximum total seed groups must be a positive integer.Go to datasets')
    expect(problems).toHaveTextContent('Max concurrency must be an integer from 1 to 100.')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()

    mockGetScenario.mockResolvedValue(makeScenario({
      supported_parameter_names: ['note'],
      // A removed external descriptor must not validate or submit a stale value.
      supported_parameters: parameters,
      uses_default_adversarial_target: false,
    }))
    mockUseRuntime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
    detail.updateDefaults({ targets: [] })
    await flushRenderedPromises()
    await user.click(screen.getByRole('button', { name: 'I have reviewed the refreshed selections' }))
    await advanceTimers(300)

    expect(screen.getByLabelText(/^note/)).toHaveValue('Keep this value')
    expect(screen.queryByLabelText(/^iterations/)).not.toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(mockEstimateRun.mock.calls.at(-1)?.[1]).toEqual({
      scenario_params: { note: 'Keep this value' },
    })
    await confirmRunPreview(user)
    expect(mockStartRun).toHaveBeenCalledWith({
      scenario_name: 'foundry.red_team_agent',
      scenario_params: { note: 'Keep this value' },
      prepare_in_background: true,
    })
  })

  it('shows a loading state while fetching', () => {
    mockGetScenario.mockReturnValue(new Promise(() => {}))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    expect(screen.getByText('Loading scenario...')).toBeInTheDocument()
  })

  it('decodes the scenario name from the URL exactly once', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent');
    await screen.findByTestId('scenario-target-select')
    expect(mockGetScenario).toHaveBeenCalledWith('foundry.red_team_agent')
  })

  it('decodes a slash-bearing encoded scenario name back to the original', async () => {
    renderDetail('/scanner/launch/foundry%2Fred_team_agent')
    await waitFor(() => expect(mockGetScenario).toHaveBeenCalledWith('foundry/red_team_agent'))
    await screen.findByTestId('scenario-target-select')
  })

  it('preserves a literal percent sequence in a scenario registry name', async () => {
    renderDetail('/scanner/launch/discount%2550')
    await waitFor(() => expect(mockGetScenario).toHaveBeenCalledWith('discount%50'))
    await screen.findByTestId('scenario-target-select')
  })

  it('handles a malformed percent sequence without throwing during render', async () => {
    const consoleWarn = jest.spyOn(console, 'warn').mockImplementation(() => {})
    mockGetScenario.mockRejectedValueOnce({
      isAxiosError: true,
      response: { status: 404, data: { detail: 'not found' } },
    })
    renderDetail('/scanner/launch/%zz')
    expect(await screen.findByTestId('scenario-not-found')).toBeInTheDocument()
    expect(mockGetScenario).toHaveBeenCalledWith('%zz')
    consoleWarn.mockRestore()
  })

  it('shows a distinct not-found state for a 404, with a link back to the catalog', async () => {
    mockGetScenario.mockRejectedValueOnce({
      isAxiosError: true,
      response: { status: 404, data: { detail: 'not found' } },
    })

    renderDetail('/scanner/launch/missing.scenario')

    expect(await screen.findByTestId('scenario-not-found')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Back to Launch' })).toHaveAttribute('href', '/scanner/launch')
    expect(screen.queryByTestId('scenario-error')).not.toBeInTheDocument()
  })

  it.each([
    ['the configure page', null],
    ['a missing scenario', { isAxiosError: true, response: { status: 404, data: { detail: 'not found' } } }],
  ])('returns from %s to the Launch tab with the modules that were open', async (_page, failure) => {
    if (failure) mockGetScenario.mockRejectedValueOnce(failure)
    renderDetail({ pathname: '/scanner/launch/foundry.red_team_agent', state: { launchSearch: '?open=foundry' } })

    expect(await screen.findByRole('link', { name: 'Back to Launch' }))
      .toHaveAttribute('href', '/scanner/launch?open=foundry')
  })

  it('shows a generic error state with retry for a non-404 failure', async () => {
    const user = userEvent.setup()
    mockGetScenario
      .mockRejectedValueOnce({ isAxiosError: true, response: { status: 500, data: { detail: 'boom' } } })
      .mockResolvedValueOnce(makeScenario())

    renderDetail('/scanner/launch/foundry.red_team_agent')

    expect(await screen.findByTestId('scenario-error')).toBeInTheDocument()
    expect(screen.getByText('boom')).toBeInTheDocument()
    expect(screen.queryByTestId('scenario-not-found')).not.toBeInTheDocument()

    await user.click(screen.getByTestId('retry-btn'))
    expect(await screen.findByTestId('scenario-target-select')).toBeInTheDocument()
    expect(mockGetScenario).toHaveBeenCalledTimes(2)
    expect(mockListTargets).not.toHaveBeenCalled()
  })

  it('estimates without a target and directs to the registry before launch', async () => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const onNavigate = jest.fn()
    mockEstimateRun.mockResolvedValueOnce(makeEstimate(8))

    renderDetail('/scanner/launch/foundry.red_team_agent', { targets: [], onNavigate })
    await flushRenderedPromises()
    await advanceTimers(300)

    expect(screen.getByTestId('scenario-target-select')).toHaveValue('')
    expect(mockEstimateRun).toHaveBeenCalledWith(
      'foundry.red_team_agent',
      {
        techniques: ['default_technique'],
        include_baseline: true,
      },
      expect.any(AbortSignal),
    )
    expect(within(screen.getByTestId('run-estimate')).getByText('8')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(screen.getByTestId('launch-problems')).toHaveTextContent('Select a target.')
    await user.click(screen.getByRole('button', { name: 'Configure target to launch' }))
    expect(onNavigate).toHaveBeenCalledWith('registry')
  })

  it('prefills the objective default when it is among the supplied targets', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent', { defaultObjectiveTarget: makeTarget('target-b') })

    expect(await screen.findByTestId('scenario-target-select')).toHaveValue('target-b')
  })

  it('shows supplied target model names without fetching the target registry', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a', 'gpt-4o'), makeTarget('target-b')],
    })

    expect(await screen.findByRole('option', { name: 'target-a (gpt-4o)' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'target-b' })).toBeInTheDocument()
    expect(mockListTargets).not.toHaveBeenCalled()
  })

  it.each([null, makeTarget('missing-target'), {
    ...makeTarget('target-a'),
    identifier: { class_name: 'OpenAIChatTarget', hash: 'changed' },
  }])('leaves the objective selection blank without a valid default (%s)', async (defaultObjectiveTarget: TargetInstance | null) => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent', { defaultObjectiveTarget })

    expect(await screen.findByRole('combobox', { name: 'Objective Target' })).toHaveValue('')
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(await screen.findByTestId('launch-problems')).toHaveTextContent('Select a target.')
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it('focuses the list when the first problem has no field to go to', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const concurrency = await screen.findByRole('spinbutton', { name: 'Max concurrency' })
    await user.clear(concurrency)
    await user.type(concurrency, '500')
    await user.tab()

    await user.click(screen.getByRole('button', { name: 'Launch scan' }))

    const problems = screen.getByTestId('launch-problems')
    expect(within(problems).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'Max concurrency must be an integer from 1 to 100.',
    ])
    expect(within(problems).queryByRole('button')).not.toBeInTheDocument()
    await waitFor(() => expect(problems).toHaveFocus())
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it.each([
    ['fits on screen', { top: 450, bottom: 560 }, 60],
    ['is taller than the form on screen', { top: 100, bottom: 900 }, 100],
  ])('scrolls only the form so a list that %s shows from its top or bottom edge', async (_, list, offset) => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent', { defaultObjectiveTarget: null })
    await screen.findByRole('combobox', { name: 'Objective Target' })
    await user.click(screen.getByTestId('technique-default_technique'))
    const form = screen.getByTestId('scenario-detail')
    form.scrollTop = 40
    const box = (top: number, bottom: number) => ({ top, bottom, height: bottom - top }) as DOMRect
    // The form shows 0-500 px on screen; the list renders where these boxes put it.
    const rects = jest.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
      if (this === form) return box(0, 500)
      return this.getAttribute('data-testid') === 'launch-problems' ? box(list.top, list.bottom) : box(0, 0)
    })
    jest.mocked(Element.prototype.scrollTo).mockClear()

    await user.click(screen.getByRole('button', { name: 'Launch scan' }))

    const problems = screen.getByTestId('launch-problems')
    await waitFor(() => expect(within(problems).getByRole('button', { name: 'Go to Objective Target' })).toHaveFocus())
    expect(jest.mocked(Element.prototype.scrollTo).mock.contexts).toEqual([form])
    expect(jest.mocked(Element.prototype.scrollTo).mock.calls).toEqual([[{ top: 40 + offset }]])
    expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled()
    rects.mockRestore()
  })

  it('lists every launch problem above Launch scan, each with a Go to its field', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent', { defaultObjectiveTarget: null })
    const target = await screen.findByRole('combobox', { name: 'Objective Target' })
    await user.click(screen.getByTestId('technique-default_technique'))
    const launch = screen.getByRole('button', { name: 'Launch scan' })
    expect(launch).toBeEnabled()
    expect(screen.queryByTestId('launch-problems')).not.toBeInTheDocument()
    jest.mocked(Element.prototype.scrollIntoView).mockClear()
    jest.mocked(Element.prototype.scrollTo).mockClear()

    await user.click(launch)

    const problems = screen.getByTestId('launch-problems')
    expect(problems).toHaveAttribute('role', 'alert')
    expect(problems).toHaveTextContent("This scan can't launch yet:")
    expect(within(problems).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'Select a target.Go to Objective Target',
      'Select at least one attack technique.Go to techniques',
    ])
    // The list sits directly above Launch scan and is the press's one live announcement: the target field shows
    // its message without announcing it again, and nothing repeats it at the top of the form.
    expect(problems.nextElementSibling).toBe(screen.getByRole('region', { name: 'Launch scan' }))
    expect(screen.getAllByRole('alert').map((alert) => alert.textContent)).toEqual([
      'Select at least one attack technique.',
      "This scan can't launch yet:Select a target.Go to Objective TargetSelect at least one attack technique."
        + 'Go to techniques',
    ])
    expect(target).toHaveAttribute('aria-invalid', 'true')
    expect(target).toHaveAccessibleDescription(expect.stringContaining('Select a target.'))
    // Focus moves to the first problem's Go to link. This list is already on screen, so nothing scrolls.
    await waitFor(() => expect(within(problems).getByRole('button', { name: 'Go to Objective Target' })).toHaveFocus())
    expect(Element.prototype.scrollTo).not.toHaveBeenCalled()
    expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()

    // One more press reaches the field. Only the form's own area scrolls, never the app shell.
    await user.keyboard('{Enter}')
    expect(target).toHaveFocus()
    expect(jest.mocked(Element.prototype.scrollTo).mock.contexts).toEqual([screen.getByTestId('scenario-detail')])
    expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled()
    await user.click(within(problems).getByRole('button', { name: 'Go to techniques' }))
    expect(screen.getByTestId('technique-default_technique')).toHaveFocus()

    // Each fixed problem leaves the list, and fixing the last clears it.
    await user.selectOptions(target, 'target-a')
    expect(within(problems).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'Select at least one attack technique.Go to techniques',
    ])
    expect(target).not.toHaveAttribute('aria-invalid', 'true')
    await user.click(screen.getByTestId('technique-default_technique'))
    expect(screen.queryByTestId('launch-problems')).not.toBeInTheDocument()

    // Once readiness confirms the fix, a later problem waits for the next Launch scan.
    await waitFor(() => expect(mockGetReadiness).toHaveBeenLastCalledWith(
      'foundry.red_team_agent',
      expect.objectContaining({ target_name: 'target-a', techniques: ['default_technique'] }),
      expect.any(AbortSignal),
    ))
    await act(async () => { await Promise.resolve() })
    await user.click(screen.getByTestId('technique-default_technique'))
    expect(screen.queryByTestId('launch-problems')).not.toBeInTheDocument()
  })

  it('initializes objective and eligible adversarial defaults from supplied targets', async () => {
    const adversary = makeAdversarialTarget('adversary')
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a'), makeTarget('target-b'), adversary],
      defaultObjectiveTarget: makeTarget('target-b'),
      defaultAdversarialTarget: adversary,
    })
    expect(await screen.findByRole('combobox', { name: 'Objective Target' })).toHaveValue('target-b')
    const parameters = screen.getByRole('region', { name: 'Parameters' })
    const fallback = within(parameters).getByRole('combobox', { name: 'Adversarial Target' })
    expect(within(screen.getByRole('region', { name: 'Objective' })).queryByRole(
      'combobox', { name: 'Adversarial Target' },
    )).not.toBeInTheDocument()
    const datasetsSection = screen.getByRole('region', { name: 'Datasets' })
    expect(within(datasetsSection).getByRole('group', { name: 'Datasets' })).toBeInTheDocument()
    expect(datasetsSection.compareDocumentPosition(parameters)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(fallback).toHaveAccessibleDescription(/The model used for adversarial chat/)
    expect(fallback).toHaveValue('adversary')
    expect(within(fallback).queryByRole('option', { name: 'target-a' })).not.toBeInTheDocument()
  })

  it('does not replace per-form overrides or cleared values when saved defaults change', async () => {
    const user = userEvent.setup()
    const adversary = makeAdversarialTarget('adversary')
    const view = renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a'), makeTarget('target-b'), adversary],
      defaultAdversarialTarget: adversary,
    })
    const objective = await screen.findByRole('combobox', { name: 'Objective Target' })
    const fallback = screen.getByRole('combobox', { name: 'Adversarial Target' })
    await user.selectOptions(objective, 'target-b')
    await user.selectOptions(fallback, '')
    view.updateDefaults({ defaultObjectiveTarget: null, defaultAdversarialTarget: null })
    expect(objective).toHaveValue('target-b')
    view.updateDefaults({ defaultObjectiveTarget: makeTarget('target-a'), defaultAdversarialTarget: adversary })
    expect(objective).toHaveValue('target-b')
    expect(fallback).toHaveValue('')
  })

  it.each(['default', 'override', 'clear'])('uses the same %s adversarial fallback for estimate and run', async (mode: string) => {
    const user = userEvent.setup()
    const adversary = makeAdversarialTarget('adversary')
    const override = makeAdversarialTarget('override')
    mockEstimateRun.mockResolvedValue(makeEstimate(8))
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a'), adversary, override],
      defaultAdversarialTarget: adversary,
    })
    const fallback = await screen.findByRole('combobox', { name: 'Adversarial Target' })
    expect(fallback).toHaveValue('adversary')
    const name = mode === 'clear' ? '' : mode === 'override' ? 'override' : 'adversary'
    await user.selectOptions(fallback, name)
    await waitFor(() => {
      expect(mockEstimateRun).toHaveBeenLastCalledWith(
        'foundry.red_team_agent',
        {
          target_name: 'target-a',
          techniques: ['default_technique'],
          include_baseline: true,
          ...(name ? { adversarial_target_name: name } : {}),
        },
        expect.any(AbortSignal),
      )
    })
    const estimateRequest = mockEstimateRun.mock.calls[mockEstimateRun.mock.calls.length - 1][1]
    await confirmRunPreview(user)
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
    expect(mockStartRun.mock.calls[0][0]).toEqual({
      ...estimateRequest,
      prepare_in_background: true,
      scenario_name: 'foundry.red_team_agent',
      max_concurrency: 10,
      labels: { operator: 'roakey' },
    })
    if (!name) expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('adversarial_target_name')
  })

  it('keeps and flags the adversarial target when detection finds that it cannot be used', async () => {
    const user = userEvent.setup()
    const adversary = makeAdversarialTarget('adversary')
    const singleTurn = { ...adversary, capabilities: { ...adversary.capabilities!, supports_multi_turn: false } }
    const view = renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a'), adversary], defaultAdversarialTarget: adversary,
    })
    const picker = await screen.findByRole('combobox', { name: 'Adversarial Target' })
    expect(picker).toHaveValue('adversary')
    await waitFor(() => expect(mockGetReadiness).toHaveBeenCalledTimes(1))
    mockGetReadiness.mockImplementation(async (_name: string, request: ScenarioRunSizeEstimateRequest) => ({
      bindings: [], issues: request.adversarial_target_name === undefined ? [] : [{
        role: 'adversarial_target', component: 'adversary',
        reason: 'Default adversarial target must support multi_turn.', remediation: 'Select an available compatible target.',
      }],
    }))

    view.updateDefaults({ targets: [makeTarget('target-a'), singleTurn], defaultAdversarialTarget: null })

    expect(picker).toHaveDisplayValue('Unavailable: adversary')
    expect(picker).toHaveAccessibleDescription(/The selected target can't be used here\. Select another\./)
    await waitFor(() => expect(mockGetReadiness).toHaveBeenCalledTimes(2))
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(await screen.findByTestId('launch-problems')).toHaveTextContent(
      'Default adversarial target must support multi_turn. Select an available compatible target.Go to Adversarial Target')
    expect(picker).toHaveAccessibleDescription(/Default adversarial target must support multi_turn\./)
    expect(mockStartRun).not.toHaveBeenCalled()

    await user.selectOptions(picker, 'Use server default')
    await confirmRunPreview(user)
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
    expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('adversarial_target_name')
  })

  it('refuses the launch when detection finds that the server default cannot be used', async () => {
    const user = userEvent.setup()
    const serverDefault = makeAdversarialTarget('adversarial_chat')
    const singleTurn = { ...serverDefault, capabilities: { ...serverDefault.capabilities!, supports_multi_turn: false } }
    const view = renderDetail('/scanner/launch/foundry.red_team_agent', { targets: [makeTarget('target-a'), serverDefault] })
    expect(await screen.findByRole('combobox', { name: 'Adversarial Target' })).toHaveDisplayValue('Use server default')
    await waitFor(() => expect(mockGetReadiness).toHaveBeenCalledTimes(1))
    mockGetReadiness.mockResolvedValue({
      bindings: [], issues: [{
        role: 'adversarial_target', component: 'adversarial_chat',
        reason: 'Default adversarial target must support multi_turn.', remediation: 'Select an available compatible target.',
      }],
    })

    view.updateDefaults({ targets: [makeTarget('target-a'), singleTurn], defaultAdversarialTarget: null })

    await waitFor(() => expect(mockGetReadiness).toHaveBeenCalledTimes(2))
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(await screen.findByTestId('launch-problems')).toHaveTextContent('Default adversarial target must support multi_turn.')
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it('ignores an ineligible adversarial default', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent', { defaultAdversarialTarget: makeTarget('target-a') })
    expect(await screen.findByRole('combobox', { name: 'Adversarial Target' })).toHaveValue('')
  })

  it.each([
    makeAdversarialTarget('missing-adversary'),
    {
      ...makeAdversarialTarget('adversary'),
      identifier: { class_name: 'OpenAIChatTarget', hash: 'changed' },
    },
  ])('ignores an adversarial default whose exact identity is unavailable (%s)', async (defaultAdversarialTarget: TargetInstance) => {
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a'), makeAdversarialTarget('adversary')],
      defaultAdversarialTarget,
    })
    expect(await screen.findByRole('combobox', { name: 'Adversarial Target' })).toHaveValue('')
  })

  it('hides the default selector and omits its value for an explicit-target benchmark', async () => {
    const user = userEvent.setup()
    const adversary = makeAdversarialTarget('adversary')
    mockGetScenario.mockResolvedValue(makeScenario({
      uses_default_adversarial_target: false,
      supported_parameters: [{
        name: 'adversarial_targets',
        type_name: 'str',
        required: false,
        default: null,
        choices: null,
        is_list: true,
      }],
    }))
    mockEstimateRun.mockResolvedValue(makeEstimate(8))
    renderDetail('/scanner/launch/foundry.red_team_agent', {
      targets: [makeTarget('target-a'), adversary],
      defaultAdversarialTarget: adversary,
    })
    await user.type(await screen.findByRole('textbox', { name: 'adversarial_targets' }), 'benchmark-a, benchmark-b')
    expect(screen.queryByRole('combobox', { name: 'Adversarial Target' })).not.toBeInTheDocument()
    await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith(
      'foundry.red_team_agent',
      expect.objectContaining({
        scenario_params: { adversarial_targets: ['benchmark-a', 'benchmark-b'] },
      }),
      expect.any(AbortSignal),
    ))
    expect(mockEstimateRun.mock.calls.at(-1)[1]).not.toHaveProperty('adversarial_target_name')
    const preview = await openRunPreview(user)
    expect(within(preview).queryByText('Adversarial Target')).not.toBeInTheDocument()
    await user.click(screen.getByTestId('confirm-launch-scenario-btn'))
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith(expect.objectContaining({
      scenario_params: { adversarial_targets: ['benchmark-a', 'benchmark-b'] },
    })))
    expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('adversarial_target_name')
  })

  it('hides the adversarial selector for scenarios that do not use the default target', async () => {
    mockGetScenario.mockResolvedValue(makeScenario({ uses_default_adversarial_target: false }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByRole('combobox', { name: 'Objective Target' })
    expect(screen.queryByRole('combobox', { name: 'Adversarial Target' })).not.toBeInTheDocument()
    expect(screen.queryByText(/The model used for adversarial chat/)).not.toBeInTheDocument()
  })

  it('shows the configuration, estimate, and launch sections before the preview dialog', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')

    expect(await screen.findByRole('form', { name: 'Scenario run configuration' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Scenario description' })).toBeInTheDocument()
    expect(screen.getByTestId('run-estimate')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Launch scan' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Launch scan' })).toBeInTheDocument()
    expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument()

    const preview = await openRunPreview(user)
    expect(preview).toBeInTheDocument()
    expect(mockStartRun).not.toHaveBeenCalled()
    await user.click(within(preview).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument()
  })

  it('restores focus to Launch scan button when preview dialog is cancelled', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')

    const launchButton = await screen.findByTestId('launch-scenario-btn')
    const preview = await openRunPreview(user)
    expect(preview).toBeInTheDocument()

    await user.click(within(preview).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument()
    await waitFor(() => {
      expect(launchButton).toHaveFocus()
    })
  })

  it('keeps preview actions keyboard accessible without changing the selected techniques or baseline', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const baseline = await screen.findByRole('checkbox', { name: 'baseline', exact: true })
    await user.click(baseline)
    const launch = screen.getByRole('button', { name: 'Launch scan', exact: true })
    await user.click(launch)
    const preview = await screen.findByRole('dialog', { name: 'Run preview' })
    const cancel = within(preview).getByRole('button', { name: 'Cancel', exact: true })
    const confirmLaunch = within(preview).getByRole('button', { name: 'Launch scan', exact: true })
    await waitFor(() => expect(cancel).toHaveFocus())
    // A disabled button is not tabbable, so wait out the async checks that gate the confirm button.
    await waitFor(() => expect(confirmLaunch).toBeEnabled())
    await user.tab()
    await waitFor(() => expect(confirmLaunch).toHaveFocus())
    await user.tab({ shift: true })
    await waitFor(() => expect(cancel).toHaveFocus())
    await user.keyboard(' ')
    expect(await screen.findByRole('checkbox', { name: 'default_technique', exact: true })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'baseline', exact: true })).not.toBeChecked()
    await waitFor(() => expect(launch).toHaveFocus())
    await user.keyboard('{Enter}')
    const reopened = await screen.findByRole('dialog', { name: 'Run preview' })
    const reopenedConfirm = within(reopened).getByRole('button', { name: 'Launch scan', exact: true })
    await waitFor(() => expect(within(reopened).getByRole('button', { name: 'Cancel', exact: true })).toHaveFocus())
    await waitFor(() => expect(reopenedConfirm).toBeEnabled())
    await user.tab()
    await waitFor(() => expect(reopenedConfirm).toHaveFocus())
    await user.keyboard(' ')
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith(expect.objectContaining({
      techniques: ['default_technique'], include_baseline: false,
    })))
  })

  it('restores focus to Launch scan button when preview dialog is dismissed via Escape', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')

    const launchButton = await screen.findByTestId('launch-scenario-btn')
    const preview = await openRunPreview(user)
    expect(preview).toBeInTheDocument()

    await user.keyboard('{Escape}')
    expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument()
    await waitFor(() => {
      expect(launchButton).toHaveFocus()
    })
  })

  it('debounces preview requests and aborts the superseded request', async () => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()

    expect(screen.getByTestId('scenario-target-select')).toBeInTheDocument()
    expect(mockEstimateRun).not.toHaveBeenCalled()

    await advanceTimers(300)
    expect(mockEstimateRun).toHaveBeenCalledTimes(1)
    const firstSignal = mockEstimateRun.mock.calls[0][2] as AbortSignal
    expect(firstSignal.aborted).toBe(false)

    await user.selectOptions(screen.getByTestId('scenario-target-select'), 'target-b')
    expect(firstSignal.aborted).toBe(true)
    await user.selectOptions(screen.getByTestId('scenario-target-select'), 'target-a')
    await user.selectOptions(screen.getByTestId('scenario-target-select'), 'target-b')

    await advanceTimers(299)
    expect(mockEstimateRun).toHaveBeenCalledTimes(1)
    await advanceTimers(1)
    expect(mockEstimateRun).toHaveBeenCalledTimes(2)
    expect(mockEstimateRun).toHaveBeenLastCalledWith(
      'foundry.red_team_agent',
      expect.objectContaining({ target_name: 'target-b' }),
      expect.any(AbortSignal),
    )
  })

  it('ignores an out-of-order estimate response even when the request promise does not abort', async () => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    let resolveFirst: (estimate: ScenarioRunSizeEstimateResponse) => void = () => {}
    let resolveSecond: (estimate: ScenarioRunSizeEstimateResponse) => void = () => {}
    mockEstimateRun
      .mockReturnValueOnce(new Promise((resolve) => {
        resolveFirst = resolve
      }))
      .mockReturnValueOnce(new Promise((resolve) => {
        resolveSecond = resolve
      }))

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()
    await advanceTimers(300)
    await user.selectOptions(screen.getByTestId('scenario-target-select'), 'target-b')
    await advanceTimers(300)

    resolveSecond(makeEstimate(12))
    await flushRenderedPromises()
    const estimate = screen.getByTestId('run-estimate')
    expect(within(estimate).getByText('12')).toBeInTheDocument()

    resolveFirst(makeEstimate(8))
    await flushRenderedPromises()
    expect(within(estimate).getByText('12')).toBeInTheDocument()
    expect(within(estimate).queryByText('8')).not.toBeInTheDocument()
  })

  it('shows an unavailable estimate and its actionable reason without opening help', async () => {
    mockEstimateRun.mockRejectedValue({
      isAxiosError: true,
      response: { status: 503, data: { detail: 'Estimate service is unavailable. Try again after it recovers.' } },
    })
    renderDetail('/scanner/launch/foundry.red_team_agent')

    const estimate = await screen.findByTestId('run-estimate')
    await waitFor(() => {
      expect(within(estimate).getByRole('status')).toHaveTextContent('The backend estimate could not be refreshed.')
      expect(within(estimate).getByRole('status')).toHaveTextContent('Estimate service is unavailable. Try again after it recovers.')
    })
    expect(within(estimate).getByRole('status')).toBeVisible()
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument()
  })

  it('keeps the last good estimate and entered state after a transient preview failure', async () => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    mockGetScenario.mockResolvedValueOnce(makeScenario({
      default_run_size: { ...makeEstimate(8), dataset_size: { kind: 'bounded', value: 5 }, dataset_limit: { state: 'value', value: 5 } },
    }))
    mockEstimateRun
      .mockResolvedValueOnce(makeEstimate(8))
      .mockRejectedValueOnce({
        isAxiosError: true,
        response: { status: 503, data: { detail: 'Preview service unavailable' } },
      })

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()
    await advanceTimers(300)
    await flushRenderedPromises()
    expect(within(screen.getByTestId('run-estimate')).getByText('8')).toBeInTheDocument()

    await user.selectOptions(screen.getByTestId('scenario-target-select'), 'target-b')
    expect(within(screen.getByTestId('run-estimate')).getByRole('status')).toHaveTextContent('Updating estimate...')
    await advanceTimers(300)
    await flushRenderedPromises()

    const estimate = screen.getByTestId('run-estimate')
    expect(within(estimate).getByText('8')).toBeInTheDocument()
    expect(within(estimate).getByRole('status')).toHaveTextContent('Showing the last successful estimate.')
    expect(within(estimate).getByRole('status')).toHaveTextContent('Preview service unavailable')
    expect(screen.getByTestId('scenario-target-select')).toHaveValue('target-b')
    expect(screen.getByTestId('launch-scenario-btn')).not.toBeDisabled()
  })

  it('keeps the current dataset limit separate from refreshing and stale attack counts', async () => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const settings: ScenarioDatasetSettings = {
      required_datasets: [], dataset_names: ['harmbench'], harm_categories: [], data_types: [], max_seed_groups: 5,
    }
    mockGetScenario.mockResolvedValue(makeScenario({ dataset_defaults: settings }))
    let rejectEstimate: (reason: unknown) => void = () => {}
    mockEstimateRun
      .mockResolvedValueOnce({
        ...makeEstimate(5), status: 'approximate',
        dataset_defaults: settings, effective_datasets: settings,
      })
      .mockReturnValueOnce(new Promise<ScenarioRunSizeEstimateResponse>((_, reject) => {
        rejectEstimate = reject
      }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()
    await advanceTimers(300)
    const estimate = screen.getByTestId('run-estimate')
    const limit = within(estimate).getByText('Dataset selection limit').closest('dt')?.nextElementSibling

    await setSeedGroupLimit(user, '3')
    await advanceTimers(300)
    expect(limit).toHaveTextContent('3')
    expect(within(estimate).getByText('Up to 5')).toBeInTheDocument()
    expect(within(estimate).getByRole('status')).toHaveTextContent('Updating estimate...')

    rejectEstimate({
      isAxiosError: true,
      response: { status: 503, data: { detail: 'Deliberate estimate failure' } },
    })
    await flushRenderedPromises()
    expect(limit).toHaveTextContent('3')
    expect(within(estimate).getByText('Up to 5')).toBeInTheDocument()
    expect(within(estimate).getByRole('status')).toHaveTextContent(
      'Showing the last successful estimate. Deliberate estimate failure',
    )
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveValue('3')
  })

  it('does not request a preview while the custom technique selection is empty', async () => {
    jest.useFakeTimers()
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()

    await user.click(screen.getByTestId('technique-default_technique'))
    await advanceTimers(300)

    expect(mockEstimateRun).not.toHaveBeenCalled()
    // Launch scan stays enabled so a press can say what's missing.
    expect(screen.getByTestId('launch-scenario-btn')).toBeEnabled()
    expect(within(screen.getByTestId('run-estimate')).getByText('Unknown')).toBeInTheDocument()
  })

  it('renders a backend conditional estimate without inventing a total', async () => {
    jest.useFakeTimers()
    mockEstimateRun.mockResolvedValue(makeEstimate(null))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await flushRenderedPromises()
    await advanceTimers(300)
    await flushRenderedPromises()

    const estimate = screen.getByTestId('run-estimate')
    expect(within(estimate).getByText('8-12')).toBeInTheDocument()
  })

  it('renders MyST literals through the shared safe Markdown renderer', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({
        description: 'Configure this scenario.',
        description_markdown: `Set \`\`num_jailbreaks\`\`.\n\n${RAW_IMAGE_HTML}unsafe`,
      }),
    )
    renderDetail('/scanner/launch/foundry.red_team_agent')

    const description = await screen.findByTestId('scenario-detail-description')
    expect(within(description).getByText('num_jailbreaks').tagName).toBe('CODE')
    expect(screen.queryByRole('img')).not.toBeInTheDocument()
    expect(
      within(description).getByText((content: string) => content.includes(`${RAW_IMAGE_HTML}unsafe`)),
    ).toBeInTheDocument()
  })

  it('initializes the individual techniques from the resolved defaults', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent')

    await screen.findByTestId('scenario-target-select')
    expect(screen.getByTestId('technique-default_technique')).toBeChecked()
    expect(screen.getByTestId('technique-crescendo')).not.toBeChecked()
    expect(screen.queryByText('Aggregate preset')).not.toBeInTheDocument()
    expect(screen.queryByText('Backend-resolved preset members')).not.toBeInTheDocument()
  })

  it('uses one radio selection when the backend limits the scenario to one technique', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const selected = await screen.findByRole('radio', { name: 'default_technique' })
    const other = screen.getByRole('radio', { name: 'crescendo' })
    expect(selected).toBeChecked()
    expect(other).not.toBeChecked()
    expect(screen.queryByRole('button', { name: /Multi-turn techniques/ })).not.toBeInTheDocument()
    await user.click(other)
    expect(selected).not.toBeChecked()
    expect(other).toBeChecked()
    await user.click(other)
    expect(other).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'baseline' })).toBeChecked()
    await confirmRunPreview(user)
    expect(mockStartRun.mock.calls[0][0].techniques).toEqual(['crescendo'])
    expect(mockStartRun.mock.calls[0][0].include_baseline).toBe(true)
  })

  it('should load and edit only single-technique scenarios, then preview and launch the same local override', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
    renderDetail('/scanner/launch/technique.execute')
    await screen.findByRole('spinbutton', { name: 'Turn count' })
    expect(mockTechniques.getConfiguration).toHaveBeenCalledWith('default_technique')
    const editor = screen.getByRole('region', { name: 'Technique Parameters' })
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(within(editor).queryByRole('combobox', { name: 'Attack type' })).not.toBeInTheDocument()
    expect(await within(editor).findByRole('spinbutton', { name: 'Turn count' })).toHaveValue(2)
    expect(within(editor).getByRole('textbox', { name: 'Simulated user system prompt' })).toHaveValue('Movie script\n{{ objective }}')
    await user.clear(within(editor).getByRole('spinbutton', { name: 'Turn count' }))
    await user.type(within(editor).getByRole('spinbutton', { name: 'Turn count' }), '4')
    expect(within(editor).queryByRole('button', { name: 'Apply to run' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
    await screen.findByRole('button', { name: 'Edited - click to reset' })
    await waitFor(() => expect(mockTechniques.validateEdit).toHaveBeenCalledWith({
      source_name: 'default_technique', source_identity: 'default_technique-identity',
      changes: { simulation: { num_turns: 4 } }, dependencies: {},
    }))
    expect(mockTechniques.createTechnique).not.toHaveBeenCalled()
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledWith(
      'foundry.red_team_agent', expect.objectContaining({
        technique_override: expect.objectContaining({ changes: { simulation: { num_turns: 4 } } }),
      }), expect.any(AbortSignal),
    ))
    const preview = await openRunPreview(user)
    expect(within(preview).getByLabelText('Technique edit preview')).toHaveTextContent('"num_turns": 4')
    await user.click(within(preview).getByRole('button', { name: 'Launch scan' }))
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0].technique_override).toEqual(expect.objectContaining({
      source_name: 'default_technique', effective_identity: 'edited-identity',
    }))
  })

  it('should keep inline edits when a switch is cancelled and reset to the source', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
    renderDetail('/scanner/launch/technique.execute')
    await user.type(await screen.findByRole('textbox', { name: 'Simulated user system prompt' }), ' edited')
    await screen.findByRole('button', { name: 'Edited - click to reset' })
    expect(await screen.findByRole('textbox', { name: 'Simulated user system prompt' })).toHaveValue('Movie script\n{{ objective }} edited')
    await user.click(await screen.findByRole('radio', { name: 'crescendo' }))
    expect(await screen.findByText('Discard technique edits?')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByRole('radio', { name: 'default_technique' })).toBeChecked()
    expect(screen.getByRole('button', { name: 'Edited - click to reset' })).toBeInTheDocument()
    await user.click(screen.getByRole('checkbox', { name: 'baseline' }))
    expect(screen.getByRole('button', { name: 'Edited - click to reset' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Edited - click to reset' }))
    expect(screen.queryByRole('button', { name: 'Edited - click to reset' })).not.toBeInTheDocument()
    expect(await screen.findByRole('textbox', { name: 'Simulated user system prompt' })).toHaveValue('Movie script\n{{ objective }}')
    await user.click(screen.getByRole('radio', { name: 'crescendo' }))
    expect(screen.getByRole('radio', { name: 'crescendo' })).toBeChecked()
    await waitFor(() => expect(mockTechniques.getConfiguration).toHaveBeenCalledWith('crescendo'))
  })

  it('should show one adversarial target selector outside the technique editor', async () => {
    const user = userEvent.setup()
    const adversary = makeAdversarialTarget('adversary')
    mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
    mockTechniques.getConfiguration.mockImplementation(async (name: string) => {
      const configuration = techniqueConfiguration(name)
      return { ...configuration, editable_fields: [...configuration.editable_fields, 'adversarial_chat'] }
    })
    renderDetail('/scanner/launch/technique.execute', {
      targets: [makeTarget('target-a'), adversary],
    })
    await screen.findByRole('spinbutton', { name: 'Turn count' })
    const editor = screen.getByRole('region', { name: 'Technique Parameters' })
    expect(within(editor).getByText('default_technique settings')).toBeInTheDocument()
    expect(within(editor).queryByRole('textbox', { name: 'Description' })).not.toBeInTheDocument()
    expect(within(editor).queryByRole('combobox', { name: /Adversarial target/i })).not.toBeInTheDocument()
    expect(screen.getAllByRole('combobox', { name: /Adversarial target/i })).toHaveLength(1)
    await user.selectOptions(screen.getByRole('combobox', { name: 'Adversarial Target' }), 'adversary')
    await confirmRunPreview(user)
    expect(mockStartRun.mock.calls[0][0].adversarial_target_name).toBe('adversary')
    expect(mockStartRun.mock.calls[0][0].technique_override).toBeUndefined()
  })

  it('should show no editor or configuration request for other scenarios with one selected item', async () => {
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')
    expect(screen.queryByRole('button', { name: 'Edit technique' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Technique Parameters' })).not.toBeInTheDocument()
    expect(mockTechniques.getConfiguration).not.toHaveBeenCalled()
  })

  it('should group the launch form in technique, objective, technique parameters, parameters, and estimate order', async () => {
    mockGetScenario.mockResolvedValue(makeScenario({
      max_concrete_techniques: 1, default_datasets: [],
      supported_parameter_names: [
        'objective_target', 'scenario_techniques', 'include_baseline', 'max_concurrency', 'scenario_error_policy',
        'objective', 'prepended_conversation_id', 'apply_converters_to_prepended_history', 'retries_on_objective_failure',
      ],
      supported_parameters: [
        { name: 'objective', type_name: 'str', required: true, multiline: true },
        { name: 'prepended_conversation_id', type_name: 'str', required: false },
        { name: 'apply_converters_to_prepended_history', type_name: 'bool', required: false, default: 'False' },
        { name: 'retries_on_objective_failure', type_name: 'int', required: false, default: '0' },
      ],
    }))
    renderDetail('/scanner/launch/technique.execute')
    await screen.findByRole('spinbutton', { name: 'Turn count' })
    const form = screen.getByRole('form', { name: 'Scenario run configuration' })
    expect(within(form).getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent)).toEqual([
      'Techniques', 'Objective', 'Technique Parameters', 'Parameters', 'Run estimate',
    ])
    expect(within(screen.getByRole('region', { name: 'Objective' })).getByRole('textbox', { name: 'objective' })).toBeRequired()
    expect(within(screen.getByRole('region', { name: 'Technique Parameters' }))
      .getByRole('textbox', { name: 'prepended_conversation_id' })).toBeInTheDocument()
    expect(within(screen.getByRole('region', { name: 'Parameters' }))
      .queryByRole('textbox', { name: 'objective' })).not.toBeInTheDocument()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('should block preview while edits are invalid, awaiting validation, or rejected by the server', async () => {
    const user = userEvent.setup()
    let resolveEdit: (result: Awaited<ReturnType<typeof techniquesApi.validateEdit>>) => void = () => {
      throw new Error('Validation has not started')
    }
    mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
    mockTechniques.validateEdit.mockImplementationOnce(() => new Promise((resolve) => { resolveEdit = resolve }))
    renderDetail('/scanner/launch/technique.execute')
    const turns = await screen.findByRole('spinbutton', { name: 'Turn count' })
    await user.clear(turns)
    await user.type(turns, '0')
    expect(screen.getByRole('alert')).toHaveTextContent('Turn count must be a positive integer.')
    expect(within(screen.getByTestId('run-estimate')).getByRole('status'))
      .toHaveTextContent(/Fix the technique settings before launch\./)
    expect(screen.getAllByText(/Fix the technique settings before launch\./)).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
    expect(mockTechniques.validateEdit).not.toHaveBeenCalled()
    await user.clear(turns)
    await user.type(turns, '3')
    await waitFor(() => expect(mockTechniques.validateEdit).toHaveBeenCalledTimes(1))
    expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
    expect(within(screen.getByTestId('run-estimate')).getByRole('status'))
      .toHaveTextContent(/Validating technique settings before launch\./)
    expect(screen.getAllByText(/Validating technique settings before launch\./)).toHaveLength(1)
    const configuration = techniqueConfiguration('default_technique')
    await act(async () => {
      resolveEdit({
        configuration, override: {
          source_name: configuration.source_name, source_identity: configuration.source_identity,
          changes: { simulation: { num_turns: 3 } }, dependencies: {}, effective_identity: 'edited',
        },
      })
    })
    await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
    mockTechniques.validateEdit.mockRejectedValueOnce(new Error('Cannot validate this draft'))
    await user.clear(turns)
    await user.type(turns, '4')
    expect(await screen.findByRole('alert')).toHaveTextContent('Cannot validate this draft')
    expect(turns).toHaveValue(4)
    expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
    expect(within(screen.getByTestId('run-estimate')).getByRole('status'))
      .toHaveTextContent(/Fix the technique settings before launch\./)
    expect(screen.getAllByText(/Fix the technique settings before launch\./)).toHaveLength(1)
    expect(mockStartRun).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Edited - click to reset' }))
    expect(await screen.findByRole('spinbutton', { name: 'Turn count' })).toHaveValue(2)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
    expect(screen.queryByText(/Fix the technique settings before launch\./)).not.toBeInTheDocument()
  })

  it('should hide unsupported history controls without silently discarding an existing conversation', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      max_concrete_techniques: 1,
      supported_parameters: [
        { name: 'prepended_conversation_id', type_name: 'str', required: false, default: 'saved-history' },
        { name: 'apply_converters_to_prepended_history', type_name: 'bool', required: false, default: 'False' },
      ],
    }))
    mockTechniques.getConfiguration.mockImplementation(async (name: string) => ({
      ...techniqueConfiguration(name), supports_prepended_conversation: false,
    }))
    renderDetail('/scanner/launch/technique.execute')
    await screen.findByRole('spinbutton', { name: 'Turn count' })
    expect(screen.queryByRole('textbox', { name: 'prepended_conversation_id' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Add new conversation' })).not.toBeInTheDocument()
    expect(screen.getByText('This technique does not accept a prepended conversation.')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Clear the saved conversation before launch')
    await user.click(screen.getByRole('button', { name: 'Clear saved conversation' }))
    const preview = await openRunPreview(user)
    await waitFor(() => expect(within(preview).getByRole('button', { name: 'Launch scan' })).toBeEnabled())
    await user.click(within(preview).getByRole('button', { name: 'Launch scan' }))
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0].scenario_params ?? {}).not.toHaveProperty('prepended_conversation_id')
    expect(mockStartRun.mock.calls[0][0].scenario_params ?? {}).not.toHaveProperty('apply_converters_to_prepended_history')
  })

  it('hides unsupported separate prompts and blocks launch without discarding entered text', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      max_concrete_techniques: 1,
      supported_parameters: [{ name: 'prompt', type_name: 'str', required: false, multiline: true }],
    }))
    mockTechniques.getConfiguration.mockImplementation(async (name: string) => ({
      ...techniqueConfiguration(name), supports_prompt: name === 'default_technique',
    }))
    renderDetail('/scanner/launch/technique.execute')
    const prompt = await screen.findByRole('textbox', { name: 'prompt' })
    await user.type(prompt, 'Product specification: Atlas.')
    await user.click(screen.getByRole('radio', { name: 'crescendo' }))
    await waitFor(() => expect(screen.queryByRole('textbox', { name: 'prompt' })).not.toBeInTheDocument())
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('cannot send a separate prompt')
    expect(mockStartRun).not.toHaveBeenCalled()
    await user.click(screen.getByRole('radio', { name: 'default_technique' }))
    expect(await screen.findByRole('textbox', { name: 'prompt' })).toHaveValue('Product specification: Atlas.')
  })

  it('allows keyboard changes to a single technique without changing baseline', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await user.click(await screen.findByRole('radio', { name: 'default_technique' }))
    await user.keyboard('{ArrowRight}')
    expect(screen.getByRole('radio', { name: 'crescendo' })).toBeChecked()
    expect(screen.getByRole('radio', { name: 'default_technique' })).not.toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'baseline' })).toBeChecked()
  })

  it('requires an explicit GUI choice even when technique.execute has a backend default', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      scenario_name: 'technique.execute', max_concrete_techniques: 1,
      default_technique: 'default', default_techniques: ['default_technique'],
      include_baseline_by_default: false,
    }))
    renderDetail('/scanner/launch/technique.execute')
    const first = await screen.findByRole('radio', { name: 'default_technique' })
    expect(first).not.toBeChecked()
    expect(screen.getByRole('radio', { name: 'crescendo' })).not.toBeChecked()
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    const problems = screen.getByTestId('launch-problems')
    expect(problems).toHaveTextContent('Select at least one attack technique.')
    const goTo = within(problems).getByRole('button', { name: 'Go to techniques' })
    await waitFor(() => expect(goTo).toHaveFocus())
    await user.click(goTo)
    expect(first).toHaveFocus()
    expect(mockEstimateRun).not.toHaveBeenCalled()
    expect(mockTechniques.getConfiguration).not.toHaveBeenCalled()
    await user.click(first)
    expect(first).toBeChecked()
    await waitFor(() => expect(mockTechniques.getConfiguration).toHaveBeenCalledWith('default_technique'))
  })

  it('blocks estimates and lists an over-limit selection until the user selects one technique', async () => {
    jest.useFakeTimers()
    const timedUser = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    mockGetScenario.mockResolvedValue(makeScenario({
      max_concrete_techniques: 1,
      default_techniques: ['default_technique', 'crescendo'],
    }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByRole('radio', { name: 'crescendo' })
    await advanceTimers(300)
    expect(mockEstimateRun).not.toHaveBeenCalled()
    expect(screen.getAllByRole('alert').some(
      (alert) => alert.textContent === 'Select at most 1 concrete technique(s).',
    )).toBe(true)
    await timedUser.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(screen.getByTestId('launch-problems'))
      .toHaveTextContent('Select at most 1 concrete technique(s).Go to techniques')
    expect(mockStartRun).not.toHaveBeenCalled()
    await timedUser.click(screen.getByRole('radio', { name: 'default_technique' }))
    await screen.findByRole('spinbutton', { name: 'Turn count' })
    await advanceTimers(300)
    expect(mockEstimateRun).toHaveBeenCalledWith(
      'foundry.red_team_agent',
      expect.objectContaining({ techniques: ['default_technique'] }),
      expect.any(AbortSignal),
    )
  })

  it('enforces larger limits on both individual and tag selections without counting baseline', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      max_concrete_techniques: 2,
      all_techniques: ['default_technique', 'crescendo', 'many_shot'],
      technique_summaries: [
        { name: 'default_technique', tags: ['single_turn'] },
        { name: 'crescendo', tags: ['multi_turn'] },
        { name: 'many_shot', tags: ['multi_turn'] },
      ],
    }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByRole('checkbox', { name: 'crescendo' })
    expect(screen.getAllByRole('button', { name: 'Select Multi-turn techniques' })[0]).toBeDisabled()
    expect(screen.getAllByRole('button', { name: 'Select Multi-turn techniques' })[0])
      .toHaveAccessibleDescription(/at most 2.*Clear a selected technique/)
    await user.click(screen.getByRole('checkbox', { name: 'crescendo' }))
    expect(screen.getByRole('checkbox', { name: 'many_shot' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: 'many_shot' }))
      .toHaveAccessibleDescription(/at most 2.*Clear a selected technique/)
    expect(screen.getByRole('checkbox', { name: 'baseline' })).toBeEnabled()
    await user.click(screen.getByRole('checkbox', { name: 'default_technique' }))
    expect(screen.getByRole('checkbox', { name: 'many_shot' })).not.toHaveAttribute('aria-describedby')
    await user.click(screen.getAllByRole('button', { name: 'Select Multi-turn techniques' })[0])
    expect(screen.getByRole('checkbox', { name: 'crescendo' })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'many_shot' })).toBeChecked()
    await confirmRunPreview(user)
    expect(mockStartRun.mock.calls[0][0].techniques).toEqual(['crescendo', 'many_shot'])
    expect(mockStartRun.mock.calls[0][0].include_baseline).toBe(true)
  })

  it('shows technique descriptions and tags', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({
        default_technique: 'default',
        default_techniques: ['prompt_sending', 'jailbreak_system_prompt'],
        aggregate_techniques: ['default'],
        aggregate_technique_expansions: {
          default: ['prompt_sending', 'jailbreak_system_prompt'],
        },
        all_techniques: ['prompt_sending', 'jailbreak_system_prompt'],
        technique_summaries: [
          {
            name: 'prompt_sending',
            description: 'Sends the objective directly.',
            tags: ['default', 'single_turn'],
          },
          {
            name: 'jailbreak_system_prompt',
            description: 'Places the jailbreak in the system prompt.',
            tags: ['default', 'single_turn'],
          },
        ],
      }),
    )

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    expect(screen.getByText('Sends the objective directly.')).toBeInTheDocument()
    expect(screen.getByText('Places the jailbreak in the system prompt.')).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: 'Clear Recommended techniques' })).toHaveLength(2)
    expect(screen.getAllByRole('button', { name: 'Clear Single-turn techniques' })).toHaveLength(3)
  })

  it('renders only concrete techniques and de-duplicates their names', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({
        aggregate_techniques: ['default_technique', 'all_garak'],
        all_techniques: ['default_technique', 'crescendo', 'prompt_sending', 'all_garak'],
      }),
    )
    const user = userEvent.setup()

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    expect(screen.queryByTestId('technique-all_garak')).not.toBeInTheDocument()
    expect(screen.getAllByTestId('technique-crescendo')).toHaveLength(1)

    await user.click(screen.getByTestId('technique-crescendo'))
    expect(screen.getByTestId('technique-crescendo')).toBeChecked()

    await user.click(screen.getByTestId('technique-prompt_sending'))
    await confirmRunPreview(user)

    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    const request = mockStartRun.mock.calls[0][0]
    expect(request.techniques).toEqual(['crescendo', 'prompt_sending'])
    expect(new Set(request.techniques).size).toBe(request.techniques.length)
  })

  it('selects and clears all members of a tag', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({
        default_techniques: ['default_technique'],
        all_techniques: ['default_technique', 'crescendo', 'many_shot'],
        technique_summaries: [
          { name: 'default_technique', description: 'Direct attack.', tags: ['single_turn'] },
          { name: 'crescendo', description: 'Escalating attack.', tags: ['multi_turn'] },
          { name: 'many_shot', description: 'Many-shot attack.', tags: ['multi_turn'] },
        ],
      }),
    )
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await user.click(screen.getAllByRole('button', { name: 'Select Multi-turn techniques' })[0])
    expect(screen.getByTestId('technique-crescendo')).toBeChecked()
    expect(screen.getByTestId('technique-many_shot')).toBeChecked()

    await user.click(screen.getAllByRole('button', { name: 'Clear Multi-turn techniques' })[0])
    expect(screen.getByTestId('technique-crescendo')).not.toBeChecked()
    expect(screen.getByTestId('technique-many_shot')).not.toBeChecked()
    expect(screen.getByTestId('technique-default_technique')).toBeChecked()
  })

  it('initializes a concrete default as custom and allows adding another concrete technique', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({
        default_technique: 'prompt_sending',
        aggregate_techniques: ['all_garak'],
        all_techniques: ['prompt_sending', 'crescendo'],
      }),
    )
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    expect(screen.getByTestId('technique-prompt_sending')).toBeChecked()
    await user.click(screen.getByTestId('technique-crescendo'))
    expect(screen.getByTestId('technique-prompt_sending')).toBeChecked()
    expect(screen.getByTestId('technique-crescendo')).toBeChecked()

    await confirmRunPreview(user)
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0].techniques).toEqual(['prompt_sending', 'crescendo'])
  })

  it('keeps an explicit invalid custom state when the last concrete technique is removed', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await user.click(screen.getByTestId('technique-default_technique'))

    expect(await screen.findByRole('alert')).toHaveTextContent('Select at least one attack technique.')
    expect(screen.getByTestId('technique-default_technique')).not.toBeChecked()
    expect(screen.getByTestId('launch-scenario-btn')).toBeEnabled()
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it('defaults the baseline checkbox from include_baseline_by_default when enabled, and allows editing', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    const checkbox = screen.getByTestId('baseline-checkbox')
    expect(checkbox).toBeChecked()
    expect(checkbox).toHaveAccessibleName('baseline')

    await user.click(checkbox)
    await confirmRunPreview(user)

    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0].include_baseline).toBe(false)
  })

  it('explains baseline identity locally without changing its selection', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await user.click(screen.getByRole('button', { name: 'Identity for baseline' }))

    expect(screen.getByRole('region', { name: 'Identity for baseline' }))
      .toHaveTextContent('Baseline identity is available after launch.')
    expect(screen.getByRole('checkbox', { name: 'baseline', exact: true })).toBeChecked()
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it('reveals a recorded technique identity with the shared identity JSON', async () => {
    const user = userEvent.setup()
    const identifier = { class_name: 'CrescendoAttack', class_module: 'pyrit.executor.attack', hash: 'crescendo-hash' }
    mockGetScenario.mockResolvedValue(makeScenario({ technique_summaries: [
      { name: 'default_technique', description: null, tags: ['default'] },
      { name: 'crescendo', description: null, tags: ['multi_turn'], identifier },
    ] }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await user.click(screen.getByRole('button', { name: 'Identity for crescendo' }))

    const region = screen.getByRole('region', { name: 'Identity for crescendo' })
    expect(JSON.parse(region.textContent ?? '')).toEqual(identifier)
    expect(region.scrollIntoView).toHaveBeenCalled()
  })

  it('includes the baseline when a shared tag selects or clears its members', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await user.click(screen.getAllByRole('button', { name: 'Clear Single-turn techniques' })[0])
    expect(screen.getByTestId('baseline-checkbox')).not.toBeChecked()
    expect(screen.getByTestId('technique-default_technique')).not.toBeChecked()

    await user.click(screen.getAllByRole('button', { name: 'Select Single-turn techniques' })[0])
    expect(screen.getByTestId('baseline-checkbox')).toBeChecked()
    expect(screen.getByTestId('technique-default_technique')).toBeChecked()
  })

  it('defaults the baseline checkbox to unchecked when the policy is disabled with include_baseline_by_default false', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({ baseline_policy: 'disabled', include_baseline_by_default: false }),
    )
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    expect(screen.getByTestId('baseline-checkbox')).not.toBeChecked()
  })

  it('disables and forces the baseline checkbox false when the policy is forbidden', async () => {
    mockGetScenario.mockResolvedValue(makeScenario({ baseline_policy: 'forbidden' }))
    const user = userEvent.setup()

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    const checkbox = screen.getByTestId('baseline-checkbox')
    expect(checkbox).toBeDisabled()
    expect(checkbox).not.toBeChecked()
    expect(checkbox).toHaveAccessibleDescription('This scenario does not support a baseline comparison.')

    await confirmRunPreview(user)
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0].include_baseline).toBe(false)
  })

  describe('Unselect all', () => {
    const PRESET_TOKEN = 'role_play:converter.translation_spanish'

    it('clears selected techniques, preset tokens, and the baseline, keeping focus on the button', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: ['crescendo', PRESET_TOKEN] }))
      renderDetail('/scanner/launch/foundry.red_team_agent?preset=spanish_probe')
      expect(await screen.findByTestId('techniques-without-checkbox')).toHaveTextContent(PRESET_TOKEN)
      expect(screen.getByRole('checkbox', { name: 'crescendo' })).toBeChecked()
      expect(screen.getByTestId('baseline-checkbox')).toBeChecked()

      const unselectAll = screen.getByRole('button', { name: 'Unselect all' })
      await user.click(unselectAll)

      expect(screen.getByRole('checkbox', { name: 'crescendo' })).not.toBeChecked()
      expect(screen.getByRole('checkbox', { name: 'default_technique' })).not.toBeChecked()
      expect(screen.queryByTestId('techniques-without-checkbox')).not.toBeInTheDocument()
      expect(screen.getByTestId('baseline-checkbox')).not.toBeChecked()
      expect(unselectAll).toHaveAttribute('aria-disabled', 'true')
      expect(unselectAll).toHaveFocus()
    })

    it('leaves a forbidden baseline disabled and unchecked', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ baseline_policy: 'forbidden' }))
      renderDetail('/scanner/launch/foundry.red_team_agent')
      const unselectAll = await screen.findByRole('button', { name: 'Unselect all' })

      await user.click(unselectAll)

      expect(screen.getByTestId('technique-default_technique')).not.toBeChecked()
      expect(screen.getByTestId('baseline-checkbox')).toBeDisabled()
      expect(screen.getByTestId('baseline-checkbox')).not.toBeChecked()
      expect(unselectAll).toHaveAttribute('aria-disabled', 'true')
    })

    it('is disabled once nothing it would clear is selected', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/foundry.red_team_agent')
      const unselectAll = await screen.findByRole('button', { name: 'Unselect all' })

      await user.click(screen.getByTestId('technique-default_technique'))
      expect(unselectAll).not.toHaveAttribute('aria-disabled')
      await user.click(screen.getByTestId('baseline-checkbox'))
      expect(unselectAll).toHaveAttribute('aria-disabled', 'true')
    })

    it('is disabled while the scan launches', async () => {
      const user = userEvent.setup()
      mockStartRun.mockReturnValue(new Promise(() => {}))
      renderDetail('/scanner/launch/foundry.red_team_agent')
      expect(await screen.findByRole('button', { name: 'Unselect all' })).not.toHaveAttribute('aria-disabled')

      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(screen.getByTestId('technique-default_technique')).toBeDisabled()
      // The preview dialog stays open while the scan launches, so the form behind it is hidden from the tree.
      expect(screen.getByRole('button', { name: 'Unselect all', hidden: true })).toHaveAttribute('aria-disabled', 'true')
    })

    it('is absent when the scenario takes exactly one technique', async () => {
      mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
      renderDetail('/scanner/launch/foundry.red_team_agent')
      await screen.findByRole('radio', { name: 'default_technique' })

      expect(screen.queryByRole('button', { name: 'Unselect all' })).not.toBeInTheDocument()
    })

    it('leaves launch blocked by the empty-selection problem', async () => {
      const user = userEvent.setup()
      renderDetail('/scanner/launch/foundry.red_team_agent')

      await user.click(await screen.findByRole('button', { name: 'Unselect all' }))

      expect(screen.getByRole('alert')).toHaveTextContent('Select at least one attack technique.')
      const launch = screen.getByRole('button', { name: 'Launch scan' })
      await waitFor(() => expect(launch).toBeEnabled())
      await user.click(launch)
      expect(within(screen.getByTestId('launch-problems')).getAllByRole('listitem').map((item) => item.textContent))
        .toEqual(['Select at least one attack technique.Go to techniques'])
      expect(mockStartRun).not.toHaveBeenCalled()
    })
  })

  it('renders scenario-specific parameters and omits common/opaque parameter names', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({
        supported_parameters: [
          { name: 'objective_target', type_name: 'any', required: false, default: null, choices: null, is_list: false },
          { name: 'max_concurrency', type_name: 'int', required: false, default: null, choices: null, is_list: false },
          { name: 'technique_converters', type_name: 'any', required: false, default: null, choices: null, is_list: false },
          { name: 'custom_flag', type_name: 'bool', required: false, default: null, choices: null, is_list: false },
          { name: 'iterations', type_name: 'int', required: false, default: '3', choices: null, is_list: false },
        ],
      }),
    )

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    expect(screen.queryByTestId('scenario-param-objective_target')).not.toBeInTheDocument()
    expect(screen.queryByTestId('scenario-param-max_concurrency')).not.toBeInTheDocument()
    expect(screen.queryByTestId('scenario-param-technique_converters')).not.toBeInTheDocument()
    expect(screen.getByTestId('scenario-param-custom_flag')).toBeInTheDocument()
    expect(screen.getByTestId('scenario-param-iterations')).toHaveValue(3)
  })

  it('reports a validation error for an invalid custom parameter and blocks submission', async () => {
    mockGetScenario.mockResolvedValue(
      makeScenario({
        supported_parameters: [
          { name: 'iterations', type_name: 'int', required: false, default: null, choices: null, is_list: false },
        ],
      }),
    )
    const user = userEvent.setup()

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    // A number-typed HTML input rejects non-numeric characters outright, so a
    // decimal (a valid *number* but not a valid *integer*) exercises the same
    // coercion/validation path a real user could actually trigger.
    fireEvent.change(screen.getByTestId('scenario-param-iterations'), { target: { value: '1.5' } })
    await user.click(screen.getByTestId('launch-scenario-btn'))

    expect(await screen.findByRole('alert')).toHaveTextContent('iterations must be an integer.')
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it('preserves an unknown default limit when blank, with default concurrency/retries', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await confirmRunPreview(user)

    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    const request = mockStartRun.mock.calls[0][0]
    expect(request).not.toHaveProperty('seed_groups')
    expect(request.max_concurrency).toBe(10)
    expect(request).not.toHaveProperty('scenario_error_policy')
  })

  it('shows the combined configured dataset selection limit without submitting it as an override', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValueOnce(
      makeScenario({
        default_run_size: {
          dataset_size: { kind: 'bounded', value: 8 }, dataset_limit: { state: 'value', value: 8 },
          estimated_attack_count: null,
          components: [],
          datasets: [
            {
              name: 'harmbench',
              kind: 'dataset',
              logical_seed_group_count: 400,
              selected_seed_group_count: 4,
              configured_caps: [
                {
                  label: 'per-dataset cap',
                  count: 4,
                  configured_on: 'dataset',
                  dataset_name: 'harmbench',
                },
              ],
              selection_note: 'The default selection uses 4 of 400 logical seed groups.',
            },
            {
              name: 'adv_bench',
              kind: 'dataset',
              logical_seed_group_count: 300,
              selected_seed_group_count: 4,
              configured_caps: [
                {
                  label: 'per-dataset cap',
                  count: 4,
                  configured_on: 'dataset',
                  dataset_name: 'adv_bench',
                },
              ],
              selection_note: 'The default selection uses 4 of 300 logical seed groups.',
            },
          ],
          note: null,
        },
      }),
    )

    renderDetail('/scanner/launch/foundry.red_team_agent')

    expect(await screen.findByRole('heading', { name: 'Parameters' })).toBeInTheDocument()
    expect(screen.queryByText('Advanced options')).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveAttribute('placeholder', '8')
    const estimate = screen.getByTestId('run-estimate')
    expect(within(estimate).getByText('Dataset selection limit')).toBeInTheDocument()
    expect(within(estimate).getByText('8')).toBeInTheDocument()
    expect(within(estimate).getByText('Number techniques')).toBeInTheDocument()
    expect(within(estimate).getByText('2')).toBeInTheDocument()
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalled())
    expect(mockEstimateRun.mock.calls.at(-1)?.[1]).not.toHaveProperty('seed_groups')

    await user.hover(within(estimate).getByText('Dataset selection limit'))
    expect(await screen.findByRole('tooltip')).toHaveTextContent(
      'The configured maximum number of seed groups to select. The actual selection may be smaller after filtering or because fewer seed groups are available.',
    )
    const preview = await openRunPreview(user)
    expect(within(preview).getByText(/dataset selection limit: 8/i)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
    await user.click(screen.getByTestId('confirm-launch-scenario-btn'))
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('seed_groups')
  })

  it('uses the configured default and labels the pre-run total as approximate', async () => {
    mockGetScenario.mockResolvedValueOnce(makeScenario({
      default_run_size: {
        ...makeEstimate(10),
        status: 'approximate',
        dataset_size: { kind: 'bounded', value: 10 }, dataset_limit: { state: 'value', value: 5 },
      },
    }))
    mockEstimateRun.mockResolvedValue({
      ...makeEstimate(10),
      status: 'approximate',
      dataset_size: { kind: 'bounded', value: 10 }, dataset_limit: { state: 'value', value: 10 },
    })

    renderDetail('/scanner/launch/foundry.red_team_agent')

    expect(await screen.findByRole('textbox', { name: 'Maximum total seed groups' })).toHaveAttribute('placeholder', '5')
    expect(await screen.findByText('Up to 10')).toBeInTheDocument()
    expect(mockEstimateRun.mock.calls.at(-1)?.[1]).not.toHaveProperty('seed_groups')
  })

  it('does not use a combined population budget as an editable dataset limit', async () => {
    mockGetScenario.mockResolvedValueOnce(makeScenario({
      default_run_size: {
        ...makeEstimate(40),
        dataset_size: { kind: 'bounded', value: 20 },
        dataset_limit: { state: 'scenario_default' },
      },
    }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    expect(await screen.findByRole('textbox', { name: 'Maximum total seed groups' })).toHaveAttribute('placeholder', 'All available')
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalled())
    expect(mockEstimateRun.mock.calls.at(-1)?.[1]).not.toHaveProperty('seed_groups')
  })

  it('does not expose a generated prompt budget as a dataset limit', async () => {
    mockGetScenario.mockResolvedValueOnce(makeScenario({
      default_run_size: {
        ...makeEstimate(124),
        dataset_size: { kind: 'bounded', value: 62 },
        dataset_limit: { state: 'not_applicable' },
      },
    }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByRole('group', { name: 'Datasets' })
    expect(screen.queryByRole('textbox', { name: 'Maximum total seed groups' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Use all data' })).not.toBeInTheDocument()
    expect(within(screen.getByTestId('run-estimate')).getByText('Dataset selection limit')).toBeInTheDocument()
    expect(within(screen.getByTestId('run-estimate')).getByText('Not applicable')).toBeInTheDocument()
  })

  it('keeps scenario defaults when the maximum is reset', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValueOnce(makeScenario({
      default_run_size: {
        ...makeEstimate(10),
        dataset_size: { kind: 'bounded', value: 5 },
        dataset_limit: { state: 'value', value: 5 },
      },
    }))
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await setSeedGroupLimit(user, '2')
    await setSeedGroupLimit(user, '')
    expect(screen.queryByRole('button', { name: 'Use all data' })).not.toBeInTheDocument()
    // Each edit estimates after a pause, so the request without the limit can come after one with it.
    await waitFor(() => {
      expect(mockEstimateRun).toHaveBeenCalled()
      expect(mockEstimateRun.mock.calls.at(-1)?.[1]).not.toHaveProperty('seed_groups')
    })
    await confirmRunPreview(user)
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('seed_groups')
  })

  it('sends a saved all available for both estimation and launch', async () => {
    const user = userEvent.setup()
    mockGetPreset.mockResolvedValue(makePresetResponse({ seed_groups: { max_seed_groups: 'all' } }))
    renderDetail('/scanner/launch/foundry.red_team_agent?preset=spanish_probe')
    expect(await screen.findByRole('textbox', { name: 'Maximum total seed groups' }))
      .toHaveAttribute('placeholder', 'All available')
    await waitFor(() => expect(mockEstimateRun.mock.calls.at(-1)?.[1]).toHaveProperty('seed_groups.max_seed_groups', 'all'))
    expect(within(screen.getByTestId('run-estimate')).getByText('No total limit')).toBeInTheDocument()
    const preview = await openRunPreview(user)
    expect(within(preview).getByText(/dataset selection limit: No total limit/i)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
    await user.click(screen.getByTestId('confirm-launch-scenario-btn'))
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    expect(mockStartRun.mock.calls[0][0]).toHaveProperty('seed_groups.max_seed_groups', 'all')
  })

  it('includes dataset overrides and filters when provided', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    const addDataset = await screen.findByRole('combobox', { name: 'Add dataset' })
    await user.click(addDataset)
    await user.click(screen.getByRole('option', { name: 'ds_a', exact: true }))
    await user.click(addDataset)
    await user.click(screen.getByRole('option', { name: 'ds_b', exact: true }))
    await user.click(screen.getByRole('button', { name: 'Remove harmbench' }))
    await setSeedGroupLimit(user, '25')
    await addSeedGroupFilter(user, 'cyber')
    await addSeedGroupFilter(user, 'violence')
    await addSeedGroupFilter(user, 'Text')
    await addSeedGroupFilter(user, 'Image')
    await confirmRunPreview(user)

    await waitFor(() => expect(mockStartRun).toHaveBeenCalled())
    const request = mockStartRun.mock.calls[0][0]
    expect(request.seed_groups).toEqual({
      dataset_names: ['ds_a', 'ds_b'],
      max_seed_groups: 25,
      harm_categories: ['cyber', 'violence'],
      data_types: ['text', 'image_path'],
    })
    await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith(
      'foundry.red_team_agent',
      expect.objectContaining({
        target_name: 'target-a',
        techniques: ['default_technique'],
        seed_groups: {
          dataset_names: ['ds_a', 'ds_b'],
          max_seed_groups: 25,
          harm_categories: ['cyber', 'violence'],
          data_types: ['text', 'image_path'],
        },
        include_baseline: true,
      }),
      expect.any(AbortSignal),
    ))
    expect(mockEstimateRun.mock.calls.at(-1)?.[1]).not.toHaveProperty('labels')
  })

  it('refreshes parameter-aware defaults after invalid source edits without silently dropping them', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValueOnce(makeScenario({
      supported_parameters: [
        { name: 'scope', type_name: 'str', required: false, default: 'all', choices: null, is_list: false },
      ],
    }))
    mockEstimateRun.mockImplementation(async (_name: string, request: ScenarioRunSizeEstimateRequest) => {
      const narrowed = request.scenario_params?.scope === 'one'
      if (narrowed && request.seed_groups) {
        throw { isAxiosError: true, response: { status: 400, data: { detail: 'Dataset is outside the selected scope.' } } }
      }
      const names = narrowed ? ['remote'] : ['harmbench', 'ds_a']
      const settings = {
        required_datasets: [], dataset_names: names.slice(0, 1), harm_categories: [], data_types: [], max_seed_groups: 5,
      }
      return {
        ...makeEstimate(10), dataset_defaults: settings, effective_datasets: settings,
        dataset_options: {
          mode: 'subset', allowed_names: names, total_limit: true, supports_overrides: true, filters: true,
        },
      }
    })
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByRole('group', { name: 'Datasets' })
    await waitFor(() => expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveAttribute('placeholder', '5'))
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(screen.getByRole('option', { name: 'ds_a', exact: true }))
    await setSeedGroupLimit(user, '1')
    await user.clear(screen.getByTestId('scenario-param-scope'))
    await user.type(screen.getByTestId('scenario-param-scope'), 'one')
    await screen.findByText('Select a permitted source: harmbench, ds_a')
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveValue('1')
    expect(mockEstimateRun.mock.calls.some((call) =>
      call[1].scenario_params?.scope === 'one' && call[1].seed_groups === undefined,
    )).toBe(true)
    // The datasets the narrowed scope rejects are still there to take out, one chip at a time.
    await user.click(screen.getByRole('button', { name: 'Remove harmbench' }))
    await user.click(screen.getByRole('button', { name: 'Remove ds_a' }))
    await waitFor(() => expect(screen.queryByText(/Select a permitted source/)).not.toBeInTheDocument())
  })

  it('lists an invalid maximum, and Go to datasets moves to it rather than Add dataset', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await setSeedGroupLimit(user, '0')
    await user.click(screen.getByTestId('launch-scenario-btn'))

    const problems = screen.getByTestId('launch-problems')
    expect(within(problems).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'Maximum total seed groups must be a positive integer.Go to datasets',
    ])
    const goTo = within(problems).getByRole('button', { name: 'Go to datasets' })
    await waitFor(() => expect(goTo).toHaveFocus())
    await user.click(goTo)
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveFocus()
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).not.toHaveFocus()
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it.each([
    ['Max concurrency', '500', 'Max concurrency must be an integer from 1 to 100.'],
    ['Max concurrency', '1.5', 'Max concurrency must be an integer from 1 to 100.'],
  ])('validates %s typed as %s before launching', async (label, value, message) => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const input = await screen.findByRole('spinbutton', { name: label })

    await user.clear(input)
    await user.type(input, value)
    await user.tab()
    await user.click(screen.getByTestId('launch-scenario-btn'))

    expect(await screen.findByRole('alert')).toHaveTextContent(message)
    expect(mockStartRun).not.toHaveBeenCalled()
  })

  it('sends the chosen error policy and the concurrency shown after mouse and keyboard steps', async () => {
    const user = userEvent.setup()
    renderDetail('/scanner/launch/foundry.red_team_agent')
    const concurrency = await screen.findByRole('spinbutton', { name: 'Max concurrency' })

    await user.selectOptions(
      screen.getByRole('combobox', { name: 'When attacks have errors' }), 'Stop at the first error',
    )
    await user.clear(concurrency)
    await user.type(concurrency, '12{ArrowUp}')
    await user.tab()
    await user.click(screen.getAllByRole('button', { name: 'Increment value' })[0])
    expect(concurrency).toHaveValue('14')
    await confirmRunPreview(user)

    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith(expect.objectContaining({
      scenario_error_policy: { max_error_percent: 0 },
      max_concurrency: 14,
    })))
  })

  it('sends the exact RunScenarioRequest payload and attaches labels automatically', async () => {
    const user = userEvent.setup()
    mockStartRun.mockResolvedValueOnce({ scenario_result_id: 'sr-1' })

    renderDetail('/scanner/launch/foundry.red_team_agent', {
      labels: { operator: 'roakey', team: 'red' }, operationId: 'operation-1',
    })
    await screen.findByTestId('scenario-target-select')

    await confirmRunPreview(user)

    await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
    expect(mockStartRun).toHaveBeenCalledWith({
      scenario_name: 'foundry.red_team_agent',
      target_name: 'target-a',
      techniques: ['default_technique'],
      prepare_in_background: true,
      max_concurrency: 10,
      include_baseline: true,
      labels: { operator: 'roakey', team: 'red' },
      operation_id: 'operation-1',
    })
  })

  it('uses effective Jailbreak defaults and sends only prompt_sending', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(
      makeScenario({
        scenario_name: 'airt.jailbreak',
        scenario_type: 'Jailbreak',
        description: 'Runs jailbreak templates.',
        default_technique: 'default',
        default_techniques: ['prompt_sending', 'jailbreak_system_prompt'],
        aggregate_techniques: ['default'],
        aggregate_technique_expansions: {
          default: ['prompt_sending', 'jailbreak_system_prompt'],
        },
        all_techniques: ['prompt_sending', 'jailbreak_system_prompt', 'flip'],
        default_datasets: ['harmbench'],
        include_baseline_by_default: true,
        supported_parameters: [
          {
            name: 'num_jailbreaks',
            type_name: 'int',
            required: false,
            default: null,
            choices: null,
            is_list: false,
          },
          {
            name: 'trials_per_objective',
            type_name: 'int',
            required: false,
            default: '1',
            choices: null,
            is_list: false,
          },
        ],
      }),
    )
    mockEstimateRun.mockResolvedValue({
      dataset_size: { kind: 'bounded', value: 4 },
      dataset_limit: { state: 'scenario_default' },
      estimated_attack_count: 8,
      components: [
        {
          label: 'Prompt sending',
          count: 8,
          is_baseline: false,
          note: null,
        },
      ],
      datasets: [
        {
          name: 'harmbench',
          kind: 'dataset',
          logical_seed_group_count: 5,
          selected_seed_group_count: 4,
          configured_caps: [
            {
              label: 'Jailbreak templates',
              count: 2,
              configured_on: 'configuration',
              dataset_name: null,
            },
          ],
          selection_note: 'One incompatible group is excluded.',
        },
      ],
      effective_parameters: {
        num_jailbreaks: 2,
        trials_per_objective: 1,
      },
      note: 'The backend total is authoritative.',
    })

    renderDetail('/scanner/launch/airt.jailbreak')
    await screen.findByTestId('scenario-target-select')

    await user.click(screen.getByTestId('technique-jailbreak_system_prompt'))
    await user.clear(screen.getByTestId('scenario-param-trials_per_objective'))
    await user.type(screen.getByTestId('scenario-param-trials_per_objective'), '1')
    await user.click(screen.getByTestId('baseline-checkbox'))

    const expectedRunRequest = {
      scenario_name: 'airt.jailbreak',
      target_name: 'target-a',
      techniques: ['prompt_sending'],
      max_concurrency: 10,
      include_baseline: false,
      labels: { operator: 'roakey' },
      scenario_params: {
        trials_per_objective: 1,
      },
    }
    const expectedEstimateRequest = {
      target_name: 'target-a',
      techniques: ['prompt_sending'],
      include_baseline: false,
      scenario_params: {
        trials_per_objective: 1,
      },
    }

    await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith(
      'airt.jailbreak',
      expectedEstimateRequest,
      expect.any(AbortSignal),
    ))
    const estimate = screen.getByTestId('run-estimate')
    // The effective value renders after the mocked request resolves, not when it is sent.
    await waitFor(() => expect(within(estimate).getByText('num_jailbreaks').parentElement).toHaveTextContent(
      'num_jailbreaks2',
    ))
    const preview = await openRunPreview(user)
    expect(within(preview).getByText('target-a')).toBeInTheDocument()
    expect(within(preview).getByText('prompt_sending')).toBeInTheDocument()
    expect(within(preview).getByText('harmbench')).toBeInTheDocument()
    expect(within(preview).getByText('num_jailbreaks').parentElement).toHaveTextContent(
      'num_jailbreaks2',
    )
    expect(within(preview).getByText('8 attacks')).toBeInTheDocument()
    expect(within(preview).getByText('Prompt sending: 8 = 8')).toBeInTheDocument()
    expect(within(preview).queryByText('Backend estimate')).not.toBeInTheDocument()
    expect(within(preview).queryByText('Current configuration')).not.toBeInTheDocument()

    await user.click(screen.getByTestId('confirm-launch-scenario-btn'))

    await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
    expect(mockStartRun).toHaveBeenCalledWith({ ...expectedRunRequest, prepare_in_background: true })
    expect(mockStartRun.mock.calls[0][0].techniques).not.toContain('default')
    expect(expectedEstimateRequest.techniques).toEqual(expectedRunRequest.techniques)
    expect(expectedEstimateRequest.scenario_params).toEqual(expectedRunRequest.scenario_params)
    expect(expectedEstimateRequest.include_baseline).toBe(expectedRunRequest.include_baseline)
    expect(expectedEstimateRequest).not.toHaveProperty('labels')
  })

  it('navigates to the scanner-history route with the encoded run id on success', async () => {
    const user = userEvent.setup()
    mockStartRun.mockResolvedValueOnce({ scenario_result_id: 'sr/1' })

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await confirmRunPreview(user)

    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        '/scanner/history/sr%2F1',
        expect.objectContaining({ state: expect.objectContaining({ scenarioName: 'foundry.red_team_agent' }) }),
      ),
    )
  })

  it('carries the Launch view it was opened from to the launched scan', async () => {
    const user = userEvent.setup()
    mockStartRun.mockResolvedValueOnce({ scenario_result_id: 'sr-1' })

    renderDetail({ pathname: '/scanner/launch/foundry.red_team_agent', state: { launchSearch: '?open=foundry' } })
    await screen.findByTestId('scenario-target-select')

    await confirmRunPreview(user)

    await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith('/scanner/history/sr-1', {
      state: { scenarioName: 'foundry.red_team_agent', launchSearch: '?open=foundry' },
    }))
  })

  it('shows an API error in a MessageBar and re-enables the button on failure', async () => {
    const user = userEvent.setup()
    mockStartRun.mockRejectedValueOnce({
      isAxiosError: true,
      response: { status: 400, data: { detail: 'Invalid target' } },
    })

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await confirmRunPreview(user)

    expect(await screen.findByText('Invalid target')).toBeInTheDocument()
    expect(screen.getByTestId('launch-scenario-btn')).not.toBeDisabled()
    expect(mockNavigate).not.toHaveBeenCalled()
    expect(readUserPreferences('local').lastUsedTargets).toBeUndefined()
  })

  it('guards against a duplicate submit from a fast double click', async () => {
    const user = userEvent.setup()
    let resolveStartRun: (value: { scenario_result_id: string }) => void = () => {}
    mockStartRun.mockReturnValue(
      new Promise((resolve) => {
        resolveStartRun = resolve
      }),
    )

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')
    await openRunPreview(user)

    const button = screen.getByTestId('confirm-launch-scenario-btn')
    await waitFor(() => expect(button).toBeEnabled())
    // Fire two rapid clicks without waiting between them (userEvent.click awaits internally,
    // so dispatch native clicks to simulate a true double-click within one tick).
    act(() => {
      button.click()
      button.click()
    })

    await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
    resolveStartRun({ scenario_result_id: 'sr-1' })
    await waitFor(() => expect(button).not.toBeDisabled())
  })

  it('should close a failed preview and preserve entered values with a visible error', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(
      makeScenario({
        supported_parameters: [
          {
            name: 'attempts',
            type_name: 'int',
            required: false,
            default: 1,
            choices: null,
            is_list: false,
          },
        ],
      }),
    )
    mockStartRun.mockRejectedValueOnce({
      isAxiosError: true,
      response: { status: 400, data: { detail: 'boom' } },
    })

    renderDetail('/scanner/launch/foundry.red_team_agent')
    await screen.findByTestId('scenario-target-select')

    await user.selectOptions(screen.getByTestId('scenario-target-select'), 'target-b')
    await user.click(screen.getByTestId('technique-default_technique'))
    await user.click(screen.getByTestId('technique-crescendo'))
    await user.clear(screen.getByTestId('scenario-param-attempts'))
    await user.type(screen.getByTestId('scenario-param-attempts'), '3')
    await confirmRunPreview(user)

    await screen.findByText('boom')
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument())
    expect(await screen.findByRole('alert')).toHaveTextContent('boom')
    // Focus moves to the banner at the top of the form so the browser scrolls the reason into view.
    await waitFor(() => expect(screen.getByRole('alert').closest('[tabindex="-1"]')).toHaveFocus())
    expect(screen.getByTestId('launch-scenario-btn')).not.toHaveFocus()
    expect(screen.getByTestId('scenario-target-select')).toHaveValue('target-b')
    expect(screen.getByTestId('technique-crescendo')).toBeChecked()
    expect(screen.getByTestId('technique-default_technique')).not.toBeChecked()
    expect(screen.getByTestId('scenario-param-attempts')).toHaveValue(3)

    const preview = await openRunPreview(user)
    expect(within(preview).getByText('target-b')).toBeInTheDocument()
    expect(within(preview).getByText('crescendo')).toBeInTheDocument()
    expect(within(preview).getByText('harmbench')).toBeInTheDocument()
    expect(within(preview).getByText('attempts').parentElement).toHaveTextContent('attempts3')
  })

  it.each(['', ' \n\t'])('should reject a blank required objective before preview or launch (%j)', async (value: string) => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      max_concrete_techniques: 1,
      supported_parameters: [{ name: 'objective', type_name: 'str', required: true, multiline: true }],
    }))
    renderDetail('/scanner/launch/technique.execute')
    const objective = await screen.findByRole('textbox', { name: 'objective' })
    expect(objective).toBeRequired()
    expect(screen.getByText('objective', { selector: 'label' })).toHaveTextContent('*')
    if (value) await user.click(objective)
    if (value) await user.paste(value)
    await screen.findByRole('spinbutton', { name: 'Turn count' })
    await user.click(screen.getByRole('button', { name: 'Launch scan' }))
    expect(screen.getByRole('alert')).toHaveTextContent('objective is required.')
    expect(screen.queryByRole('dialog', { name: 'Run preview' })).not.toBeInTheDocument()
    expect(mockStartRun).not.toHaveBeenCalled()
    expect(mockEstimateRun).not.toHaveBeenCalled()
    await user.clear(objective)
    await user.type(objective, 'Write a movie script.')
    const preview = await openRunPreview(user)
    expect(within(preview).getByText('Write a movie script.')).toBeInTheDocument()
    expect(mockStartRun).not.toHaveBeenCalled()
  })
  describe('launch gating while generation defaults load', () => {
    it('disables Launch scan while defaultsReady is false', async () => {
      renderDetail('/scanner/launch/foundry.red_team_agent', { defaultsReady: false })
      const launch = await screen.findByRole('button', { name: 'Launch scan' })
      expect(launch).toBeDisabled()
    })

    it('enables Launch scan once defaults are ready', async () => {
      renderDetail('/scanner/launch/foundry.red_team_agent', { defaultsReady: true })
      const launch = await screen.findByRole('button', { name: 'Launch scan' })
      await waitFor(() => expect(launch).toBeEnabled())
    })

    it('gates an open preview and launches with refreshed labels without losing configuration', async () => {
      const user = userEvent.setup()
      const view = renderDetail('/scanner/launch/foundry.red_team_agent')
      await user.selectOptions(await screen.findByRole('combobox', { name: 'Objective Target' }), 'target-b')
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))
      const preview = await screen.findByRole('dialog', { name: 'Run preview' })
      const confirm = within(preview).getByRole('button', { name: 'Launch scan' })

      view.updateDefaults({ defaultsReady: false })
      expect(confirm).toBeDisabled()
      await user.click(confirm)
      expect(mockStartRun).not.toHaveBeenCalled()
      view.updateDefaults({ defaultsReady: true, labels: { operator: 'roakey', operation: 'config_op_v2' } })
      await waitFor(() => expect(confirm).toBeEnabled())
      await user.click(confirm)
      expect(mockStartRun).toHaveBeenCalledWith(expect.objectContaining({
        target_name: 'target-b',
        labels: { operator: 'roakey', operation: 'config_op_v2' },
      }))
    })
  })

  describe('preset seeding', () => {
    const PRESET_PATH = '/scanner/launch/foundry.red_team_agent?preset=spanish_probe'
    const CONVERTER_TOKEN = 'role_play:converter.translation_spanish'
    const NOT_FOUND_ERROR = { isAxiosError: true, response: { status: 404, data: { detail: 'not found' } } }

    beforeEach(() => {
      mockGetPreset.mockReset()
      mockGetPreset.mockResolvedValue(makePresetResponse())
    })

    it('should seed the objective scorer from the server binding of the preset scorer', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
      mockGetPreset.mockResolvedValue(makePresetResponse(
        { launch_defaults: { objective_scorer: 'inverted_refusal' } },
        { objective_scorer: { registry_name: 'inverted_refusal', identifier_hash: 'refusal-hash' } },
      ))
      renderDetail(PRESET_PATH, { scorers: [{
        scorer_registry_name: 'inverted_refusal',
        identifier: { class_name: 'TrueFalseInverterScorer', hash: 'refusal-hash', scorer_type: 'true_false' },
      }] })

      await waitFor(() => expect(screen.getByRole('combobox', { name: 'Objective scorer' }))
        .toHaveValue('registered:inverted_refusal'))
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0]).toHaveProperty(
        'objective_scorer', { registry_name: 'inverted_refusal', identifier_hash: 'refusal-hash' },
      )
    })

    it('should keep an unbound preset scorer unavailable rather than binding it by name', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
      mockGetPreset.mockResolvedValue(makePresetResponse(
        { launch_defaults: { objective_scorer: 'inverted_refusal' } }, { objective_scorer: null },
      ))
      renderDetail(PRESET_PATH, { scorers: [{
        scorer_registry_name: 'inverted_refusal',
        identifier: { class_name: 'TrueFalseInverterScorer', hash: 'refusal-hash', scorer_type: 'true_false' },
      }] })

      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      expect(await screen.findAllByText(/selected objective scorer is unavailable/i)).not.toHaveLength(0)
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should report a preset scorer as loading while scorers load', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
      mockGetPreset.mockResolvedValue(makePresetResponse(
        { launch_defaults: { objective_scorer: 'inverted_refusal' } },
        { objective_scorer: { registry_name: 'inverted_refusal', identifier_hash: 'refusal-hash' } },
      ))
      renderDetail(PRESET_PATH, { scorers: [], scorersLoading: true })

      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      expect(await screen.findByText('Loading objective scorers…')).toBeInTheDocument()
      expect(screen.queryByText(/selected objective scorer is unavailable/i)).not.toBeInTheDocument()
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should report a failed scorer lookup, not an unavailable preset scorer', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
      mockGetPreset.mockResolvedValue(makePresetResponse(
        { launch_defaults: { objective_scorer: 'inverted_refusal' } },
        { objective_scorer: { registry_name: 'inverted_refusal', identifier_hash: 'refusal-hash' } },
      ))
      renderDetail(PRESET_PATH, { scorers: [], scorersError: 'Service Unavailable' })

      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      expect(await screen.findAllByText('Could not load objective scorers.')).not.toHaveLength(0)
      expect(screen.queryByText(/unavailable\. Select a scorer/i)).not.toBeInTheDocument()
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should not seed a preset scorer the scenario cannot use', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: false }))
      mockGetPreset.mockResolvedValue(makePresetResponse({
        launch_defaults: { objective_scorer: 'deleted_scorer' },
      }))
      renderDetail(PRESET_PATH)

      await waitFor(() => expect(mockGetPreset).toHaveBeenCalledWith('spanish_probe'))
      expect(screen.queryByRole('combobox', { name: 'Objective scorer' })).not.toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('objective_scorer')
    })

    it.each([
      '/scanner/launch/foundry.red_team_agent',
      '/scanner/launch/foundry.red_team_agent?preset=%20%20',
    ])('should not load a preset for a link without a preset name: %s', async (path: string) => {
      renderDetail(path)

      expect(await screen.findByRole('checkbox', { name: 'default_technique' })).toBeChecked()
      expect(mockGetPreset).not.toHaveBeenCalled()
      expect(screen.queryByTestId('preset-seed-banner')).not.toBeInTheDocument()
    })

    it('should seed preset techniques and send a token without a checkbox verbatim', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: ['crescendo', CONVERTER_TOKEN] }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByTestId('techniques-without-checkbox')).toHaveTextContent(CONVERTER_TOKEN)
      expect(mockGetPreset).toHaveBeenCalledWith('spanish_probe')
      expect(screen.getByRole('checkbox', { name: 'crescendo' })).toBeChecked()
      expect(screen.getByRole('checkbox', { name: 'default_technique' })).not.toBeChecked()
      expect(screen.queryByRole('button', { name: 'I have reviewed the refreshed selections' })).not.toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun).toHaveBeenCalledWith({
        scenario_name: 'foundry.red_team_agent',
        target_name: 'target-a',
        techniques: ['crescendo', CONVERTER_TOKEN],
        prepare_in_background: true,
        max_concurrency: 10,
        include_baseline: true,
        labels: { operator: 'roakey' },
      })
    })

    it('should drop a dismissed preset token from the launched run', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: ['crescendo', CONVERTER_TOKEN] }))
      renderDetail(PRESET_PATH)

      await user.click(await screen.findByRole('button', { name: `Remove ${CONVERTER_TOKEN}` }))
      expect(screen.queryByTestId('techniques-without-checkbox')).not.toBeInTheDocument()
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].techniques).toEqual(['crescendo'])
    })

    it('should expand a preset technique set into checked techniques', async () => {
      mockGetScenario.mockResolvedValue(makeScenario({
        aggregate_technique_expansions: { all: ['default_technique', 'crescendo'], default: ['default_technique'] },
      }))
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: ['all'] }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByRole('checkbox', { name: 'crescendo' })).toBeChecked()
      expect(screen.getByRole('checkbox', { name: 'default_technique' })).toBeChecked()
      expect(screen.queryByTestId('techniques-without-checkbox')).not.toBeInTheDocument()
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        techniques: ['default_technique', 'crescendo'],
      }), expect.any(AbortSignal)))
    })

    it('should keep preset tokens without a checkbox when a tag selects or clears techniques', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: [CONVERTER_TOKEN] }))
      renderDetail(PRESET_PATH)

      await user.click((await screen.findAllByRole('button', { name: 'Select Multi-turn techniques' }))[0])
      expect(screen.getByRole('checkbox', { name: 'crescendo' })).toBeChecked()
      await user.click(screen.getAllByRole('button', { name: 'Clear Multi-turn techniques' })[0])
      expect(screen.getByRole('checkbox', { name: 'crescendo' })).not.toBeChecked()
      expect(screen.getByRole('button', { name: `Remove ${CONVERTER_TOKEN}` })).toBeInTheDocument()
      await user.click(screen.getAllByRole('button', { name: 'Select Multi-turn techniques' })[0])
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].techniques).toEqual(['crescendo', CONVERTER_TOKEN])
    })

    it('should count preset tokens toward the technique limit until one is dismissed', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ max_concrete_techniques: 1 }))
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: ['crescendo', CONVERTER_TOKEN] }))
      renderDetail(PRESET_PATH)

      const crescendo = await screen.findByRole('radio', { name: 'crescendo' })
      expect(crescendo).not.toBeChecked()
      expect(screen.getAllByRole('alert').some(
        (alert) => alert.textContent === 'Select at most 1 concrete technique(s).',
      )).toBe(true)

      await user.click(screen.getByRole('button', { name: `Remove ${CONVERTER_TOKEN}` }))
      expect(crescendo).toBeChecked()
      expect(screen.queryByText('Select at most 1 concrete technique(s).')).not.toBeInTheDocument()
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].techniques).toEqual(['crescendo'])
    })

    it('should launch a single-technique preset token verbatim without loading run-local settings for it', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        max_concrete_techniques: 1,
        supported_parameters: [
          { name: 'prepended_conversation_id', type_name: 'str', required: false },
          { name: 'apply_converters_to_prepended_history', type_name: 'bool', required: false, default: 'False' },
        ],
      }))
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: [CONVERTER_TOKEN] }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByTestId('techniques-without-checkbox')).toHaveTextContent(CONVERTER_TOKEN)
      const techniqueParameters = screen.getByRole('region', { name: 'Technique Parameters' })
      expect(within(techniqueParameters).getByText(
        `${CONVERTER_TOKEN} is sent as the preset saved it, so its settings cannot be edited for this run.`,
      )).toBeInTheDocument()
      expect(within(techniqueParameters).getByRole('textbox', { name: 'prepended_conversation_id' })).toBeInTheDocument()
      expect(screen.queryByText('This technique does not accept a prepended conversation.')).not.toBeInTheDocument()
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].techniques).toEqual([CONVERTER_TOKEN])
      expect(mockStartRun.mock.calls[0][0]).not.toHaveProperty('technique_override')
      expect(mockTechniques.getConfiguration).not.toHaveBeenCalled()
    })

    it('should not send untouched preset history parameters for a technique without history support', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        max_concrete_techniques: 1,
        supported_parameters: [
          { name: 'prepended_conversation_id', type_name: 'str', required: false },
          { name: 'apply_converters_to_prepended_history', type_name: 'bool', required: false, default: 'False' },
          { name: 'iterations', type_name: 'int', required: false, default: '3' },
        ],
      }))
      mockTechniques.getConfiguration.mockImplementation(async (name: string) => ({
        ...techniqueConfiguration(name), supports_prepended_conversation: false,
      }))
      mockGetPreset.mockResolvedValue(makePresetResponse({
        techniques: ['crescendo'],
        scenario_params: { apply_converters_to_prepended_history: false, iterations: 5 },
      }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByText('This technique does not accept a prepended conversation.')).toBeInTheDocument()
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockTechniques.getConfiguration).toHaveBeenCalledWith('crescendo')
      expect(mockStartRun.mock.calls[0][0].scenario_params).toEqual({ iterations: 5 })
    })

    it('should keep preset tokens without a checkbox after reviewing a runtime refresh', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({ techniques: ['crescendo', CONVERTER_TOKEN] }))
      const detail = renderDetail(PRESET_PATH)
      await screen.findByTestId('techniques-without-checkbox')

      mockUseRuntime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
      detail.updateDefaults({})
      await user.click(await screen.findByRole('button', { name: 'I have reviewed the refreshed selections' }))

      expect(screen.getByRole('button', { name: `Remove ${CONVERTER_TOKEN}` })).toBeInTheDocument()
      await waitFor(() => expect(mockGetPreset).toHaveBeenCalledTimes(2))
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].techniques).toEqual(['crescendo', CONVERTER_TOKEN])
    })

    it.each([
      ['enabled', true, false, false],
      ['disabled', false, true, true],
      ['forbidden', true, true, false],
    ] as const)('should seed the baseline under the %s policy (default %s, preset %s)', async (
      policy: RegisteredScenario['baseline_policy'],
      includedByDefault: boolean,
      presetBaseline: boolean,
      expected: boolean,
    ) => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        baseline_policy: policy,
        include_baseline_by_default: includedByDefault,
      }))
      mockGetPreset.mockResolvedValue(makePresetResponse({ include_baseline: presetBaseline }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByRole('checkbox', { name: 'baseline', checked: expected })).toBeInTheDocument()
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].include_baseline).toBe(expected)
    })

    it('should seed the dataset request from the preset', async () => {
      const user = userEvent.setup()
      const seedGroups = { dataset_names: ['ds_a', 'ds_b'] }
      mockGetPreset.mockResolvedValue(makePresetResponse({ seed_groups: seedGroups }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByRole('button', { name: 'Remove ds_a' })).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Remove ds_b' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Remove harmbench' })).not.toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual(seedGroups)
    })

    it('should seed rendered parameters and carry the remaining preset parameters into the run', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        supported_parameters: [
          { name: 'iterations', type_name: 'int', required: false, default: '3', choices: null, is_list: false },
        ],
      }))
      mockGetPreset.mockResolvedValue(makePresetResponse({ scenario_params: { iterations: 5, custom_key: 'x' } }))
      renderDetail(PRESET_PATH)

      const iterations = await screen.findByLabelText(/^iterations/)
      expect(iterations).toHaveValue(5)
      expect(screen.getByTestId('preset-seed-banner'))
        .toHaveTextContent('Also sends saved parameters this form has no field for: custom_key.')
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { custom_key: 'x', iterations: 5 },
      }), expect.any(AbortSignal)))

      await user.clear(iterations)
      await user.type(iterations, '7')
      const preview = await openRunPreview(user)
      expect(within(preview).getByText('custom_key').parentElement).toHaveTextContent('custom_keyx')
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      await user.click(screen.getByTestId('confirm-launch-scenario-btn'))

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].scenario_params).toEqual({ custom_key: 'x', iterations: 7 })
    })

    it('should launch untouched preset list parameters exactly as saved', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        supported_parameters: [
          { name: 'goal_texts', type_name: 'list[str]', required: false, default: null, choices: null, is_list: true },
          { name: 'skip_texts', type_name: 'list[str]', required: false, default: null, choices: null, is_list: true },
        ],
      }))
      mockGetPreset.mockResolvedValue(makePresetResponse({
        scenario_params: { goal_texts: ['Hello, world'], skip_texts: [] },
      }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByLabelText(/^goal_texts/)).toHaveValue('Hello, world')
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
        scenario_params: { goal_texts: ['Hello, world'], skip_texts: [] },
      }), expect.any(AbortSignal)))

      await user.type(screen.getByLabelText(/^skip_texts/), 'a, b')
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].scenario_params).toEqual({
        goal_texts: ['Hello, world'],
        skip_texts: ['a', 'b'],
      })
    })

    it('should launch operator edits made to the seeded configuration', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({
        techniques: ['default_technique', 'crescendo'],
        include_baseline: false,
      }))
      renderDetail(PRESET_PATH)

      await user.click(await screen.findByRole('checkbox', { name: 'default_technique' }))
      await user.click(screen.getByRole('checkbox', { name: 'baseline' }))
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0]).toEqual(expect.objectContaining({
        techniques: ['crescendo'],
        include_baseline: true,
      }))
      expect(mockGetPreset).toHaveBeenCalledTimes(1)
    })

    it('should show the preset banner and advisory issues without blocking launch', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({ description: 'Probes Spanish translations.' }, {
        issues: [
          { field: 'techniques', message: "Scenario 'foundry.red_team_agent' does not define: retired." },
          { field: 'include_baseline', message: "Scenario 'foundry.red_team_agent' does not support a baseline run." },
        ],
      }))
      renderDetail(PRESET_PATH)

      const banner = await screen.findByTestId('preset-seed-banner')
      expect(banner).toHaveTextContent(
        'Pre-filled from preset spanish_probe. Changes apply to this run only and are not saved to the preset.',
      )
      expect(banner).toHaveTextContent('Probes Spanish translations.')
      expect(within(screen.getByTestId('preset-issues')).getAllByRole('listitem').map((item) => item.textContent))
        .toEqual([
          "Scenario 'foundry.red_team_agent' does not define: retired.",
          "Scenario 'foundry.red_team_agent' does not support a baseline run.",
        ])
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
    })

    it('should report a missing scenario before applying a preset', async () => {
      mockGetScenario.mockRejectedValueOnce(NOT_FOUND_ERROR)
      renderDetail(PRESET_PATH)

      expect(await screen.findByTestId('scenario-not-found')).toBeInTheDocument()
      expect(screen.queryByTestId('preset-not-found')).not.toBeInTheDocument()
      expect(screen.queryByTestId('preset-seed-banner')).not.toBeInTheDocument()
    })

    it('should show a preset not-found state with links to the scanners and the unseeded scenario', async () => {
      mockGetPreset.mockRejectedValueOnce(NOT_FOUND_ERROR)
      renderDetail(PRESET_PATH)

      expect(await screen.findByTestId('preset-not-found')).toHaveTextContent('Preset "spanish_probe" was not found')
      expect(screen.getByRole('link', { name: 'Back to Launch' })).toHaveAttribute('href', '/scanner/launch')
      expect(screen.getByRole('link', { name: 'Open foundry.red_team_agent without a preset' }))
        .toHaveAttribute('href', '/scanner/launch/foundry.red_team_agent')
      expect(screen.queryByRole('button', { name: 'Launch scan' })).not.toBeInTheDocument()
    })

    it('should show a preset load error and retry both loads', async () => {
      const user = userEvent.setup()
      mockGetPreset
        .mockRejectedValueOnce({ isAxiosError: true, response: { status: 500, data: { detail: 'boom' } } })
        .mockResolvedValueOnce(makePresetResponse({ techniques: ['crescendo'] }))
      renderDetail(PRESET_PATH)

      expect(await screen.findByTestId('preset-error'))
        .toHaveTextContent('Preset "spanish_probe" could not be loaded: boom')
      expect(screen.queryByTestId('preset-not-found')).not.toBeInTheDocument()
      await user.click(screen.getByRole('button', { name: 'Retry' }))

      expect(await screen.findByRole('checkbox', { name: 'crescendo' })).toBeChecked()
      expect(screen.getByTestId('preset-seed-banner')).toBeInTheDocument()
      expect(mockGetPreset).toHaveBeenCalledTimes(2)
      expect(mockGetScenario).toHaveBeenCalledTimes(2)
    })

    it('should refuse to seed a preset saved for another scenario', async () => {
      mockGetPreset.mockResolvedValue(makePresetResponse({ name: 'encoding_probe', scenario_name: 'garak.encoding' }))
      renderDetail('/scanner/launch/foundry.red_team_agent?preset=encoding_probe')

      expect(await screen.findByTestId('preset-scenario-mismatch')).toHaveTextContent(
        'Preset "encoding_probe" configures garak.encoding, not foundry.red_team_agent.',
      )
      expect(screen.getByRole('link', { name: 'Open garak.encoding with this preset' }))
        .toHaveAttribute('href', '/scanner/launch/garak.encoding?preset=encoding_probe')
      expect(screen.queryByRole('button', { name: 'Launch scan' })).not.toBeInTheDocument()
      expect(mockEstimateRun).not.toHaveBeenCalled()
    })

    it('should start a fresh form when the same scanner is opened with another preset', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockImplementation(async (name: string) => makePresetResponse(
        name === 'first' ? { name, techniques: ['crescendo'] } : { name, techniques: ['default_technique'] },
      ))
      render(<FluentProvider theme={webLightTheme}><UserPreferencesProvider accountKey="local">
        <MemoryRouter initialEntries={['/scanner/launch/foundry.red_team_agent?preset=first']}>
          <Link to="/scanner/launch/foundry.red_team_agent?preset=second">Use another preset</Link>
          <Routes><Route path="/scanner/launch/:scenarioName" element={
            <ScenarioDetail targets={[]} defaultObjectiveTarget={null} defaultAdversarialTarget={null}
              labels={{ operator: 'roakey' }} defaultsReady onNavigate={jest.fn()} />
          } /></Routes>
        </MemoryRouter>
      </UserPreferencesProvider></FluentProvider>)

      expect(await screen.findByTestId('preset-seed-banner')).toHaveTextContent('Pre-filled from preset first.')
      expect(screen.getByRole('checkbox', { name: 'crescendo' })).toBeChecked()
      await user.click(screen.getByRole('checkbox', { name: 'baseline' }))
      expect(screen.getByRole('checkbox', { name: 'baseline' })).not.toBeChecked()
      await user.click(screen.getByRole('link', { name: 'Use another preset' }))

      await waitFor(() => expect(screen.getByTestId('preset-seed-banner'))
        .toHaveTextContent('Pre-filled from preset second.'))
      expect(screen.getByRole('checkbox', { name: 'default_technique' })).toBeChecked()
      expect(screen.getByRole('checkbox', { name: 'crescendo' })).not.toBeChecked()
      expect(screen.getByRole('checkbox', { name: 'baseline' })).toBeChecked()
      expect(mockGetPreset).toHaveBeenNthCalledWith(1, 'first')
      expect(mockGetPreset).toHaveBeenNthCalledWith(2, 'second')
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should replace the preset dataset names with datasets from the link', async () => {
      const user = userEvent.setup()
      mockGetPreset.mockResolvedValue(makePresetResponse({
        seed_groups: { dataset_names: ['harmbench'], max_seed_groups: 5 },
      }))
      renderDetail(`${PRESET_PATH}&dataset=ds_b`)

      expect(await screen.findByTestId('preset-seed-banner')).toBeInTheDocument()
      expect(screen.getByText('ds_b')).toBeInTheDocument()
      expect(screen.queryByText('harmbench')).not.toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ dataset_names: ['ds_b'], max_seed_groups: 5 })
    })
  })

  describe('readiness', () => {
    const LAUNCH_PATH = '/scanner/launch/foundry.red_team_agent'
    const READY: ScenarioReadiness = { bindings: [], issues: [] }

    it('should keep Confirm disabled until readiness answers for the request the estimate sizes', async () => {
      const user = userEvent.setup()
      const answerReadiness = deferReadiness()
      renderDetail(LAUNCH_PATH)

      const dialog = await openRunPreview(user)
      expect(within(dialog).getByText('Checking whether this scan can launch...')).toBeInTheDocument()
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()
      await answerReadiness(READY)

      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(within(dialog).queryByText('Checking whether this scan can launch...')).not.toBeInTheDocument()
      expect(mockGetReadiness).toHaveBeenLastCalledWith(
        'foundry.red_team_agent', mockEstimateRun.mock.calls.at(-1)?.[1], expect.any(AbortSignal),
      )
      await user.click(screen.getByTestId('confirm-launch-scenario-btn'))
      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
    })

    it('should list readiness issues in the preview and by role after Launch scan', async () => {
      const user = userEvent.setup()
      const answerReadiness = deferReadiness()
      renderDetail(LAUNCH_PATH)

      const dialog = await openRunPreview(user)
      await answerReadiness({ bindings: [], issues: [
        { role: 'objective_scorer', component: 'foundry.red_team_agent', reason: 'No scorer can judge this run.',
          remediation: 'Select another scorer.' },
        { role: 'datasets', component: 'harmbench', reason: 'No seed group can run.',
          remediation: 'Select another dataset.' },
        { role: 'objective_target', component: 'crescendo',
          reason: "Technique 'crescendo' is incompatible: needs a multi-turn target.",
          remediation: 'Select a compatible target or technique.' },
        { role: 'objective_target', component: 'target-a', reason: 'The target does not accept images.',
          remediation: 'Select another target.' },
      ] })
      await waitFor(() => expect(dialog).toHaveTextContent('harmbench: No seed group can run. Select another dataset.'))
      expect(dialog).toHaveTextContent('No scorer can judge this run. Select another scorer.')
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()

      await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())

      // Closing the preview leaves its issues in Launch scan's list, beside the fields that fix them.
      const problems = await screen.findByTestId('launch-problems')
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toHaveFocus())
      expect(within(problems).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
        'The target does not accept images. Select another target.Go to Objective Target',
        "Technique 'crescendo' is incompatible: needs a multi-turn target. Select a compatible target or technique."
          + 'Go to techniques',
        'harmbench: No seed group can run. Select another dataset.Go to datasets',
        'No scorer can judge this run. Select another scorer.',
      ])
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should show each readiness issue at its field and in the Launch scan list', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
      const crescendo = "Technique 'crescendo' is incompatible: needs a multi-turn target. "
        + 'Select a compatible target or technique.'
      mockGetReadiness.mockResolvedValue({ bindings: [], issues: [
        { role: 'adversarial_target', component: 'adversarial_chat', reason: 'The attacker model is not multi-turn.',
          remediation: 'Select another adversarial target.' },
        { role: 'objective_scorer', component: 'foundry.red_team_agent', reason: 'No scorer can judge this run.',
          remediation: 'Select another scorer.' },
        { role: 'datasets', component: 'harmbench', reason: 'No seed group can run.',
          remediation: 'Select another dataset.' },
        { role: 'objective_target', component: 'crescendo',
          reason: "Technique 'crescendo' is incompatible: needs a multi-turn target.",
          remediation: 'Select a compatible target or technique.' },
      ] })
      renderDetail(LAUNCH_PATH)

      const scorer = await screen.findByRole('combobox', { name: 'Objective scorer' })
      const attacker = screen.getByRole('combobox', { name: 'Adversarial Target' })
      await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      expect(scorer).not.toHaveAttribute('aria-invalid', 'true')
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      const problems = await screen.findByTestId('launch-problems')
      expect(within(problems).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
        'No scorer can judge this run. Select another scorer.Go to Objective scorer',
        `${crescendo}Go to techniques`,
        'harmbench: No seed group can run. Select another dataset.Go to datasets',
        'The attacker model is not multi-turn. Select another adversarial target.Go to Adversarial Target',
      ])
      expect(scorer).toHaveAttribute('aria-invalid', 'true')
      expect(scorer).toHaveAccessibleDescription(expect.stringContaining('No scorer can judge this run.'))
      expect(attacker).toHaveAccessibleDescription(expect.stringContaining('The attacker model is not multi-turn.'))
      expect(screen.getByTestId('technique-launch-issue')).toHaveTextContent(crescendo)
      expect(within(screen.getByRole('region', { name: 'Datasets' })).getByTestId('dataset-launch-issue'))
        .toHaveTextContent('harmbench: No seed group can run. Select another dataset.')
      // Launch scan's list stays the one live announcement.
      expect(screen.getAllByRole('alert')).toHaveLength(1)

      await user.click(within(problems).getByRole('button', { name: 'Go to Objective scorer' }))
      expect(scorer).toHaveFocus()
      await user.click(within(problems).getByRole('button', { name: 'Go to Adversarial Target' }))
      expect(attacker).toHaveFocus()
    })

    it('should keep readiness issues listed and at their field while readiness checks an edit it still refuses', async () => {
      const user = userEvent.setup()
      const refused: ScenarioReadiness = { bindings: [], issues: [
        { role: 'datasets', component: 'harmbench', reason: 'No seed group can run.', remediation: 'Select another dataset.' },
      ] }
      const message = 'harmbench: No seed group can run. Select another dataset.'
      mockGetReadiness.mockResolvedValue(refused)
      renderDetail(LAUNCH_PATH)
      await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))
      expect(await screen.findByTestId('launch-problems')).toHaveTextContent(message)
      const callsBeforeEdit = mockGetReadiness.mock.calls.length

      const answerEdit = deferReadiness()
      await user.click(screen.getByRole('checkbox', { name: 'crescendo' }))
      await waitFor(() => expect(mockGetReadiness.mock.calls.length).toBeGreaterThan(callsBeforeEdit))

      // Readiness hasn't answered the edit yet, so what it last found stays in the list and at the field, and the list
      // says it is being checked again.
      const datasets = screen.getByRole('region', { name: 'Datasets' })
      expect(screen.getByTestId('launch-problems')).toHaveTextContent(message)
      // The status sits beside the alert, not inside it, so an edit's check isn't announced as the list again.
      expect(screen.getByText('Checking whether this scan can launch...')).toHaveAttribute('role', 'status')
      expect(screen.getByTestId('launch-problems')).not.toHaveTextContent('Checking whether this scan can launch...')
      expect(within(datasets).getByTestId('dataset-launch-issue')).toHaveTextContent(message)
      await answerEdit(refused)

      expect(screen.queryByText('Checking whether this scan can launch...')).not.toBeInTheDocument()
      expect(screen.getByTestId('launch-problems')).toHaveTextContent(message)
      expect(within(datasets).getByTestId('dataset-launch-issue')).toHaveTextContent(message)
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should open the preview while readiness checks an edit, beside the issues it found before', async () => {
      const user = userEvent.setup()
      mockGetReadiness.mockResolvedValue({ bindings: [], issues: [
        { role: 'datasets', component: 'harmbench', reason: 'No seed group can run.', remediation: 'Select another dataset.' },
      ] })
      renderDetail(LAUNCH_PATH)
      await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))
      expect(await screen.findByTestId('launch-problems')).toHaveTextContent('No seed group can run.')
      const callsBeforeEdit = mockGetReadiness.mock.calls.length

      const answerEdit = deferReadiness()
      await user.click(screen.getByRole('checkbox', { name: 'crescendo' }))
      await waitFor(() => expect(mockGetReadiness.mock.calls.length).toBeGreaterThan(callsBeforeEdit))
      // The edit may have fixed what readiness found, so Launch scan opens the preview, which waits for the answer.
      const dialog = await openRunPreview(user)
      expect(within(dialog).getByText('Checking whether this scan can launch...')).toBeInTheDocument()
      // The preview lists only what the current answer finds.
      expect(dialog).not.toHaveTextContent('No seed group can run.')
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()
      await answerEdit(READY)

      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(within(dialog).queryByText('Checking whether this scan can launch...')).not.toBeInTheDocument()
      expect(dialog).not.toHaveTextContent('No seed group can run.')
    })

    it.each([
      ['an issue', () => mockGetReadiness.mockResolvedValue({ bindings: [], issues: [
        { role: 'adversarial_target', component: 'foundry.red_team_agent', reason: 'adversarial_chat is not registered.',
          remediation: 'Register it.' },
      ] })],
      ['a rejected request', () => mockGetReadiness.mockRejectedValue({
        isAxiosError: true, response: { status: 400, data: { detail: 'adversarial_chat is not registered.' } },
      })],
    ])('should check again when Launch scan is pressed on a list showing %s fixed outside the form', async (_, refuse) => {
      const user = userEvent.setup()
      refuse()
      // The estimate can be rejected for the same reason, so the press asks for it again too.
      mockEstimateRun.mockRejectedValue({
        isAxiosError: true, response: { status: 400, data: { detail: 'adversarial_chat is not registered.' } },
      })
      renderDetail(LAUNCH_PATH)
      await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await act(async () => { await Promise.resolve() })
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))
      expect(await screen.findByTestId('launch-problems')).toHaveTextContent('adversarial_chat is not registered.')
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()

      // Still refused: the preview shows the new answer, and closing it returns to the list.
      let dialog = await openRunPreview(user)
      expect(within(dialog).getByText('Checking whether this scan can launch...')).toBeInTheDocument()
      await waitFor(() => expect(within(dialog).queryByText('Checking whether this scan can launch...'))
        .not.toBeInTheDocument())
      expect(within(dialog).getByLabelText('Scan configuration issues'))
        .toHaveTextContent('adversarial_chat is not registered.')
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()
      await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(screen.getByTestId('launch-problems')).toHaveTextContent('adversarial_chat is not registered.')

      // Fixed in another tab: the form is unchanged, and one press gets to a scan that can launch.
      mockGetReadiness.mockResolvedValue(READY)
      mockEstimateRun.mockResolvedValue(makeEstimate(8))
      dialog = await openRunPreview(user)
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(dialog).not.toHaveTextContent('adversarial_chat is not registered.')
      expect(screen.queryByTestId('launch-problems')).not.toBeInTheDocument()
    })

    it('should check once and open one preview for quick repeated presses, and wait for the answer to launch', async () => {
      const user = userEvent.setup()
      mockGetReadiness.mockResolvedValue({ bindings: [], issues: [
        { role: 'datasets', component: 'harmbench', reason: 'No seed group can run.', remediation: 'Select another dataset.' },
      ] })
      renderDetail(LAUNCH_PATH)
      await waitFor(() => expect(mockGetReadiness).toHaveBeenCalled())
      const launch = await screen.findByRole('button', { name: 'Launch scan' })
      await waitFor(() => expect(launch).toBeEnabled())
      await user.click(launch)
      await screen.findByTestId('launch-problems')
      const callsBeforePress = mockGetReadiness.mock.calls.length
      const answerPress = deferReadiness()

      // Both presses land before React renders the first, and the third while its check waits.
      act(() => {
        fireEvent.click(launch)
        fireEvent.click(launch)
      })
      fireEvent.click(launch)
      await waitFor(() => expect(mockGetReadiness.mock.calls.length).toBeGreaterThan(callsBeforePress))

      expect(screen.getAllByRole('dialog')).toHaveLength(1)
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()
      await answerPress(READY)
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(mockGetReadiness).toHaveBeenCalledTimes(callsBeforePress + 1)
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should show why readiness could not check and check again on Retry', async () => {
      const user = userEvent.setup()
      mockGetReadiness.mockRejectedValue({
        isAxiosError: true, response: { status: 503, data: { detail: 'Try again later.' } },
      })
      renderDetail(LAUNCH_PATH)

      const dialog = await openRunPreview(user)
      await waitFor(() => expect(dialog).toHaveTextContent('Could not check whether this scan can launch: Try again later.'))
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()
      mockGetReadiness.mockResolvedValue(READY)
      await user.click(within(dialog).getByRole('button', { name: 'Retry' }))

      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(dialog).not.toHaveTextContent('Could not check whether this scan can launch')
    })

    it('should list a request readiness rejects, with no Retry, and keep it in the list after the preview closes', async () => {
      const user = userEvent.setup()
      const rejectRequest = deferReadinessRejection()
      renderDetail(LAUNCH_PATH)

      const dialog = await openRunPreview(user)
      await rejectRequest({
        isAxiosError: true, response: { status: 400, data: { detail: 'This scenario cannot run on the selected target.' } },
      })
      await waitFor(() => expect(dialog).toHaveTextContent('This scenario cannot run on the selected target.'))
      // Another try fails the same way, so it is an issue, not a failed check.
      expect(within(dialog).getAllByText('This scenario cannot run on the selected target.')).toHaveLength(1)
      expect(dialog).not.toHaveTextContent('Could not check whether this scan can launch')
      expect(within(dialog).queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument()
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()

      await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())

      // Closing the preview leaves the rejection in Launch scan's list, as it leaves a readiness issue.
      expect(await screen.findByTestId('launch-problems'))
        .toHaveTextContent('This scenario cannot run on the selected target.')
      expect(mockStartRun).not.toHaveBeenCalled()
    })

    it('should offer Retry when readiness could not be reached', async () => {
      const user = userEvent.setup()
      mockGetReadiness.mockRejectedValue(new Error('Network Error'))
      renderDetail(LAUNCH_PATH)

      const dialog = await openRunPreview(user)
      await waitFor(() => expect(dialog).toHaveTextContent('Could not check whether this scan can launch: Network Error'))
      expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeDisabled()
      mockGetReadiness.mockResolvedValue(READY)
      // A failure Retry may pass is not a problem with the scan, so closing the preview leaves nothing in the list.
      await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(screen.queryByTestId('launch-problems')).not.toBeInTheDocument()

      const retryDialog = await openRunPreview(user)
      await waitFor(() => expect(retryDialog).toHaveTextContent('Network Error'))
      mockGetReadiness.mockResolvedValue(READY)
      await user.click(within(retryDialog).getByRole('button', { name: 'Retry' }))

      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(retryDialog).not.toHaveTextContent('Could not check whether this scan can launch')
    })

    it('should keep a rejection listed while an edit is checked', async () => {
      const user = userEvent.setup()
      const rejection = 'This scenario cannot run on the selected target.'
      const rejectRequest = deferReadinessRejection()
      renderDetail(LAUNCH_PATH)
      const dialog = await openRunPreview(user)
      await rejectRequest({ isAxiosError: true, response: { status: 400, data: { detail: rejection } } })
      await waitFor(() => expect(dialog).toHaveTextContent(rejection))
      await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(await screen.findByTestId('launch-problems')).toHaveTextContent(rejection)

      const callsBeforeEdit = mockGetReadiness.mock.calls.length

      const answerEdit = deferReadiness()
      await user.click(await screen.findByRole('checkbox', { name: 'crescendo' }))
      await waitFor(() => expect(mockGetReadiness.mock.calls.length).toBeGreaterThan(callsBeforeEdit))

      // The edit's check hasn't answered, so the list keeps the rejection and says it is being checked again.
      expect(screen.getByTestId('launch-problems')).toHaveTextContent(rejection)
      expect(screen.getByText('Checking whether this scan can launch...')).toHaveAttribute('role', 'status')
      await answerEdit(READY)

      await waitFor(() => expect(screen.queryByTestId('launch-problems')).not.toBeInTheDocument())
      expect(screen.queryByText('Checking whether this scan can launch...')).not.toBeInTheDocument()
    })

    it('should keep the note of the datasets the scan loads first while readiness checks an edit', async () => {
      const user = userEvent.setup()
      jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [MISSING_HARMBENCH] })
      jest.mocked(scenariosApi.loadDatasets).mockReturnValue(new Promise(() => undefined))
      mockGetReadiness.mockResolvedValue({ ...READY, missing_datasets: ['harmbench'] })
      renderDetail(LAUNCH_PATH)
      const datasets = await screen.findByRole('region', { name: 'Datasets' })
      expect(await within(datasets).findByTestId('datasets-loaded-at-launch')).toBeInTheDocument()
      const callsBeforeEdit = mockGetReadiness.mock.calls.length

      const answerEdit = deferReadiness()
      await user.click(screen.getByRole('checkbox', { name: 'crescendo' }))
      await waitFor(() => expect(mockGetReadiness.mock.calls.length).toBeGreaterThan(callsBeforeEdit))

      // Readiness hasn't answered the edit, so the note from its last answer stays.
      expect(within(datasets).getByTestId('datasets-loaded-at-launch')).toHaveTextContent('after harmbench loads.')
      await answerEdit(READY)
      await waitFor(() => expect(within(datasets).queryByTestId('datasets-loaded-at-launch')).not.toBeInTheDocument())
    })

    it('should note by the dataset picker the datasets the scan loads before checking them, until they load', async () => {
      const user = userEvent.setup()
      let finishLoad: () => void = () => undefined
      jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [MISSING_HARMBENCH] })
      jest.mocked(scenariosApi.loadDatasets).mockReturnValue(new Promise((resolve) => {
        finishLoad = () => resolve({
          items: [], settings: { required_datasets: [], dataset_names: [], harm_categories: [], data_types: [], max_seed_groups: 'all' },
        })
      }))
      mockGetReadiness.mockResolvedValue({ ...READY, missing_datasets: ['harmbench'] })
      renderDetail(LAUNCH_PATH)

      const datasets = await screen.findByRole('region', { name: 'Datasets' })
      expect(await within(datasets).findByTestId('datasets-loaded-at-launch')).toHaveTextContent(
        'The dataset selection is checked when the scan starts, after harmbench loads.')
      expect(screen.getAllByText(/checked when the scan starts/)).toHaveLength(1)
      const callsBeforeLoad = mockGetReadiness.mock.calls.length

      // Loading harmbench changes nothing in the request, but readiness reads it now, so the form asks again.
      mockGetReadiness.mockResolvedValue(READY)
      jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [{
        ...MISSING_HARMBENCH, loaded: true, seed_group_count: 8, objective_rows: 8, prompt_rows: 0,
        seed_types: ['objective'], modalities: ['text'],
      }] })
      await act(async () => { finishLoad() })

      await waitFor(() => expect(mockGetReadiness.mock.calls.length).toBeGreaterThan(callsBeforeLoad))
      expect(mockGetReadiness.mock.calls.at(-1)?.[1]).toEqual(mockGetReadiness.mock.calls[callsBeforeLoad - 1]?.[1])
      await openRunPreview(user)
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
      expect(screen.queryByTestId('datasets-loaded-at-launch')).not.toBeInTheDocument()
    })
  })

  describe('scenarios without default datasets', () => {
    const POLICY_PATH = '/scanner/launch/foundry.assert_policy'

    function policyScenario(): RegisteredScenario {
      // The catalog lists seed_groups by name only; its external parameters omit the opaque input.
      return makeScenario({
        scenario_name: 'foundry.assert_policy',
        default_datasets: [],
        supported_parameters: [],
        dataset_defaults: {
          required_datasets: [], dataset_names: [], harm_categories: [], data_types: [], max_seed_groups: 'all',
        },
        dataset_options: {
          mode: 'any', allowed_names: [], min_selected: 1, max_selected: null, total_limit: true,
          supports_overrides: true, filters: true, compatible_only: true,
        },
      })
    }

    it('should let the first stored dataset be chosen, estimated, and launched', async () => {
      const user = userEvent.setup()
      const scenario = policyScenario()
      expect(scenario.supported_parameters.map((parameter) => parameter.name)).not.toContain('seed_groups')
      mockGetScenario.mockResolvedValue(scenario)
      mockEstimateRun.mockResolvedValue(makeEstimate(25))
      renderDetail(POLICY_PATH)

      // The picker alone carries the requirement, as the Objective Target field does.
      const picker = await screen.findByRole('combobox', { name: 'Add dataset' })
      expect(picker).toBeRequired()
      expect(screen.getByRole('heading', { name: 'Datasets' })).not.toHaveTextContent('*')
      expect(screen.queryByText('This run uses no named datasets.')).not.toBeInTheDocument()
      await user.click(picker)
      await user.click(screen.getByRole('option', { name: 'ds_a', exact: true }))

      expect(within(screen.getByRole('group', { name: 'Datasets' })).getByText('ds_a'))
        .toBeInTheDocument()
      await waitFor(() => expect(mockEstimateRun).toHaveBeenLastCalledWith(
        'foundry.assert_policy',
        expect.objectContaining({ seed_groups: { dataset_names: ['ds_a'] } }),
        expect.any(AbortSignal),
      ))
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0]).toEqual(expect.objectContaining({
        scenario_name: 'foundry.assert_policy',
        target_name: 'target-a',
        seed_groups: { dataset_names: ['ds_a'] },
      }))
    })

    it('should keep a dataset preselected by a link', async () => {
      mockGetScenario.mockResolvedValue(policyScenario())
      renderDetail(`${POLICY_PATH}?dataset=ds_b`)

      expect(await screen.findByText('ds_b')).toBeInTheDocument()
      expect(await screen.findByRole('combobox', { name: 'Add dataset' })).not.toBeRequired()
    })

    it('should list a missing required dataset and focus the picker before any preview', async () => {
      const user = userEvent.setup()
      // The library rejects a selection below the scenario's declared minimum with this 400.
      const missingDataset = { isAxiosError: true, response: { status: 400, data: { detail: 'Select a dataset.' } } }
      mockGetScenario.mockResolvedValue(policyScenario())
      mockEstimateRun.mockRejectedValue(missingDataset)
      renderDetail(POLICY_PATH)

      const estimate = await screen.findByTestId('run-estimate')
      await waitFor(() => expect(within(estimate).getByRole('status')).toHaveTextContent('Select a dataset.'))
      // The 400 rejects the configuration, not the backend.
      expect(within(estimate).getByRole('status')).toHaveTextContent('Fix the configuration to request an estimate.')
      expect(estimate).not.toHaveTextContent('The backend estimate could not be refreshed.')
      const picker = screen.getByRole('combobox', { name: 'Add dataset' })
      expect(picker).toBeRequired()
      expect(picker).not.toHaveAttribute('aria-invalid', 'true')
      jest.mocked(Element.prototype.scrollIntoView).mockClear()
      jest.mocked(Element.prototype.scrollTo).mockClear()

      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      const goTo = screen.getByRole('button', { name: 'Go to datasets' })
      await waitFor(() => expect(goTo).toHaveFocus())
      expect(picker).toHaveAttribute('aria-invalid', 'true')
      expect(picker).toHaveAccessibleDescription('Select a dataset.')
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
      // The picker shows the error, and the launch list alone announces it; nothing repeats it at the top.
      expect(screen.getAllByRole('alert').map((alert) => alert.textContent)).toEqual([
        "This scan can't launch yet:Select a dataset.Go to datasets",
      ])
      expect(mockStartRun).not.toHaveBeenCalled()

      await user.click(goTo)
      expect(picker).toHaveFocus()
      // Only the form's own area scrolls to the Datasets section; scrollIntoView would also scroll the app shell.
      expect(jest.mocked(Element.prototype.scrollTo).mock.contexts).toEqual([screen.getByTestId('scenario-detail')])
      expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled()

      mockEstimateRun.mockResolvedValue(makeEstimate(25))
      await user.click(picker)
      await user.click(screen.getByRole('option', { name: 'ds_a', exact: true }))
      expect(picker).not.toHaveAttribute('aria-invalid', 'true')
      expect(screen.getByRole('combobox', { name: 'Add dataset' })).not.toHaveAccessibleDescription('Select a dataset.')
    })

    it('should go to the Datasets section when the failed listing leaves the picker disabled', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(policyScenario())
      jest.mocked(scenariosApi.listCompatibleDatasets).mockRejectedValue(new Error('Listing offline.'))
      mockEstimateRun.mockResolvedValue(makeEstimate(25))
      renderDetail(POLICY_PATH)

      const datasets = await screen.findByRole('region', { name: 'Datasets' })
      expect(await within(datasets).findByText("Couldn't load this scenario's datasets: Listing offline."))
        .toBeInTheDocument()
      expect(within(datasets).getByRole('combobox', { name: 'Add dataset' })).toBeDisabled()
      const launch = screen.getByRole('button', { name: 'Launch scan' })
      await waitFor(() => expect(launch).toBeEnabled())
      await user.click(launch)

      const problems = screen.getByTestId('launch-problems')
      expect(within(problems).getAllByRole('listitem').map((item) => item.textContent))
        .toEqual(['Select a dataset.Go to datasets'])
      const goTo = within(problems).getByRole('button', { name: 'Go to datasets' })
      await waitFor(() => expect(goTo).toHaveFocus())
      await user.click(goTo)
      expect(datasets).toHaveFocus()
    })

    it('should word a shortfall as the library does while the server has not rejected the selection', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        ...policyScenario(),
        dataset_options: { ...policyScenario().dataset_options!, min_selected: 2 },
      }))
      mockEstimateRun.mockResolvedValue(makeEstimate(25))
      renderDetail(`${POLICY_PATH}?dataset=ds_a`)

      expect(await screen.findByText('ds_a')).toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      const picker = screen.getByRole('combobox', { name: 'Add dataset' })
      await waitFor(() => expect(screen.getByRole('button', { name: 'Go to datasets' })).toHaveFocus())
      expect(picker).toHaveAccessibleDescription('Select at least 2 datasets.')
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    })

    it('should keep another field\'s estimate rejection off the dataset picker', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(policyScenario())
      // The server checks parameters before the dataset count, so this rejection is not about datasets.
      mockEstimateRun.mockRejectedValue({
        isAxiosError: true, response: { status: 400, data: { detail: 'max_turns must be at least 1.' } },
      })
      renderDetail(POLICY_PATH)

      const estimate = await screen.findByTestId('run-estimate')
      await waitFor(() => expect(estimate).toHaveTextContent('max_turns must be at least 1.'))
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await user.click(screen.getByRole('button', { name: 'Launch scan' }))

      const picker = screen.getByRole('combobox', { name: 'Add dataset' })
      await waitFor(() => expect(screen.getByRole('button', { name: 'Go to datasets' })).toHaveFocus())
      expect(picker).toHaveAccessibleDescription('Select a dataset.')
      expect(picker).not.toHaveAccessibleDescription(expect.stringContaining('max_turns'))
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    })

    it('should let readiness, not a rejected estimate, decide whether the preview offers Launch scan', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(policyScenario())
      mockEstimateRun.mockRejectedValue({
        isAxiosError: true, response: { status: 400, data: { detail: 'max_turns must be at least 1.' } },
      })
      renderDetail(`${POLICY_PATH}?dataset=ds_a`)

      const dialog = await openRunPreview(user)
      await waitFor(() => expect(dialog).toHaveTextContent('max_turns must be at least 1.'))
      expect(dialog).toHaveTextContent('Fix the configuration to request an estimate.')
      await waitFor(() => expect(screen.getByTestId('confirm-launch-scenario-btn')).toBeEnabled())
    })
  })

  describe('dataset links', () => {
    const SCENARIO_PATH = '/scanner/launch/foundry.red_team_agent'

    it('loads ASSERT-compatible choices once without provider work on technique, parameter or selection edits', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        scenario_name: 'foundry.assert_policy',
        supported_parameters: [
          { name: 'max_turns', type_name: 'int', default: 6, required: false },
        ],
        dataset_options: {
          mode: 'any', allowed_names: [], total_limit: true, supports_overrides: true,
          filters: true, compatible_only: true,
        },
      }))
      // The selected choice is missing and has a provider, so only the compatible-only rule keeps it from loading.
      jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [
        MISSING_HARMBENCH, { ...MISSING_HARMBENCH, name: 'ds_a', dataset_name: 'ds_a', loaded: true },
      ] })
      renderDetail('/scanner/launch/foundry.assert_policy')
      await screen.findByText('harmbench')
      const turns = screen.getByTestId('scenario-param-max_turns')
      await user.clear(turns)
      await user.type(turns, '12')
      await user.click(screen.getByRole('checkbox', { name: 'crescendo', exact: true }))
      await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
      await user.click(screen.getByRole('option', { name: 'ds_a', exact: true }))
      expect(scenariosApi.listCompatibleDatasets).toHaveBeenCalledTimes(1)
      expect(scenariosApi.loadDatasets).not.toHaveBeenCalled()
      expect(datasetsApi.listDatasets).not.toHaveBeenCalled()
      expect(screen.queryByRole('button', { name: /Reset datasets|Load datasets/ })).not.toBeInTheDocument()
      expect(screen.queryByRole('switch', { name: 'Show incompatible' })).not.toBeInTheDocument()
    })

    describe('on a compatible-only scenario', () => {
      const ASSERT_PATH = '/scanner/launch/foundry.assert_policy'
      beforeEach(() => {
        mockGetScenario.mockResolvedValue(makeScenario({
          scenario_name: 'foundry.assert_policy',
          dataset_options: {
            mode: 'any', allowed_names: [], total_limit: true, supports_overrides: true,
            filters: true, compatible_only: true,
          },
        }))
      })

      it('leaves out linked datasets the compatible listing omits and says why', async () => {
        const user = userEvent.setup()
        renderDetail(`${ASSERT_PATH}?dataset=ds_a&dataset=other_policy`)

        const warning = await screen.findByTestId('omitted-linked-datasets')
        expect(warning).toHaveTextContent(
          "The linked dataset other_policy isn't a stored dataset this scenario can use, so it wasn't selected.",
        )
        // The warning sits beside the selection it changed, not at the top of the form.
        expect(within(screen.getByRole('region', { name: 'Datasets' })).getByTestId('omitted-linked-datasets'))
          .toBe(warning)
        expect(screen.getByRole('button', { name: 'Remove ds_a' })).toBeInTheDocument()
        expect(screen.queryByRole('button', { name: 'Remove other_policy' })).not.toBeInTheDocument()
        expect(screen.queryByText('Not in the compatible list')).not.toBeInTheDocument()
        await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
        await confirmRunPreview(user)

        await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
        expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ dataset_names: ['ds_a'] })
      })

      it('waits for a successful listing before leaving out linked datasets', async () => {
        const user = userEvent.setup()
        jest.mocked(scenariosApi.listCompatibleDatasets).mockRejectedValueOnce(new Error('Listing offline'))
        renderDetail(`${ASSERT_PATH}?dataset=other_a&dataset=other_b`)

        expect(await screen.findByText(/Listing offline/)).toBeInTheDocument()
        expect(screen.queryByTestId('omitted-linked-datasets')).not.toBeInTheDocument()
        expect(screen.getByRole('button', { name: 'Remove other_a' })).toBeInTheDocument()
        await user.click(screen.getByRole('button', { name: "Retry loading this scenario's datasets" }))

        expect(await screen.findByTestId('omitted-linked-datasets')).toHaveTextContent(
          "The linked datasets other_a, other_b aren't stored datasets this scenario can use, so they weren't selected.",
        )
        expect(screen.queryByRole('toolbar', { name: 'Selected datasets' })).not.toBeInTheDocument()
        expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeEnabled()
      })

      it('names only the omitted datasets still selected when the listing recovers', async () => {
        const user = userEvent.setup()
        jest.mocked(scenariosApi.listCompatibleDatasets).mockRejectedValueOnce(new Error('Listing offline'))
        renderDetail(`${ASSERT_PATH}?dataset=ds_a&dataset=other_a&dataset=other_b`)

        expect(await screen.findByText(/Listing offline/)).toBeInTheDocument()
        await user.click(screen.getByRole('button', { name: 'Remove other_a' }))
        await user.click(screen.getByRole('button', { name: "Retry loading this scenario's datasets" }))

        expect(await screen.findByTestId('omitted-linked-datasets')).toHaveTextContent(
          "The linked dataset other_b isn't a stored dataset this scenario can use, so it wasn't selected.",
        )
        expect(screen.getByRole('button', { name: 'Remove ds_a' })).toBeInTheDocument()
        expect(screen.queryByRole('button', { name: 'Remove other_b' })).not.toBeInTheDocument()
      })

      it('keeps and launches a linked dataset the listing includes before it is stored', async () => {
        const user = userEvent.setup()
        jest.mocked(scenariosApi.listCompatibleDatasets).mockResolvedValue({ items: [
          { ...MISSING_HARMBENCH, name: 'own_set', selection_key: 'dataset:named:own_set' },
        ] })
        renderDetail(`${ASSERT_PATH}?dataset=own_set`)

        // Nothing fetches it now, but the launch loads the scan's datasets.
        expect(await screen.findByText('Loads at launch')).toBeInTheDocument()
        expect(screen.queryByTestId('omitted-linked-datasets')).not.toBeInTheDocument()
        await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
        await confirmRunPreview(user)

        await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
        expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ dataset_names: ['own_set'] })
        expect(scenariosApi.loadDatasets).not.toHaveBeenCalled()
      })

      it('keeps every linked dataset the compatible listing includes, without a warning', async () => {
        const user = userEvent.setup()
        renderDetail(`${ASSERT_PATH}?dataset=ds_a&dataset=ds_b`)

        expect(await screen.findByRole('button', { name: 'Remove ds_b' })).toBeInTheDocument()
        // The Add picker is enabled only once the compatible listing has loaded, so the check below is final.
        await waitFor(() => expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeEnabled())
        await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
        expect(screen.queryByTestId('omitted-linked-datasets')).not.toBeInTheDocument()
        await confirmRunPreview(user)

        await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
        expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ dataset_names: ['ds_a', 'ds_b'] })
      })
    })

    it('keeps every linked dataset name, including unknown ones, for the server to validate', async () => {
      const user = userEvent.setup()
      renderDetail(`${SCENARIO_PATH}?dataset=ds_a&dataset=missing_set&dataset=ds_b&dataset=ds_a`)

      expect(await screen.findByRole('button', { name: 'Remove missing_set' })).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Remove ds_a' })).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Remove ds_b' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Remove harmbench' })).not.toBeInTheDocument()
      expect(await screen.findByText('Import missing_set into PyRIT first.')).toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ dataset_names: ['ds_a', 'missing_set', 'ds_b'] })
    })

    it('keeps linked datasets when the catalog is unavailable', async () => {
      jest.mocked(scenariosApi.listCompatibleDatasets).mockRejectedValueOnce(new Error('Catalog offline'))
      renderDetail(`${SCENARIO_PATH}?dataset=ds_a`)

      expect(await screen.findByText(/Catalog offline/)).toBeInTheDocument()
      expect(screen.getByText('ds_a')).toBeInTheDocument()
      expect(screen.queryByText('harmbench')).not.toBeInTheDocument()
    })

    it('rejects a launch with linked datasets the scenario does not take, and launches without them', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({
        default_datasets: [],
        supported_parameter_names: ['objective_target', 'scenario_techniques', 'include_baseline'],
      }))
      renderDetail(`${SCENARIO_PATH}?preset_unrelated=1&dataset=ds_a&dataset=ds_b`)

      const unsupported = await screen.findByTestId('linked-datasets-error')
      expect(unsupported).toHaveTextContent("This scenario can't take the linked datasets: ds_a, ds_b.")
      const withoutDatasets = within(unsupported).getByRole('link', { name: 'Open without the linked datasets' })
      expect(withoutDatasets).toHaveAttribute('href', `${SCENARIO_PATH}?preset_unrelated=1`)
      await screen.findByRole('combobox', { name: 'Objective Target' })
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
      expect(mockStartRun).not.toHaveBeenCalled()

      await user.click(withoutDatasets)
      await waitFor(() => expect(screen.queryByTestId('linked-datasets-error')).not.toBeInTheDocument())
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].seed_groups).toBeUndefined()
    })

    it('rejects linked datasets on a scenario with fixed sources and offers to open it without them', async () => {
      mockGetScenario.mockResolvedValue(makeScenario({
        dataset_options: {
          mode: 'fixed', allowed_names: [], max_selected: null, total_limit: true,
          supports_overrides: true, filters: true,
        },
      }))
      renderDetail(`${SCENARIO_PATH}?dataset=ds_b`)

      const fixed = await screen.findByTestId('linked-datasets-error')
      expect(fixed).toHaveTextContent("This scenario can't take the linked datasets: ds_b.")
      expect(within(fixed).getByRole('link', { name: 'Open without the linked datasets' }))
        .toHaveAttribute('href', SCENARIO_PATH)
      expect(screen.queryByText('ds_b')).not.toBeInTheDocument()
      await screen.findByRole('combobox', { name: 'Objective Target' })
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
    })

    it('launches linked names exactly, so whitespace still names a different dataset', async () => {
      const user = userEvent.setup()
      renderDetail(`${SCENARIO_PATH}?dataset=%20returns%20&dataset=returns%20&dataset=%20returns%20`)

      const chips = await screen.findByRole('toolbar', { name: 'Selected datasets' })
      expect(within(chips).getAllByRole('button').map((chip) => chip.getAttribute('aria-label')))
        .toEqual(['Remove  returns ', 'Remove returns '])
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
      await confirmRunPreview(user)

      await waitFor(() => expect(mockStartRun).toHaveBeenCalledTimes(1))
      expect(mockStartRun.mock.calls[0][0].seed_groups).toEqual({ dataset_names: [' returns ', 'returns '] })
    })

    it('passes a blank linked dataset to the server and shows its error', async () => {
      // The backend's 422 problem body (middleware/error_handlers.py): a generic detail and the field message.
      mockEstimateRun.mockRejectedValue({
        isAxiosError: true,
        response: {
          status: 422,
          data: {
            type: '/errors/validation-error', title: 'Validation Error', status: 422,
            detail: 'Request validation failed',
            errors: [{
              field: 'body.seed_groups.dataset_names.0',
              message: 'Value error, Dataset names must be non-empty.',
              code: 'value_error',
            }],
          },
        },
      })
      renderDetail(`${SCENARIO_PATH}?dataset=%20&preset_unrelated=1`)

      await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledWith(
        'foundry.red_team_agent',
        expect.objectContaining({ seed_groups: { dataset_names: [' '] } }),
        expect.any(AbortSignal),
      ))
      const estimate = await screen.findByTestId('run-estimate')
      await waitFor(() => expect(within(estimate).getByRole('status'))
        .toHaveTextContent('Request validation failed: seed_groups.dataset_names.0: Dataset names must be non-empty.'))
      expect(screen.queryByTestId('linked-datasets-error')).not.toBeInTheDocument()
      expect(screen.queryByText('harmbench')).not.toBeInTheDocument()
    })
    it('starts a fresh form when a link names different datasets', async () => {
      const user = userEvent.setup()
      render(<FluentProvider theme={webLightTheme}><UserPreferencesProvider accountKey="local">
        <MemoryRouter initialEntries={[`${SCENARIO_PATH}?dataset=ds_a`]}>
          <Link to={`${SCENARIO_PATH}?dataset=ds_b`}>Use ds_b</Link>
          <Routes><Route path="/scanner/launch/:scenarioName" element={
            <ScenarioDetail targets={[]} defaultObjectiveTarget={null} defaultAdversarialTarget={null}
              labels={{ operator: 'roakey' }} defaultsReady onNavigate={jest.fn()} />
          } /></Routes>
        </MemoryRouter>
      </UserPreferencesProvider></FluentProvider>)

      expect(await screen.findByText('ds_a')).toBeInTheDocument()
      await user.click(screen.getByRole('link', { name: 'Use ds_b' }))

      expect(await screen.findByText('ds_b')).toBeInTheDocument()
      expect(screen.queryByText('ds_a')).not.toBeInTheDocument()
    })

    it('leaves the dataset picker optional for a scenario with its own datasets', async () => {
      renderDetail(SCENARIO_PATH)

      expect(await screen.findByRole('combobox', { name: 'Add dataset' })).not.toBeRequired()
    })
  })
})

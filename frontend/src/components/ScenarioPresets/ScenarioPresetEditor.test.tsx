import type { ReactNode } from 'react'

import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, Tab, TabList, webLightTheme } from '@fluentui/react-components'
import { createMemoryRouter, RouterProvider, Link, useLocation, useNavigate } from 'react-router'

import * as scenarioConfigForm from '@/components/Scenarios/scenarioConfigForm'
import { promptGeneratorsApi, scenarioPresetsApi, scenariosApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import { installRouterTestRequest } from '@/test-utils/routerRequest'
import { makeScenario } from '@/test-utils/scenarioFixtures'
import type {
  Parameter,
  RegisteredScenario,
  ScenarioDatasetRequest,
  ScenarioDatasetSettings,
  ScenarioPreset,
  ScenarioPresetResponse,
  ScenarioRunSizeEstimateResponse,
  ScorerInstance,
} from '@/types'

import ScenarioPresetEditor from './ScenarioPresetEditor'

jest.mock('@/services/api', () => ({
  datasetsApi: {
    listDatasets: jest.fn().mockResolvedValue({
      items: ['harmbench', 'xstest'].map((name) => ({
        name, selection_key: `dataset:named:${name}`, loaded: true, provider_available: true,
        logical_examples: 8, seed_pieces: null, objectives: null, modalities: ['text'],
        harm_categories: ['violence'], has_unlabeled_harm_categories: false,
      })),
    }),
  },
  promptGeneratorsApi: { list: jest.fn() },
  scenarioPresetsApi: {
    get: jest.fn(),
    create: jest.fn(),
    update: jest.fn(),
  },
  scenariosApi: {
    listCompatibleDatasets: jest.fn().mockResolvedValue({
      items: ['harmbench', 'xstest'].map((name) => ({
        name, selection_key: `dataset:named:${name}`, loaded: true, provider_available: true,
        logical_examples: 8, modalities: ['text'], harm_categories: ['violence'],
        has_unlabeled_harm_categories: false,
      })),
    }),
    loadDatasets: jest.fn(),
    listCatalog: jest.fn(),
    getScenario: jest.fn(),
    estimateRun: jest.fn(),
  },
}))

const mockGet = scenarioPresetsApi.get as jest.Mock
const mockCreate = scenarioPresetsApi.create as jest.Mock
const mockUpdate = scenarioPresetsApi.update as jest.Mock
const mockListCatalog = scenariosApi.listCatalog as jest.Mock
const mockGetScenario = scenariosApi.getScenario as jest.Mock
const mockEstimateRun = scenariosApi.estimateRun as jest.Mock
const mockListGenerators = promptGeneratorsApi.list as jest.Mock

const mockNavigate = jest.fn()

jest.mock('react-router', () => ({
  ...jest.requireActual('react-router'),
  useNavigate: jest.fn(() => mockNavigate),
}))

const mockUseNavigate = jest.mocked(useNavigate)
const SCENARIO = makeScenario()

const STORED_PRESET: ScenarioPreset = {
  name: 'nightly_probe',
  scenario_name: 'foundry.red_team_agent',
  description: 'Nightly smoke test.',
  techniques: ['crescendo'],
  include_baseline: false,
}

/** What the API returns for a preset that pinned two datasets: every field is present, each unset one as its default. */
const API_DATASETS: ScenarioDatasetRequest = {
  sources: [
    { name: 'harmbench', max_size: 'default', fetch: null },
    { name: 'xstest', max_size: 'default', fetch: null },
  ],
  max_per_dataset: 'default',
  max_total: 'default',
  fetch: null,
  filters: null,
}

function apiError(status: number, detail: string): unknown {
  return {
    isAxiosError: true,
    response: { status, data: { detail } },
  }
}


async function selectScenario(user: ReturnType<typeof userEvent.setup>, scenarioName: string): Promise<void> {
  await user.click(screen.getByRole('combobox', { name: 'Scenario' }))
  await user.click(await screen.findByRole('option', { name: scenarioName, exact: true }))
}

function submitPresetForm(): void {
  const form = screen.getByRole('button', { name: /^(Save preset|Saving\.\.\.)$/ }).closest('form')
  if (!form) throw new Error('Save preset must submit the preset form.')
  fireEvent.submit(form)
}

/** Drives the shared dataset table's limit popover the same way its own suite does. */
async function editLimit(user: ReturnType<typeof userEvent.setup>, label: string, value: string): Promise<void> {
  await user.click(await screen.findByRole('button', { name: `Edit ${label}` }))
  const all = screen.getByRole('checkbox', { name: `All available for ${label}` })
  if (all instanceof HTMLInputElement && all.checked) await user.click(all)
  const input = screen.getByRole('textbox', { name: label })
  await user.clear(input)
  await user.type(input, value)
}

function RouterProbe(): ReactNode {
  const location = useLocation()
  const navigate = useNavigate()
  return (
    <>
      <output aria-label="Current URL">{location.pathname}</output>
      <button type="button" onClick={() => void navigate('/other')}>Leave editor</button>
    </>
  )
}

// The app shell keeps a Fluent tab list mounted across routes. That keeps the
// shared accessibility manager alive when a routed dialog unmounts, which is
// what restores the background the dialog had hidden. The harness mirrors the
// shell for that reason: with the dialog as the only holder, the manager is
// disposed together with it and the restore can be lost.
function AppShell(): ReactNode {
  return (
    <TabList defaultSelectedValue="presets" aria-label="Sections">
      <Tab value="presets">Presets</Tab>
    </TabList>
  )
}

interface EditorScorerProps {
  scorers?: ScorerInstance[]
  scorersLoading?: boolean
}

function buildPresetRouter(initialPath: string, parentPath?: string, scorerProps: EditorScorerProps = {}) {
  return createMemoryRouter([
    {
      path: '/registry/scenario-presets/new',
      element: (
        <>
          <ScenarioPresetEditor mode="create" />
          <RouterProbe />
        </>
      ),
    },
    {
      path: '/registry/scenario-presets/:presetName/edit',
      element: (
        <>
          <ScenarioPresetEditor mode="edit" {...scorerProps} />
          <RouterProbe />
        </>
      ),
    },
    {
      path: '/registry/scenario-presets',
      element: <><h1>Preset library</h1><RouterProbe /></>,
    },
    {
      path: '/other',
      element: <><h1>Other page</h1><RouterProbe /></>,
    },
  ], { initialEntries: parentPath ? [parentPath, initialPath] : [initialPath] })
}

function renderCreate() {
  const router = buildPresetRouter('/registry/scenario-presets/new')
  return {
    router,
    ...render(
      <FluentProvider theme={webLightTheme}>
        <AppShell />
        <RouterProvider router={router} />
      </FluentProvider>,
    ),
  }
}

function renderEdit(name = 'nightly_probe', scorers?: ScorerInstance[], { scorersLoading = false } = {}) {
  const router = buildPresetRouter(`/registry/scenario-presets/${name}/edit`, undefined, { scorers, scorersLoading })
  return {
    router,
    ...render(
      <FluentProvider theme={webLightTheme}>
        <AppShell />
        <RouterProvider router={router} />
      </FluentProvider>,
    ),
  }
}

async function listThreeHarmCategories(): Promise<() => void> {
  const listing = scenariosApi.listCompatibleDatasets as jest.Mock
  const { items } = await listing('probe')
  const original = listing.getMockImplementation()
  listing.mockResolvedValue({
    items: items.map((item) => ({
      ...item,
      harm_categories: item.name === 'harmbench' ? ['hate', 'violence'] : ['toxicity'],
    })),
  })
  return () => listing.mockImplementation(original)
}

/** A clean editor neither objects to unloading nor asks before an in-app navigation. */
async function expectToLeaveWithoutPrompt(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  const event = new Event('beforeunload', { cancelable: true })
  window.dispatchEvent(event)
  expect(event.defaultPrevented).toBe(false)
  await user.click(screen.getByRole('button', { name: 'Leave editor' }))
  expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
}

let restoreRouterRequest: (() => void) | null = null

beforeEach(() => {
  restoreRouterRequest = installRouterTestRequest()
  jest.clearAllMocks()
  for (const mock of [mockGet, mockCreate, mockUpdate, mockListCatalog, mockGetScenario, mockEstimateRun, mockListGenerators]) {
    mock.mockReset()
  }
  mockListGenerators.mockResolvedValue({ items: [] })
  mockUseNavigate.mockReturnValue(mockNavigate)
  mockListCatalog.mockResolvedValue({
    items: [SCENARIO],
    pagination: { has_more: false, next_cursor: null },
  })
  mockGetScenario.mockResolvedValue(SCENARIO)
  mockEstimateRun.mockResolvedValue(SCENARIO.default_run_size)
  mockGet.mockResolvedValue({ preset: STORED_PRESET, version: 'v1', issues: [] })
  mockCreate.mockResolvedValue({ preset: STORED_PRESET, version: 'v1', issues: [] })
  mockUpdate.mockResolvedValue({ preset: STORED_PRESET, version: 'v2', issues: [] })
})

afterEach(() => {
  restoreRouterRequest?.()
})

describe('ScenarioPresetEditor create mode', () => {
  it('cannot save before a scenario is chosen', async () => {
    renderCreate()

    expect(await screen.findByTestId('scenario-preset-editor')).toBeInTheDocument()
    expect(screen.getByTestId('save-preset-btn')).toBeDisabled()
  })

  it('creates a preset that pins nothing the operator left at the scenario default', async () => {
    const user = userEvent.setup()
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'nightly_probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockCreate).toHaveBeenCalledWith({
      name: 'nightly_probe',
      scenario_name: 'foundry.red_team_agent',
    }))
    expect(mockUpdate).not.toHaveBeenCalled()
    expect(mockNavigate).toHaveBeenCalledWith('/registry/scenario-presets')
  })

  it('pins a technique selection the operator moved off the scenario default', async () => {
    const user = userEvent.setup()
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'nightly_probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))

    await user.click(await screen.findByTestId('technique-crescendo'))
    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockCreate).toHaveBeenCalledWith({
      name: 'nightly_probe',
      scenario_name: 'foundry.red_team_agent',
      techniques: ['default_technique', 'crescendo'],
    }))
  })

  it('creates a preset hidden from the Scanner when the operator turns that off', async () => {
    const user = userEvent.setup()
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'nightly_probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))
    const visibility = screen.getByRole('switch', { name: /add to scanner/i })
    expect(visibility).toBeChecked()
    await user.click(visibility)

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockCreate).toHaveBeenCalledWith({
      name: 'nightly_probe',
      scenario_name: 'foundry.red_team_agent',
      show_in_scanner: false,
    }))
  })

  it('rejects a name the server pattern would reject, without calling the API', async () => {
    const user = userEvent.setup()
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'Nightly-Probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    expect(await screen.findByText(/Use lowercase letters/)).toBeInTheDocument()
    expect(mockCreate).not.toHaveBeenCalled()
  })

  it('reports a duplicate name returned by the server', async () => {
    const user = userEvent.setup()
    mockCreate.mockRejectedValue(apiError(409, 'A preset named "nightly_probe" already exists.'))
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'nightly_probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    expect(
      await screen.findByText('A preset named "nightly_probe" already exists.'),
    ).toBeInTheDocument()
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it('reports a missing admin permission', async () => {
    const user = userEvent.setup()
    mockCreate.mockRejectedValue(apiError(403, 'Admin access required.'))
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'nightly_probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    expect(await screen.findByText('Admin access required.')).toBeInTheDocument()
  })

  it('reports an unselectable technique set rather than saving an empty one', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      default_techniques: [],
      default_technique: 'all',
      aggregate_techniques: ['all'],
    }))
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'nightly_probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    expect(await screen.findByText('Select at least one technique.')).toBeInTheDocument()
    expect(mockCreate).not.toHaveBeenCalled()
  })

  it('cannot save the previous scenario while a newly picked scenario is loading', async () => {
    const user = userEvent.setup()
    const multilingual = makeScenario({ scenario_name: 'airt.multilingual' })
    mockListCatalog.mockResolvedValue({
      items: [SCENARIO, multilingual],
      pagination: { has_more: false, next_cursor: null },
    })
    let resolveMultilingual: (scenario: typeof multilingual) => void = () => {}
    mockGetScenario.mockImplementation((scenarioName: string) => (scenarioName === 'airt.multilingual'
      ? new Promise((resolve) => { resolveMultilingual = resolve })
      : Promise.resolve(SCENARIO)))
    renderCreate()

    await user.type(await screen.findByTestId('preset-name-input'), 'nightly_probe')
    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))
    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())

    await user.click(screen.getByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'airt.multilingual' }))

    expect(await screen.findByText('Loading scenario...')).toBeInTheDocument()
    expect(screen.getByTestId('save-preset-btn')).toBeDisabled()
    fireEvent.submit(screen.getByTestId('save-preset-btn').closest('form') as HTMLFormElement)
    expect(mockCreate).not.toHaveBeenCalled()

    await act(async () => resolveMultilingual(multilingual))
    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockCreate).toHaveBeenCalledTimes(1))
    expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({ scenario_name: 'airt.multilingual' }))
  })

  it('reports a failure to load the scenario the operator picked', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockRejectedValue(apiError(503, 'Scenario registry is unavailable.'))
    renderCreate()

    await user.click(await screen.findByTestId('preset-scenario-select'))
    await user.click(await screen.findByRole('option', { name: 'foundry.red_team_agent' }))

    expect(await screen.findByText('Scenario registry is unavailable.')).toBeInTheDocument()
    expect(screen.getByTestId('save-preset-btn')).toBeDisabled()
  })
})

describe('ScenarioPresetEditor scenario selection ownership', () => {
  const REPLACEMENT_SCENARIO = makeScenario({
    scenario_name: 'airt.multilingual',
    all_techniques: ['multilingual'],
    default_techniques: ['multilingual'],
    supported_parameters: [
      { name: 'languages', type_name: 'list[str]', is_list: true, required: false, default: ['Spanish'] },
    ],
  })
  const LATEST_SCENARIO = makeScenario({
    scenario_name: 'garak.prompt_inject',
    all_techniques: ['prompt_inject'],
    default_techniques: ['prompt_inject'],
  })

  beforeEach(() => {
    mockListCatalog.mockResolvedValue({
      items: [SCENARIO, REPLACEMENT_SCENARIO, LATEST_SCENARIO],
      pagination: { has_more: false, next_cursor: null },
    })
  })

  async function renderSelectedCreate(
    user: ReturnType<typeof userEvent.setup>,
  ): Promise<ReturnType<typeof renderCreate>> {
    const view = renderCreate()
    await user.type(await screen.findByRole('textbox', { name: 'Name' }), 'nightly_probe')
    await selectScenario(user, SCENARIO.scenario_name)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Save preset' })).toBeEnabled())
    return view
  }

  it('disables Save during a pending replacement and saves only the replacement configuration', async () => {
    const user = userEvent.setup()
    await renderSelectedCreate(user)
    await user.click(screen.getByTestId('technique-crescendo'))
    const replacement = deferred<RegisteredScenario>()
    mockGetScenario.mockReturnValueOnce(replacement.promise)

    await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)

    expect(screen.getByText('Loading scenario...')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Scenario' })).toHaveValue(REPLACEMENT_SCENARIO.scenario_name)
    const save = screen.getByRole('button', { name: 'Save preset' })
    expect(save).toBeDisabled()
    await user.click(save)
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockNavigate).not.toHaveBeenCalled()

    await act(async () => { replacement.resolve(REPLACEMENT_SCENARIO) })
    expect(await screen.findByRole('textbox', { name: 'languages' })).toHaveValue('Spanish')
    expect(save).toBeEnabled()
    await user.click(save)
    expect(mockCreate).toHaveBeenCalledWith({
      name: 'nightly_probe',
      scenario_name: REPLACEMENT_SCENARIO.scenario_name,
    })
    expect(mockNavigate).toHaveBeenCalledWith('/registry/scenario-presets')
  })

  it('guards a programmatic submit during pending replacement metadata', async () => {
    const user = userEvent.setup()
    await renderSelectedCreate(user)
    const replacement = deferred<RegisteredScenario>()
    mockGetScenario.mockReturnValueOnce(replacement.promise)
    await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)

    submitPresetForm()

    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockUpdate).not.toHaveBeenCalled()
    expect(mockNavigate).not.toHaveBeenCalled()
    expect(screen.getByRole('alert')).toHaveTextContent('Wait for the selected scenario to finish loading.')
    await act(async () => { replacement.resolve(REPLACEMENT_SCENARIO) })
  })

  it('guards a programmatic submit before the selection event finishes rendering', async () => {
    const user = userEvent.setup()
    await renderSelectedCreate(user)
    const replacement = deferred<RegisteredScenario>()
    mockGetScenario.mockReturnValueOnce(replacement.promise)
    await user.click(screen.getByRole('combobox', { name: 'Scenario' }))
    const option = await screen.findByRole('option', { name: REPLACEMENT_SCENARIO.scenario_name, exact: true })
    let selectionStarted = false
    const submitDuringSelection = (): void => {
      selectionStarted = mockGetScenario.mock.calls.length === 2
      submitPresetForm()
    }
    document.addEventListener('click', submitDuringSelection, { once: true })
    try {
      await user.click(option)

      expect(selectionStarted).toBe(true)
      expect(mockCreate).not.toHaveBeenCalled()
      expect(mockNavigate).not.toHaveBeenCalled()
    } finally {
      document.removeEventListener('click', submitDuringSelection)
      await act(async () => { replacement.resolve(REPLACEMENT_SCENARIO) })
    }
  })

  it('rejects resolved metadata that does not match the selected identity', async () => {
    const user = userEvent.setup()
    await renderSelectedCreate(user)
    mockGetScenario.mockResolvedValueOnce(SCENARIO)

    await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)

    expect(await screen.findByText(/metadata does not match the selected scenario/i)).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Scenario' })).toHaveValue(REPLACEMENT_SCENARIO.scenario_name)
    expect(screen.getByRole('button', { name: 'Save preset' })).toBeDisabled()
    submitPresetForm()
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it('keeps the latest selection and its edits when responses arrive in reverse order', async () => {
    const user = userEvent.setup()
    await renderSelectedCreate(user)
    const older = deferred<RegisteredScenario>()
    const latest = deferred<RegisteredScenario>()
    mockGetScenario.mockReturnValueOnce(older.promise).mockReturnValueOnce(latest.promise)

    await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)
    expect(screen.getByRole('combobox', { name: 'Scenario' })).toBeEnabled()
    await selectScenario(user, LATEST_SCENARIO.scenario_name)
    await act(async () => { latest.resolve(LATEST_SCENARIO) })
    await user.click(screen.getByRole('checkbox', { name: /^baseline$/i }))
    await act(async () => { older.resolve(REPLACEMENT_SCENARIO) })

    expect(screen.getByRole('combobox', { name: 'Scenario' })).toHaveValue(LATEST_SCENARIO.scenario_name)
    expect(screen.getByRole('checkbox', { name: /^baseline$/i })).not.toBeChecked()
    expect(screen.queryByRole('textbox', { name: 'languages' })).not.toBeInTheDocument()
    const save = screen.getByRole('button', { name: 'Save preset' })
    expect(save).toBeEnabled()
    await user.click(save)
    expect(mockCreate).toHaveBeenCalledWith({
      name: 'nightly_probe',
      scenario_name: LATEST_SCENARIO.scenario_name,
      include_baseline: false,
    })
  })

  it.each(['resolve', 'reject'] as const)(
    'ignores an older request that %ss while the latest selection is pending',
    async (outcome: 'resolve' | 'reject') => {
      const user = userEvent.setup()
      await renderSelectedCreate(user)
      const older = deferred<RegisteredScenario>()
      const latest = deferred<RegisteredScenario>()
      mockGetScenario.mockReturnValueOnce(older.promise).mockReturnValueOnce(latest.promise)

      await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)
      expect(screen.getByRole('combobox', { name: 'Scenario' })).toBeEnabled()
      await selectScenario(user, LATEST_SCENARIO.scenario_name)
      await act(async () => {
        if (outcome === 'resolve') older.resolve(REPLACEMENT_SCENARIO)
        else older.reject(apiError(503, 'Older scenario request failed.'))
      })

      expect(screen.getByText('Loading scenario...')).toBeInTheDocument()
      expect(screen.getByRole('combobox', { name: 'Scenario' })).toHaveValue(LATEST_SCENARIO.scenario_name)
      expect(screen.getByRole('button', { name: 'Save preset' })).toBeDisabled()
      expect(screen.queryByText('Older scenario request failed.')).not.toBeInTheDocument()
      submitPresetForm()
      expect(mockCreate).not.toHaveBeenCalled()
      await act(async () => { latest.resolve(LATEST_SCENARIO) })
      expect(screen.getByRole('button', { name: 'Save preset' })).toBeEnabled()
    },
  )

  it('keeps a failed selection and its error without saving the old configuration, then permits retry', async () => {
    const user = userEvent.setup()
    await renderSelectedCreate(user)
    await user.type(screen.getByRole('textbox', { name: 'Description' }), 'Keep this draft.')
    mockGetScenario.mockRejectedValueOnce(apiError(503, 'Replacement scenario is unavailable.'))

    await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)

    expect(await screen.findByText('Replacement scenario is unavailable.')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Scenario' })).toHaveValue(REPLACEMENT_SCENARIO.scenario_name)
    expect(screen.queryByText('Loading scenario...')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save preset' })).toBeDisabled()
    submitPresetForm()
    expect(screen.getByText('Replacement scenario is unavailable.')).toBeInTheDocument()
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockNavigate).not.toHaveBeenCalled()

    mockGetScenario.mockResolvedValueOnce(REPLACEMENT_SCENARIO)
    await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)
    expect(await screen.findByRole('textbox', { name: 'languages' })).toHaveValue('Spanish')
    expect(screen.queryByText('Replacement scenario is unavailable.')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Save preset' }))
    expect(mockCreate).toHaveBeenCalledWith({
      name: 'nightly_probe',
      scenario_name: REPLACEMENT_SCENARIO.scenario_name,
      description: 'Keep this draft.',
    })
  })

  it('leaves pending replacement metadata behind when Cancel navigates to the library', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    await renderSelectedCreate(user)
    const replacement = deferred<RegisteredScenario>()
    mockGetScenario.mockReturnValueOnce(replacement.promise)
    await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)
    expect(screen.getByText('Loading scenario...')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByRole('heading', { name: 'Preset library' })).toBeInTheDocument()
    await act(async () => { replacement.resolve(REPLACEMENT_SCENARIO) })

    expect(screen.getByRole('heading', { name: 'Preset library' })).toBeInTheDocument()
    expect(screen.queryByText('Loading scenario...')).not.toBeInTheDocument()
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockUpdate).not.toHaveBeenCalled()
  })

  it('blocks in-app navigation until unsaved preset edits are discarded', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    renderEdit()
    await user.type(await screen.findByTestId('preset-description-input'), ' Updated.')
    const leave = screen.getByRole('button', { name: 'Leave editor' })

    await user.click(leave)
    expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(
      '/registry/scenario-presets/nightly_probe/edit',
    )

    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    await waitFor(() => expect(screen.queryByRole('dialog', { name: /discard/i })).not.toBeInTheDocument())
    await waitFor(() => expect(leave).toHaveFocus())

    await user.click(leave)
    await user.click(await screen.findByRole('button', { name: 'Discard changes' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
  })

  it('navigates to the library without a prompt after saving unsaved edits', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    renderCreate()
    const nameInput = await screen.findByRole('textbox', { name: 'Name', exact: true })
    await user.type(nameInput, 'fresh_preset')
    const scenarioCombo = screen.getByRole('combobox', { name: 'Scenario', exact: true })
    await user.click(scenarioCombo)
    await user.click(await screen.findByRole('option', { name: SCENARIO.scenario_name, exact: true }))

    const save = await screen.findByRole('button', { name: 'Save preset' })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    expect(await screen.findByRole('heading', { name: 'Preset library' })).toBeInTheDocument()
    expect(screen.queryByRole('dialog', { name: /discard/i })).not.toBeInTheDocument()
    expect(mockCreate).toHaveBeenCalledTimes(1)
  })

  it('requests browser confirmation before unloading unsaved preset edits', async () => {
    const user = userEvent.setup()
    renderEdit()
    await user.type(await screen.findByTestId('preset-description-input'), ' Updated.')

    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
  })

  it('leaves a clean preset editor without a discard prompt', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    const scenario = deferred<RegisteredScenario>()
    mockGetScenario.mockReturnValueOnce(scenario.promise)
    renderEdit()
    await screen.findByTestId('preset-description-input')

    // Untouched while the stored scenario is still loading.
    const duringLoad = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(duringLoad)
    expect(duringLoad.defaultPrevented).toBe(false)

    // Untouched after the stored scenario has loaded.
    scenario.resolve(SCENARIO)
    expect(await screen.findByTestId('technique-crescendo')).toBeChecked()
    await waitFor(() => expect(screen.queryByText('Loading scenario...')).not.toBeInTheDocument())
    const afterLoad = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(afterLoad)
    expect(afterLoad.defaultPrevented).toBe(false)

    await user.click(screen.getByRole('button', { name: 'Leave editor' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
  })

  it('keeps the leave guard on while the stored scenario is still loading', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGetScenario.mockReturnValueOnce(deferred<RegisteredScenario>().promise)
    renderEdit()

    const description = await screen.findByRole('textbox', { name: 'Description' })
    expect(screen.getByText('Loading scenario...')).toBeInTheDocument()
    await user.type(description, 'Typed while the scenario loads.')

    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)

    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(
      '/registry/scenario-presets/nightly_probe/edit',
    )
  })

  it('stays on the page chosen while a save was pending once the save completes', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    const saving = deferred<ScenarioPresetResponse>()
    mockUpdate.mockReturnValueOnce(saving.promise)
    renderEdit()

    await user.type(await screen.findByRole('textbox', { name: 'Description' }), ' Updated.')
    const save = screen.getByRole('button', { name: 'Save preset' })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)
    expect(await screen.findByRole('button', { name: 'Saving...' })).toBeDisabled()

    await user.click(screen.getByRole('button', { name: 'Leave editor' }))
    expect(await screen.findByRole('dialog', { name: 'Leave while saving?' })).toHaveTextContent(
      'The save continues after you leave. If it fails, you will not see the error.',
    )
    await user.click(screen.getByRole('button', { name: 'Leave' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()

    await act(async () => { saving.resolve({ preset: STORED_PRESET, version: 'v2', issues: [] }) })

    expect(screen.getByRole('heading', { name: 'Other page' })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Preset library' })).not.toBeInTheDocument()
  })

  it('keeps leave protection while a save is pending and after it is rejected', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    const saving = deferred<ScenarioPresetResponse>()
    mockUpdate.mockReturnValueOnce(saving.promise)
    renderEdit()

    await user.type(await screen.findByTestId('preset-description-input'), ' Updated.')
    const save = screen.getByRole('button', { name: 'Save preset' })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    // The pending save dialog is found by role alone, because its wording
    // differs from the discard dialog.
    await user.click(screen.getByRole('button', { name: 'Leave editor' }))
    expect(await screen.findByRole('dialog')).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(
      '/registry/scenario-presets/nightly_probe/edit',
    )
    await user.keyboard('{Escape}')

    await act(async () => { saving.reject(apiError(409, 'The preset changed since it was loaded.')) })
    expect(await screen.findByText('The preset changed since it was loaded.')).toBeInTheDocument()
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)

    await user.click(await screen.findByRole('button', { name: 'Leave editor' }))
    expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(
      '/registry/scenario-presets/nightly_probe/edit',
    )
  })

  it('does not treat the click order of a restored technique selection as an edit', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, techniques: ['crescendo', 'default_technique'] },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    const crescendo = await screen.findByTestId('technique-crescendo')
    expect(crescendo).toBeChecked()
    expect(screen.getByTestId('technique-default_technique')).toBeChecked()
    await user.click(crescendo)
    expect(crescendo).not.toBeChecked()
    await user.click(crescendo)
    expect(crescendo).toBeChecked()

    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(false)
    await user.click(screen.getByRole('button', { name: 'Leave editor' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
  })

  it('does not treat the click order of a restored dataset selection as an edit', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, datasets: API_DATASETS },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    const removeHarmbench = await screen.findByRole('button', { name: 'Remove harmbench' })
    await user.click(removeHarmbench)
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(await screen.findByRole('option', { name: 'harmbench (Unknown)', exact: true }))
    expect(await screen.findByRole('button', { name: 'Remove harmbench' })).toBeInTheDocument()

    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(false)
    await user.click(screen.getByRole('button', { name: 'Leave editor' }))
    expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
  })

  it('does not treat the click order of a restored filter selection as an edit', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    // Three harm categories across the two stored datasets, and a preset that keeps two of them.
    const listedDatasets = scenariosApi.listCompatibleDatasets as jest.Mock
    const { items } = await scenariosApi.listCompatibleDatasets('probe')
    const defaultListing = listedDatasets.getMockImplementation()
    listedDatasets.mockResolvedValue({
      items: items.map((item) => ({
        ...item,
        harm_categories: item.name === 'harmbench' ? ['hate', 'violence'] : ['toxicity'],
      })),
    })
    mockGet.mockResolvedValue({
      preset: {
        ...STORED_PRESET,
        datasets: {
          ...API_DATASETS,
          filters: { harm_categories: ['hate', 'violence'] },
        },
      },
      version: 'v1',
      issues: [],
    })
    try {
      renderEdit()

      const hate = 'Filter harm category hate'
      await screen.findByRole('button', { name: hate, pressed: true })
      await user.click(screen.getByRole('button', { name: hate }))
      await screen.findByRole('button', { name: hate, pressed: false })
      await user.click(screen.getByRole('button', { name: hate }))
      await screen.findByRole('button', { name: hate, pressed: true })

      const event = new Event('beforeunload', { cancelable: true })
      window.dispatchEvent(event)
      expect(event.defaultPrevented).toBe(false)
      await user.click(screen.getByRole('button', { name: 'Leave editor' }))
      expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
    } finally {
      listedDatasets.mockImplementation(defaultListing)
    }
  })

  it('does not treat a re-selected filter group as an edit', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    // Three harm categories across the two stored datasets, and a preset that keeps
    // two of them alongside a second filter key.
    const listedDatasets = scenariosApi.listCompatibleDatasets as jest.Mock
    const { items } = await scenariosApi.listCompatibleDatasets('probe')
    const defaultListing = listedDatasets.getMockImplementation()
    listedDatasets.mockResolvedValue({
      items: items.map((item) => ({
        ...item,
        harm_categories: item.name === 'harmbench' ? ['hate', 'violence'] : ['toxicity'],
      })),
    })
    mockGet.mockResolvedValue({
      preset: {
        ...STORED_PRESET,
        datasets: {
          ...API_DATASETS,
          filters: { harm_categories: ['hate', 'violence'], data_types: ['text'] },
        },
      },
      version: 'v1',
      issues: [],
    })
    try {
      renderEdit()

      // Checking the last missing harm category deletes the key, because every
      // value is selected, and unchecking it adds the key back at the end. The
      // selection ends where it started, so neither step may read as an edit.
      const toxicity = 'Filter harm category toxicity'
      await screen.findByRole('button', { name: toxicity, pressed: false })
      await user.click(screen.getByRole('button', { name: toxicity }))
      await screen.findByRole('button', { name: toxicity, pressed: true })
      await user.click(screen.getByRole('button', { name: toxicity }))
      await screen.findByRole('button', { name: toxicity, pressed: false })

      const event = new Event('beforeunload', { cancelable: true })
      window.dispatchEvent(event)
      expect(event.defaultPrevented).toBe(false)
      await user.click(screen.getByRole('button', { name: 'Leave editor' }))
      expect(await screen.findByRole('heading', { name: 'Other page' })).toBeInTheDocument()
    } finally {
      listedDatasets.mockImplementation(defaultListing)
    }
  })

  it('does not treat a toggled filter chip as an edit when the stored preset has no filters', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    const restoreListing = await listThreeHarmCategories()
    // The API returns null for a preset that stored no filters, and the table drops the
    // key again once every value is selected, so the request ends without it.
    mockGet.mockResolvedValue({ preset: { ...STORED_PRESET, datasets: API_DATASETS }, version: 'v1', issues: [] })
    try {
      renderEdit()

      const hate = 'Filter harm category hate'
      await screen.findByRole('button', { name: hate, pressed: true })
      await user.click(screen.getByRole('button', { name: hate }))
      await screen.findByRole('button', { name: hate, pressed: false })
      await user.click(screen.getByRole('button', { name: hate }))
      await screen.findByRole('button', { name: hate, pressed: true })

      await expectToLeaveWithoutPrompt(user)
    } finally {
      restoreListing()
    }
  })

  it('does not treat a retyped total as an edit', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, datasets: { ...API_DATASETS, max_total: 20 } },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    // A reset drops max_total from the request, so typing it again appends the key after
    // the fields the API had returned ahead of it.
    await editLimit(user, 'Maximum objectives', '30')
    await user.click(screen.getByRole('button', { name: /^Reset to / }))
    await user.click(screen.getByRole('button', { name: 'Done' }))
    await editLimit(user, 'Maximum objectives', '20')

    await expectToLeaveWithoutPrompt(user)
  })

  it('does not treat a reset total as an edit when the preset stored the default', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGet.mockResolvedValue({ preset: { ...STORED_PRESET, datasets: API_DATASETS }, version: 'v1', issues: [] })
    renderEdit()

    // The API spells an unset total out as 'default', and the table writes nothing instead.
    await editLimit(user, 'Maximum objectives', '20')
    await user.click(screen.getByRole('button', { name: /^Reset to / }))

    await expectToLeaveWithoutPrompt(user)
  })

  it('does not treat a reset dataset limit as an edit', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGet.mockResolvedValue({ preset: { ...STORED_PRESET, datasets: API_DATASETS }, version: 'v1', issues: [] })
    renderEdit()

    await user.click(await screen.findByRole('button', { name: 'Remove harmbench' }))
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(await screen.findByRole('option', { name: 'harmbench (Unknown)', exact: true }))
    // The picker adds the dataset back without its unset fields, and resetting its limit
    // leaves an explicit 'default' behind.
    await editLimit(user, 'harmbench objective limit', '10')
    await user.click(screen.getByRole('button', { name: /^Reset to / }))

    await expectToLeaveWithoutPrompt(user)
  })

  it('asks before the browser back button leaves unsaved edits, and stays when kept', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    const router = buildPresetRouter(
      '/registry/scenario-presets/nightly_probe/edit', '/registry/scenario-presets',
    )
    render(
      <FluentProvider theme={webLightTheme}>
        <AppShell />
        <RouterProvider router={router} />
      </FluentProvider>,
    )
    await user.type(await screen.findByTestId('preset-description-input'), ' Updated.')

    // Back is a POP, which the router handles on another path than a link or a navigate call.
    await act(async () => { void router.navigate(-1) })
    expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(await screen.findByLabelText('Current URL')).toHaveTextContent(
      '/registry/scenario-presets/nightly_probe/edit',
    )
    expect(await screen.findByTestId('preset-description-input')).toHaveValue('Nightly smoke test. Updated.')
  })

  it('does not apply replacement metadata after unmount', async () => {
    const user = userEvent.setup()
    const view = await renderSelectedCreate(user)
    const replacement = deferred<RegisteredScenario>()
    mockGetScenario.mockReturnValueOnce(replacement.promise)
    const initializeConfig = jest.spyOn(scenarioConfigForm, 'initialScenarioConfigState')
    try {
      await selectScenario(user, REPLACEMENT_SCENARIO.scenario_name)
      view.unmount()
      await act(async () => { replacement.resolve(REPLACEMENT_SCENARIO) })

      expect(initializeConfig).not.toHaveBeenCalled()
      expect(mockCreate).not.toHaveBeenCalled()
      expect(mockUpdate).not.toHaveBeenCalled()
      expect(mockNavigate).not.toHaveBeenCalled()
    } finally {
      initializeConfig.mockRestore()
    }
  })

  it('does not cancel an accepted save on unmount or accept a duplicate programmatic submit', async () => {
    const user = userEvent.setup()
    const view = await renderSelectedCreate(user)
    const saving = deferred<ScenarioPresetResponse>()
    mockCreate.mockReturnValueOnce(saving.promise)

    await user.click(screen.getByRole('button', { name: 'Save preset' }))
    expect(mockCreate).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Saving...' })).toBeDisabled()
    expect(screen.getByRole('combobox', { name: 'Scenario' })).toBeDisabled()
    submitPresetForm()
    view.unmount()
    await act(async () => { saving.resolve({ preset: STORED_PRESET, version: 'v1', issues: [] }) })

    expect(mockCreate).toHaveBeenCalledTimes(1)
    // The editor was left before the save finished, so its result must not redirect.
    expect(mockNavigate).not.toHaveBeenCalled()
  })
})

describe('ScenarioPresetEditor edit mode', () => {
  it('loads the stored preset and pins its name and scenario', async () => {
    renderEdit()

    expect(await screen.findByTestId('scenario-preset-editor')).toBeInTheDocument()
    expect(screen.getByTestId('preset-name-input')).toBeDisabled()
    expect(screen.getByTestId('preset-name-input')).toHaveValue('nightly_probe')
    expect(screen.getByTestId('preset-description-input')).toHaveValue('Nightly smoke test.')
  })

  it('updates with the version it read so a concurrent edit is not overwritten', async () => {
    const user = userEvent.setup()
    renderEdit()

    await user.click(await screen.findByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ name: 'nightly_probe', techniques: ['crescendo'] }),
      'v1',
    ))
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockNavigate).toHaveBeenCalledWith('/registry/scenario-presets')
  })

  it('preserves stored list values when edit metadata finishes loading', async () => {
    const user = userEvent.setup()
    const metadata = deferred<RegisteredScenario>()
    const languages = ['French', 'German']
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, scenario_params: { languages } },
      version: 'v1',
      issues: [],
    })
    mockGetScenario.mockReturnValueOnce(metadata.promise)
    renderEdit()

    expect(await screen.findByRole('button', { name: 'Save preset' })).toBeDisabled()
    await act(async () => {
      metadata.resolve(makeScenario({
        supported_parameters: [
          { name: 'languages', type_name: 'list[str]', is_list: true, required: false, default: ['English'] },
        ],
      }))
    })
    expect(await screen.findByRole('textbox', { name: 'languages' })).toHaveValue('French, German')
    await user.type(screen.getByRole('textbox', { name: 'Description' }), ' Updated.')
    await user.click(screen.getByRole('button', { name: 'Save preset' }))

    expect(mockUpdate).toHaveBeenCalledWith(
      STORED_PRESET.name,
      expect.objectContaining({ techniques: STORED_PRESET.techniques, scenario_params: { languages } }),
      'v1',
    )
  })

  it('reports a version conflict instead of navigating away', async () => {
    const user = userEvent.setup()
    mockUpdate.mockRejectedValue(apiError(409, 'The preset changed since it was loaded.'))
    renderEdit()

    await user.click(await screen.findByTestId('save-preset-btn'))

    expect(await screen.findByText('The preset changed since it was loaded.')).toBeInTheDocument()
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it('keeps pinned techniques this deployment does not offer instead of rewriting them', async () => {
    const user = userEvent.setup()
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, techniques: ['crescendo', 'retired_attack'] },
      version: 'v1',
      issues: [{ field: 'techniques', message: "Technique 'retired_attack' is not available." }],
    })

    renderEdit()

    expect(await screen.findByTestId('dropped-techniques-warning')).toHaveTextContent(
      'retired_attack',
    )
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ techniques: ['crescendo', 'retired_attack'] }),
      'v1',
    ))
  })

  it('keeps a converter-qualified technique through an unrelated edit', async () => {
    const user = userEvent.setup()
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, techniques: ['crescendo:converter.translation_spanish'] },
      version: 'v1',
      issues: [],
    })

    renderEdit()

    await user.type(await screen.findByTestId('preset-description-input'), ' Updated.')
    expect(screen.queryByTestId('dropped-techniques-warning')).not.toBeInTheDocument()
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ techniques: ['crescendo:converter.translation_spanish'] }),
      'v1',
    ))
  })

  it('shows modifier validation from the server even when the base technique is available', async () => {
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, techniques: ['crescendo:converter.missing'] },
      version: 'v1',
      issues: [{ field: 'techniques', message: "Converter 'missing' is not registered." }],
    })

    renderEdit()

    expect(await screen.findByTestId('dropped-techniques-warning')).toHaveTextContent(
      "Converter 'missing' is not registered.",
    )
    expect(screen.getByTestId('techniques-without-checkbox')).toHaveTextContent('crescendo:converter.missing')
  })

  it('does not invent a technique issue for a token the server accepts', async () => {
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, techniques: ['server_extension'] },
      version: 'v1',
      issues: [{ field: 'scenario_params', message: 'A parameter is unavailable.' }],
    })

    renderEdit()

    expect(await screen.findByTestId('techniques-without-checkbox')).toHaveTextContent('server_extension')
    expect(screen.queryByTestId('dropped-techniques-warning')).not.toBeInTheDocument()
  })

  it('shows a pinned aggregate technique as a tag the operator can remove', async () => {
    const user = userEvent.setup()
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, techniques: ['all'] },
      version: 'v1',
      issues: [],
    })

    renderEdit()

    expect(await screen.findByTestId('techniques-without-checkbox')).toHaveTextContent('all')
    expect(screen.getByTestId('technique-crescendo')).not.toBeChecked()
    expect(screen.queryByTestId('dropped-techniques-warning')).not.toBeInTheDocument()

    await user.click(screen.getByTestId('technique-crescendo'))
    await user.click(screen.getByRole('button', { name: 'Remove all' }))
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ techniques: ['crescendo'] }),
      'v1',
    ))
  })

  it('reports a missing preset as not found', async () => {
    mockGet.mockRejectedValue(apiError(404, 'No such preset.'))

    renderEdit()

    expect(await screen.findByTestId('editor-error-state')).toHaveTextContent(
      'No preset named "nightly_probe"',
    )
  })

  it('reports an unavailable scenario as unavailable, not as a missing preset', async () => {
    mockGetScenario.mockRejectedValue(apiError(404, 'Unknown scenario "foundry.red_team_agent".'))

    renderEdit()

    expect(await screen.findByTestId('scenario-unavailable-warning')).toBeInTheDocument()
    expect(screen.queryByTestId('editor-error-state')).not.toBeInTheDocument()
    expect(screen.getByTestId('save-preset-btn')).toBeDisabled()
  })

  it('decodes a preset name that was escaped into the route', async () => {
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, name: 'a_b' },
      version: 'v1',
      issues: [],
    })

    renderEdit('a_b')

    await waitFor(() => expect(mockGet).toHaveBeenCalledWith('a_b'))
  })

  it('saves the edited description', async () => {
    const user = userEvent.setup()
    renderEdit()

    const description = await screen.findByTestId('preset-description-input')
    await user.clear(description)
    await user.type(description, 'Weekly smoke test.')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ description: 'Weekly smoke test.' }),
      'v1',
    ))
  })

  it('keeps a hidden preset hidden through an unrelated edit', async () => {
    const user = userEvent.setup()
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, show_in_scanner: false },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    const description = await screen.findByTestId('preset-description-input')
    expect(screen.getByRole('switch', { name: /add to scanner/i })).not.toBeChecked()
    await user.type(description, ' Suite only.')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ show_in_scanner: false }),
      'v1',
    ))
  })

  it('lists a hidden preset in the Scanner again when the operator turns that on', async () => {
    const user = userEvent.setup()
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, show_in_scanner: false },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    await user.click(await screen.findByRole('switch', { name: /add to scanner/i }))
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    expect(mockUpdate.mock.calls.at(-1)?.[1]).not.toHaveProperty('show_in_scanner')
  })

  describe('objective scorer', () => {
    const REFUSAL: ScorerInstance = {
      scorer_registry_name: 'inverted_refusal',
      identifier: { class_name: 'TrueFalseInverterScorer', class_module: 'pyrit.score', hash: 'refusal-hash', scorer_type: 'true_false' },
    }
    const ALLOW: ScorerInstance = {
      scorer_registry_name: 'refusal',
      identifier: { class_name: 'SelfAskRefusalScorer', class_module: 'pyrit.score', hash: 'allow-hash', scorer_type: 'true_false' },
    }

    beforeEach(() => {
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: true }))
      mockListCatalog.mockResolvedValue({
        items: [makeScenario({ supports_objective_scorer: true })],
        pagination: { has_more: false, next_cursor: null },
      })
    })

    it('loads the named scorer and saves a newly picked one by name in launch defaults', async () => {
      const user = userEvent.setup()
      mockGet.mockResolvedValue({
        preset: {
          ...STORED_PRESET,
          launch_defaults: { objective_scorer: 'inverted_refusal' },
        },
        version: 'v1',
        issues: [],
      })
      renderEdit('nightly_probe', [REFUSAL, ALLOW])

      const picker = await screen.findByRole('combobox', { name: 'Objective scorer' })
      expect(picker).toHaveValue('registered:inverted_refusal')
      await user.selectOptions(picker, 'registered:refusal')
      await user.click(screen.getByTestId('save-preset-btn'))

      await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
        'nightly_probe',
        expect.objectContaining({
          launch_defaults: { objective_scorer: 'refusal' },
        }),
        'v1',
      ))
    })

    it('leaves a stored scorer clean and guards an edit that only changes the scorer', async () => {
      const user = userEvent.setup()
      mockUseNavigate.mockImplementation(
        jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
      )
      mockGet.mockResolvedValue({
        preset: { ...STORED_PRESET, launch_defaults: { objective_scorer: 'inverted_refusal' } },
        version: 'v1',
        issues: [],
      })
      renderEdit('nightly_probe', [REFUSAL, ALLOW])

      const picker = await screen.findByRole('combobox', { name: 'Objective scorer' })
      await waitFor(() => expect(screen.queryByText('Loading scenario...')).not.toBeInTheDocument())
      const untouched = new Event('beforeunload', { cancelable: true })
      window.dispatchEvent(untouched)
      expect(untouched.defaultPrevented).toBe(false)

      await user.selectOptions(picker, 'registered:refusal')
      await user.click(screen.getByRole('button', { name: 'Leave editor' }))
      expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()
    })

    it('drops launch defaults when the operator returns to the scenario default scorer', async () => {
      const user = userEvent.setup()
      mockGet.mockResolvedValue({
        preset: {
          ...STORED_PRESET,
          launch_defaults: { objective_scorer: 'inverted_refusal' },
        },
        version: 'v1',
        issues: [],
      })
      renderEdit('nightly_probe', [REFUSAL])

      await user.selectOptions(await screen.findByRole('combobox', { name: 'Objective scorer' }), '')
      await user.click(screen.getByTestId('save-preset-btn'))

      await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
      expect(mockUpdate.mock.calls.at(-1)?.[1]).not.toHaveProperty('launch_defaults')
    })

    it('keeps the stored scorer when the scenario renders no scorer control', async () => {
      const user = userEvent.setup()
      const scenario = makeScenario({ supports_objective_scorer: false })
      mockGetScenario.mockResolvedValue(scenario)
      mockListCatalog.mockResolvedValue({ items: [scenario], pagination: { has_more: false, next_cursor: null } })
      mockGet.mockResolvedValue({
        preset: { ...STORED_PRESET, launch_defaults: { objective_scorer: 'inverted_refusal' } },
        version: 'v1',
        issues: [],
      })
      renderEdit('nightly_probe', [REFUSAL])

      const description = await screen.findByTestId('preset-description-input')
      expect(screen.queryByRole('combobox', { name: 'Objective scorer' })).not.toBeInTheDocument()
      await user.type(description, ' Edited.')
      await user.click(screen.getByTestId('save-preset-btn'))

      await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
      expect(mockUpdate.mock.calls.at(-1)?.[1]).toHaveProperty('launch_defaults', { objective_scorer: 'inverted_refusal' })
    })

    it('shows a stored scorer the scenario cannot use and removes it only when asked', async () => {
      const user = userEvent.setup()
      const scenario = makeScenario({ supports_objective_scorer: false })
      mockGetScenario.mockResolvedValue(scenario)
      mockListCatalog.mockResolvedValue({ items: [scenario], pagination: { has_more: false, next_cursor: null } })
      mockGet.mockResolvedValue({
        preset: { ...STORED_PRESET, launch_defaults: { objective_scorer: 'inverted_refusal' } },
        version: 'v1',
        issues: [{
          field: 'launch_defaults.objective_scorer',
          message: 'This scenario does not support a custom objective scorer.',
        }],
      })
      renderEdit('nightly_probe', [REFUSAL])

      const warning = await screen.findByTestId('unsupported-scorer-warning')
      expect(warning).toHaveTextContent(
        /^This preset stores objective scorer inverted_refusal, which .+ cannot use\. Suite launches refuse this preset until you remove the scorer\.Remove scorer$/,
      )
      expect(warning).not.toHaveTextContent('does not support a custom objective scorer')
      await user.click(screen.getByRole('button', { name: 'Remove scorer' }))
      expect(screen.queryByTestId('unsupported-scorer-warning')).not.toBeInTheDocument()
      await user.click(screen.getByTestId('save-preset-btn'))

      await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
      expect(mockUpdate.mock.calls.at(-1)?.[1]).not.toHaveProperty('launch_defaults')
    })

    it('does not report a stored scorer as unavailable while scorers load', async () => {
      mockGet.mockResolvedValue({
        preset: { ...STORED_PRESET, launch_defaults: { objective_scorer: 'inverted_refusal' } },
        version: 'v1',
        issues: [],
      })
      renderEdit('nightly_probe', [], { scorersLoading: true })

      const picker = await screen.findByRole('combobox', { name: 'Objective scorer' })
      expect(picker).toHaveDisplayValue('inverted_refusal')
      expect(screen.queryByText(/Unavailable:/)).not.toBeInTheDocument()
      expect(screen.queryByText(/The saved scorer is unavailable/)).not.toBeInTheDocument()
    })
  })

  it('associates the unavailable baseline with its scenario-owned explanation', async () => {
    mockGetScenario.mockResolvedValue(makeScenario({
      baseline_policy: 'forbidden', include_baseline_by_default: false,
    }))
    renderEdit()

    const baseline = await screen.findByRole('checkbox', { name: 'baseline', exact: true })
    expect(baseline).toBeDisabled()
    expect(baseline).toHaveAccessibleDescription('This scenario does not support a baseline comparison.')
  })

  it('saves the techniques and baseline choice the operator changed', async () => {
    const user = userEvent.setup()
    renderEdit()

    await user.click(await screen.findByTestId('technique-default_technique'))
    await user.click(screen.getByTestId('baseline-checkbox'))
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({
        techniques: ['crescendo', 'default_technique'],
        include_baseline: true,
      }),
      'v1',
    ))
  })

  it('saves the dataset selection the operator made', async () => {
    const user = userEvent.setup()
    renderEdit()

    await user.click(await screen.findByRole('combobox', { name: 'Add dataset' }))
    await user.click(screen.getByRole('option', { name: 'xstest (Unknown)', exact: true }))
    await editLimit(user, 'Maximum objectives', '25')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    const saved = mockUpdate.mock.calls.at(-1)?.[1] as ScenarioPreset
    expect(saved.datasets?.sources?.map((source) => source.name)).toEqual(['harmbench', 'xstest'])
    expect(saved.datasets?.max_total).toBe(25)
  })

  it('opens the dataset catalog in a new tab so unsaved preset edits stay', async () => {
    renderEdit()

    const actions = await screen.findByRole('group', { name: 'Dataset actions' })
    expect(within(actions).getByRole('link', { name: 'Browse datasets' })).toHaveAttribute('target', '_blank')
    expect(screen.getAllByRole('link', { name: 'Browse datasets' })).toHaveLength(1)
  })

  it("offers Generate datasets for the preset's scenario once its generators load", async () => {
    const generators = deferred<{ items: unknown[] }>()
    mockListGenerators.mockReturnValue(generators.promise)
    renderEdit()

    const actions = await screen.findByRole('group', { name: 'Dataset actions' })
    expect(within(actions).getByRole('button', { name: 'Generate datasets' })).toHaveAttribute('aria-disabled', 'true')
    await act(async () => {
      generators.resolve({ items: [{
        name: 'objective', display_name: 'Objective dataset', description: 'Objectives.',
        stages: [], target_roles: [], follow_up_scenario: STORED_PRESET.scenario_name,
      }] })
    })

    expect(await within(actions).findByRole('link', { name: 'Generate datasets' }))
      .toHaveAttribute('href', '/datasets/generate/new?generator=objective')
    expect(within(actions).getAllByRole('link').map((link) => link.textContent)).toEqual([
      'Browse datasets', 'Generate datasets',
    ])
  })

  it('offers only Browse datasets when the scenario takes only named datasets', async () => {
    mockGetScenario.mockResolvedValue(makeScenario({
      dataset_options: {
        mode: 'subset', allowed_names: ['harmbench', 'xstest'], max_selected: null, per_dataset_limit: true,
        total_limit: true, supports_overrides: true, filters: true, source_settings: true,
      },
    }))
    renderEdit()

    const actions = await screen.findByRole('group', { name: 'Dataset actions' })
    expect(within(actions).getByRole('link', { name: 'Browse datasets' })).toBeInTheDocument()
    expect(within(actions).queryByRole('button', { name: 'Generate datasets' })).not.toBeInTheDocument()
    expect(within(actions).queryByRole('link', { name: 'Generate datasets' })).not.toBeInTheDocument()
    expect(mockListGenerators).not.toHaveBeenCalled()
  })

  it('refuses to save while the dataset control reports an invalid limit', async () => {
    const user = userEvent.setup()
    renderEdit()

    await editLimit(user, 'Maximum objectives', '0')
    await user.keyboard('{Escape}')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    expect(mockUpdate).not.toHaveBeenCalled()
  })

  it('offers no objective cap on a scenario that sizes itself by prompt generation', async () => {
    const generativeScenario = makeScenario({
      default_run_size: {
        dataset_size: { kind: 'indeterminate', detail: 'Generated at run time.' },
        dataset_limit: { state: 'not_applicable' },
        estimated_attack_count: null,
        components: [],
        datasets: [],
        note: null,
      },
    })
    mockGetScenario.mockResolvedValue(generativeScenario)
    renderEdit()

    expect(await screen.findByRole('combobox', { name: 'Add dataset' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Edit Maximum objectives' })).not.toBeInTheDocument()
  })

  it('leaves the editor without saving when cancelled', async () => {
    const user = userEvent.setup()
    renderEdit()

    await user.click(await screen.findByRole('button', { name: 'Cancel' }))

    expect(mockUpdate).not.toHaveBeenCalled()
    expect(mockNavigate).toHaveBeenCalledWith('/registry/scenario-presets')
  })

  it('returns to the library from the not-found state', async () => {
    const user = userEvent.setup()
    mockGet.mockRejectedValue(apiError(404, 'No such preset.'))

    renderEdit()

    await user.click(await screen.findByRole('button', { name: 'Back to presets' }))

    expect(mockNavigate).toHaveBeenCalledWith('/registry/scenario-presets')
  })

  it('reports a catalog failure that is not a missing preset as an error', async () => {
    mockListCatalog.mockRejectedValue(apiError(503, 'Preset storage is not configured.'))

    renderEdit()

    expect(await screen.findByTestId('editor-error-state')).toHaveTextContent(
      'Preset storage is not configured.',
    )
  })
})

describe('ScenarioPresetEditor dataset projection', () => {
  const defaults: ScenarioDatasetSettings = {
    sources: [{ name: 'harmbench', max_size: 5, fetch: 'if_missing', configured_provider: false }],
    max_per_dataset: 5,
    max_total: 'all',
    fetch: 'if_missing',
    filters: {},
  }

  function projection(limit: number | 'all'): ScenarioRunSizeEstimateResponse {
    return {
      ...SCENARIO.default_run_size,
      dataset_defaults: defaults,
      effective_datasets: {
        ...defaults,
        max_per_dataset: limit,
        sources: [{ ...defaults.sources[0], max_size: limit }],
      },
    }
  }

  beforeEach(() => {
    jest.useFakeTimers()
    mockGetScenario.mockResolvedValue(makeScenario({ dataset_defaults: defaults }))
  })

  afterEach(() => {
    jest.useRealTimers()
  })

  it.each([
    { limit: 2, text: 'Up to 2 of 8' },
    { limit: 'all', text: '8 examples' },
  ] as const)('shows the effective size for max_per_dataset=$limit', async ({ limit, text }) => {
    const datasets = { max_per_dataset: limit }
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, datasets },
      version: 'v1',
      issues: [],
    })
    mockEstimateRun.mockResolvedValue(projection(limit))

    renderEdit()

    const row = await screen.findByRole('row', { name: /harmbench/ })
    expect(await within(row).findByText(text)).toBeInTheDocument()
    expect(mockEstimateRun).toHaveBeenCalledWith(
      STORED_PRESET.scenario_name,
      expect.objectContaining({ techniques: ['crescendo'], datasets, include_baseline: false }),
      expect.any(AbortSignal),
    )
  })

  it('uses projected limits for a source that is not in the scenario defaults', async () => {
    const datasets = { sources: [{ name: 'xstest' }], max_per_dataset: 2 }
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, datasets },
      version: 'v1',
      issues: [],
    })
    mockEstimateRun.mockResolvedValue({
      ...projection(2),
      effective_datasets: {
        ...defaults,
        max_per_dataset: 2,
        sources: [{ name: 'xstest', max_size: 2, fetch: 'if_missing', configured_provider: false }],
      },
    })

    renderEdit()

    const row = await screen.findByRole('row', { name: /xstest/ })
    expect(await within(row).findByText('Up to 2 of 8')).toBeInTheDocument()
  })

  it('preserves a source-specific cap while projecting the inherited per-dataset cap', async () => {
    const sourceDefaults: ScenarioDatasetSettings = {
      ...defaults,
      sources: [
        { ...defaults.sources[0], max_size: 3 },
        { ...defaults.sources[0], name: 'xstest' },
      ],
    }
    mockGetScenario.mockResolvedValue(makeScenario({ dataset_defaults: sourceDefaults }))
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, datasets: { max_per_dataset: 2 } },
      version: 'v1',
      issues: [],
    })
    mockEstimateRun.mockResolvedValue({
      ...projection(2),
      dataset_defaults: sourceDefaults,
      effective_datasets: {
        ...sourceDefaults,
        max_per_dataset: 2,
        sources: [sourceDefaults.sources[0], { ...sourceDefaults.sources[1], max_size: 2 }],
      },
    })

    renderEdit()

    const inherited = await screen.findByRole('row', { name: /xstest/ })
    expect(await within(inherited).findByText('Up to 2 of 8')).toBeInTheDocument()
    const pinned = screen.getByRole('row', { name: /harmbench/ })
    expect(within(pinned).getByText('Up to 3 of 8')).toBeInTheDocument()
  })

  it('reports projection errors without preventing a preset from being saved', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    mockEstimateRun.mockRejectedValue(new Error('Projection unavailable.'))

    renderEdit()

    expect(await screen.findByText(
      'Dataset preview could not be updated: Projection unavailable.',
    )).toBeInTheDocument()
    await user.click(screen.getByTestId('save-preset-btn'))
    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
  })

  it('ignores a pending projection after the operator resets the datasets', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    let complete: (value: ScenarioRunSizeEstimateResponse) => void = () => {}
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, datasets: { max_per_dataset: 2 } },
      version: 'v1',
      issues: [],
    })
    mockEstimateRun
      .mockReturnValueOnce(new Promise<ScenarioRunSizeEstimateResponse>((resolve) => { complete = resolve }))
      .mockResolvedValue(projection(5))

    renderEdit()

    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledTimes(1))
    const signal: AbortSignal = mockEstimateRun.mock.calls[0][2]
    await user.click(screen.getByRole('button', { name: 'Reset datasets' }))
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledTimes(2))
    expect(signal.aborted).toBe(true)

    await act(async () => { complete(projection(2)) })

    const row = screen.getByRole('row', { name: /harmbench/ })
    expect(within(row).getByText('Up to 5 of 8')).toBeInTheDocument()
    expect(within(row).queryByText('Up to 2 of 8')).not.toBeInTheDocument()
  })

  it('stops the preview spinner when an invalid edit cancels the pending request', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    mockEstimateRun.mockReturnValueOnce(new Promise<ScenarioRunSizeEstimateResponse>(() => {}))

    renderEdit()

    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledTimes(1))
    expect(screen.getByText('Updating dataset preview...')).toBeInTheDocument()
    const signal: AbortSignal = mockEstimateRun.mock.calls[0][2]

    await user.click(screen.getByTestId('technique-crescendo'))

    expect(signal.aborted).toBe(true)
    expect(screen.queryByText('Updating dataset preview...')).not.toBeInTheDocument()
    await user.click(screen.getByTestId('save-preset-btn'))
    expect(await screen.findByText('Select at least one technique.')).toBeInTheDocument()
    expect(mockUpdate).not.toHaveBeenCalled()
  })
})

describe('ScenarioPresetEditor dynamic parameters', () => {
  const GOALS_PARAMETER: Parameter = {
    name: 'goals',
    type_name: 'list[str]',
    is_list: true,
    required: false,
    default: ['Default goal'],
  }
  const SCENARIO_WITH_PARAM = makeScenario({
    supported_parameters: [
      {
        name: 'max_turns',
        type_name: 'int',
        required: false,
        default: '5',
        description: 'Turn budget.',
      },
    ],
  })

  it('stores a scenario-specific parameter the operator changed', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(SCENARIO_WITH_PARAM)
    renderEdit()

    const field = await screen.findByTestId('preset-param-max_turns')
    await user.clear(field)
    await user.type(field, '9')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ scenario_params: { max_turns: 9 } }),
      'v1',
    ))
  })

  it('preserves and surfaces stored parameters this editor renders no field for', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(SCENARIO_WITH_PARAM)
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, scenario_params: { max_turns: 5, max_concurrency: 4 } },
      version: 'v1',
      issues: [],
    })

    renderEdit()

    expect(await screen.findByTestId('carried-params-notice')).toHaveTextContent('max_concurrency')

    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ scenario_params: { max_turns: 5, max_concurrency: 4 } }),
      'v1',
    ))
  })

  it.each([
    { label: 'comma-containing goals', goals: ['Hello, world!', 'Second goal'] },
    { label: 'a comma-only goal', goals: [','] },
    { label: 'an explicit empty list', goals: [] },
    { label: 'whitespace, duplicates and order', goals: [' third ', 'first', 'first'] },
  ])('should preserve $label during a description-only edit', async ({ goals }) => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ supported_parameters: [GOALS_PARAMETER] }))
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, scenario_params: { goals } },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    await screen.findByRole('textbox', { name: 'goals' })
    await user.type(screen.getByRole('textbox', { name: 'Description' }), ' Updated.')
    await user.click(screen.getByRole('button', { name: 'Save preset' }))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ scenario_params: { goals } }),
      'v1',
    ))
  })

  it.each([
    { input: 'a, b', goals: ['a', 'b'] },
    { input: 'padded, Second goal', goals: ['padded', 'Second goal'] },
  ])('should save an explicit list edit to "$input"', async ({ input, goals }) => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ supported_parameters: [GOALS_PARAMETER] }))
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, scenario_params: { goals: [' padded ', 'Second goal'] } },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    const field = await screen.findByRole('textbox', { name: 'goals' })
    await user.clear(field)
    await user.type(field, input)
    await user.click(screen.getByRole('button', { name: 'Save preset' }))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ scenario_params: { goals } }),
      'v1',
    ))
  })

  it('should preserve an untouched list when the operator fills a missing required field', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({
      supported_parameters: [
        { name: 'objective', type_name: 'str', required: true, multiline: true },
        GOALS_PARAMETER,
      ],
    }))
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, scenario_params: { goals: ['Hello, world!'] } },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    await user.type(await screen.findByRole('textbox', { name: 'objective' }), 'Test this objective')
    await user.click(screen.getByRole('button', { name: 'Save preset' }))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({
        scenario_params: { objective: 'Test this objective', goals: ['Hello, world!'] },
      }),
      'v1',
    ))
  })

  it('should estimate with the same untouched list that will be saved', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ supported_parameters: [GOALS_PARAMETER] }))
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, scenario_params: { goals: ['Hello, world!'] } },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    await screen.findByRole('textbox', { name: 'goals' })
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledWith(
      STORED_PRESET.scenario_name,
      expect.objectContaining({ scenario_params: { goals: ['Hello, world!'] } }),
      expect.any(AbortSignal),
    ))
    await user.click(screen.getByRole('button', { name: 'Save preset' }))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ scenario_params: { goals: ['Hello, world!'] } }),
      'v1',
    ))
  })

  it('should preserve values from the newly opened preset rather than the previous form', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ supported_parameters: [GOALS_PARAMETER] }))
    mockGet.mockImplementation((name: string) => Promise.resolve({
      preset: {
        ...STORED_PRESET,
        name,
        scenario_params: { goals: name === 'first' ? ['Hello, world!'] : [' Next, goal '] },
      },
      version: 'v1',
      issues: [],
    }))
    const router = createMemoryRouter([
      {
        path: '/registry/scenario-presets/:presetName/edit',
        element: (
          <>
            <ScenarioPresetEditor mode="edit" />
            <Link to="/registry/scenario-presets/second/edit">Open second preset</Link>
          </>
        ),
      },
    ], { initialEntries: ['/registry/scenario-presets/first/edit'] })
    render(
      <FluentProvider theme={webLightTheme}>
        <AppShell />
        <RouterProvider router={router} />
      </FluentProvider>,
    )

    await user.type(await screen.findByRole('textbox', { name: 'goals' }), ' discarded edit')
    await user.click(screen.getByRole('link', { name: 'Open second preset' }))
    expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Discard changes' }))
    await waitFor(() =>
      expect(screen.getByRole('textbox', { name: 'goals' })).toHaveValue(' Next, goal ')
    )
    const save = await screen.findByRole('button', { name: 'Save preset' })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'second',
      expect.objectContaining({ scenario_params: { goals: [' Next, goal '] } }),
      'v1',
    ))
  })
})


describe('ScenarioPresetEditor compatible-only datasets', () => {
  const POLICY = makeScenario({
    dataset_defaults: { sources: [], max_per_dataset: 'all', max_total: 'all', fetch: 'if_missing', filters: {} },
    dataset_options: {
      mode: 'any', allowed_names: [], per_dataset_limit: true, total_limit: true, supports_overrides: true,
      filters: true, compatible_only: true,
    },
  })
  const listing = scenariosApi.listCompatibleDatasets as jest.Mock

  it('shows the launch form\'s failure Retry and empty state for a scenario that checks stored contents', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(POLICY)
    listing.mockRejectedValueOnce(apiError(503, 'Compatible listing unavailable.')).mockResolvedValueOnce({ items: [] })
    renderEdit()

    expect(await screen.findByText('Compatible listing unavailable.')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Retry loading compatible datasets' }))
    expect(await screen.findByText('No compatible datasets available.')).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()
    expect(screen.queryByRole('radiogroup', { name: 'Dataset loading' })).not.toBeInTheDocument()
  })

  it('does not treat adding and removing the only dataset as an edit', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGetScenario.mockResolvedValue(POLICY)
    renderEdit()
    const picker = await screen.findByRole('combobox', { name: 'Add dataset' })
    await waitFor(() => expect(picker).toBeEnabled())

    await user.click(picker)
    await user.click(await screen.findByRole('option', { name: 'harmbench (Unknown)', exact: true }))
    await user.click(await screen.findByRole('button', { name: 'Remove harmbench' }))

    // Removing the last dataset leaves an empty list where the stored preset had no sources at all.
    await expectToLeaveWithoutPrompt(user)
  })
})

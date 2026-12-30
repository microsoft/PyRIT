import type { ReactNode } from 'react'

import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, Tab, TabList, webLightTheme } from '@fluentui/react-components'
import { createMemoryRouter, RouterProvider, Link, useLocation, useNavigate } from 'react-router'

import { promptGeneratorsApi, scenarioPresetsApi, scenariosApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import { ASSERT_DESCRIPTOR, OBJECTIVE_DESCRIPTOR } from '@/test-utils/promptGenerationFixtures'
import { installRouterTestRequest } from '@/test-utils/routerRequest'
import { makeScenario } from '@/test-utils/scenarioFixtures'
import type {
  Parameter,
  RegisteredScenario,
  ScenarioDatasetSettings,
  ScenarioPreset,
  ScenarioPresetResponse,
  ScenarioRunSizeEstimateResponse,
  ScorerInstance,
  SeedGroupQuery,
} from '@/types'

import ScenarioPresetEditor from './ScenarioPresetEditor'

jest.mock('@/services/api', () => ({
  datasetsApi: {
    listDatasets: jest.fn().mockResolvedValue({
      items: ['harmbench', 'xstest'].map((name) => ({
        name, dataset_name: name, loaded: true, provider_available: true,
        seed_group_count: 8, seed_pieces: null, objectives: null, modalities: ['text'],
        harm_categories: ['violence'], has_unlabeled_harm_categories: false,
      })),
    }),
  },
  promptGeneratorsApi: { list: jest.fn(), listAssertBehaviors: jest.fn(), listAssertSuites: jest.fn() },
  scenarioPresetsApi: {
    get: jest.fn(),
    update: jest.fn(),
  },
  scenariosApi: {
    listCompatibleDatasets: jest.fn().mockResolvedValue({
      items: ['harmbench', 'xstest'].map((name) => ({
        name, dataset_name: name, loaded: true, provider_available: true,
        seed_group_count: 8, modalities: ['text'], harm_categories: ['violence'],
        has_unlabeled_harm_categories: false,
      })),
    }),
    loadDatasets: jest.fn(),
    getScenario: jest.fn(),
    estimateRun: jest.fn(),
    getReadiness: jest.fn(),
    searchSeedGroups: jest.fn().mockResolvedValue({
      items: [], total: 8, pagination: { limit: 1, has_more: true, next_cursor: null, prev_cursor: null },
      seed_group_issues: [],
    }),
  },
}))

const mockGet = scenarioPresetsApi.get as jest.Mock
const mockUpdate = scenarioPresetsApi.update as jest.Mock
const mockGetScenario = scenariosApi.getScenario as jest.Mock
const mockEstimateRun = scenariosApi.estimateRun as jest.Mock
const mockGetReadiness = scenariosApi.getReadiness as jest.Mock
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


/** What the API returns for a preset that pinned two datasets: every field is present, each unset one as `null`. */
const API_SEED_GROUPS: SeedGroupQuery = {
  dataset_names: ['harmbench', 'xstest'],
  harm_categories: null,
  data_types: null,
  max_seed_groups: null,
}

function apiError(status: number, detail: string): unknown {
  return {
    isAxiosError: true,
    response: { status, data: { detail } },
  }
}


async function editLimit(user: ReturnType<typeof userEvent.setup>, label: string, value: string): Promise<void> {
  const input = await screen.findByRole('textbox', { name: label })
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
      path: '/registry/scenario-presets/:presetName/edit',
      element: (
        <>
          <ScenarioPresetEditor {...scorerProps} />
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
  for (const mock of [mockGet, mockUpdate, mockGetScenario, mockEstimateRun, mockGetReadiness, mockListGenerators]) {
    mock.mockReset()
  }
  mockListGenerators.mockResolvedValue({ items: [OBJECTIVE_DESCRIPTOR] })
  mockUseNavigate.mockReturnValue(mockNavigate)

  mockGetScenario.mockResolvedValue(SCENARIO)
  mockEstimateRun.mockResolvedValue(SCENARIO.default_run_size)
  mockGetReadiness.mockResolvedValue({ bindings: [], issues: [] })
  mockGet.mockResolvedValue({ preset: STORED_PRESET, version: 'v1', issues: [] })
  mockUpdate.mockResolvedValue({ preset: STORED_PRESET, version: 'v2', issues: [] })
})

afterEach(() => {
  restoreRouterRequest?.()
})

describe('ScenarioPresetEditor edit mode', () => {
  it('leads with the scenario and keeps the stored name as secondary text', async () => {
    renderEdit()

    expect(await screen.findByRole('heading', { level: 1, name: 'Edit foundry.red_team_agent' })).toBeInTheDocument()
    expect(screen.getByText(/^Scenario configuration: nightly_probe\./)).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Name' })).not.toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Scenario' })).not.toBeInTheDocument()
    expect(screen.queryByRole('switch')).not.toBeInTheDocument()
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

    expect(await screen.findByRole('button', { name: 'Save scenario' })).toBeDisabled()
    await act(async () => {
      metadata.resolve(makeScenario({
        supported_parameters: [
          { name: 'languages', type_name: 'list[str]', is_list: true, required: false, default: ['English'] },
        ],
      }))
    })
    expect(await screen.findByRole('textbox', { name: 'languages' })).toHaveValue('French, German')
    await user.type(screen.getByRole('textbox', { name: 'Description' }), ' Updated.')
    await user.click(screen.getByRole('button', { name: 'Save scenario' }))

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
      'No scenario configuration named "nightly_probe"',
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
    await user.type(description, ' Suite only.')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalledWith(
      'nightly_probe',
      expect.objectContaining({ show_in_scanner: false }),
      'v1',
    ))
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

    it('checks readiness with the stored scorer and shows what readiness finds wrong with it', async () => {
      mockGet.mockResolvedValue({
        preset: { ...STORED_PRESET, launch_defaults: { objective_scorer: 'inverted_refusal' } },
        version: 'v1',
        issues: [],
      })
      mockGetReadiness.mockResolvedValue({
        bindings: [],
        issues: [{
          role: 'objective_scorer', component: 'foundry.red_team_agent',
          reason: 'TrueFalseInverterScorer does not support OutputMatches conditions.',
          remediation: "Select an objective scorer that meets this scenario's requirements.",
        }],
      })
      renderEdit('nightly_probe', [REFUSAL, ALLOW])

      const problems = await screen.findByLabelText('Preset configuration issues')
      expect(problems).toHaveTextContent('TrueFalseInverterScorer does not support OutputMatches conditions.')
      expect(mockGetReadiness).toHaveBeenLastCalledWith(
        expect.any(String),
        expect.objectContaining({ objective_scorer: { registry_name: 'inverted_refusal', identifier_hash: 'refusal-hash' } }),
        expect.any(AbortSignal),
      )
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
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: false }))
      mockGet.mockResolvedValue({
        preset: { ...STORED_PRESET, launch_defaults: { objective_scorer: 'inverted_refusal' } },
        version: 'v1',
        issues: [],
      })
      renderEdit('nightly_probe', [REFUSAL])

      const description = await screen.findByTestId('preset-description-input')
      await waitFor(() => expect(screen.queryByText('Loading scenario...')).not.toBeInTheDocument())
      expect(screen.queryByRole('combobox', { name: 'Objective scorer' })).not.toBeInTheDocument()
      await user.type(description, ' Edited.')
      await user.click(screen.getByTestId('save-preset-btn'))

      await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
      expect(mockUpdate.mock.calls.at(-1)?.[1]).toHaveProperty('launch_defaults', { objective_scorer: 'inverted_refusal' })
    })

    it('shows a stored scorer the scenario cannot use and removes it only when asked', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockResolvedValue(makeScenario({ supports_objective_scorer: false }))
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
        /^This saved scenario stores objective scorer inverted_refusal, which .+ cannot use\. Presets that include it refuse to launch until you remove the scorer\.Remove scorer$/,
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
    await user.click(screen.getByRole('option', { name: 'xstest', exact: true }))
    await editLimit(user, 'Maximum total seed groups', '25')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    const saved = mockUpdate.mock.calls.at(-1)?.[1] as ScenarioPreset
    expect(saved.seed_groups).toEqual({ dataset_names: ['harmbench', 'xstest'], max_seed_groups: 25 })
  })

  it('saves what to generate in place of the datasets, without a target', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ seed_group_generators: ['target_objective'] }))
    renderEdit()

    await user.click(await screen.findByRole('tab', { name: 'Generate' }))
    expect(await screen.findByRole('combobox', { name: 'Generator' })).toHaveValue('target_objective')
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Generation target' })).not.toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: 'Instructions' }), 'Move money')
    // The other tab keeps its choices, and coming back loses nothing.
    await user.click(screen.getByRole('tab', { name: 'Random from datasets' }))
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeInTheDocument()
    await user.click(screen.getByRole('tab', { name: 'Generate' }))
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    const saved = mockUpdate.mock.calls.at(-1)?.[1] as ScenarioPreset
    expect(saved.seed_groups).toEqual({
      generator: 'target_objective', request: { instructions: 'Move money', count: 20, harm_categories: [] },
    })
  })

  it('saves an ASSERT policy to write seed groups for, without its targets', async () => {
    const user = userEvent.setup()
    mockListGenerators.mockResolvedValue({ items: [OBJECTIVE_DESCRIPTOR, ASSERT_DESCRIPTOR] })
    jest.mocked(promptGeneratorsApi.listAssertBehaviors).mockResolvedValue({ items: [] })
    jest.mocked(promptGeneratorsApi.listAssertSuites).mockResolvedValue({ items: [] })
    mockGetScenario.mockResolvedValue(makeScenario({ seed_group_generators: ['assert'] }))
    renderEdit()

    await user.click(await screen.findByRole('tab', { name: 'Generate' }))
    await user.type(await screen.findByRole('textbox', { name: 'Behavior name' }), 'returns')
    await user.type(screen.getByRole('textbox', { name: 'Policy text' }), 'Explain return policies.')
    expect(screen.queryByRole('combobox', { name: 'Generation target' })).not.toBeInTheDocument()
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    const saved = mockUpdate.mock.calls.at(-1)?.[1] as ScenarioPreset
    expect(saved.seed_groups).toEqual({
      generator: 'assert',
      request: expect.objectContaining({
        behavior_name: 'returns', behavior_description: 'Explain return policies.', include_adversarial_prompt: false,
      }),
    })
  })

  it('repairs a preset whose generator its scenario can no longer use', async () => {
    const user = userEvent.setup()
    mockGet.mockResolvedValue({
      preset: {
        ...STORED_PRESET,
        seed_groups: { generator: 'target_objective', request: { instructions: 'Move money', count: 7, harm_categories: [] } },
      },
      version: 'v1', issues: [],
    })
    renderEdit()

    expect(await screen.findByText('This scenario can\'t use the "target_objective" generator.')).toBeInTheDocument()
    await user.click(screen.getByRole('tab', { name: 'Random from datasets' }))
    await user.click(await screen.findByRole('combobox', { name: 'Add dataset' }))
    await user.click(screen.getByRole('option', { name: 'xstest', exact: true }))
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    const saved = mockUpdate.mock.calls.at(-1)?.[1] as ScenarioPreset
    expect(saved.seed_groups).toEqual({ dataset_names: ['harmbench', 'xstest'] })
  })

  it('keeps the maximum of a scenario that writes its own seed groups on screen while it is retyped', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(makeScenario({ default_datasets: [], generates_default_seed_groups: true }))
    mockGet.mockResolvedValue({ preset: { ...STORED_PRESET, seed_groups: { max_seed_groups: 1 } }, version: 'v1', issues: [] })
    renderEdit()

    await editLimit(user, 'Maximum total seed groups', '0')
    await user.click(screen.getByTestId('save-preset-btn'))
    expect((await screen.findAllByText('Maximum total seed groups must be a positive integer.')).length).toBeGreaterThan(1)
    expect(mockUpdate).not.toHaveBeenCalled()

    await editLimit(user, 'Maximum total seed groups', '2')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(mockUpdate).toHaveBeenCalled())
    const saved = mockUpdate.mock.calls.at(-1)?.[1] as ScenarioPreset
    expect(saved.seed_groups).toEqual({ max_seed_groups: 2 })
  })

  it('offers no Generate tab for a scenario that no generator can write for', async () => {
    renderEdit()

    expect(await screen.findByRole('combobox', { name: 'Add dataset' })).toBeInTheDocument()
    expect(screen.queryByRole('tab', { name: 'Generate' })).not.toBeInTheDocument()
  })

  it('refuses to save while the dataset control reports an invalid limit', async () => {
    const user = userEvent.setup()
    renderEdit()

    await editLimit(user, 'Maximum total seed groups', '0')
    await user.click(screen.getByTestId('save-preset-btn'))

    await waitFor(() => expect(screen.getByTestId('save-preset-btn')).toBeEnabled())
    expect(mockUpdate).not.toHaveBeenCalled()
  })

  it('offers no seed group maximum on a scenario that sizes itself by prompt generation', async () => {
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
    expect(screen.queryByRole('textbox', { name: 'Maximum total seed groups' })).not.toBeInTheDocument()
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

  it('reports a read failure that is not a missing preset as an error', async () => {
    mockGet.mockRejectedValue(apiError(503, 'Preset storage is not configured.'))

    renderEdit()

    expect(await screen.findByTestId('editor-error-state')).toHaveTextContent(
      'Preset storage is not configured.',
    )
  })
})

describe('ScenarioPresetEditor leave guard', () => {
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
    renderEdit()
    await user.type(await screen.findByTestId('preset-description-input'), ' Updated.')

    const save = screen.getByRole('button', { name: 'Save scenario' })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    expect(await screen.findByRole('heading', { name: 'Preset library' })).toBeInTheDocument()
    expect(screen.queryByRole('dialog', { name: /discard/i })).not.toBeInTheDocument()
    expect(mockUpdate).toHaveBeenCalledTimes(1)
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
    const save = screen.getByRole('button', { name: 'Save scenario' })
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
    const save = screen.getByRole('button', { name: 'Save scenario' })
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
      preset: { ...STORED_PRESET, seed_groups: API_SEED_GROUPS },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    const removeHarmbench = await screen.findByRole('button', { name: 'Remove harmbench' })
    await user.click(removeHarmbench)
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(await screen.findByRole('option', { name: 'harmbench', exact: true }))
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
        seed_groups: { ...API_SEED_GROUPS, harm_categories: ['hate', 'violence'] },
      },
      version: 'v1',
      issues: [],
    })
    try {
      renderEdit()

      // A filter taken off and chosen again belongs where it was, however it was clicked.
      await user.click(await screen.findByRole('button', { name: 'Remove filter hate' }))
      await user.click(screen.getByRole('combobox', { name: 'Add filter' }))
      await user.click(await screen.findByRole('option', { name: 'hate', exact: true }))
      await screen.findByRole('button', { name: 'Remove filter hate' })

      await expectToLeaveWithoutPrompt(user)
    } finally {
      listedDatasets.mockImplementation(defaultListing)
    }
  })

  it('does not treat a filter that is chosen and taken off again as an edit', async () => {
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
        seed_groups: { ...API_SEED_GROUPS, harm_categories: ['hate', 'violence'], data_types: ['text'] },
      },
      version: 'v1',
      issues: [],
    })
    try {
      renderEdit()

      // The third harm category is added at the end and taken off again, which ends
      // where the preset started, so neither step may read as an edit.
      await user.click(await screen.findByRole('combobox', { name: 'Add filter' }))
      await user.click(await screen.findByRole('option', { name: 'toxicity', exact: true }))
      await user.click(await screen.findByRole('button', { name: 'Remove filter toxicity' }))

      await expectToLeaveWithoutPrompt(user)
    } finally {
      listedDatasets.mockImplementation(defaultListing)
    }
  })

  it('does not treat a filter chip as an edit when the stored preset has no filters', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    const restoreListing = await listThreeHarmCategories()
    // The API returns null for a preset that stored no filters, and the tray drops the
    // key again once its last value is taken off, so the request ends without it.
    mockGet.mockResolvedValue({ preset: { ...STORED_PRESET, seed_groups: API_SEED_GROUPS }, version: 'v1', issues: [] })
    try {
      renderEdit()

      await user.click(await screen.findByRole('combobox', { name: 'Add filter' }))
      await user.click(await screen.findByRole('option', { name: 'hate', exact: true }))
      await user.click(await screen.findByRole('button', { name: 'Remove filter hate' }))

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
      preset: { ...STORED_PRESET, seed_groups: { ...API_SEED_GROUPS, max_seed_groups: 20 } },
      version: 'v1',
      issues: [],
    })
    renderEdit()

    // A reset drops max_seed_groups from the request, so typing it again appends the key after
    // the fields the API had returned ahead of it.
    await editLimit(user, 'Maximum total seed groups', '30')
    await user.clear(screen.getByRole('textbox', { name: 'Maximum total seed groups' }))
    await editLimit(user, 'Maximum total seed groups', '20')

    await expectToLeaveWithoutPrompt(user)
  })

  it('does not treat a reset total as an edit when the preset stored the default', async () => {
    const user = userEvent.setup()
    mockUseNavigate.mockImplementation(
      jest.requireActual<typeof import('react-router')>('react-router').useNavigate,
    )
    mockGet.mockResolvedValue({ preset: { ...STORED_PRESET, seed_groups: API_SEED_GROUPS }, version: 'v1', issues: [] })
    renderEdit()

    // The API spells an unset total out as null, and the table writes nothing instead.
    await editLimit(user, 'Maximum total seed groups', '20')
    await user.clear(screen.getByRole('textbox', { name: 'Maximum total seed groups' }))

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
    await user.tab()
    await act(async () => { void router.navigate(-1) })
    expect(await screen.findByRole('dialog', { name: /discard/i })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Keep editing' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(await screen.findByLabelText('Current URL')).toHaveTextContent(
      '/registry/scenario-presets/nightly_probe/edit',
    )
    expect(await screen.findByTestId('preset-description-input')).toHaveValue('Nightly smoke test. Updated.')
  })
})

describe('ScenarioPresetEditor dataset projection', () => {
  const defaults: ScenarioDatasetSettings = {
    required_datasets: [],
    dataset_names: ['harmbench'],
    harm_categories: [],
    data_types: [],
    max_seed_groups: 8,
  }

  /** An estimate whose dataset defaults carry this maximum, which the form shows. */
  function projection(maxSeedGroups: number): ScenarioRunSizeEstimateResponse {
    const settings = { ...defaults, max_seed_groups: maxSeedGroups }
    return { ...SCENARIO.default_run_size, dataset_defaults: settings, effective_datasets: settings }
  }

  beforeEach(() => {
    jest.useFakeTimers()
    mockGetScenario.mockResolvedValue(makeScenario({ dataset_defaults: defaults }))
  })

  afterEach(() => {
    jest.useRealTimers()
  })

  it('shows the stored seed query and estimates with it', async () => {
    const seedGroups: SeedGroupQuery = { dataset_names: ['xstest'], max_seed_groups: 2 }
    mockGet.mockResolvedValue({ preset: { ...STORED_PRESET, seed_groups: seedGroups }, version: 'v1', issues: [] })

    renderEdit()

    expect(await screen.findByText('xstest')).toBeInTheDocument()
    expect(screen.queryByText('harmbench')).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveValue('2')
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledWith(
      STORED_PRESET.scenario_name,
      expect.objectContaining({ techniques: ['crescendo'], seed_groups: seedGroups, include_baseline: false }),
      expect.any(AbortSignal),
    ))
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

  it('shows the configuration problem readiness and the estimate both reject once, as a launch problem', async () => {
    mockEstimateRun.mockRejectedValue({
      isAxiosError: true, response: { status: 400, data: { detail: 'This scenario requires techniques: crescendo.' } },
    })
    mockGetReadiness.mockResolvedValue({
      bindings: [],
      issues: [
        { role: 'objective_target', component: 'x', reason: 'objective_target is required; no target selected.',
          remediation: 'Pick one.' },
        { role: 'configuration', component: 'x', reason: 'This scenario requires techniques: crescendo.',
          remediation: 'Select every technique this scenario requires.' },
      ],
    })

    renderEdit()

    const problems = await screen.findByLabelText('Preset configuration issues')
    expect(problems).toHaveTextContent("This configuration can't launch:")
    expect(within(problems).getByRole('listitem')).toHaveTextContent(
      'This scenario requires techniques: crescendo. Select every technique this scenario requires.',
    )
    expect(await screen.findByText('Dataset preview could not be updated.')).toBeInTheDocument()
    expect(screen.getAllByText(/This scenario requires techniques: crescendo\./)).toHaveLength(1)
    // A preset names no target; whoever launches it picks one.
    expect(screen.queryByText(/objective_target is required/)).not.toBeInTheDocument()
    expect(mockGetReadiness).toHaveBeenCalledWith(
      mockEstimateRun.mock.calls[0][0], mockEstimateRun.mock.calls[0][1], expect.any(AbortSignal),
    )
  })

  it('says when readiness could not check the configuration and checks again on Retry', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    mockGetReadiness.mockRejectedValueOnce({
      isAxiosError: true, response: { status: 503, data: { detail: 'Try again later.' } },
    })

    renderEdit()

    const failure = await screen.findByLabelText('Preset readiness error')
    expect(failure).toHaveTextContent('Could not check whether this preset can launch: Try again later.')
    expect(screen.queryByLabelText('Preset configuration issues')).not.toBeInTheDocument()
    await user.click(within(failure).getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(mockGetReadiness).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByLabelText('Preset readiness error')).not.toBeInTheDocument())
    expect(screen.queryByLabelText('Preset configuration issues')).not.toBeInTheDocument()
  })

  it('ignores a pending projection after the operator resets the datasets', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    let complete: (value: ScenarioRunSizeEstimateResponse) => void = () => {}
    mockGet.mockResolvedValue({
      preset: { ...STORED_PRESET, seed_groups: { dataset_names: ['xstest'] } },
      version: 'v1',
      issues: [],
    })
    mockEstimateRun
      .mockReturnValueOnce(new Promise<ScenarioRunSizeEstimateResponse>((resolve) => { complete = resolve }))
      .mockResolvedValue(projection(5))

    renderEdit()

    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledTimes(1))
    const signal: AbortSignal = mockEstimateRun.mock.calls[0][2]
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(await screen.findByRole('option', { name: 'harmbench', exact: true }))
    await waitFor(() => expect(mockEstimateRun).toHaveBeenCalledTimes(2))
    expect(signal.aborted).toBe(true)

    await act(async () => { complete(projection(2)) })

    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveAttribute('placeholder', '5')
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
    await user.click(screen.getByRole('button', { name: 'Save scenario' }))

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
    await user.click(screen.getByRole('button', { name: 'Save scenario' }))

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
    await user.click(screen.getByRole('button', { name: 'Save scenario' }))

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
    await user.click(screen.getByRole('button', { name: 'Save scenario' }))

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
            <ScenarioPresetEditor />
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
    const save = await screen.findByRole('button', { name: 'Save scenario' })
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
    dataset_defaults: {
      required_datasets: [], dataset_names: [], harm_categories: [], data_types: [], max_seed_groups: 'all',
    },
    dataset_options: {
      mode: 'any', allowed_names: [], total_limit: true, supports_overrides: true, filters: true, compatible_only: true,
    },
  })
  const listing = scenariosApi.listCompatibleDatasets as jest.Mock

  it('shows the launch form\'s failure Retry and empty state for a scenario that checks stored contents', async () => {
    const user = userEvent.setup()
    mockGetScenario.mockResolvedValue(POLICY)
    listing.mockRejectedValueOnce(apiError(503, 'Compatible listing unavailable.')).mockResolvedValueOnce({ items: [] })
    renderEdit()

    expect(await screen.findByText("Couldn't load this scenario's datasets: Compatible listing unavailable."))
      .toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: "Retry loading this scenario's datasets" }))
    expect(await screen.findByText('No compatible datasets available.', { exact: false })).toBeInTheDocument()
    // The picker stays, with nothing to offer, beside the link to the page that stores datasets.
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeEnabled()
    expect(screen.getByRole('link', { name: 'Datasets' })).toHaveAttribute('href', '/datasets')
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
    await user.click(await screen.findByRole('option', { name: 'harmbench', exact: true }))
    await user.click(await screen.findByRole('button', { name: 'Remove harmbench' }))

    // Removing the last dataset leaves an empty list where the stored preset had no dataset names at all.
    await expectToLeaveWithoutPrompt(user)
  })
})

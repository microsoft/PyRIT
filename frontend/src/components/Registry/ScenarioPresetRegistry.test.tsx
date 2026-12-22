import type { ReactNode } from 'react'

import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter, useLocation } from 'react-router'

import { AUTO_REFRESH_INTERVAL_MS } from '@/hooks/useAutoRefresh'
import { scenarioPresetsApi, scenarioSuitesApi, scenariosApi } from '@/services/api'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'
import { makeScenario } from '@/test-utils/scenarioFixtures'
import { makePresetResponse, makeRunSize, makeSuite } from '@/test-utils/scenarioSuiteFixtures'
import type { Parameter, ScenarioPreset, ScenarioSuite, ScenarioSuiteResponse, ScorerInstance } from '@/types'

import ScenarioPresetRegistry from './ScenarioPresetRegistry'

jest.mock('@/services/api', () => ({
  scenarioPresetsApi: { list: jest.fn(), create: jest.fn(), remove: jest.fn() },
  scenarioSuitesApi: { list: jest.fn(), get: jest.fn(), create: jest.fn(), update: jest.fn(), remove: jest.fn() },
  scenariosApi: {
    listCatalog: jest.fn(),
    estimateRun: jest.fn(),
    getReadiness: jest.fn().mockResolvedValue({ bindings: [], issues: [] }),
    getScenario: jest.fn(),
    listCompatibleDatasets: jest.fn(),
  },
}))

const mockListPresets = scenarioPresetsApi.list as jest.Mock
const mockCreatePreset = scenarioPresetsApi.create as jest.Mock
const mockRemovePreset = scenarioPresetsApi.remove as jest.Mock
const mockListSuites = scenarioSuitesApi.list as jest.Mock
const mockGetSuite = scenarioSuitesApi.get as jest.Mock
const mockCreateSuite = scenarioSuitesApi.create as jest.Mock
const mockUpdateSuite = scenarioSuitesApi.update as jest.Mock
const mockRemoveSuite = scenarioSuitesApi.remove as jest.Mock
const mockListCatalog = scenariosApi.listCatalog as jest.Mock
const mockEstimateRun = scenariosApi.estimateRun as jest.Mock
const mockGetScenario = scenariosApi.getScenario as jest.Mock
const mockListCompatibleDatasets = scenariosApi.listCompatibleDatasets as jest.Mock

const RELEASE = makeSuite('release_gate', ['weekly_smoke', 'leak_check'], { author: 'ateam' })
const QUARTERLY = makeSuite('quarterly_comparison', ['weekly_smoke', 'retired'], {
  description: "Last quarter's configurations.",
  entryOrigins: ['stored', null],
  entryIssues: [[], [{ field: 'preset_name', message: "Preset 'retired' is not available." }]],
})
const BUILTIN = makeSuite('builtin_smoke', ['code_scenario'], { origin: 'registered' })
const PRESETS = [
  makePresetResponse({ name: 'weekly_smoke', scenario_name: 'airt.jailbreak' }),
  makePresetResponse({ name: 'leak_check', scenario_name: 'garak.system_prompt_extraction' }),
  makePresetResponse({ name: 'code_scenario', scenario_name: 'airt.jailbreak' }, { origin: 'registered', version: null }),
]
// A scenario preset saved by PyRIT 1.2, before presets could hold several scenarios.
const STANDALONE = makePresetResponse({ name: 'old_standalone', scenario_name: 'garak.system_prompt_extraction' })
// Defined in code and used by no preset; only stored scenarios are listed as unused.
const UNUSED_CODE_SCENARIO = makePresetResponse(
  { name: 'unused_code_scenario', scenario_name: 'airt.jailbreak' },
  { origin: 'registered', version: null },
)
const SCENARIOS = [
  makeScenario({ scenario_name: 'airt.jailbreak', description: 'Jailbreak templates.' }),
  makeScenario({ scenario_name: 'garak.system_prompt_extraction', description: 'Prompt leakage.' }),
]

const REFUSAL: ScorerInstance = {
  scorer_registry_name: 'refusal',
  identifier: { class_name: 'SelfAskRefusalScorer', class_module: 'pyrit.score', hash: 'refusal-hash', scorer_type: 'true_false' },
}
const INVERTED_REFUSAL: ScorerInstance = {
  scorer_registry_name: 'inverted_refusal',
  identifier: { class_name: 'TrueFalseInverterScorer', class_module: 'pyrit.score', hash: 'inverted-hash', scorer_type: 'true_false' },
}

function apiError(status: number, detail: string, errors?: Array<{ field: string; message: string }>): unknown {
  return { isAxiosError: true, response: { status, data: errors ? { detail, errors } : { detail } } }
}

/** The server's refusal to delete a scenario that presets use, naming them. */
function inUseError(suiteNames: string[]): unknown {
  return {
    isAxiosError: true,
    response: {
      status: 409,
      data: { type: '/errors/scenario-preset-in-use', detail: 'In use.', suite_names: suiteNames, unreadable_suite_names: [] },
    },
  }
}

function LocationProbe() {
  return <output aria-label="Current route">{useLocation().pathname}</output>
}

function TestWrapper({ children, path }: { children: ReactNode; path: string }) {
  return (
    <FluentProvider theme={webLightTheme}>
      <MemoryRouter initialEntries={[path]}>
        {children}
        <LocationProbe />
      </MemoryRouter>
    </FluentProvider>
  )
}

function renderRegistry({ creating = false } = {}) {
  render(
    <TestWrapper path={creating ? '/registry/scenario-presets/new' : '/registry/scenario-presets'}>
      <ScenarioPresetRegistry scorers={[REFUSAL, INVERTED_REFUSAL]} />
    </TestWrapper>,
  )
}

function route(): string {
  // A probe outside the page; a closing dialog may still hide it from the accessibility tree.
  return screen.getByRole('status', { name: 'Current route', hidden: true }).textContent ?? ''
}

function card(name: string): HTMLElement {
  return screen.getByTestId(`registry-suite-${name}`)
}

async function openCard(user: ReturnType<typeof userEvent.setup>, name: string): Promise<HTMLElement> {
  const toggle = await screen.findByRole('button', { name: new RegExp(`^${name} `) })
  await user.click(toggle)
  return card(name)
}

/** Opens the card of saved scenarios no preset uses; `name` is the toggle's start. */
async function openUnused(user: ReturnType<typeof userEvent.setup>, name = 'Not in any preset'): Promise<HTMLElement> {
  await user.click(await screen.findByRole('button', { name: new RegExp(`^${name}`) }))
  return screen.getByTestId('registry-unused-scenarios')
}

async function chooseScenario(user: ReturnType<typeof userEvent.setup>, dialog: HTMLElement, name: string) {
  await user.click(within(dialog).getByRole('combobox', { name: 'Scenario' }))
  await user.click(await screen.findByRole('option', { name }))
  // The new scenario's configuration loads from its defaults before it can be saved.
  await within(dialog).findByRole('group', { name: 'Techniques' })
}

function updatedSuite(call = 0): ScenarioSuite {
  return mockUpdateSuite.mock.calls[call][1] as ScenarioSuite
}

describe('ScenarioPresetRegistry', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockListSuites.mockResolvedValue({ source: 'suites', items: [RELEASE, QUARTERLY, BUILTIN] })
    mockListPresets.mockResolvedValue({ source: 'presets', items: PRESETS })
    mockListCatalog.mockResolvedValue({ items: SCENARIOS, pagination: { limit: 200, has_more: false } })
    mockEstimateRun.mockResolvedValue(makeRunSize(90))
    mockGetScenario.mockImplementation(async (name: string) => SCENARIOS.find((item) => item.scenario_name === name))
    mockListCompatibleDatasets.mockResolvedValue({ items: [] })
    mockCreatePreset.mockImplementation(async (preset) => makePresetResponse(preset))
    mockCreateSuite.mockImplementation(async (suite) => suite)
    mockUpdateSuite.mockResolvedValue(RELEASE)
    mockRemoveSuite.mockResolvedValue(undefined)
  })

  it('lists presets as cards with those needing attention first', async () => {
    renderRegistry()

    expect(screen.getByRole('heading', { level: 1, name: 'Scenario presets' })).toBeInTheDocument()
    expect(screen.getByText('A scenario preset is a saved set of scenarios that the Scanner launches together.'))
      .toBeInTheDocument()
    await screen.findByTestId('registry-suite-release_gate')
    expect(screen.getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent)).toEqual([
      'quarterly_comparison 2 scenarios',
      'builtin_smoke 1 scenario',
      'release_gate 2 scenarios · ateam',
    ])
    expect(within(card('quarterly_comparison')).getByText('Needs attention')).toBeInTheDocument()
    expect(within(card('builtin_smoke')).getByText('Defined in code')).toBeInTheDocument()
  })

  it('opens the presets that need attention from the banner and says how to fix each scenario', async () => {
    const user = userEvent.setup()
    renderRegistry()

    const banner = await screen.findByTestId('attention-banner')
    expect(banner).toHaveTextContent("1 preset needs attention and won't show in the Scanner until fixed.")
    await user.click(within(banner).getByRole('button', { name: 'Show' }))

    const broken = screen.getByTestId('suite-member-quarterly_comparison-entry-2')
    expect(within(broken).getByText("Preset 'retired' is not available.")).toBeInTheDocument()
    // A missing scenario may only be unreadable for now, so the row adds no advice to remove it.
    expect(within(broken).queryByText(/Remove it|Edit it/)).not.toBeInTheDocument()
    expect(within(broken).queryByRole('button', { name: /^Edit/ })).not.toBeInTheDocument()
    expect(within(broken).getByRole('button', { name: 'Remove retired from quarterly_comparison' })).toBeInTheDocument()
    expect(screen.queryByTestId('suite-member-release_gate-entry-1')).not.toBeInTheDocument()
  })

  it('flags an empty preset like any other that cannot launch, and says how to fix it', async () => {
    const user = userEvent.setup()
    const emptyBuiltin = makeSuite('empty_builtin', [], { origin: 'registered' })
    mockListSuites.mockResolvedValue({ source: 'suites', items: [RELEASE, makeSuite('emptied', []), emptyBuiltin] })
    renderRegistry()

    const banner = await screen.findByTestId('attention-banner')
    expect(banner).toHaveTextContent("2 presets need attention and won't show in the Scanner until fixed.")
    expect(screen.getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent)).toEqual([
      'emptied 0 scenarios',
      'empty_builtin 0 scenarios',
      'release_gate 2 scenarios · ateam',
    ])
    expect(within(card('emptied')).getByText('Needs attention')).toBeInTheDocument()
    await user.click(within(banner).getByRole('button', { name: 'Show' }))

    expect(within(card('emptied')).getByText('This preset has no scenarios. Add one to launch it from the Scanner.'))
      .toBeInTheDocument()
    expect(within(card('empty_builtin')).getByText("This preset has no scenarios, so the Scanner can't launch it."))
      .toBeInTheDocument()
  })

  it('lists each scenario led by what it runs, with sharing and named row actions', async () => {
    const user = userEvent.setup()
    renderRegistry()

    const release = await openCard(user, 'release_gate')
    const row = within(release).getByTestId('suite-member-release_gate-entry-1')
    expect(within(row).getByText('airt.jailbreak')).toBeInTheDocument()
    expect(within(row).getByText('Configuration: weekly_smoke')).toBeInTheDocument()
    expect(within(row).getByText('Jailbreak templates.')).toBeInTheDocument()
    expect(within(row).getByText('Also in 1 other preset')).toBeInTheDocument()
    expect(within(row).getByRole('button', { name: 'Edit weekly_smoke' })).toBeInTheDocument()
    expect(within(row).getByRole('button', { name: 'Remove weekly_smoke from release_gate' })).toBeInTheDocument()
    expect(await within(row).findByText('90 attacks')).toBeInTheDocument()
    expect(within(release).getAllByRole('columnheader').map((header) => header.textContent)).toEqual([
      'Scenario / purpose', 'Datasets', 'Techniques', 'Run size', 'Actions',
    ])
  })

  it('shows a preset defined in code without actions', async () => {
    const user = userEvent.setup()
    renderRegistry()

    const builtin = await openCard(user, 'builtin_smoke')
    expect(within(builtin).queryByRole('button', { name: /Add scenario|Edit|Delete|Remove/ })).not.toBeInTheDocument()
    expect(within(builtin).getByText('airt.jailbreak')).toBeInTheDocument()
  })

  it('creates a preset with its first scenario and opens it', async () => {
    const user = userEvent.setup()
    mockListSuites
      .mockResolvedValueOnce({ source: 'suites', items: [RELEASE] })
      .mockResolvedValue({ source: 'suites', items: [RELEASE, makeSuite('nightly', ['nightly_airt_jailbreak'])] })
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    expect(within(dialog).getByRole('button', { name: 'Create' })).toBeDisabled()
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
    await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'Every night.')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockCreatePreset).toHaveBeenCalledWith({ name: 'nightly_airt_jailbreak', scenario_name: 'airt.jailbreak' })
    expect(mockCreateSuite).toHaveBeenCalledWith(expect.objectContaining({ name: 'nightly', description: 'Every night.' }))
    expect(await screen.findByTestId('suite-member-nightly-entry-1')).toBeInTheDocument()
  })

  it('rejects an invalid name before saving anything', async () => {
    const user = userEvent.setup()
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'release-gate')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    expect(within(dialog).getByText(/Use lowercase letters, digits and underscores/)).toBeInTheDocument()
    expect(mockCreatePreset).not.toHaveBeenCalled()
  })

  it('rejects a name another preset already has before saving anything', async () => {
    const user = userEvent.setup()
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'release_gate')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    expect(within(dialog).getByText("A preset named 'release_gate' already exists.")).toBeInTheDocument()
    expect(mockCreatePreset).not.toHaveBeenCalled()
    expect(mockCreateSuite).not.toHaveBeenCalled()
  })

  it('says the scenario was saved but not added when the preset write fails, then retries', async () => {
    const user = userEvent.setup()
    mockCreateSuite.mockRejectedValueOnce(apiError(409, "Scenario suite 'nightly' already exists"))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    const notice = await within(dialog).findByTestId('partial-save-notice')
    expect(notice).toHaveTextContent(
      "The scenario was saved but not added to a new preset."
      + "A preset named 'nightly' was just created by someone else. Choose another name. Select Retry to finish.",
    )
    expect(notice).not.toHaveTextContent(/suite/i)
    const name = within(dialog).getByRole('textbox', { name: /Name/ })
    await user.clear(name)
    await user.type(name, 'release_gate_two')
    await user.click(within(dialog).getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockCreatePreset).toHaveBeenCalledTimes(1)
    expect(mockCreateSuite).toHaveBeenLastCalledWith(expect.objectContaining({
      name: 'release_gate_two',
      entries: [expect.objectContaining({ preset_name: 'nightly_airt_jailbreak' })],
    }))
  })

  it('opens New preset from its route and returns to the page when dismissed', async () => {
    const user = userEvent.setup()
    renderRegistry({ creating: true })

    const dialog = await screen.findByRole('dialog', { name: 'New preset' })
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))

    expect(route()).toBe('/registry/scenario-presets')
  })

  it('keeps the created preset open after creating it from the New preset route', async () => {
    const user = userEvent.setup()
    mockListSuites
      .mockResolvedValueOnce({ source: 'suites', items: [RELEASE] })
      .mockResolvedValue({ source: 'suites', items: [RELEASE, makeSuite('nightly', ['nightly_airt_jailbreak'])] })
    renderRegistry({ creating: true })

    const dialog = await screen.findByRole('dialog', { name: 'New preset' })
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(await screen.findByTestId('suite-member-nightly-entry-1')).toBeInTheDocument()
    expect(route()).toBe('/registry/scenario-presets')
  })

  it('adds a scenario to a preset', async () => {
    const user = userEvent.setup()
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Add scenario to release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Add a scenario to release_gate' })
    await chooseScenario(user, dialog, 'garak.system_prompt_extraction')
    await user.click(within(dialog).getByRole('button', { name: 'Add' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockCreatePreset).toHaveBeenCalledWith({
      name: 'release_gate_garak_system_prompt_extraction',
      scenario_name: 'garak.system_prompt_extraction',
    })
    expect(mockUpdateSuite).toHaveBeenCalledWith('release_gate', expect.anything(), 'release_gate-v1')
    expect(updatedSuite().entries.map((entry) => entry.preset_name)).toEqual([
      'weekly_smoke', 'leak_check', 'release_gate_garak_system_prompt_extraction',
    ])
  })

  it('adds a saved scenario configuration as it is, so a removed scenario can be added back', async () => {
    const user = userEvent.setup()
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Add scenario to release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Add a scenario to release_gate' })
    await user.click(within(dialog).getByRole('radio', { name: 'A saved scenario configuration' }))
    await user.click(within(dialog).getByRole('combobox', { name: /Scenario configuration/ }))
    await user.click(await screen.findByRole('option', { name: 'code_scenario (airt.jailbreak)' }))
    await user.click(within(dialog).getByRole('button', { name: 'Add' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockCreatePreset).not.toHaveBeenCalled()
    expect(updatedSuite().entries.map((entry) => entry.preset_name)).toEqual([
      'weekly_smoke', 'leak_check', 'code_scenario',
    ])
  })

  it("reports a taken scenario name as a name conflict, not as the preset changing", async () => {
    const user = userEvent.setup()
    mockCreatePreset.mockRejectedValueOnce(
      apiError(409, "Scenario preset 'release_gate_garak_system_prompt_extraction' already exists"),
    )
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Add scenario to release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Add a scenario to release_gate' })
    await chooseScenario(user, dialog, 'garak.system_prompt_extraction')
    await user.click(within(dialog).getByRole('button', { name: 'Add' }))

    expect(await within(dialog).findByText(
      "Couldn't save the scenario because the name 'release_gate_garak_system_prompt_extraction' is already taken. "
      + 'Try again to save it under another name.',
    )).toBeInTheDocument()
    expect(dialog).not.toHaveTextContent('changed since it was loaded')
    expect(mockUpdateSuite).not.toHaveBeenCalled()
  })

  it('keeps Add scenario open with Retry when the second write fails', async () => {
    const user = userEvent.setup()
    mockUpdateSuite.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Add scenario to release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Add a scenario to release_gate' })
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Add' }))

    expect(await within(dialog).findByTestId('partial-save-notice')).toHaveTextContent(
      'The scenario was saved but not added to release_gate.',
    )
    const reloaded = { ...makeSuite('release_gate', ['weekly_smoke', 'leak_check', 'added_elsewhere']), version: 'release_gate-v2' }
    mockGetSuite.mockResolvedValueOnce(reloaded)
    await user.click(within(dialog).getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockCreatePreset).toHaveBeenCalledTimes(1)
    expect(mockUpdateSuite).toHaveBeenCalledTimes(2)
    expect(mockUpdateSuite).toHaveBeenLastCalledWith('release_gate', expect.anything(), 'release_gate-v2')
    expect(updatedSuite(1).entries.map((entry) => entry.preset_name)).toEqual([
      'weekly_smoke', 'leak_check', 'added_elsewhere', 'release_gate_airt_jailbreak',
    ])
  })

  it('locks both scenario sources while Retry is pending', async () => {
    const user = userEvent.setup()
    mockUpdateSuite.mockRejectedValueOnce(apiError(502, 'Bad gateway.'))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Add scenario to release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Add a scenario to release_gate' })
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Add' }))

    await within(dialog).findByTestId('partial-save-notice')
    expect(within(dialog).getByRole('radio', { name: 'Configure a new scenario' })).toBeDisabled()
    expect(within(dialog).getByRole('radio', { name: 'A saved scenario configuration' })).toBeDisabled()
    expect(within(dialog).getByRole('button', { name: 'Retry' })).toBeEnabled()
  })

  it('locks both scenario sources while a new preset is saving', async () => {
    const user = userEvent.setup()
    let finishSave: () => void = () => {}
    mockCreatePreset.mockReturnValueOnce(new Promise((resolve) => {
      finishSave = () => resolve(makePresetResponse({ name: 'nightly_airt_jailbreak', scenario_name: 'airt.jailbreak' }))
    }))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    expect(within(dialog).getByRole('button', { name: 'Creating...' })).toBeDisabled()
    expect(within(dialog).getByRole('radio', { name: 'Configure a new scenario' })).toBeDisabled()
    expect(within(dialog).getByRole('radio', { name: 'A saved scenario configuration' })).toBeDisabled()
    await act(async () => { finishSave() })
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  })

  it.each([
    ['Add scenario to release_gate', 'Add a scenario to release_gate', 'Add'],
    ['New preset', 'New preset', 'Create'],
  ])('does not let %s add a saved scenario configuration that has issues', async (opener, title, submit) => {
    const user = userEvent.setup()
    const broken = makePresetResponse(
      { name: 'old_standalone', scenario_name: 'garak.system_prompt_extraction' },
      { issues: [{ field: 'techniques', message: "Scenario 'garak.system_prompt_extraction' does not define: base64." }] },
    )
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, broken] })
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: opener }))
    const dialog = screen.getByRole('dialog', { name: title })
    if (submit === 'Create') await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
    await user.click(within(dialog).getByRole('radio', { name: 'A saved scenario configuration' }))
    await user.click(within(dialog).getByRole('combobox', { name: /Scenario configuration/ }))
    const option = await screen.findByRole('option', { name: /^old_standalone \(garak\.system_prompt_extraction\)/ })
    expect(option).toHaveAttribute('aria-disabled', 'true')
    expect(option).toHaveTextContent('It has issues. Fix it with Edit in the Registry first.')
    await user.click(option)

    expect(within(dialog).getByRole('button', { name: submit })).toBeDisabled()
    expect(mockUpdateSuite).not.toHaveBeenCalled()
    expect(mockCreateSuite).not.toHaveBeenCalled()
  })

  it('creates a preset from a saved scenario configuration without saving a copy', async () => {
    const user = userEvent.setup()
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
    await user.click(within(dialog).getByRole('radio', { name: 'A saved scenario configuration' }))
    await user.click(within(dialog).getByRole('combobox', { name: /Scenario configuration/ }))
    await user.click(await screen.findByRole('option', { name: 'leak_check (garak.system_prompt_extraction)' }))
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockCreatePreset).not.toHaveBeenCalled()
    expect(mockCreateSuite).toHaveBeenCalledWith(expect.objectContaining({
      name: 'nightly',
      entries: [expect.objectContaining({ preset_name: 'leak_check' })],
    }))
  })

  it('says a name exists when Retry renames a new preset to one already loaded', async () => {
    const user = userEvent.setup()
    mockCreateSuite.mockRejectedValueOnce(apiError(502, 'Bad gateway.'))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    const name = within(dialog).getByRole('textbox', { name: /Name/ })
    await user.type(name, 'nightly')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))
    await within(dialog).findByTestId('partial-save-notice')
    await user.clear(name)
    await user.type(name, 'release_gate')
    await user.click(within(dialog).getByRole('button', { name: 'Retry' }))

    expect(await within(dialog).findByText("A preset named 'release_gate' already exists.")).toBeInTheDocument()
    expect(dialog).not.toHaveTextContent('just created by someone else')
    expect(mockGetSuite).not.toHaveBeenCalled()
    expect(mockCreateSuite).toHaveBeenCalledTimes(1)
  })

  it('finishes a new preset whose response was lost when Retry keeps the name', async () => {
    const user = userEvent.setup()
    // The lost create landed, so the reload lists the new preset and reading it finds the scenario.
    const landed = (): ScenarioSuiteResponse => ({
      ...makeSuite('nightly', []),
      suite: mockCreateSuite.mock.calls[0][0] as ScenarioSuite,
    })
    mockListSuites.mockImplementation(async () => ({
      source: 'suites',
      items: mockCreateSuite.mock.calls.length > 0 ? [RELEASE, landed()] : [RELEASE],
    }))
    mockGetSuite.mockImplementation(async () => landed())
    mockCreateSuite.mockRejectedValueOnce(apiError(502, 'Bad gateway.'))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'New preset' }))
    const dialog = screen.getByRole('dialog', { name: 'New preset' })
    await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
    await chooseScenario(user, dialog, 'airt.jailbreak')
    await user.click(within(dialog).getByRole('button', { name: 'Create' }))
    await within(dialog).findByTestId('partial-save-notice')
    await user.click(within(dialog).getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockGetSuite).toHaveBeenCalledWith('nightly')
    expect(mockCreatePreset).toHaveBeenCalledTimes(1)
    expect(mockCreateSuite).toHaveBeenCalledTimes(1)
  })

  it("saves a description again with the version reloaded after a conflict", async () => {
    const user = userEvent.setup()
    const reloaded = { ...RELEASE, version: 'release_gate-v2' }
    mockListSuites
      .mockResolvedValueOnce({ source: 'suites', items: [RELEASE] })
      .mockResolvedValue({ source: 'suites', items: [reloaded] })
    mockUpdateSuite.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Edit release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Edit release_gate' })
    await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'Before a model ships.')
    await user.click(within(dialog).getByRole('button', { name: 'Save' }))
    expect(await within(dialog).findByText("'release_gate' changed since it was loaded. Review it and try again."))
      .toBeInTheDocument()
    await waitFor(() => expect(mockListSuites).toHaveBeenCalledTimes(2))
    await user.click(within(dialog).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockUpdateSuite).toHaveBeenLastCalledWith('release_gate', expect.anything(), 'release_gate-v2')
  })

  describe('while the page refreshes itself', () => {
    installAutoRefreshTimers()

    it('saves a description against the version it opened with, not a newer one', async () => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const concurrent = {
        ...makeSuite('release_gate', ['weekly_smoke'], { description: 'Another operator changed this.' }),
        version: 'release_gate-v2',
      }
      mockListSuites
        .mockResolvedValueOnce({ source: 'suites', items: [RELEASE] })
        .mockResolvedValue({ source: 'suites', items: [concurrent] })
      renderRegistry()

      await user.click(await screen.findByRole('button', { name: 'Edit release_gate' }))
      const dialog = screen.getByRole('dialog', { name: 'Edit release_gate' })
      await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'My draft based on v1.')
      await advanceAutoRefresh()
      await waitFor(() => expect(mockListSuites).toHaveBeenCalledTimes(2))
      await user.click(within(dialog).getByRole('button', { name: 'Save' }))

      await waitFor(() => expect(mockUpdateSuite).toHaveBeenCalledWith(
        'release_gate', expect.objectContaining({ description: 'My draft based on v1.' }), 'release_gate-v1',
      ))
    })
  })

  it.each([
    ['techniques', 'Edit it to fix this, or remove it from this preset.'],
    ['scenario_name', 'Remove it from this preset.'],
  ])('says how to fix a %s issue on a saved scenario', async (field, hint) => {
    const user = userEvent.setup()
    const broken = makeSuite('release_gate', ['weekly_smoke'], {
      entryIssues: [[{ field, message: 'The server explains the problem.' }]],
    })
    mockListSuites.mockResolvedValue({ source: 'suites', items: [broken] })
    renderRegistry()

    const release = await openCard(user, 'release_gate')
    const row = within(release).getByTestId('suite-member-release_gate-entry-1')
    expect(within(row).getByText('The server explains the problem.')).toBeInTheDocument()
    expect(within(row).getByText(hint)).toBeInTheDocument()
  })

  it("edits a preset's description", async () => {
    const user = userEvent.setup()
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Edit release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Edit release_gate' })
    await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'Before a model ships.')
    await user.click(within(dialog).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(updatedSuite().description).toBe('Before a model ships.')
  })

  it('deletes a preset after confirmation and reports a conflict', async () => {
    const user = userEvent.setup()
    mockRemoveSuite.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Delete release_gate' }))
    const dialog = screen.getByRole('dialog', { name: 'Delete release_gate?' })
    expect(dialog).toHaveTextContent('Its scenario configurations stay saved, so you can add them to another preset')
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockRemoveSuite).toHaveBeenCalledWith('release_gate', 'release_gate-v1')
    expect(await screen.findByText("'release_gate' changed since it was loaded. Review it and try again."))
      .toBeInTheDocument()
  })

  it('focuses New preset in the empty state after deleting the last preset', async () => {
    const user = userEvent.setup()
    mockListSuites
      .mockResolvedValueOnce({ source: 'suites', items: [RELEASE] })
      .mockResolvedValue({ source: 'suites', items: [] })
    renderRegistry()

    await user.click(await screen.findByRole('button', { name: 'Delete release_gate' }))
    await user.click(within(screen.getByRole('dialog', { name: 'Delete release_gate?' })).getByRole('button', { name: 'Delete' }))

    const empty = await screen.findByTestId('registry-presets-empty-state')
    await waitFor(() => expect(within(empty).getByRole('button', { name: 'New preset', hidden: true })).toHaveFocus())
  })

  it('removes a scenario from one preset without a confirmation', async () => {
    const user = userEvent.setup()
    renderRegistry()

    const release = await openCard(user, 'release_gate')
    await user.click(within(release).getByRole('button', { name: 'Remove leak_check from release_gate' }))

    await waitFor(() => expect(mockUpdateSuite).toHaveBeenCalledTimes(1))
    expect(updatedSuite().entries.map((entry) => entry.preset_name)).toEqual(['weekly_smoke'])
    // The removed row took the focused button with it, so focus stays on the same card.
    await waitFor(() => expect(within(release).getByRole('button', { name: 'Add scenario to release_gate', hidden: true }))
      .toHaveFocus())
  })

  it('edits a scenario used only here directly', async () => {
    const user = userEvent.setup()
    renderRegistry()

    const release = await openCard(user, 'release_gate')
    await user.click(within(release).getByRole('button', { name: 'Edit leak_check' }))

    expect(route()).toBe('/registry/scenario-presets/leak_check/edit')
  })

  it('warns before editing a scenario other presets share', async () => {
    const user = userEvent.setup()
    renderRegistry()

    const release = await openCard(user, 'release_gate')
    await user.click(within(release).getByRole('button', { name: 'Edit weekly_smoke' }))
    const warning = screen.getByRole('dialog', { name: 'weekly_smoke is shared' })
    expect(warning).toHaveTextContent('This scenario configuration is also used in quarterly_comparison.')
    expect(warning).toHaveTextContent('Your changes will apply to every preset that uses it.')
    await user.click(within(warning).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(route()).toBe('/registry/scenario-presets')

    // The page leaves the accessibility tree hidden for a moment after a dialog closes.
    await user.click(await within(release).findByRole('button', { name: 'Edit weekly_smoke' }))
    await user.click(screen.getByRole('button', { name: 'Edit for all presets' }))
    expect(route()).toBe('/registry/scenario-presets/weekly_smoke/edit')
  })

  it('shows one New preset button in the empty state', async () => {
    const user = userEvent.setup()
    mockListSuites.mockResolvedValue({ source: 'suites', items: [] })
    renderRegistry()

    const empty = await screen.findByTestId('registry-presets-empty-state')
    expect(within(empty).getByRole('heading', { name: 'No presets yet' })).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: 'New preset' })).toHaveLength(1)
    await user.click(within(empty).getByRole('button', { name: 'New preset' }))
    expect(screen.getByRole('dialog', { name: 'New preset' })).toBeInTheDocument()
  })

  it('lists saved scenarios no preset uses and offers only stored presets to add them to', async () => {
    const user = userEvent.setup()
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE, UNUSED_CODE_SCENARIO] })
    renderRegistry()

    const unused = await openUnused(user, 'Not in any preset 1 scenario')
    const row = within(unused).getByTestId('unused-scenario-old_standalone')
    expect(row).toHaveTextContent('Configuration: old_standalone')
    expect(row).toHaveTextContent('Prompt leakage.')
    // Scenarios a preset uses, and scenarios defined in code, are not listed here.
    // Each row lists its techniques as a nested list, so rows are counted by their test id.
    expect(within(unused).getAllByTestId(/^unused-scenario-[a-z0-9_]+$/)).toHaveLength(1)
    expect(within(unused).queryByTestId('unused-scenario-unused_code_scenario')).not.toBeInTheDocument()

    await user.click(within(row).getByRole('button', { name: 'Add old_standalone to a preset' }))
    expect((await screen.findAllByRole('menuitem')).map((item) => item.textContent)).toEqual([
      'quarterly_comparison', 'release_gate',
    ])
    await user.keyboard('{Escape}')

    await user.click(within(row).getByRole('button', { name: 'Edit old_standalone' }))
    expect(route()).toBe('/registry/scenario-presets/old_standalone/edit')
  })

  it('adds a saved scenario no preset uses to a preset without copying it', async () => {
    const user = userEvent.setup()
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE] })
    mockGetSuite.mockResolvedValue(RELEASE)
    renderRegistry()

    const unused = await openUnused(user)
    await user.click(within(unused).getByRole('button', { name: 'Add old_standalone to a preset' }))
    await user.click(await screen.findByRole('menuitem', { name: 'release_gate' }))

    await waitFor(() => expect(mockUpdateSuite).toHaveBeenCalledTimes(1))
    expect(mockCreatePreset).not.toHaveBeenCalled()
    expect(mockUpdateSuite).toHaveBeenCalledWith('release_gate', expect.anything(), 'release_gate-v1')
    expect(updatedSuite().entries.map((entry) => entry.preset_name)).toEqual([
      'weekly_smoke', 'leak_check', 'old_standalone',
    ])
  })

  it('deletes a saved scenario no preset uses after confirmation, even with no presets', async () => {
    const user = userEvent.setup()
    mockListSuites.mockResolvedValue({ source: 'suites', items: [] })
    mockListPresets.mockResolvedValue({ source: 'presets', items: [STANDALONE] })
    mockRemovePreset.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))
    renderRegistry()

    await screen.findByTestId('registry-presets-empty-state')
    const unused = await openUnused(user)
    // With no preset to add to, the row points to New preset instead.
    const add = within(unused).getByRole('button', { name: 'Add old_standalone to a preset' })
    expect(add).toHaveAttribute('aria-disabled', 'true')
    expect(add).toHaveAccessibleDescription('Create a preset with New preset first, then add this scenario to it.')
    await user.click(within(unused).getByRole('button', { name: 'Delete old_standalone' }))
    const dialog = screen.getByRole('dialog', { name: 'Delete old_standalone?' })
    expect(dialog).toHaveTextContent('No preset uses it.')
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(mockRemovePreset).toHaveBeenCalledWith('old_standalone', 'v1')
    expect(await screen.findByText("'old_standalone' changed since it was loaded. Review it and try again."))
      .toBeInTheDocument()
  })

  it('keeps focus on the row of a saved scenario whose delete was refused, and says why there', async () => {
    const user = userEvent.setup()
    const reason = "'old_standalone' changed since it was loaded. Review it and try again."
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE] })
    mockRemovePreset.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))
    renderRegistry()

    const unused = await openUnused(user)
    const remove = within(unused).getByRole('button', { name: 'Delete old_standalone' })
    await user.click(remove)
    const listsBefore = mockListPresets.mock.calls.length
    await user.click(within(screen.getByRole('dialog', { name: 'Delete old_standalone?' }))
      .getByRole('button', { name: 'Delete' }))

    expect(await screen.findByText(reason)).toBeInTheDocument()
    // After the reload the row is still listed, so focus stays on it rather than jumping to New preset.
    await waitFor(() => expect(mockListPresets.mock.calls.length).toBeGreaterThan(listsBefore))
    await waitFor(() => expect(screen.getByRole('button', { name: 'New preset' })).toBeEnabled())
    expect(within(screen.getByTestId('registry-unused-scenarios'))
      .getByRole('button', { name: 'Delete old_standalone' })).toHaveFocus()
    expect(screen.getByRole('button', { name: 'New preset' })).not.toHaveFocus()
    // The reason shows in that row, next to focus, rather than in the bar at the top of the page.
    const row = within(screen.getByTestId('registry-unused-scenarios')).getByTestId('unused-scenario-old_standalone')
    expect(within(row).getByTestId('unused-scenario-refusal-old_standalone')).toHaveTextContent(reason)
    expect(screen.getAllByText(reason)).toHaveLength(1)
    // It sits right under the row's buttons and scrolls into view, so a row near the bottom shows it.
    const bar = within(row).getByTestId('unused-scenario-refusal-old_standalone')
    const deleteButton = within(row).getByRole('button', { name: 'Delete old_standalone' })
    expect(bar.previousElementSibling).toContainElement(deleteButton)
    expect(bar.parentElement).not.toBe(row)
    expect(jest.mocked(Element.prototype.scrollIntoView).mock.contexts).toContain(bar)
  })

  it('does not scroll to a refused delete again when a refresh fails and the next one succeeds', async () => {
    const user = userEvent.setup()
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE] })
    mockRemovePreset.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))
    renderRegistry()

    const unused = await openUnused(user)
    await user.click(within(unused).getByRole('button', { name: 'Delete old_standalone' }))
    await user.click(within(screen.getByRole('dialog', { name: 'Delete old_standalone?' }))
      .getByRole('button', { name: 'Delete' }))
    await screen.findByTestId('unused-scenario-refusal-old_standalone')
    await waitFor(() => expect(screen.getByRole('button', { name: 'New preset' })).toBeEnabled())
    const scroll = jest.mocked(Element.prototype.scrollIntoView)
    scroll.mockClear()

    // A failed refresh hides the row; the next one brings it and its reason back without user input.
    const now = performance.now()
    const clock = jest.spyOn(performance, 'now').mockReturnValue(now + AUTO_REFRESH_INTERVAL_MS * 2)
    try {
      mockListPresets.mockRejectedValueOnce(apiError(503, 'Busy.'))
      await act(async () => { document.dispatchEvent(new Event('visibilitychange')) })
      expect(await screen.findByText(/Couldn.t load presets\. Busy\./)).toBeInTheDocument()
      await waitFor(() => expect(screen.getByRole('button', { name: 'New preset' })).toBeEnabled())
      clock.mockReturnValue(now + AUTO_REFRESH_INTERVAL_MS * 4)
      await act(async () => { document.dispatchEvent(new Event('visibilitychange')) })
      await screen.findByTestId('unused-scenario-refusal-old_standalone')
    } finally {
      clock.mockRestore()
    }
    expect(scroll).not.toHaveBeenCalled()
  })

  it('says why a saved scenario delete was refused even when the reload after it fails', async () => {
    const user = userEvent.setup()
    const reason = "'old_standalone' changed since it was loaded. Review it and try again."
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE] })
    mockRemovePreset.mockRejectedValueOnce(apiError(409, 'Version mismatch.'))
    renderRegistry()

    const unused = await openUnused(user)
    await user.click(within(unused).getByRole('button', { name: 'Delete old_standalone' }))
    mockListPresets.mockRejectedValue(apiError(503, 'Busy.'))
    await user.click(within(screen.getByRole('dialog', { name: 'Delete old_standalone?' }))
      .getByRole('button', { name: 'Delete' }))

    // A failed load hides the section, so the reason shows at the top with the load error, by New preset.
    expect(await screen.findByText(/Couldn.t load presets\. Busy\./)).toBeInTheDocument()
    expect(await screen.findByText(reason)).toBeInTheDocument()
    expect(screen.queryByTestId('registry-unused-scenarios')).not.toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('button', { name: 'New preset' })).toHaveFocus())
  })

  it('does not offer to add a saved scenario with issues to a preset', async () => {
    const user = userEvent.setup()
    const broken = makePresetResponse(
      { name: 'old_standalone', scenario_name: 'garak.system_prompt_extraction' },
      { issues: [{ field: 'techniques', message: "Scenario 'garak.system_prompt_extraction' does not define: base64." }] },
    )
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, broken] })
    renderRegistry()

    const unused = await openUnused(user)
    const add = within(unused).getByRole('button', { name: 'Add old_standalone to a preset' })
    expect(add).toHaveAttribute('aria-disabled', 'true')
    expect(add).toHaveAccessibleDescription('Fix this scenario with Edit, or delete it, before adding it to a preset.')
    await user.click(add)
    expect(screen.queryByRole('menuitem')).not.toBeInTheDocument()
    expect(within(unused).getByRole('button', { name: 'Edit old_standalone' })).toBeEnabled()
  })

  it('does not delete a saved scenario that a preset started using after the dialog opened', async () => {
    const user = userEvent.setup()
    const nowUsing = makeSuite('release_gate', ['weekly_smoke', 'leak_check', 'old_standalone'], { author: 'ateam' })
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE] })
    renderRegistry()

    const unused = await openUnused(user)
    await user.click(within(unused).getByRole('button', { name: 'Delete old_standalone' }))
    const dialog = screen.getByRole('dialog', { name: 'Delete old_standalone?' })
    expect(dialog).toHaveTextContent('No preset uses it.')

    // Another administrator adds it to release_gate; the server refuses and names the presets that use it.
    mockListSuites.mockResolvedValue({ source: 'suites', items: [nowUsing, QUARTERLY, BUILTIN] })
    mockRemovePreset.mockRejectedValueOnce(inUseError(['release_gate']))
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(await screen.findByText("'old_standalone' was not deleted because release_gate now uses it."))
      .toBeInTheDocument()
    expect(mockRemovePreset).toHaveBeenCalledWith('old_standalone', 'v1')
    // The reload moves the row out of the section, so focus goes to New preset rather than the page,
    // and the reason shows at the top, near it.
    await waitFor(() => expect(screen.getByRole('button', { name: 'New preset' })).toHaveFocus())
    expect(screen.queryByTestId('unused-scenario-old_standalone')).not.toBeInTheDocument()
    expect(screen.getByText("'old_standalone' was not deleted because release_gate now uses it.")).toBeInTheDocument()
  })

  it('deletes the version the user confirmed, not one a reload brought in', async () => {
    const user = userEvent.setup()
    const edited = makePresetResponse(
      { name: 'old_standalone', scenario_name: 'garak.system_prompt_extraction', description: 'Edited elsewhere.' },
      { version: 'v2' },
    )
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE] })
    renderRegistry()

    const unused = await openUnused(user)
    await user.click(within(unused).getByRole('button', { name: 'Delete old_standalone' }))
    const dialog = screen.getByRole('dialog', { name: 'Delete old_standalone?' })

    // Another administrator edits the scenario while the confirmation is open.
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, edited] })
    const now = performance.now()
    const clock = jest.spyOn(performance, 'now').mockReturnValue(now + AUTO_REFRESH_INTERVAL_MS * 2)
    try {
      await act(async () => { document.dispatchEvent(new Event('visibilitychange')) })
      await waitFor(() => expect(dialog).toHaveTextContent(
        'This scenario changed after you opened this. Cancel, review it, then delete it again.',
      ))
    } finally {
      clock.mockRestore()
    }
    const confirm = within(dialog).getByRole('button', { name: 'Delete' })
    expect(confirm).toBeDisabled()
    await user.click(confirm)
    expect(mockRemovePreset).not.toHaveBeenCalled()
  })

  it('updates an open Delete confirmation when a reload shows a preset now uses the scenario', async () => {
    const user = userEvent.setup()
    const nowUsing = makeSuite('release_gate', ['weekly_smoke', 'leak_check', 'old_standalone'], { author: 'ateam' })
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, STANDALONE] })
    renderRegistry()

    const unused = await openUnused(user)
    await user.click(within(unused).getByRole('button', { name: 'Delete old_standalone' }))
    const dialog = screen.getByRole('dialog', { name: 'Delete old_standalone?' })

    mockListSuites.mockResolvedValue({ source: 'suites', items: [nowUsing, QUARTERLY, BUILTIN] })
    const now = performance.now()
    const clock = jest.spyOn(performance, 'now').mockReturnValue(now + AUTO_REFRESH_INTERVAL_MS * 2)
    try {
      await act(async () => { document.dispatchEvent(new Event('visibilitychange')) })
      await waitFor(() => expect(dialog).toHaveTextContent(
        "release_gate now uses this scenario, so it can't be deleted here. Remove it from that preset first.",
      ))
    } finally {
      clock.mockRestore()
    }
    expect(dialog).not.toHaveTextContent('No preset uses it.')
    const confirm = within(dialog).getByRole('button', { name: 'Delete' })
    expect(confirm).toBeDisabled()
    await user.click(confirm)
    expect(mockRemovePreset).not.toHaveBeenCalled()
    // The row that opened the dialog is gone, so Cancel focuses New preset rather than the page.
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'New preset' })).toHaveFocus())
  })

  it('says a saved scenario this deployment does not register can only be deleted', async () => {
    const user = userEvent.setup()
    const unavailable = makePresetResponse(
      { name: 'old_standalone', scenario_name: 'retired.scenario' },
      { issues: [{ field: 'scenario_name', message: "Scenario 'retired.scenario' is not available here." }] },
    )
    mockListPresets.mockResolvedValue({ source: 'presets', items: [...PRESETS, unavailable] })
    renderRegistry()

    const unused = await openUnused(user)
    const add = within(unused).getByRole('button', { name: 'Add old_standalone to a preset' })
    expect(add).toHaveAttribute('aria-disabled', 'true')
    expect(add).toHaveAccessibleDescription(
      "This scenario isn't available in this deployment, so it can't be added to a preset. Edit shows why, or delete it.",
    )
    expect(within(unused).getByRole('button', { name: 'Edit old_standalone' })).toBeEnabled()
  })

  it('reports a failed load with Retry', async () => {
    const user = userEvent.setup()
    mockListPresets.mockRejectedValueOnce(new Error('Preset storage is unavailable.'))
    renderRegistry()

    expect(await screen.findByText(/Couldn't load presets\. Preset storage is unavailable\./)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('registry-suite-release_gate')).toBeInTheDocument()
  })

  describe('configuring a new scenario', () => {
    const MAX_TURNS: Parameter = {
      name: 'max_turns', type_name: 'int', required: false, default: '5', description: 'Turn budget.',
    }
    const CONFIGURABLE = makeScenario({
      scenario_name: 'airt.jailbreak', description: 'Jailbreak templates.', supported_parameters: [MAX_TURNS],
      supports_objective_scorer: true,
    })
    const DATASETS = {
      items: ['harmbench', 'xstest'].map((name) => ({
        name, selection_key: `dataset:named:${name}`, loaded: true, provider_available: true,
        logical_examples: 8, modalities: ['text'], harm_categories: ['violence'],
        has_unlabeled_harm_categories: false,
      })),
    }
    type User = ReturnType<typeof userEvent.setup>

    beforeEach(() => {
      mockGetScenario.mockImplementation(async (name: string) => (
        name === CONFIGURABLE.scenario_name ? CONFIGURABLE : SCENARIOS.find((item) => item.scenario_name === name)
      ))
      mockListCompatibleDatasets.mockResolvedValue(DATASETS)
    })

    async function openAddScenario(user: User): Promise<HTMLElement> {
      await user.click(await screen.findByRole('button', { name: 'Add scenario to release_gate' }))
      return screen.getByRole('dialog', { name: 'Add a scenario to release_gate' })
    }

    /** Sets a dataset limit through the shared dataset table's popover. */
    async function editLimit(user: User, label: string, value: string): Promise<void> {
      await user.click(await screen.findByRole('button', { name: `Edit ${label}` }))
      const all = screen.getByRole('checkbox', { name: `All available for ${label}` })
      if (all instanceof HTMLInputElement && all.checked) await user.click(all)
      const input = screen.getByRole('textbox', { name: label })
      await user.clear(input)
      await user.type(input, value)
    }

    async function setMaxTurns(user: User, dialog: HTMLElement, value: string): Promise<void> {
      const field = within(dialog).getByTestId('preset-param-max_turns')
      await user.clear(field)
      await user.type(field, value)
    }

    function savedPreset(): ScenarioPreset {
      return mockCreatePreset.mock.calls[0][0] as ScenarioPreset
    }

    it("starts from the scenario's defaults and offers no link that would leave the dialog", async () => {
      const user = userEvent.setup()
      renderRegistry()

      const dialog = await openAddScenario(user)
      await chooseScenario(user, dialog, 'airt.jailbreak')

      expect(within(dialog).getByRole('checkbox', { name: 'default_technique' })).toBeChecked()
      expect(within(dialog).getByRole('checkbox', { name: 'crescendo' })).not.toBeChecked()
      expect(within(dialog).getByRole('checkbox', { name: 'baseline' })).toBeChecked()
      expect(within(dialog).getByTestId('preset-param-max_turns')).toHaveValue(5)
      const actions = within(dialog).getByRole('group', { name: 'Dataset actions' })
      expect(within(actions).getAllByRole('link').map((link) => link.textContent)).toEqual(['Browse datasets'])
      expect(mockCreatePreset).not.toHaveBeenCalled()
    })

    it('saves the techniques, datasets, and limits configured in Add scenario, then adds it', async () => {
      const user = userEvent.setup()
      renderRegistry()

      const dialog = await openAddScenario(user)
      await chooseScenario(user, dialog, 'airt.jailbreak')
      await user.click(within(dialog).getByRole('checkbox', { name: 'crescendo' }))
      await user.click(within(dialog).getByRole('checkbox', { name: 'baseline' }))
      await user.click(within(dialog).getByRole('combobox', { name: 'Add dataset' }))
      await user.click(screen.getByRole('option', { name: 'xstest (Unknown)' }))
      await editLimit(user, 'Maximum objectives', '25')
      await setMaxTurns(user, dialog, '9')
      expect(mockCreatePreset).not.toHaveBeenCalled()
      await user.click(within(dialog).getByRole('button', { name: 'Add' }))

      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(savedPreset()).toEqual(expect.objectContaining({
        name: 'release_gate_airt_jailbreak',
        scenario_name: 'airt.jailbreak',
        techniques: ['default_technique', 'crescendo'],
        include_baseline: false,
        scenario_params: { max_turns: 9 },
      }))
      expect(savedPreset().datasets?.sources?.map((source) => source.name)).toEqual(['harmbench', 'xstest'])
      expect(savedPreset().datasets?.max_total).toBe(25)
      expect(updatedSuite().entries.map((entry) => entry.preset_name)).toEqual([
        'weekly_smoke', 'leak_check', 'release_gate_airt_jailbreak',
      ])
    })

    it('saves nothing when Add scenario is cancelled after configuring', async () => {
      const user = userEvent.setup()
      renderRegistry()

      const dialog = await openAddScenario(user)
      await chooseScenario(user, dialog, 'airt.jailbreak')
      await user.click(within(dialog).getByRole('checkbox', { name: 'crescendo' }))
      await setMaxTurns(user, dialog, '9')
      await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))

      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(mockCreatePreset).not.toHaveBeenCalled()
      expect(mockUpdateSuite).not.toHaveBeenCalled()
      expect(mockCreateSuite).not.toHaveBeenCalled()
    })

    it.each([
      ['no technique', 'Select at least one technique.', async (user: User, dialog: HTMLElement) => {
        await user.click(within(dialog).getByRole('checkbox', { name: 'default_technique' }))
      }],
      ['a parameter that is not an integer', 'max_turns must be an integer.', async (user: User, dialog: HTMLElement) => {
        await setMaxTurns(user, dialog, '2.5')
      }],
      ['an invalid dataset limit', 'Maximum objectives must be a positive integer.', async (user: User) => {
        await editLimit(user, 'Maximum objectives', '0')
      }],
    ])('refuses to add a scenario with %s and says why', async (_, message, configure) => {
      const user = userEvent.setup()
      renderRegistry()

      const dialog = await openAddScenario(user)
      await chooseScenario(user, dialog, 'airt.jailbreak')
      await configure(user, dialog)
      await user.click(within(dialog).getByRole('button', { name: 'Add' }))

      // The dataset table also shows its own error, so the message may appear twice.
      expect(await within(dialog).findAllByText(message, { selector: '[role="alert"]' })).not.toHaveLength(0)
      expect(screen.getByRole('dialog', { name: 'Add a scenario to release_gate' })).toBeInTheDocument()
      expect(mockCreatePreset).not.toHaveBeenCalled()
      expect(mockUpdateSuite).not.toHaveBeenCalled()
    })

    it('adds a saved configuration, not the new one configured before switching to it', async () => {
      const user = userEvent.setup()
      renderRegistry()

      const dialog = await openAddScenario(user)
      await chooseScenario(user, dialog, 'airt.jailbreak')
      await user.click(within(dialog).getByRole('checkbox', { name: 'crescendo' }))
      await user.click(within(dialog).getByRole('radio', { name: 'A saved scenario configuration' }))
      await user.click(within(dialog).getByRole('combobox', { name: /Scenario configuration/ }))
      await user.click(await screen.findByRole('option', { name: 'code_scenario (airt.jailbreak)' }))
      await user.click(within(dialog).getByRole('button', { name: 'Add' }))

      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(mockCreatePreset).not.toHaveBeenCalled()
      expect(updatedSuite().entries.map((entry) => entry.preset_name)).toEqual([
        'weekly_smoke', 'leak_check', 'code_scenario',
      ])
    })

    it('keeps the configuration through a partial save and saves it only once on Retry', async () => {
      const user = userEvent.setup()
      mockUpdateSuite.mockRejectedValueOnce(apiError(502, 'Bad gateway.'))
      mockGetSuite.mockResolvedValue(RELEASE)
      renderRegistry()

      const dialog = await openAddScenario(user)
      await chooseScenario(user, dialog, 'airt.jailbreak')
      await user.click(within(dialog).getByRole('checkbox', { name: 'crescendo' }))
      await user.click(within(dialog).getByRole('button', { name: 'Add' }))

      expect(await within(dialog).findByTestId('partial-save-notice')).toHaveTextContent(
        'The scenario was saved but not added to release_gate.',
      )
      expect(within(dialog).getByRole('checkbox', { name: 'crescendo' })).toBeDisabled()
      await user.click(within(dialog).getByRole('button', { name: 'Retry' }))

      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(mockCreatePreset).toHaveBeenCalledTimes(1)
      expect(savedPreset().techniques).toEqual(['default_technique', 'crescendo'])
      expect(mockUpdateSuite).toHaveBeenCalledTimes(2)
      expect(updatedSuite(1).entries.map((entry) => entry.preset_name)).toEqual([
        'weekly_smoke', 'leak_check', 'release_gate_airt_jailbreak',
      ])
    })

    it('says when the scenario could not be loaded and loads it again', async () => {
      const user = userEvent.setup()
      mockGetScenario.mockRejectedValueOnce(apiError(503, 'Scenario registry is not ready.'))
      renderRegistry()

      const dialog = await openAddScenario(user)
      await user.click(within(dialog).getByRole('combobox', { name: 'Scenario' }))
      await user.click(await screen.findByRole('option', { name: 'airt.jailbreak' }))

      expect(await within(dialog).findByText("Couldn't load airt.jailbreak. Scenario registry is not ready."))
        .toBeInTheDocument()
      expect(within(dialog).getByRole('button', { name: 'Add' })).toBeDisabled()
      await user.click(within(dialog).getByRole('button', { name: 'Try again' }))

      expect(await within(dialog).findByRole('group', { name: 'Techniques' })).toBeInTheDocument()
      expect(within(dialog).getByRole('button', { name: 'Add' })).toBeEnabled()
    })

    it('creates a preset whose first scenario is configured in New preset', async () => {
      const user = userEvent.setup()
      renderRegistry()

      await user.click(await screen.findByRole('button', { name: 'New preset' }))
      const dialog = screen.getByRole('dialog', { name: 'New preset' })
      await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
      await chooseScenario(user, dialog, 'airt.jailbreak')
      await user.click(within(dialog).getByRole('checkbox', { name: 'crescendo' }))
      await setMaxTurns(user, dialog, '9')
      await user.click(within(dialog).getByRole('button', { name: 'Create' }))

      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(mockCreatePreset).toHaveBeenCalledWith({
        name: 'nightly_airt_jailbreak',
        scenario_name: 'airt.jailbreak',
        techniques: ['default_technique', 'crescendo'],
        scenario_params: { max_turns: 9 },
      })
      expect(mockCreateSuite).toHaveBeenCalledWith(expect.objectContaining({
        name: 'nightly',
        entries: [expect.objectContaining({ preset_name: 'nightly_airt_jailbreak' })],
      }))
    })

    it('shows name and configuration problems in New preset together before saving anything', async () => {
      const user = userEvent.setup()
      renderRegistry()

      await user.click(await screen.findByRole('button', { name: 'New preset' }))
      const dialog = screen.getByRole('dialog', { name: 'New preset' })
      await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'release-gate')
      await chooseScenario(user, dialog, 'airt.jailbreak')
      await user.click(within(dialog).getByRole('checkbox', { name: 'default_technique' }))
      await user.click(within(dialog).getByRole('button', { name: 'Create' }))

      expect(within(dialog).getByText(/Use lowercase letters, digits and underscores/)).toBeInTheDocument()
      expect(within(dialog).getByText('Select at least one technique.')).toBeInTheDocument()
      expect(mockCreatePreset).not.toHaveBeenCalled()
      expect(mockCreateSuite).not.toHaveBeenCalled()
    })

    describe('objective scorer', () => {
      function scorerPicker(dialog: HTMLElement): HTMLElement {
        return within(dialog).getByRole('combobox', { name: 'Objective scorer' })
      }

      it('offers the objective scorer only for a scenario that takes one, starting from its default', async () => {
        const user = userEvent.setup()
        renderRegistry()

        const dialog = await openAddScenario(user)
        await chooseScenario(user, dialog, 'garak.system_prompt_extraction')
        expect(within(dialog).queryByRole('combobox', { name: 'Objective scorer' })).not.toBeInTheDocument()

        await chooseScenario(user, dialog, 'airt.jailbreak')
        expect(scorerPicker(dialog)).toHaveDisplayValue('Use scenario default')
      })

      it.each([
        ['Add scenario to release_gate', 'Add a scenario to release_gate', 'Add', 'release_gate_airt_jailbreak'],
        ['New preset', 'New preset', 'Create', 'nightly_airt_jailbreak'],
      ])('saves the scorer picked in %s by name in launch defaults', async (opener, title, submit, savedName) => {
        const user = userEvent.setup()
        renderRegistry()

        await user.click(await screen.findByRole('button', { name: opener }))
        const dialog = screen.getByRole('dialog', { name: title })
        if (submit === 'Create') await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
        await chooseScenario(user, dialog, 'airt.jailbreak')
        await user.selectOptions(scorerPicker(dialog), 'registered:inverted_refusal')
        await user.click(within(dialog).getByRole('button', { name: submit }))

        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
        expect(mockCreatePreset).toHaveBeenCalledWith({
          name: savedName,
          scenario_name: 'airt.jailbreak',
          launch_defaults: { objective_scorer: 'inverted_refusal' },
        })
      })

      it('stores no scorer when the operator returns to the scenario default', async () => {
        const user = userEvent.setup()
        renderRegistry()

        const dialog = await openAddScenario(user)
        await chooseScenario(user, dialog, 'airt.jailbreak')
        await user.selectOptions(scorerPicker(dialog), 'registered:refusal')
        await user.selectOptions(scorerPicker(dialog), '')
        await user.click(within(dialog).getByRole('button', { name: 'Add' }))

        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
        expect(savedPreset()).not.toHaveProperty('launch_defaults')
      })

      it('does not send a scorer picked for another scenario to one that takes none', async () => {
        const user = userEvent.setup()
        renderRegistry()

        const dialog = await openAddScenario(user)
        await chooseScenario(user, dialog, 'airt.jailbreak')
        await user.selectOptions(scorerPicker(dialog), 'registered:refusal')
        await chooseScenario(user, dialog, 'garak.system_prompt_extraction')
        await user.click(within(dialog).getByRole('button', { name: 'Add' }))

        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
        expect(savedPreset()).toEqual({
          name: 'release_gate_garak_system_prompt_extraction',
          scenario_name: 'garak.system_prompt_extraction',
        })
      })

      it('shows the server refusing the scorer and adds nothing', async () => {
        const user = userEvent.setup()
        mockCreatePreset.mockRejectedValueOnce(apiError(422, 'Request validation failed', [{
          field: 'body.launch_defaults.objective_scorer',
          message: 'Value error, Scorer names use lowercase letters, digits, and underscores.',
        }]))
        renderRegistry()

        const dialog = await openAddScenario(user)
        await chooseScenario(user, dialog, 'airt.jailbreak')
        await user.selectOptions(scorerPicker(dialog), 'registered:refusal')
        await user.click(within(dialog).getByRole('button', { name: 'Add' }))

        expect(await within(dialog).findByText(
          'Request validation failed: launch_defaults.objective_scorer: '
          + 'Scorer names use lowercase letters, digits, and underscores.',
        )).toBeInTheDocument()
        expect(mockUpdateSuite).not.toHaveBeenCalled()
        // Nothing was saved, so the scorer can still be changed and Add tried again.
        expect(scorerPicker(dialog)).toBeEnabled()
        expect(within(dialog).getByRole('button', { name: 'Add' })).toBeEnabled()
      })

      it('saves nothing when the dialog is cancelled after picking a scorer', async () => {
        const user = userEvent.setup()
        renderRegistry()

        await user.click(await screen.findByRole('button', { name: 'New preset' }))
        const dialog = screen.getByRole('dialog', { name: 'New preset' })
        await user.type(within(dialog).getByRole('textbox', { name: /Name/ }), 'nightly')
        await chooseScenario(user, dialog, 'airt.jailbreak')
        await user.selectOptions(scorerPicker(dialog), 'registered:refusal')
        await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))

        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
        expect(mockCreatePreset).not.toHaveBeenCalled()
        expect(mockCreateSuite).not.toHaveBeenCalled()
      })
    })
  })
})

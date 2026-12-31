import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, tokens, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter } from 'react-router'

import { scenarioSuitesApi } from '@/services/api'
import { RegisteredTargetsContext } from '@/hooks/useReadinessCheck'
import { useRuntime } from '@/hooks/useRuntime'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { readUserPreferences } from '@/utils/userPreferences'
import { capabilities } from '@/test-utils/promptGenerationFixtures'
import { makeTarget } from '@/test-utils/targetFixtures'
import type {
  LaunchValueSource,
  ScenarioReadiness,
  ScenarioSuiteReadinessRequest,
  ScenarioSuiteResponse,
  ScorerInstance,
  TargetInstance,
} from '@/types'

import { makePresetResponse } from '@/test-utils/scenarioSuiteFixtures'

import LaunchSuiteDialog from './LaunchSuiteDialog'
import { type SuiteMember, suiteMembers } from './suiteMembers'

jest.mock('@/services/api', () => ({
  scenarioSuitesApi: {
    launch: jest.fn(),
    getReadiness: jest.fn(),
  },
}))
jest.mock('@/hooks/useRuntime', () => ({ useRuntime: jest.fn() }))

const mockLaunch = scenarioSuitesApi.launch as jest.Mock
const mockGetReadiness = scenarioSuitesApi.getReadiness as jest.Mock
const mockUseRuntime = jest.mocked(useRuntime)
const mockNavigate = jest.fn()

jest.mock('react-router', () => ({
  ...jest.requireActual('react-router'),
  useNavigate: () => mockNavigate,
}))

const FIRST_ENTRY_ID = '11111111-1111-4111-8111-111111111111'
const SECOND_ENTRY_ID = '22222222-2222-4222-8222-222222222222'
const OPERATION_ID = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
const OBJECTIVE_TARGET = makeTarget({ target_registry_name: 'objective-target' })
const ADVERSARIAL_TARGET: TargetInstance = makeTarget({
  target_registry_name: 'adversarial-target',
  capabilities: {
    supports_multi_turn: true,
    supports_json_schema: false,
    supports_json_output: false,
    supports_system_prompt: true,
    supported_input_modalities: ['text'],
    supported_output_modalities: ['text'],
  },
})

function makeScorer(name: string, hash: string): ScorerInstance {
  return {
    scorer_registry_name: name,
    identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash, scorer_type: 'true_false' },
  }
}

const REFUSAL_SCORER = makeScorer('inverted_refusal', 'refusal-hash')
const OVERRIDE_SCORER = makeScorer('override_scorer', 'override-hash')

function makeSuite({
  origin = 'stored',
  version = 'suite-v1',
  presetOrigin = 'stored',
  presetVersion = 'preset-v1',
}: {
  origin?: 'stored' | 'registered'
  version?: string | null
  presetOrigin?: 'stored' | 'registered'
  presetVersion?: string | null
} = {}): ScenarioSuiteResponse {
  return {
    suite: {
      name: 'nightly_suite',
      schema_version: 1,
      entries: [
        { entry_id: FIRST_ENTRY_ID, preset_name: 'first_preset' },
        { entry_id: SECOND_ENTRY_ID, preset_name: 'second_preset' },
      ],
    },
    origin,
    version,
    entry_statuses: [
      {
        entry_id: FIRST_ENTRY_ID,
        preset_name: 'first_preset',
        origin: presetOrigin,
        preset_version: presetVersion,
        issues: [],
      },
      {
        entry_id: SECOND_ENTRY_ID,
        preset_name: 'second_preset',
        origin: presetOrigin,
        preset_version: presetVersion,
        issues: [],
      },
    ],
  }
}

interface RenderOptions {
  targets?: TargetInstance[]
  suite?: ScenarioSuiteResponse
  members?: SuiteMember[]
  defaultObjectiveTarget?: TargetInstance | null
  defaultAdversarialTarget?: TargetInstance | null
  labels?: Record<string, string>
  operationId?: string | null
  defaultsReady?: boolean
  scorers?: ScorerInstance[]
}

const onDismiss = jest.fn()
const onSuiteChanged = jest.fn()

function membersOf(suite: ScenarioSuiteResponse): SuiteMember[] {
  return suiteMembers(suite, new Map(), new Map())
}

function renderDialog({
  suite = makeSuite(),
  members = membersOf(suite),
  defaultObjectiveTarget = OBJECTIVE_TARGET,
  defaultAdversarialTarget = null,
  labels = {},
  operationId = null,
  defaultsReady = true,
  targets = [OBJECTIVE_TARGET, ADVERSARIAL_TARGET],
  scorers,
}: RenderOptions = {}) {
  return render(
    <FluentProvider theme={webLightTheme}><UserPreferencesProvider accountKey="local">
      <MemoryRouter>
        <LaunchSuiteDialog
          suite={suite}
          members={members}
          targets={targets}
          defaultObjectiveTarget={defaultObjectiveTarget}
          defaultAdversarialTarget={defaultAdversarialTarget}
          labels={labels}
          operationId={operationId}
          defaultsReady={defaultsReady}
          scorers={scorers}
          onDismiss={onDismiss}
          onSuiteChanged={onSuiteChanged}
        />
      </MemoryRouter>
    </UserPreferencesProvider></FluentProvider>,
  )
}

beforeEach(() => {
  jest.clearAllMocks()
  window.localStorage.clear()
  mockUseRuntime.mockReturnValue({ ready: true, state: 'ready', generation: 'first' })
  mockLaunch.mockResolvedValue({ suite_execution_id: 'execution-1' })
  mockGetReadiness.mockResolvedValue({ bindings: [], issues: [] })
})

describe('LaunchSuiteDialog', () => {
  it('keeps the original suite controls without inline component creation or readiness fields', async () => {
    renderDialog()
    expect(screen.getAllByRole('combobox')).toHaveLength(4)
    expect(screen.getByRole('combobox', { name: 'Target' })).toHaveValue('objective-target')
    expect(screen.getByRole('combobox', { name: 'Adversarial Target' })).toHaveValue('')
    expect(screen.getByRole('combobox', { name: 'Objective scorer override' })).toHaveValue('')
    expect(screen.getByRole('combobox', { name: "When a run's attacks have errors" })).toHaveValue('default')
    expect(screen.getByRole('option', { name: 'Use server default' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: "Use each scenario's scorer" })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Create/i })).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Preset configuration issues')).not.toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    await waitFor(() => expect(screen.getByTestId('confirm-launch-suite')).toBeEnabled())
  })

  function dialog(options: RenderOptions) {
    const targets = options.targets ?? [OBJECTIVE_TARGET, ADVERSARIAL_TARGET]
    return <FluentProvider theme={webLightTheme}><UserPreferencesProvider accountKey="local"><MemoryRouter>
      <RegisteredTargetsContext.Provider value={targets}>
        <LaunchSuiteDialog suite={makeSuite()} members={membersOf(makeSuite())} targets={targets}
          defaultObjectiveTarget={options.defaultObjectiveTarget ?? null}
          defaultAdversarialTarget={options.defaultAdversarialTarget ?? null}
          labels={{}} operationId={null} defaultsReady={options.defaultsReady ?? true}
          onDismiss={onDismiss} onSuiteChanged={onSuiteChanged} />
      </RegisteredTargetsContext.Provider>
    </MemoryRouter></UserPreferencesProvider></FluentProvider>
  }

  it('hydrates untouched defaults when the registry arrives after opening', async () => {
    const user = userEvent.setup()
    const rendered = render(dialog({ targets: [], defaultsReady: false }))
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()
    rendered.rerender(dialog({
      defaultObjectiveTarget: OBJECTIVE_TARGET, defaultAdversarialTarget: ADVERSARIAL_TARGET,
    }))
    expect(screen.getByRole('combobox', { name: 'Target' })).toHaveValue('objective-target')
    expect(await screen.findByRole('combobox', { name: 'Adversarial Target' })).toHaveValue('adversarial-target')
    await user.click(screen.getByRole('button', { name: 'Launch' }))
    expect(mockLaunch).toHaveBeenCalledWith('nightly_suite', expect.objectContaining({
      target_name: 'objective-target', adversarial_target_name: 'adversarial-target',
    }))
  })

  it('dismisses the dialog when reinitialization replaces targets under the same names', async () => {
    const user = userEvent.setup()
    const rendered = render(dialog({
      defaultObjectiveTarget: OBJECTIVE_TARGET, defaultAdversarialTarget: ADVERSARIAL_TARGET,
    }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Target' }), 'adversarial-target')
    mockUseRuntime.mockReturnValue({ ready: false, state: 'initializing', generation: 'first' })
    rendered.rerender(dialog({ defaultsReady: false }))
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()

    const replacement = makeTarget({
      target_registry_name: 'adversarial-target',
      identifier: { ...ADVERSARIAL_TARGET.identifier, hash: 'replacement-identity' },
    })
    mockUseRuntime.mockReturnValue({ ready: true, state: 'ready', generation: 'second' })
    rendered.rerender(dialog({ targets: [OBJECTIVE_TARGET, replacement] }))

    expect(onDismiss).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockLaunch).not.toHaveBeenCalled()
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it('blocks submission while the runtime is unavailable even before defaults refresh', async () => {
    const user = userEvent.setup()
    mockUseRuntime.mockReturnValue({ ready: false, state: 'initializing', generation: 'first' })
    renderDialog()
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Launch' }))
    expect(mockLaunch).not.toHaveBeenCalled()
  })

  it('preserves changed targets and an explicit server-default choice on late hydration', async () => {
    const user = userEvent.setup()
    const rendered = render(dialog({ defaultAdversarialTarget: ADVERSARIAL_TARGET }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Target' }), 'adversarial-target')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Adversarial Target' }), '')
    rendered.rerender(dialog({
      defaultObjectiveTarget: OBJECTIVE_TARGET, defaultAdversarialTarget: ADVERSARIAL_TARGET,
    }))
    expect(screen.getByRole('combobox', { name: 'Target' })).toHaveValue('adversarial-target')
    expect(screen.getByRole('combobox', { name: 'Adversarial Target' })).toHaveValue('')
    await user.click(screen.getByRole('button', { name: 'Launch' }))
    expect(mockLaunch).toHaveBeenCalledWith('nightly_suite', expect.objectContaining({ target_name: 'adversarial-target' }))
    expect(mockLaunch.mock.calls[0][1]).not.toHaveProperty('adversarial_target_name')
  })

  it('keeps the adversarial target it showed when detection finds that it cannot be used', async () => {
    const user = userEvent.setup()
    const rendered = render(dialog({
      defaultObjectiveTarget: OBJECTIVE_TARGET, defaultAdversarialTarget: ADVERSARIAL_TARGET,
    }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled())
    mockGetReadiness.mockImplementation(async (_suite: string, request: ScenarioSuiteReadinessRequest) => ({
      bindings: [], issues: request.adversarial_target_name === undefined ? [] : [{
        role: 'adversarial_target', component: 'adversarial-target',
        reason: 'Default adversarial target must support multi_turn.', remediation: 'Select an available compatible target.',
      }],
    }))

    const singleTurn = { ...ADVERSARIAL_TARGET, capabilities: capabilities({ supports_multi_turn: false }) }
    // The app's saved default resolves to nothing once it isn't multi-turn.
    rendered.rerender(dialog({ targets: [OBJECTIVE_TARGET, singleTurn], defaultObjectiveTarget: OBJECTIVE_TARGET }))

    const picker = screen.getByRole('combobox', { name: 'Adversarial Target' })
    expect(picker).toHaveDisplayValue('Unavailable: adversarial-target')
    expect(await screen.findByLabelText('Preset configuration issues'))
      .toHaveTextContent('Default adversarial target must support multi_turn.')
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()

    await user.selectOptions(picker, 'Use server default')
    await waitFor(() => expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled())
    await user.click(screen.getByRole('button', { name: 'Launch' }))
    expect(mockLaunch.mock.calls[0][1]).not.toHaveProperty('adversarial_target_name')
  })

  it('does not replace an explicitly cleared objective or submit a removed target', async () => {
    const user = userEvent.setup()
    const rendered = render(dialog({ defaultObjectiveTarget: OBJECTIVE_TARGET }))
    await user.selectOptions(screen.getByRole('combobox', { name: 'Target' }), '')
    rendered.rerender(dialog({ defaultObjectiveTarget: ADVERSARIAL_TARGET }))
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Target' }), 'objective-target')
    rendered.rerender(dialog({ targets: [ADVERSARIAL_TARGET], defaultObjectiveTarget: ADVERSARIAL_TARGET }))
    await waitFor(() => expect(screen.queryAllByText(/Scorer: Resolving/)).toHaveLength(0))
    expect(screen.getByRole('combobox', { name: 'Target' })).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()
    expect(mockLaunch).not.toHaveBeenCalled()
  })

  it('shows every entry in declared order', async () => {
    renderDialog()
    await waitFor(() => expect(screen.queryAllByText(/Scorer: Resolving/)).toHaveLength(0))

    const entries = within(screen.getByTestId('launch-suite-entries')).getAllByRole('listitem')
    expect(entries).toHaveLength(2)
    expect(entries[0]).toHaveTextContent('first_preset')
    expect(entries[1]).toHaveTextContent('second_preset')
  })

  function suiteWithPresetScorer(): ScenarioSuiteResponse {
    const suite = makeSuite()
    suite.entry_statuses[0].launch_defaults = { objective_scorer: 'inverted_refusal' }
    suite.entry_statuses[1].launch_defaults = { objective_scorer: 'deleted_scorer' }
    return suite
  }

  function scorerBinding(entryId: string, source: LaunchValueSource): ScenarioReadiness['bindings'][number] {
    return {
      role: 'objective_scorer',
      component: entryId,
      identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: `${entryId}-hash` },
      entry_id: entryId,
      source,
    }
  }

  function scorerLabel(entryId: string): HTMLElement {
    return screen.getByTestId(`launch-suite-entry-scorer-${entryId}`)
  }

  it('shows each entry scorer and source from the library readiness preview', async () => {
    mockGetReadiness.mockResolvedValue({
      bindings: [scorerBinding(FIRST_ENTRY_ID, 'preset')],
      issues: [{
        role: 'objective_scorer',
        component: 'Entry 2 (second_preset): scenario',
        reason: "Objective scorer 'deleted_scorer' is not registered in this deployment.",
        remediation: '',
        entry_id: SECOND_ENTRY_ID,
        source: 'preset',
      }],
    })
    renderDialog({ suite: suiteWithPresetScorer(), scorers: [REFUSAL_SCORER] })

    await waitFor(() => expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent('Scorer: inverted_refusal (from scenario)'))
    expect(scorerLabel(SECOND_ENTRY_ID)).toHaveTextContent(/^Scorer: deleted_scorer \(from scenario; unavailable\)$/)
    expect(mockGetReadiness).toHaveBeenCalledWith('nightly_suite', expect.objectContaining({
      expected_version: 'suite-v1',
      target_name: 'objective-target',
      entries: [
        expect.objectContaining({ entry_id: FIRST_ENTRY_ID }),
        expect.objectContaining({ entry_id: SECOND_ENTRY_ID }),
      ],
    }), expect.any(AbortSignal))
    expect(mockGetReadiness.mock.calls[0][1]).not.toHaveProperty('objective_scorer')
  })

  it('shows the scenario default when the library binds no configured scorer', async () => {
    mockGetReadiness.mockResolvedValue({
      bindings: [
        scorerBinding(FIRST_ENTRY_ID, 'scenario_default'),
        { ...scorerBinding(SECOND_ENTRY_ID, 'scenario_default'), role: 'objective_scorer_candidate:0', source: null },
      ],
      issues: [],
    })
    renderDialog({ suite: suiteWithPresetScorer() })
    await waitFor(() => expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent('Scorer: Scenario default scorer'))
    expect(scorerLabel(SECOND_ENTRY_ID)).toHaveTextContent('Scorer: Scenario default scorer')
  })

  it('shows an entry readiness could not configure as unresolved, not the scenario default', async () => {
    mockGetReadiness.mockResolvedValue({
      bindings: [scorerBinding(FIRST_ENTRY_ID, 'preset')],
      issues: [{
        role: 'configuration',
        component: 'Entry 2 (second_preset): garak.exploitation',
        reason: 'garak.exploitation does not accept dataset overrides.',
        remediation: 'Remove datasets from the preset.',
        entry_id: SECOND_ENTRY_ID,
      }],
    })
    renderDialog({ suite: suiteWithPresetScorer() })
    await waitFor(() => expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent('Scorer: inverted_refusal (from scenario)'))
    expect(scorerLabel(SECOND_ENTRY_ID)).toHaveTextContent(/^Scorer: Unresolved$/)
    expect(screen.getByLabelText('Preset configuration issues'))
      .toHaveTextContent('garak.exploitation does not accept dataset overrides.')
    expect(scorerLabel(SECOND_ENTRY_ID)).not.toHaveTextContent('Scenario default scorer')
  })

  it('warns about and refuses to launch an entry the library reports a blocking issue for', async () => {
    const reason = "Objective scorer 'deleted_scorer' is not registered in this deployment."
    mockGetReadiness.mockResolvedValue({
      bindings: [scorerBinding(FIRST_ENTRY_ID, 'preset')],
      issues: [{
        role: 'objective_scorer',
        component: 'Entry 2 (second_preset): scenario',
        reason,
        remediation: 'Update the objective scorer in scenario preset \'second_preset\'.',
        entry_id: SECOND_ENTRY_ID,
        source: 'preset',
      }],
    })
    renderDialog({ suite: suiteWithPresetScorer(), scorers: [REFUSAL_SCORER] })

    const issues = await screen.findByLabelText('Preset configuration issues')
    expect(issues).toHaveTextContent(`Entry 2 (second_preset): scenario: ${reason}`)
    expect(issues).toHaveTextContent("Update the objective scorer in scenario preset 'second_preset'.")
    expect(scorerLabel(SECOND_ENTRY_ID)).toHaveStyle({ color: tokens.colorStatusDangerForeground1 })
    expect(scorerLabel(FIRST_ENTRY_ID)).not.toHaveStyle({ color: tokens.colorStatusDangerForeground1 })
    expect(screen.getByTestId('confirm-launch-suite')).toBeDisabled()
  })

  // The suite service prefixes each entry's issue with its position and preset.
  const targetIssue = (entryId: string) => ({
    role: 'objective_target',
    component: entryId === FIRST_ENTRY_ID ? 'Entry 1 (first_preset): Execute' : 'Entry 2 (second_preset): Execute',
    reason: 'objective_target is required; no target selected.',
    remediation: 'Create and select the target to scan.',
    entry_id: entryId,
  })

  it('lists a launch-level issue once and colours only scorer issues on entries', async () => {
    mockGetReadiness.mockResolvedValue({
      bindings: [scorerBinding(FIRST_ENTRY_ID, 'preset'), scorerBinding(SECOND_ENTRY_ID, 'preset')],
      issues: [targetIssue(FIRST_ENTRY_ID), targetIssue(SECOND_ENTRY_ID)],
    })
    renderDialog({ suite: suiteWithPresetScorer(), defaultObjectiveTarget: null, targets: [] })

    const issues = await screen.findByLabelText('Preset configuration issues')
    expect(within(issues).getAllByRole('listitem')).toHaveLength(1)
    expect(issues).toHaveTextContent('Execute: objective_target is required; no target selected.')
    expect(issues).toHaveTextContent('Create and select the target to scan.')
    expect(issues).not.toHaveTextContent('Entry 1')
    expect(scorerLabel(FIRST_ENTRY_ID)).not.toHaveStyle({ color: tokens.colorStatusDangerForeground1 })
    expect(scorerLabel(SECOND_ENTRY_ID)).not.toHaveStyle({ color: tokens.colorStatusDangerForeground1 })
  })

  it('does not warn about the missing target while the operator can still select one', async () => {
    mockGetReadiness.mockResolvedValue({
      bindings: [scorerBinding(FIRST_ENTRY_ID, 'preset'), scorerBinding(SECOND_ENTRY_ID, 'preset')],
      issues: [targetIssue(FIRST_ENTRY_ID), targetIssue(SECOND_ENTRY_ID)],
    })
    renderDialog({ suite: suiteWithPresetScorer(), defaultObjectiveTarget: null })

    await waitFor(() => expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent('(from scenario)'))
    expect(screen.queryByLabelText('Preset configuration issues')).not.toBeInTheDocument()
  })

  it('lists a target issue for a selected target and refuses to launch', async () => {
    const reason = 'No compatible techniques support this target; no usable selected techniques remain.'
    mockGetReadiness.mockResolvedValue({
      bindings: [scorerBinding(FIRST_ENTRY_ID, 'preset'), scorerBinding(SECOND_ENTRY_ID, 'preset')],
      issues: [{
        role: 'objective_target',
        component: 'Entry 1 (first_preset): Execute',
        reason,
        remediation: 'Select a compatible objective target or techniques.',
        entry_id: FIRST_ENTRY_ID,
      }],
    })
    renderDialog({ suite: suiteWithPresetScorer() })

    const issues = await screen.findByLabelText('Preset configuration issues')
    expect(screen.getByRole('combobox', { name: 'Target' })).toHaveValue('objective-target')
    expect(issues).toHaveTextContent(`Entry 1 (first_preset): Execute: ${reason}`)
    expect(issues).toHaveTextContent('Select a compatible objective target or techniques.')
    expect(screen.getByTestId('confirm-launch-suite')).toBeDisabled()
  })

  it('refuses to launch until readiness succeeds, and reports a failed check once', async () => {
    let rejectReadiness: (reason: unknown) => void = () => undefined
    mockGetReadiness.mockReturnValue(new Promise((_, reject) => { rejectReadiness = reject }))
    renderDialog({ suite: suiteWithPresetScorer(), scorers: [REFUSAL_SCORER] })
    const confirm = screen.getByTestId('confirm-launch-suite')
    expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent('Scorer: Resolving...')
    expect(confirm).toBeDisabled()

    rejectReadiness(new Error('readiness unavailable'))
    expect(await screen.findByLabelText('Preset readiness error'))
      .toHaveTextContent('Could not check whether this preset can launch: readiness unavailable')
    expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent(/^Scorer: Could not resolve$/)
    expect(confirm).toBeDisabled()
  })

  const READINESS_SERVER_ERROR = { isAxiosError: true, response: { status: 503, data: { detail: 'Try again later.' } } }

  it.each([
    ['a server error', READINESS_SERVER_ERROR],
    ['a network failure', { isAxiosError: true, message: 'Network Error' }],
  ])('offers to retry a readiness check that failed with %s', async (_, failure) => {
    mockGetReadiness.mockRejectedValue(failure)
    renderDialog()

    const bar = await screen.findByLabelText('Preset readiness error')
    expect(within(bar).getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })

  it.each([400, 404])('lists a readiness request the server rejected with %i as an issue, without Retry', async (status) => {
    mockGetReadiness.mockRejectedValue({ isAxiosError: true, response: { status, data: { detail: 'Rejected.' } } })
    renderDialog()

    // Another try fails the same way, so the rejection reads as why the preset can't launch, as on the preset pages.
    const issues = await screen.findByLabelText('Preset configuration issues')
    expect(issues).toHaveTextContent('Rejected.')
    expect(screen.queryByLabelText('Preset readiness error')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument()
  })

  it('enables Launch when a retried readiness check succeeds, keeping the selection', async () => {
    const user = userEvent.setup()
    mockGetReadiness.mockRejectedValueOnce(READINESS_SERVER_ERROR)
    renderDialog({ defaultAdversarialTarget: ADVERSARIAL_TARGET })
    const confirm = screen.getByTestId('confirm-launch-suite')

    await user.click(within(await screen.findByLabelText('Preset readiness error')).getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(confirm).toBeEnabled())
    expect(screen.queryByLabelText('Preset readiness error')).not.toBeInTheDocument()
    expect(mockGetReadiness).toHaveBeenCalledTimes(2)
    expect(mockGetReadiness).toHaveBeenLastCalledWith('nightly_suite', expect.objectContaining({
      target_name: 'objective-target', adversarial_target_name: 'adversarial-target',
    }), expect.any(AbortSignal))
  })

  function readinessBySource(
    sources: (request: ScenarioSuiteReadinessRequest) => Record<string, LaunchValueSource>,
  ) {
    mockGetReadiness.mockImplementation(async (_name: string, request: ScenarioSuiteReadinessRequest) => ({
      bindings: Object.entries(sources(request)).map(([entryId, source]) => scorerBinding(entryId, source)),
      issues: [],
    }))
  }

  it('sends a launch scorer override that replaces every entry scorer', async () => {
    const user = userEvent.setup()
    readinessBySource((request) => request.objective_scorer
      ? { [FIRST_ENTRY_ID]: 'launch', [SECOND_ENTRY_ID]: 'launch' }
      : { [FIRST_ENTRY_ID]: 'preset', [SECOND_ENTRY_ID]: 'preset' })
    renderDialog({ suite: suiteWithPresetScorer(), scorers: [REFUSAL_SCORER, OVERRIDE_SCORER] })
    await waitFor(() => expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent('(from scenario)'))

    await user.selectOptions(
      screen.getByRole('combobox', { name: 'Objective scorer override' }),
      'registered:override_scorer',
    )
    for (const entryId of [FIRST_ENTRY_ID, SECOND_ENTRY_ID]) {
      await waitFor(() => expect(scorerLabel(entryId)).toHaveTextContent('Scorer: override_scorer (launch override)'))
    }
    expect(mockGetReadiness).toHaveBeenLastCalledWith('nightly_suite', expect.objectContaining({
      objective_scorer: { registry_name: 'override_scorer', identifier_hash: 'override-hash' },
    }), expect.any(AbortSignal))
    await user.click(screen.getByTestId('confirm-launch-suite'))

    await waitFor(() => expect(mockLaunch).toHaveBeenCalledWith('nightly_suite', expect.objectContaining({
      objective_scorer: { registry_name: 'override_scorer', identifier_hash: 'override-hash' },
    })))
  })

  it('marks the launch scorer override as not applicable to a scenario with a built-in scorer', async () => {
    const user = userEvent.setup()
    readinessBySource((request) => request.objective_scorer
      ? { [FIRST_ENTRY_ID]: 'launch', [SECOND_ENTRY_ID]: 'unsupported' }
      : { [FIRST_ENTRY_ID]: 'scenario_default', [SECOND_ENTRY_ID]: 'scenario_default' })
    renderDialog({ suite: makeSuite(), scorers: [OVERRIDE_SCORER] })
    await waitFor(() => expect(scorerLabel(SECOND_ENTRY_ID)).toHaveTextContent('Scorer: Scenario default scorer'))

    await user.selectOptions(
      screen.getByRole('combobox', { name: 'Objective scorer override' }),
      'registered:override_scorer',
    )

    await waitFor(() => expect(scorerLabel(FIRST_ENTRY_ID)).toHaveTextContent('Scorer: override_scorer (launch override)'))
    expect(scorerLabel(SECOND_ENTRY_ID))
      .toHaveTextContent('Scorer: Scenario default scorer (selected scorer not applicable)')
  })
  it('launches the reviewed suite and navigates to grouped progress', async () => {
    const user = userEvent.setup()
    renderDialog({ labels: { team: 'purple' }, operationId: OPERATION_ID })
    expect(readUserPreferences('local').lastUsedTargets).toBeUndefined()

    await user.click(screen.getByTestId('confirm-launch-suite'))

    await waitFor(() => expect(mockLaunch).toHaveBeenCalledWith('nightly_suite', {
      expected_version: 'suite-v1',
      entries: [
        {
          entry_id: FIRST_ENTRY_ID,
          preset_name: 'first_preset',
          origin: 'stored',
          preset_version: 'preset-v1',
        },
        {
          entry_id: SECOND_ENTRY_ID,
          preset_name: 'second_preset',
          origin: 'stored',
          preset_version: 'preset-v1',
        },
      ],
      target_name: 'objective-target',
      max_concurrency: 10,
      operation_id: OPERATION_ID,
      labels: { team: 'purple' },
    }))
    expect(mockNavigate).toHaveBeenCalledWith(
      '/scanner/history/suites/executions/execution-1',
    )
    expect(readUserPreferences('local').lastUsedTargets?.objective?.registryName).toBe('objective-target')
  })

  it('launches the scenario versions the card showed, so a later change is rejected rather than run', async () => {
    const user = userEvent.setup()
    const suite = makeSuite({ presetVersion: 'preset-v2' })
    const shown = new Map([
      ['first_preset', makePresetResponse(
        { name: 'first_preset', scenario_name: 'airt.jailbreak' },
        { version: 'preset-v1' },
      )],
    ])
    const shownEntries = [
      { entry_id: FIRST_ENTRY_ID, preset_name: 'first_preset', origin: 'stored', preset_version: 'preset-v1' },
      { entry_id: SECOND_ENTRY_ID, preset_name: 'second_preset', origin: 'stored', preset_version: 'preset-v2' },
    ]
    renderDialog({ suite, members: suiteMembers(suite, shown, new Map()) })

    await user.click(screen.getByTestId('confirm-launch-suite'))

    await waitFor(() => expect(mockLaunch).toHaveBeenCalledWith('nightly_suite', expect.objectContaining({
      entries: shownEntries,
    })))
    // Readiness checks the same versions, so it never approves content the launch would not run.
    expect(mockGetReadiness).toHaveBeenCalledWith('nightly_suite', expect.objectContaining({
      entries: shownEntries,
    }), expect.any(AbortSignal))
  })

  it('launches code-defined suites and presets with null versions', async () => {
    const user = userEvent.setup()
    renderDialog({
      suite: makeSuite({
        origin: 'registered',
        version: null,
        presetOrigin: 'registered',
        presetVersion: null,
      }),
    })

    await user.click(screen.getByTestId('confirm-launch-suite'))

    await waitFor(() => expect(mockLaunch).toHaveBeenCalledWith(
      'nightly_suite',
      expect.objectContaining({
        expected_version: null,
        entries: expect.arrayContaining([
          expect.objectContaining({ origin: 'registered', preset_version: null }),
        ]),
      }),
    ))
    expect(screen.getAllByText('Defined in code')).toHaveLength(2)
  })

  it('sends selected targets, concurrency, and error policy', async () => {
    const user = userEvent.setup()
    renderDialog()

    await user.selectOptions(screen.getByRole('combobox', { name: 'Target' }), 'adversarial-target')
    await user.selectOptions(
      screen.getByRole('combobox', { name: 'Adversarial Target' }),
      'adversarial-target',
    )
    const concurrency = screen.getByTestId('suite-max-concurrency-input')
    await user.clear(concurrency)
    await user.type(concurrency, '4')
    await user.selectOptions(
      screen.getByRole('combobox', { name: "When a run's attacks have errors" }), 'Keep running, but skip broken techniques',
    )
    await waitFor(() => expect(screen.getByTestId('confirm-launch-suite')).toBeEnabled())
    await user.click(screen.getByTestId('confirm-launch-suite'))

    await waitFor(() => expect(mockLaunch).toHaveBeenCalledWith(
      'nightly_suite',
      expect.objectContaining({
        target_name: 'adversarial-target',
        adversarial_target_name: 'adversarial-target',
        max_concurrency: 4,
        scenario_error_policy: { max_error_percent: 100, max_starting_errors: null },
      }),
    ))
  })

  it('blocks launch until the global context and objective target are ready', async () => {
    const first = renderDialog({ defaultsReady: false })
    expect(screen.getByTestId('confirm-launch-suite')).toBeDisabled()
    first.unmount()

    renderDialog({ defaultObjectiveTarget: null })
    await waitFor(() => expect(screen.queryAllByText(/Scorer: Resolving/)).toHaveLength(0))
    expect(screen.getByTestId('confirm-launch-suite')).toBeDisabled()
  })

  const SUITE_CHANGED = { isAxiosError: true, response: { status: 409, data: { detail: 'Suite changed.' } } }

  it('refreshes the library when readiness finds the reviewed suite or preset changed', async () => {
    mockGetReadiness.mockRejectedValue(SUITE_CHANGED)
    renderDialog()

    await waitFor(() => expect(onSuiteChanged).toHaveBeenCalledTimes(1))
    expect(screen.queryByLabelText('Preset readiness error')).not.toBeInTheDocument()
    expect(mockLaunch).not.toHaveBeenCalled()
  })

  it('refreshes the library when the suite changes between readiness and launch', async () => {
    const user = userEvent.setup()
    mockLaunch.mockRejectedValue(SUITE_CHANGED)
    renderDialog()

    await waitFor(() => expect(screen.getByTestId('confirm-launch-suite')).toBeEnabled())
    await user.click(screen.getByTestId('confirm-launch-suite'))

    await waitFor(() => expect(onSuiteChanged).toHaveBeenCalled())
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it('reports a launch failure and allows retry', async () => {
    const user = userEvent.setup()
    mockLaunch.mockRejectedValueOnce(new Error('Target is unavailable.'))
    renderDialog()

    await user.click(screen.getByTestId('confirm-launch-suite'))

    expect(await screen.findByText('Target is unavailable.')).toBeInTheDocument()
    expect(screen.getByTestId('confirm-launch-suite')).toBeEnabled()

    await user.click(screen.getByTestId('confirm-launch-suite'))
    await waitFor(() => expect(mockNavigate).toHaveBeenCalled())
  })

  it('does not submit twice while launch preflight is in flight', async () => {
    const user = userEvent.setup()
    let release: () => void = () => {}
    mockLaunch.mockReturnValue(new Promise((resolve) => {
      release = () => resolve({ suite_execution_id: 'execution-1' })
    }))
    renderDialog()

    await user.click(screen.getByTestId('confirm-launch-suite'))
    expect(screen.getByTestId('confirm-launch-suite')).toBeDisabled()

    release()
    await waitFor(() => expect(mockNavigate).toHaveBeenCalled())
    expect(mockLaunch).toHaveBeenCalledTimes(1)
  })
})

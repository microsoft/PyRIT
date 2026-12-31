import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'

import { useScenarioRunProgress } from '@/hooks/useScenarioRunProgress'
import {
  attacksApi,
  labelsApi,
  operationsApi,
  runtimeApi,
  scenarioPresetsApi,
  scenariosApi,
  scenarioSuitesApi,
  targetsApi,
  versionApi,
} from '@/services/api'
import { makeTarget } from '@/test-utils/targetFixtures'
import type { RegisteredScenario } from '@/types'
import { exportConversation } from '@/utils/conversationExport'
import { INITIAL_SCENARIO_RUN_PROGRESS_STATE } from '@/utils/scenarioRunProgress'
import { DEFAULT_USER_PREFERENCES, readUserPreferences, writeUserPreferences } from '@/utils/userPreferences'

import App from './App'
import '@/test-utils/preloadLazyScreens'

const mockGetActiveAccount = jest.fn()
const mockMsalInstance = { getActiveAccount: mockGetActiveAccount }

jest.mock('@azure/msal-react', () => ({
  useMsal: () => ({ instance: mockMsalInstance }),
}))

jest.mock('react-joyride', () => ({ Joyride: () => null }))
jest.mock('@/hooks/useTour', () => ({
  useTour: () => ({ startTour: jest.fn(), tourProps: {} }),
}))
jest.mock('@/hooks/useConnectionHealth', () => ({
  ConnectionHealthProvider: ({ children }: { children: React.ReactNode }) => children,
  useConnectionHealth: () => ({ status: 'connected', reconnectCount: 0 }),
}))
jest.mock('@/hooks/useScenarioRunProgress', () => ({
  useScenarioRunProgress: jest.fn(),
}))
jest.mock('@/utils/conversationExport', () => ({
  exportConversation: jest.fn().mockResolvedValue(undefined),
}))

jest.mock('@/services/api', () => ({
  runtimeApi: {
    getReadiness: jest.fn().mockResolvedValue({ ready: true, state: 'ready', generation: '' }),
  },
  authApi: { getAccess: jest.fn().mockResolvedValue({ isAdmin: false }) },
  versionApi: { getVersion: jest.fn() },
  labelsApi: { getLabels: jest.fn() },
  operationsApi: { list: jest.fn(), get: jest.fn(), create: jest.fn() },
  attacksApi: {
    listAttacks: jest.fn(),
    getAttack: jest.fn(),
    getAttackMetadata: jest.fn(),
    getMessages: jest.fn(),
    getConversations: jest.fn(),
    updateAttack: jest.fn(),
    createAttack: jest.fn(),
    submitMessageSend: jest.fn(),
    getMessageSend: jest.fn(),
  },
  targetsApi: { listTargets: jest.fn(), getTarget: jest.fn() },
  scenariosApi: {
    listCatalog: jest.fn(),
    listModules: jest.fn(),
    listCompatibleDatasets: jest.fn().mockResolvedValue({ items: [] }),
    listRuns: jest.fn(),
    getScenario: jest.fn(),
    getRunHierarchy: jest.fn(),
    estimateRun: jest.fn(),
    getReadiness: jest.fn().mockResolvedValue({ bindings: [], issues: [] }),
    startRun: jest.fn(),
    cancelRun: jest.fn(),
  },
  scenarioPresetsApi: { list: jest.fn() },
  scenarioSuitesApi: { list: jest.fn() },
  agentApi: { getStatus: jest.fn(() => new Promise(() => {})) },
}))

const SCENARIO: RegisteredScenario = {
  scenario_name: 'test.scenario',
  scenario_type: 'TestScenario',
  scenario_version: 1,
  description: 'A test scenario.',
  description_markdown: 'A test scenario.',
  default_technique: 'default',
  default_techniques: ['test_technique'],
  aggregate_techniques: ['default'],
  aggregate_technique_expansions: { default: ['test_technique'] },
  all_techniques: ['test_technique'],
  technique_summaries: [{ name: 'test_technique', description: 'Test technique.', tags: [] }],
  default_datasets: [],
  exact_selection: { unsupported_reason: 'This scenario builds its own prompts.', max_seed_groups: 100 },
  seed_group_generators: [],
  generates_default_seed_groups: false,
  baseline_policy: 'forbidden',
  include_baseline_by_default: false,
  supported_parameters: [],
  supported_parameter_names: [
    'objective_target', 'scenario_techniques', 'seed_groups', 'memory_labels',
    'max_concurrency', 'max_retries', 'include_baseline',
  ],
  uses_default_adversarial_target: false,
  default_run_size: {
    dataset_size: { kind: 'bounded', value: 1 },
    dataset_limit: { state: 'scenario_default' },
    estimated_attack_count: 1,
    components: [],
    datasets: [],
    note: null,
  },
}
const TARGET = makeTarget({ target_registry_name: 'test_target', identifier_hash: 'test_hash' })
const DEFAULT_LABELS = { operator: 'config_user', team: 'config_team' }
const DEFAULT_OPERATION = 'config_op'
const SAVED_LABELS = { operator: 'original_user', operation: 'original_op', team: 'original_team' }
const SAVED_OPERATIONS = {
  items: [
    'config_op', 'config_op_v2', 'config_op_v3', 'new_default', 'original_op', 'test_op', 'remembered_op',
    'signed_in_op', 'early_choice', 'future_op', 'user_op',
  ].map(name => ({ id: `operation-${name}`, name, created_at: '2026-10-07T16:00:00Z' })),
}
const SCENARIO_PATH = '/scanner/launch/test.scenario'
const operationId = (name: string): string => `operation-${name}`

function renderApp(path = SCENARIO_PATH) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  )
}

function currentLabels(): HTMLElement {
  return screen.getByRole('region', { name: 'Default Labels' })
}

async function chooseOperation(user: ReturnType<typeof userEvent.setup>, operation: string): Promise<void> {
  await user.click(within(currentLabels()).getByRole('combobox', { name: 'Operation' }))
  await user.paste(operation)
  await user.keyboard('{ArrowDown}')
  await user.click(await screen.findByRole('option', { name: operation, exact: true }))
  expect(within(currentLabels()).getByRole('combobox', { name: 'Operation' }))
    .toBeInTheDocument()
}

/** Picks the saved record for a proposed name from the dropdown, as a user does from the Not registered recovery. */
async function chooseExisting(user: ReturnType<typeof userEvent.setup>, operation: string): Promise<void> {
  await user.click(within(currentLabels()).getByRole('combobox', { name: 'Operation' }))
  await user.click(await screen.findByRole('option', { name: operation, exact: true }))
}

async function launchScenario(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  await user.selectOptions(await screen.findByRole('combobox', { name: 'Objective Target' }), 'test_target')
  const review = screen.queryByRole('button', { name: 'I have reviewed the refreshed selections' })
  if (review) await user.click(review)
  await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())
  await user.click(screen.getByRole('button', { name: 'Launch scan' }))
  const dialog = await screen.findByRole('dialog')
  // Confirm waits for readiness's answer.
  await waitFor(() => expect(within(dialog).getByRole('button', { name: 'Launch scan' })).toBeEnabled())
  await user.click(within(dialog).getByRole('button', { name: 'Launch scan' }))
  await waitFor(() => expect(scenariosApi.startRun).toHaveBeenCalledTimes(1))
}

describe('Shared new run labels', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    window.localStorage.clear()
    mockGetActiveAccount.mockReturnValue(null)
    jest.mocked(runtimeApi.getReadiness).mockResolvedValue({ ready: true, state: 'ready', generation: '' })
    jest.mocked(versionApi.getVersion).mockReset()
    jest.mocked(versionApi.getVersion).mockResolvedValue({
      version: '1.0.0', default_labels: DEFAULT_LABELS, default_operation: DEFAULT_OPERATION,
    })
    jest.mocked(labelsApi.getLabels).mockResolvedValue({ source: 'attacks', labels: {} })
    jest.mocked(operationsApi.list).mockResolvedValue(SAVED_OPERATIONS)
    jest.mocked(operationsApi.get).mockImplementation(async (id: string) => {
      const saved = SAVED_OPERATIONS.items.find(item => item.id === id)
      if (!saved) throw { isAxiosError: true, response: { status: 404, data: { detail: 'Not found' } } }
      return saved
    })
    jest.mocked(targetsApi.listTargets).mockResolvedValue({
      items: [TARGET], pagination: { limit: 200, has_more: false },
    })
    jest.mocked(targetsApi.getTarget).mockResolvedValue(TARGET)
    jest.mocked(attacksApi.listAttacks).mockResolvedValue({
      items: [], pagination: { limit: 50, has_more: false },
    })
    jest.mocked(attacksApi.getMessages).mockResolvedValue({
      conversation_id: 'old_conversation', messages: [], target_response_status: null,
    })
    jest.mocked(attacksApi.getConversations).mockResolvedValue({
      attack_result_id: 'old_attack', main_conversation_id: 'old_conversation', conversations: [],
    })
    jest.mocked(scenariosApi.getScenario).mockResolvedValue(SCENARIO)
    jest.mocked(scenariosApi.getRunHierarchy).mockResolvedValue({
      scenario_result_id: 'saved_run', scenario_name: 'SavedScenario', scenario_version: 1,
      status: 'COMPLETED', groups: [],
      overall_counts: { completed: 0, planned: 0, succeeded: 0, success_percentage: 0, errors: 0, retries: 0 },
      diagnostics: {
        failed_attacks: [], failed_attacks_count: 0, failed_attacks_truncated: false,
        attack_retries: [], attack_retries_count: 0, attack_retries_truncated: false,
        total_retries: 0, rootless_result_ids: [], rootless_results_count: 0, rootless_results_truncated: false,
      },
      has_more: false, truncated: false,
    })
    jest.mocked(scenariosApi.listCatalog).mockResolvedValue({
      items: [SCENARIO], pagination: { limit: 200, has_more: false },
    })
    jest.mocked(scenariosApi.listModules).mockResolvedValue({ items: [] })
    jest.mocked(scenariosApi.listRuns).mockResolvedValue({
      items: [], pagination: { limit: 5, has_more: false },
    })
    jest.mocked(scenariosApi.estimateRun).mockResolvedValue(SCENARIO.default_run_size)
    jest.mocked(scenarioPresetsApi.list).mockResolvedValue({ source: '', items: [] })
    jest.mocked(scenarioSuitesApi.list).mockResolvedValue({ source: '', items: [] })
    jest.mocked(scenariosApi.startRun).mockResolvedValue({
      scenario_result_id: 'saved_run', scenario_name: SCENARIO.scenario_name,
      scenario_version: 1, status: 'COMPLETED', created_at: '2026-01-01T00:00:00Z',
    })
    jest.mocked(useScenarioRunProgress).mockReturnValue({
      state: {
        ...INITIAL_SCENARIO_RUN_PROGRESS_STATE,
        loadStatus: 'ready',
        run: {
          scenario_result_id: 'saved_run', scenario_name: 'SavedScenario',
          scenario_version: 1, status: 'COMPLETED', created_at: '2026-01-01T00:00:00Z',
          labels: SAVED_LABELS, operation_id: 'saved_operation', operation_name: 'original_op',
        },
        summary: {
          overall: { completed: 0, planned: 0, succeeded: 0, success_percentage: 0, errors: 0, retries: 0 },
          techniques: [], seed_groups: [], atomic_groups: [],
        },
      },
      retry: jest.fn(),
      applyRunSummary: jest.fn(),
    })
  })

  it('edits operator, operation, and custom labels during scenario setup and sends them on launch', async () => {
    const user = userEvent.setup()
    renderApp()
    await user.click(await screen.findByRole('textbox', { name: 'Operator' }))
    const operator = screen.getByRole('textbox', { name: 'Operator' })
    await user.clear(operator)
    await user.paste('test_user')
    await user.keyboard('{Enter}')
    await chooseOperation(user, 'test_op')

    await user.click(screen.getByRole('button', { name: /^1 label .* click to view or add$/ }))
    await user.click(screen.getByRole('textbox', { name: 'Label key' }))
    await user.paste('campaign')
    await user.click(screen.getByRole('textbox', { name: 'Label value' }))
    await user.paste('regression')
    await user.click(screen.getByRole('button', { name: 'Add', exact: true }))
    expect(screen.getByRole('button', { name: /^2 labels .* click to view or add$/ })).toBeInTheDocument()

    await launchScenario(user)
    expect(scenariosApi.startRun).toHaveBeenCalledWith(expect.objectContaining({
      scenario_name: 'test.scenario',
      labels: { operator: 'test_user', team: 'config_team', campaign: 'regression' },
      operation_id: operationId('test_op'),
    }))
  })

  it('keeps one editor through navigation and restores choices without pinning backend defaults', async () => {
    const user = userEvent.setup()
    const app = renderApp()
    await screen.findByRole('combobox', { name: 'Operation' })
    await chooseOperation(user, 'remembered_op')
    const bar = currentLabels()

    for (const destination of ['Home', 'Attacks', 'Scanner']) {
      await user.click(screen.getByRole('button', { name: destination, exact: true }))
      expect(screen.getAllByTestId('labels-bar')).toHaveLength(1)
      expect(currentLabels()).toBe(bar)
      expect(within(bar).getByRole('combobox', { name: 'Operation' })).toHaveValue('remembered_op')
    }
    await user.click(await screen.findByRole('button', { name: /^Other scenarios/ }))
    await user.click(screen.getByRole('link', { name: 'test.scenario' }))
    await screen.findByRole('combobox', { name: 'Objective Target' })
    expect(currentLabels()).toBe(bar)
    expect(readUserPreferences('local')).toEqual(expect.objectContaining({
      labels: {}, operation: { id: operationId('remembered_op') },
    }))

    app.unmount()
    jest.mocked(versionApi.getVersion).mockResolvedValue({
      version: '1.0.0', default_labels: { ...DEFAULT_LABELS, team: 'new_team' }, default_operation: 'new_default',
    })
    renderApp()
    await screen.findByRole('button', { name: 'Edit team label, currently new_team' })
    expect(screen.getByRole('combobox', { name: 'Operation' })).toHaveValue('remembered_op')
  })

  it('promotes only the saved Operation selected in the labels bar on Home', async () => {
    const user = userEvent.setup()
    renderApp('/')
    await chooseOperation(user, 'remembered_op')
    const operations = screen.getByRole('region', { name: 'Operations', exact: true })
    await waitFor(() => {
      expect(within(operations).getAllByRole('button')[1]).toHaveAccessibleName('remembered_op')
    })
  })

  it('offers target registration only in the secondary setup area after an authoritative empty registry load', async () => {
    let finish: ((response: Awaited<ReturnType<typeof targetsApi.listTargets>>) => void) | undefined
    jest.mocked(targetsApi.listTargets).mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
    renderApp('/')
    await screen.findByText('Your recent work will appear here')
    expect(screen.queryByRole('button', { name: 'Register a target', exact: true })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Open Registry', exact: true })).toBeVisible()
    await act(async () => {
      if (!finish) throw new Error('Registry load did not start')
      finish({ items: [], pagination: { limit: 200, has_more: false } })
    })
    const register = await screen.findByRole('button', { name: 'Register a target', exact: true })
    expect(register.closest('footer')).not.toBeNull()
    expect(screen.getByRole('button', { name: 'New attack', exact: true })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Configure scan', exact: true })).toBeEnabled()
    expect(targetsApi.listTargets).toHaveBeenCalledTimes(1)
  })

  it('does not treat hidden targets or an unselected objective target as an empty registry', async () => {
    writeUserPreferences('local', {
      ...DEFAULT_USER_PREFERENCES,
      hiddenTargetRegistryNames: [TARGET.target_registry_name],
    })
    renderApp('/')
    await screen.findByText('Your recent work will appear here')
    expect(screen.getByRole('button', { name: 'Open Registry', exact: true })).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Register a target', exact: true })).not.toBeInTheDocument()
    expect(targetsApi.listTargets).toHaveBeenCalledTimes(1)
  })

  it('uses the signed-in alias ahead of stored and backend operators when launching', async () => {
    const user = userEvent.setup()
    writeUserPreferences('tenant:signed-in', {
      ...DEFAULT_USER_PREFERENCES,
      labels: { operator: 'remembered_user', operation: 'remembered_op' },
    })
    mockGetActiveAccount.mockReturnValue({
      username: 'Signed.In@contoso.com', tenantId: 'tenant', homeAccountId: 'signed-in',
    })
    renderApp()
    const operator = await screen.findByRole('textbox', { name: 'Signed-in operator' })
    expect(operator).toHaveValue('signed.in')
    expect(operator).toHaveAttribute('readonly')
    await user.click(operator)
    expect(screen.queryByRole('textbox', { name: 'Value for operator label' })).not.toBeInTheDocument()
    await chooseOperation(user, 'signed_in_op')
    await launchScenario(user)
    expect(scenariosApi.startRun).toHaveBeenCalledWith(expect.objectContaining({
      scenario_name: 'test.scenario',
      labels: { operator: 'signed.in', team: 'config_team' },
      operation_id: operationId('signed_in_op'),
    }))
  })

  it('hosts Chat controls below the labels and above the objective, and removes them when navigating away', async () => {
    const user = userEvent.setup()
    jest.mocked(targetsApi.listTargets).mockResolvedValue({
      items: [{ ...TARGET, capabilities: { ...TARGET.capabilities, supports_temperature: true } }],
      pagination: { limit: 200, has_more: false },
    })
    renderApp('/attack/chat')
    const toolbar = await screen.findByRole('group', { name: 'Chat controls' })
    expect(currentLabels()).not.toContainElement(toolbar)
    expect(currentLabels().compareDocumentPosition(toolbar) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(toolbar.compareDocumentPosition(screen.getByTestId('objective-header')) & Node.DOCUMENT_POSITION_FOLLOWING)
      .toBeTruthy()
    const settings = within(toolbar).getByRole('group', { name: 'Conversation settings' })
    const actions = within(toolbar).getByRole('group', { name: 'Conversation actions' })
    const targetPicker = await within(settings).findByRole('combobox', { name: 'Objective target' })
    await waitFor(() => expect(targetPicker).toBeEnabled())
    await user.selectOptions(targetPicker, 'test_target')
    expect(targetPicker).toHaveValue('test_target')
    expect(within(settings).queryByRole('spinbutton', { name: 'Temperature' })).not.toBeInTheDocument()
    const generation = screen.getByRole('button', { name: /^Adjust temperature/ })
    await user.click(generation)
    const temperature = screen.getByRole('textbox', { name: 'Temperature' })
    await user.type(temperature, '0.7')
    expect(temperature).toHaveValue('0.7')
    await user.click(generation)
    expect(within(settings).getByRole('button', { name: 'Edit Conversation' })).toBeEnabled()
    expect(within(screen.getByTestId('chat-area')).queryByRole('group', { name: 'Chat controls' }))
      .not.toBeInTheDocument()
    expect(within(actions).getByRole('button', { name: 'Export conversation' })).toBeDisabled()
    expect(within(actions).getByRole('button', { name: 'Toggle conversations panel' })).toBeDisabled()
    expect(within(actions).queryByRole('button', { name: 'New attack', exact: true })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'New attack', exact: true })).toBeEnabled()
    const markdown = within(actions).getByRole('switch')
    await user.click(markdown)
    expect(readUserPreferences('local').chatMarkdown).toBe(true)

    await user.click(screen.getByRole('button', { name: 'Home', exact: true }))
    expect(screen.queryByRole('group', { name: 'Chat controls' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^Adjust temperature/ })).not.toBeInTheDocument()
    expect(screen.getAllByTestId('labels-bar')).toHaveLength(1)
    await user.click(screen.getByRole('button', { name: 'Scanner', exact: true }))
    expect(screen.queryByRole('group', { name: 'Chat controls' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Attacks', exact: true }))
    expect(screen.getAllByRole('group', { name: 'Chat controls' })).toHaveLength(1)
    expect(within(screen.getByRole('group', { name: 'Conversation actions' })).getByRole('switch')).toBeChecked()
    await user.click(screen.getByRole('button', { name: /^Adjust temperature/ }))
    expect(await screen.findByRole('textbox', { name: 'Temperature' })).toHaveValue('0.7')
  })

  it('preserves an edit made before the backend defaults arrive', async () => {
    const user = userEvent.setup()
    let resolveVersion: (value: Awaited<ReturnType<typeof versionApi.getVersion>>) => void = () => {}
    jest.mocked(versionApi.getVersion).mockReturnValue(new Promise((resolve) => { resolveVersion = resolve }))
    renderApp()
    await chooseOperation(user, 'early_choice')
    await act(async () => {
      resolveVersion({ version: '1.0.0', default_labels: DEFAULT_LABELS, default_operation: DEFAULT_OPERATION })
    })
    await screen.findByRole('textbox', { name: 'Operator' })
    expect(screen.getByRole('combobox', { name: 'Operation' })).toHaveValue('early_choice')
  })

  it('leaves saved scenario attribution unchanged when future launch labels change', async () => {
    const user = userEvent.setup()
    renderApp('/scanner/history/saved_run')
    const saved = await screen.findByRole('link', { name: 'Operation: original_op' })
    await screen.findByRole('combobox', { name: 'Operation' })
    await chooseOperation(user, 'future_op')
    expect(saved).toHaveTextContent('original_op')
    expect(saved).toHaveAttribute('href', '/operations/saved_operation')
    expect(screen.queryByRole('link', { name: 'Operation: future_op' })).not.toBeInTheDocument()
    expect(scenariosApi.getRunHierarchy).toHaveBeenCalledTimes(1)
    expect(scenariosApi.startRun).not.toHaveBeenCalled()
    expect(scenariosApi.cancelRun).not.toHaveBeenCalled()
  })

  it('keeps existing chat operator restrictions and does not mutate the attack when changing future labels', async () => {
    const user = userEvent.setup()
    jest.mocked(attacksApi.getMessages).mockResolvedValue({
      conversation_id: 'old_conversation',
      target_response_status: null,
      messages: [{
        turn_number: 1, role: 'assistant', created_at: '2026-01-01T00:00:00Z',
        message_pieces: [{
          id: 'response_piece', original_value_data_type: 'text', converted_value_data_type: 'text',
          original_value: 'Saved response', converted_value: 'Saved response', scores: [], response_error: 'none',
        }],
      }],
    })
    jest.mocked(attacksApi.getAttackMetadata).mockResolvedValue({
      attack_result_id: 'old_attack', conversation_id: 'old_conversation',
      outcome: 'undetermined', labels: { team: 'original_team' }, objective: '',
      operator: 'original_user', execution_read_only: false,
      last_response_message_piece_id: 'response_piece', related_conversation_count: 0,
      selected_conversation_id: 'old_conversation', selected_conversation_valid: true,
      target: { target_type: 'OpenAIChatTarget', target_registry_name: 'test_target', identifier_hash: 'test_hash' },
    })
    renderApp('/attack/chat/old_attack')
    expect(await screen.findByTestId('operator-locked-banner')).toBeInTheDocument()
    await chooseOperation(user, 'future_op')
    expect(screen.getByTestId('operator-locked-banner')).toBeInTheDocument()
    expect(screen.getAllByTestId('labels-bar')).toHaveLength(1)
    expect(attacksApi.updateAttack).not.toHaveBeenCalled()
    expect(attacksApi.createAttack).not.toHaveBeenCalled()
    expect(attacksApi.submitMessageSend).not.toHaveBeenCalled()

    const toolbar = screen.getByRole('group', { name: 'Chat controls' })
    expect(within(toolbar).getByLabelText('Active target: test_target')).toBeInTheDocument()
    await waitFor(() => expect(within(toolbar).getByRole('button', { name: 'Export conversation' })).toBeEnabled())
    await user.click(within(toolbar).getByRole('button', { name: 'Export conversation' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Export as JSON (.json)' }))
    expect(exportConversation).toHaveBeenCalledWith(expect.objectContaining({
      conversationId: 'old_conversation', format: 'json',
      messages: expect.arrayContaining([expect.objectContaining({ content: 'Saved response' })]),
    }))
    const panelToggle = within(toolbar).getByRole('button', { name: 'Toggle conversations panel' })
    await user.click(panelToggle)
    expect(panelToggle).toHaveAttribute('aria-expanded', 'true')
    await user.click(panelToggle)
    expect(panelToggle).toHaveAttribute('aria-expanded', 'false')
    await user.click(screen.getByRole('button', { name: 'New attack', exact: true }))
    expect(await screen.findByRole('button', { name: 'New attack', exact: true })).toBeEnabled()
    expect(await screen.findByRole('combobox', { name: 'Objective target' })).toBeEnabled()
    expect(screen.queryByTestId('operator-locked-banner')).not.toBeInTheDocument()
    expect(within(currentLabels()).getByRole('combobox', { name: 'Operation' })).toHaveValue('future_op')
  })

  it.each(['configured default', 'saved preference'])(
    'shows a %s as Not registered without creating or clearing it while the table is empty',
    async (source: string) => {
      const user = userEvent.setup()
      jest.mocked(operationsApi.list).mockResolvedValue({ items: [] })
      if (source === 'saved preference') {
        writeUserPreferences('local', { ...DEFAULT_USER_PREFERENCES, labels: { operation: 'legacy_pref' } })
      }
      const proposed = source === 'saved preference' ? 'legacy_pref' : DEFAULT_OPERATION
      renderApp()
      const picker = await within(currentLabels()).findByRole('combobox', { name: 'Operation' })
      await waitFor(() => expect(picker).toHaveValue(proposed))
      expect(within(currentLabels()).getByText('Not registered')).toBeInTheDocument()
      expect(screen.queryByText(/Choose a saved Operation, register, or clear this one/)).not.toBeInTheDocument()
      await user.click(within(currentLabels()).getByRole('button', { name: 'Show warnings' }))
      expect(await screen.findByRole('heading', { name: 'Warnings' })).toBeInTheDocument()
      expect(screen.getByText(/Choose a saved Operation, register, or clear this one/)).toBeInTheDocument()
      await user.keyboard('{Escape}')
      await user.selectOptions(await screen.findByRole('combobox', { name: 'Objective Target' }), 'test_target')
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
      expect(operationsApi.create).not.toHaveBeenCalled()
      expect(picker).toHaveValue(proposed)
    },
  )

  it('keeps an explicit clear over the configured default after a reload', async () => {
    const user = userEvent.setup()
    const app = renderApp()
    await waitFor(() => expect(within(currentLabels()).getByRole('combobox', { name: 'Operation' })).toHaveValue(DEFAULT_OPERATION))
    await user.click(within(currentLabels()).getByRole('button', { name: 'Clear' }))
    expect(readUserPreferences('local').operation).toBeNull()

    app.unmount()
    renderApp()
    await screen.findByRole('textbox', { name: 'Operator' })
    expect(within(currentLabels()).getByRole('combobox', { name: 'Operation' })).toHaveValue('')
    expect(within(currentLabels()).queryByText('Not registered')).not.toBeInTheDocument()
    await launchScenario(user)
    expect(jest.mocked(scenariosApi.startRun).mock.calls[0][0]).not.toHaveProperty('operation_id')
  })

  describe('runtime generation defaults', () => {
    type VersionResponse = Awaited<ReturnType<typeof versionApi.getVersion>>

    beforeEach(() => {
      jest.useFakeTimers()
      jest.mocked(runtimeApi.getReadiness).mockResolvedValue({ ready: true, state: 'ready', generation: 'gen-1' })
    })

    afterEach(() => {
      jest.useRealTimers()
    })

    async function pollGeneration(generation: string): Promise<void> {
      jest.mocked(runtimeApi.getReadiness).mockResolvedValue({ ready: true, state: 'ready', generation })
      await act(async () => { jest.advanceTimersByTime(2_000) })
    }

    it('keeps the app mounted when an unavailable runtime response omits its generation', async () => {
      const mockGetReadiness = runtimeApi.getReadiness as jest.Mock
      mockGetReadiness.mockResolvedValue({ ready: false, state: 'unavailable' })
      renderApp('/')

      await screen.findByText(/PyRIT runtime: unavailable/)
      expect(screen.getByRole('button', { name: 'Home', exact: true })).toBeInTheDocument()
      expect(screen.queryByDisplayValue('config_op')).not.toBeInTheDocument()

      await pollGeneration('gen-1')
      expect(await screen.findByDisplayValue('config_op')).toBeInTheDocument()
    })

    it('refetches once per generation and keeps user overrides on launch', async () => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      renderApp()
      await screen.findByDisplayValue('config_op')
      await chooseOperation(user, 'user_op')
      const callsAfterFirstLoad = jest.mocked(versionApi.getVersion).mock.calls.length

      jest.mocked(versionApi.getVersion).mockResolvedValue({
        version: '1.0.0', default_labels: DEFAULT_LABELS, default_operation: 'config_op_v2',
      })
      await pollGeneration('gen-2')
      await pollGeneration('gen-2')

      expect(versionApi.getVersion).toHaveBeenCalledTimes(callsAfterFirstLoad + 1)
      expect(screen.getByRole('combobox', { name: 'Operation' })).toHaveValue('user_op')
      await launchScenario(user)
      expect(scenariosApi.startRun).toHaveBeenCalledWith(expect.objectContaining({
        labels: DEFAULT_LABELS, operation_id: operationId('user_op'),
      }))
    })

    it('blocks launches during refresh and records the refreshed default without an override', async () => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      let resolveVersion: (value: VersionResponse) => void = () => {}
      jest.mocked(versionApi.getVersion).mockResolvedValue({ version: '1.0.0', default_labels: DEFAULT_LABELS })
      renderApp()
      await screen.findByDisplayValue('config_user')
      await user.selectOptions(screen.getByRole('combobox', { name: 'Objective Target' }), 'test_target')
      await waitFor(() => expect(screen.getByRole('button', { name: 'Launch scan' })).toBeEnabled())

      jest.mocked(versionApi.getVersion).mockReturnValue(new Promise((resolve) => { resolveVersion = resolve }))
      await pollGeneration('gen-2')

      expect(screen.getByText(/Loading default labels/)).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
      expect(scenariosApi.startRun).not.toHaveBeenCalled()
      await act(async () => {
        resolveVersion({ version: '1.0.0', default_labels: DEFAULT_LABELS, default_operation: 'config_op_v2' })
      })

      expect(screen.getByRole('combobox', { name: 'Operation' })).toHaveValue('config_op_v2')
      expect(within(currentLabels()).getByText('Not registered')).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
      await chooseExisting(user, 'config_op_v2')
      await launchScenario(user)
      expect(scenariosApi.startRun).toHaveBeenCalledWith(expect.objectContaining({
        labels: DEFAULT_LABELS, operation_id: operationId('config_op_v2'),
      }))
      const saved = await screen.findByRole('link', { name: /^Operation: / })
      expect(saved).toHaveTextContent('original_op')
      expect(saved).not.toHaveTextContent('config_op_v2')
    })

    it.each(['initial load', 'generation refresh'])('recovers from a failed %s without another generation change', async (phase: string) => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      const failure = new Error('Version temporarily unavailable')
      if (phase === 'initial load') {
        jest.mocked(versionApi.getVersion).mockRejectedValue(failure)
      }
      renderApp()
      if (phase === 'generation refresh') {
        await screen.findByDisplayValue('config_op')
        jest.mocked(versionApi.getVersion).mockRejectedValue(failure)
        await pollGeneration('gen-2')
      }
      await screen.findByText(/Could not load default labels. Version temporarily unavailable/)
      await chooseOperation(user, 'user_op')
      const generation = phase === 'initial load' ? 'gen-1' : 'gen-2'
      const callsAfterFailure = jest.mocked(versionApi.getVersion).mock.calls.length
      await pollGeneration(generation)
      expect(versionApi.getVersion).toHaveBeenCalledTimes(callsAfterFailure)
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()

      let resolveVersion: (value: VersionResponse) => void = () => {}
      jest.mocked(versionApi.getVersion).mockReturnValue(new Promise((resolve) => { resolveVersion = resolve }))
      await user.click(screen.getByRole('button', { name: 'Retry default labels' }))
      expect(screen.queryByRole('button', { name: 'Retry default labels' })).not.toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
      expect(versionApi.getVersion).toHaveBeenCalledTimes(callsAfterFailure + 1)
      await act(async () => {
        resolveVersion({
          version: '1.0.0',
          default_labels: { ...DEFAULT_LABELS, team: 'new_team' }, default_operation: 'config_op_v2',
        })
      })

      expect(screen.queryByText(/Could not load default labels/)).not.toBeInTheDocument()
      expect(screen.getByRole('combobox', { name: 'Operation' })).toHaveValue('user_op')
      await launchScenario(user)
      expect(scenariosApi.startRun).toHaveBeenCalledWith(expect.objectContaining({
        labels: { ...DEFAULT_LABELS, team: 'new_team' }, operation_id: operationId('user_op'),
      }))
    })

    it.each(['success', 'failure'])('ignores an obsolete generation refresh that finishes with %s', async (outcome: string) => {
      const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
      let resolveVersion: (value: VersionResponse) => void = () => {}
      let rejectVersion: (error: Error) => void = () => {}
      renderApp()
      await screen.findByDisplayValue('config_op')
      jest.mocked(versionApi.getVersion).mockReturnValueOnce(new Promise((resolve, reject) => {
        resolveVersion = resolve
        rejectVersion = reject
      }))
      await pollGeneration('gen-2')
      expect(screen.getByRole('button', { name: 'Launch scan' })).toBeDisabled()
      jest.mocked(versionApi.getVersion).mockResolvedValue({
        version: '1.0.0', default_labels: DEFAULT_LABELS, default_operation: 'config_op_v3',
      })
      await pollGeneration('gen-3')
      await act(async () => {
        if (outcome === 'success') {
          resolveVersion({ version: '1.0.0', default_labels: DEFAULT_LABELS, default_operation: 'config_op_v2' })
        } else {
          rejectVersion(new Error('Obsolete refresh failed'))
        }
      })

      expect(screen.getByRole('combobox', { name: 'Operation' })).toHaveValue('config_op_v3')
      expect(screen.queryByText(/Could not load default labels/)).not.toBeInTheDocument()
      await chooseExisting(user, 'config_op_v3')
      await launchScenario(user)
      expect(scenariosApi.startRun).toHaveBeenCalledWith(expect.objectContaining({
        labels: DEFAULT_LABELS, operation_id: operationId('config_op_v3'),
      }))
    })
  })
})

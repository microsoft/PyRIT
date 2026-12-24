import { useState, type ReactNode } from 'react'

import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { act, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { OperationExecutedProvider, useNotifyOperationExecuted } from '@/hooks/useOperationExecuted'
import { useScenarioQueue } from '@/hooks/useScenarioQueue'
import { labelsApi, operationsApi, scenariosApi } from '@/services/api'
import { proposedCall, scanProposal } from '@/test-utils/agentFixtures'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'
import { deferred } from '@/test-utils/deferred'
import { makeScenario } from '@/test-utils/scenarioFixtures'
import type {
  ScenarioRunListItem, ScenarioRunListResponse, ScenarioRunState, ScenarioRunSummary, ScorerInstance,
} from '@/types'

import ScenarioHistory from './ScenarioHistory'
import {
  DEFAULT_SCENARIO_HISTORY_FILTERS,
  scenarioHistoryFiltersFromSearchParams,
  type ScenarioHistoryFilters,
} from './scenarioHistoryFilters'

let runtimeGeneration = ''
let runtimeReady = true

jest.mock('@/hooks/useRuntime', () => ({
  useRuntime: () => ({
    ready: runtimeReady,
    state: runtimeReady ? 'ready' : 'initializing',
    generation: runtimeGeneration,
  }),
}))

installAutoRefreshTimers()

jest.mock('@/services/api', () => ({
  scenariosApi: {
    listCatalog: jest.fn(),
    listRuns: jest.fn(),
    resumeRun: jest.fn(),
  },
  labelsApi: {
    getLabels: jest.fn(),
  },
  operationsApi: {
    list: jest.fn(),
  },
}))

jest.mock('@/hooks/useScenarioQueue', () => ({
  useScenarioQueue: jest.fn(),
}))

const mockedScenariosApi = scenariosApi as jest.Mocked<typeof scenariosApi>
const mockedLabelsApi = labelsApi as jest.Mocked<typeof labelsApi>
const mockedOperationsApi = operationsApi as jest.Mocked<typeof operationsApi>
const mockUseScenarioQueue = useScenarioQueue as jest.Mock
const mockQueueRetry = jest.fn()

const RUN: ScenarioRunListItem = {
  scenario_result_id: 'run-1',
  scenario_name: 'RedTeamScenario',
  scenario_registry_name: 'foundry.red_team',
  scenario_version: 3,
  status: 'COMPLETED',
  created_at: '2026-01-01T00:00:00Z',
  started_at: '2026-01-01T00:00:05Z',
  updated_at: '2026-01-01T00:01:00Z',
  completed_at: '2026-01-01T00:01:00Z',
  techniques_used: ['prompt injection'],
  total_attacks: 2,
  completed_attacks: 2,
  successful_attacks: 1,
  objective_achieved_rate: 50,
  error_attacks: 1,
  total_retries: 2,
  labels: { operator: 'alice', operation: 'nightly', team: 'safety' },
  operation_id: null,
  operation_name: 'nightly',
  planned_total_available: true,
  attack_details_available: false,
  datasets_used: ['harmbench'],
  scenario_parameters: {},
  target: {
    target_type: 'OpenAIChatTarget',
    model_name: 'gpt-4o',
    endpoint: 'https://example.test/v1',
    identifier_hash: 'safe-hash',
  },
  scorer: {
    scorer_type: 'TrueFalseInverterScorer',
    display_type: 'TrueFalseInverterScorer(SelfAskRefusalScorer)',
    identifier_hash: 'scorer-hash',
  },
}

const defaultProps = {
  filters: { ...DEFAULT_SCENARIO_HISTORY_FILTERS },
  onFiltersChange: jest.fn(),
  onOpenRun: jest.fn(),
  onNavigate: jest.fn(),
}

function renderHistory(props = defaultProps) {
  return render(
    <FluentProvider theme={webLightTheme}>
      <main>
        <ScenarioHistory {...props} />
      </main>
    </FluentProvider>,
  )
}

describe('ScenarioHistory', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    runtimeGeneration = ''
    runtimeReady = true
    mockUseScenarioQueue.mockReturnValue({
      snapshot: { revision: 0, snapshot_at: '2026-01-01T00:00:00Z', active: null, queued: [] },
      loading: false,
      stale: false,
      error: null,
      retry: mockQueueRetry,
    })
    mockedScenariosApi.listCatalog.mockResolvedValue({
      items: [{ scenario_name: 'foundry.red_team' }] as Awaited<ReturnType<typeof scenariosApi.listCatalog>>['items'],
      pagination: { limit: 100, has_more: false },
    })
    mockedLabelsApi.getLabels.mockResolvedValue({
      source: 'scenarios',
      labels: { operator: ['alice'], operation: ['nightly'], team: ['safety'] },
    })
    mockedOperationsApi.list.mockResolvedValue({
      items: [{ id: 'id-nightly', name: 'Nightly', created_at: '2026-01-01T00:00:00Z', finding_counts: {} }],
    })
  })

  afterEach(() => {
    jest.restoreAllMocks()
  })

  it('looks up an exact ID through the API, keeps the filter row, and clears back to history', async () => {
    const user = userEvent.setup()
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [RUN], pagination: { limit: 25, has_more: false },
    })
    function ControlledHistory() {
      const [filters, setFilters] = useState({ ...DEFAULT_SCENARIO_HISTORY_FILTERS, operator: ['alice'] })
      return <ScenarioHistory {...defaultProps} filters={filters} onFiltersChange={setFilters} />
    }
    render(<FluentProvider theme={webLightTheme}><ControlledHistory /></FluentProvider>)
    await screen.findByRole('table', { name: 'Scanner history' })
    const filters = screen.getByRole('group', { name: 'Scanner history filters' })
    const input = within(filters).getByRole('textbox', { name: 'ID', exact: true })
    await user.hover(input)
    expect(await screen.findByRole('tooltip')).toHaveTextContent('conversation, attack, finding, or scenario ID')
    await user.click(input)
    await user.paste('11111111-1111-4111-8111-111111111111')
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(expect.objectContaining({
      reference_id: '11111111-1111-4111-8111-111111111111', label: ['operator:alice'], cursor: undefined,
    })))
    expect(within(filters).getByRole('combobox', { name: 'Registered scenario' })).toBeVisible()
    expect(screen.queryByText(/matching scenario runs/)).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Clear ID search' }))
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(expect.objectContaining({
      reference_id: undefined, label: ['operator:alice'],
    })))
    const requests = mockedScenariosApi.listRuns.mock.calls.length
    await user.type(input, 'not an ID')
    await user.keyboard('{Enter}')
    expect(screen.getByText('Enter a complete ID (UUID).')).toBeVisible()
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(requests)
  })

  it('does not send an invalid URL ID as an unfiltered request', async () => {
    renderHistory({ ...defaultProps, filters: { ...DEFAULT_SCENARIO_HISTORY_FILTERS, referenceId: 'invalid' } })
    await act(async () => {
      await Promise.all([
        mockedScenariosApi.listCatalog.mock.results[0].value,
        mockedLabelsApi.getLabels.mock.results[0].value,
        mockedOperationsApi.list.mock.results[0].value,
      ])
    })
    expect(screen.getByText('Enter a complete ID (UUID).')).toBeVisible()
    expect(mockedScenariosApi.listRuns).not.toHaveBeenCalled()
  })

  it('reads the history again in place when the Agent pane starts a scan, and not for other writes', async () => {
    const empty = { items: [], pagination: { limit: 25, has_more: false } }
    mockedScenariosApi.listRuns.mockResolvedValueOnce(empty)
      .mockResolvedValueOnce({ items: [RUN], pagination: { limit: 25, has_more: false } })
    const { result: notify } = renderHook(useNotifyOperationExecuted, {
      wrapper: ({ children }: { readonly children: ReactNode }) => (
        <OperationExecutedProvider>
          <FluentProvider theme={webLightTheme}><main><ScenarioHistory {...defaultProps} /></main></FluentProvider>
          {children}
        </OperationExecutedProvider>
      ),
    })
    expect(await screen.findByText('No scenario runs found')).toBeInTheDocument()

    act(() => { notify.current(proposedCall({ operation: 'create_operation_finding', status: 'succeeded' })) })
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(1)
    act(() => { notify.current(scanProposal({ status: 'succeeded', result: { scenario_result_id: 'run-1' } })) })

    expect(await screen.findByTestId('scenario-history-row-run-1')).toBeInTheDocument()
    expect(screen.queryByText('Loading scanner history...')).not.toBeInTheDocument()
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
  })

  it('does not reuse a paginated cursor when an earlier ID search is restored', async () => {
    const user = userEvent.setup()
    const firstId = '11111111-1111-4111-8111-111111111111'
    const secondId = '22222222-2222-4222-8222-222222222222'
    mockedScenariosApi.listRuns
      .mockResolvedValueOnce({ items: [RUN], pagination: { limit: 25, has_more: true, next_cursor: 'old-page' } })
      .mockResolvedValue({ items: [RUN], pagination: { limit: 25, has_more: false } })
    const withId = (id: string) => (
      <FluentProvider theme={webLightTheme}>
        <ScenarioHistory {...defaultProps} filters={{ ...DEFAULT_SCENARIO_HISTORY_FILTERS, referenceId: id }} />
      </FluentProvider>
    )
    const history = render(withId(firstId))
    await screen.findByRole('table', { name: 'Scanner history' })
    await user.click(screen.getByRole('button', { name: 'Next' }))
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(
      expect.objectContaining({ reference_id: firstId, cursor: 'old-page' }),
    ))
    for (const id of [secondId, firstId]) {
      history.rerender(withId(id))
      await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(
        expect.objectContaining({ reference_id: id, cursor: undefined }),
      ))
      expect(await screen.findByText('Page 1')).toBeInTheDocument()
    }
  })

  it('resumes a failed history run by keyboard without navigating or replacing its ID and completed counts', async () => {
    const user = userEvent.setup()
    const resumedRun: ScenarioRunSummary = {
      ...RUN,
      total_attacks: 2,
      status: 'IN_PROGRESS',
      completed_attacks: 1,
      completed_at: null,
      failed_attacks: [],
      attack_retries: [],
    }
    let resolveResume: ((summary: ScenarioRunSummary) => void) | undefined
    mockedScenariosApi.resumeRun.mockImplementationOnce(() => new Promise<ScenarioRunSummary>((resolve) => {
      resolveResume = resolve
    }))
    mockedScenariosApi.listRuns
      .mockResolvedValueOnce({
        items: [{ ...RUN, status: 'FAILED', completed_attacks: 1 }],
        pagination: { limit: 25, has_more: false },
      })
      .mockResolvedValueOnce({
        items: [{ ...RUN, status: 'IN_PROGRESS', completed_attacks: 1, completed_at: null }],
        pagination: { limit: 25, has_more: false },
      })
    renderHistory()
    const resumeButton = await screen.findByRole('button', { name: 'Resume foundry.red_team run run-1' })
    expect(mockedScenariosApi.resumeRun).not.toHaveBeenCalled()
    resumeButton.focus()
    await user.keyboard('{Enter}')
    expect(resumeButton).toBeDisabled()
    expect(resumeButton).toHaveTextContent('Resuming...')
    await user.dblClick(resumeButton)
    expect(mockedScenariosApi.resumeRun).toHaveBeenCalledTimes(1)
    expect(mockedScenariosApi.resumeRun).toHaveBeenCalledWith('run-1')
    expect(defaultProps.onOpenRun).not.toHaveBeenCalled()
    expect(screen.getByText('1/2 attacks complete')).toBeInTheDocument()

    await act(async () => { resolveResume?.(resumedRun) })

    const row = await screen.findByRole('row', { name: /foundry.red_team.*In progress/ })
    expect(within(row).getByText('1/2 attacks complete')).toBeInTheDocument()
    expect(within(row).getByRole('link')).toHaveAttribute('href', '/scanner/history/run-1')
    expect(screen.queryByRole('button', { name: /Resume foundry/ })).not.toBeInTheDocument()
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
    expect(mockQueueRetry).toHaveBeenCalledTimes(1)
    expect(defaultProps.onOpenRun).not.toHaveBeenCalled()
  })

  it('guards history resume clicks synchronously before the disabled render', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{ ...RUN, status: 'FAILED' }],
      pagination: { limit: 25, has_more: false },
    })
    let rejectResume: ((error: Error) => void) | undefined
    mockedScenariosApi.resumeRun.mockImplementationOnce(() => new Promise<ScenarioRunSummary>((_resolve, reject) => {
      rejectResume = reject
    }))
    renderHistory()
    const resumeButton = await screen.findByRole('button', { name: /Resume foundry/ })

    act(() => {
      resumeButton.dispatchEvent(new MouseEvent('click', { bubbles: true }))
      resumeButton.dispatchEvent(new MouseEvent('click', { bubbles: true }))
    })

    await waitFor(() => expect(mockedScenariosApi.resumeRun).toHaveBeenCalledTimes(1))
    expect(mockedScenariosApi.resumeRun).toHaveBeenCalledTimes(1)
    expect(defaultProps.onOpenRun).not.toHaveBeenCalled()
    await act(async () => { rejectResume?.(new Error('Network unavailable')) })
    expect(await screen.findByText('Network unavailable')).toBeInTheDocument()
    expect(mockQueueRetry).toHaveBeenCalledTimes(1)
  })

  it.each<string | null>(['The saved target rejected execution.', null])(
    'keeps immediate execution failure feedback in history after refresh: %s',
    async (error: string | null) => {
      const user = userEvent.setup()
      const failedRun: ScenarioRunSummary = {
        ...RUN,
        status: 'FAILED',
        completed_attacks: 1,
        failed_attacks: [],
        attack_retries: [],
        error,
      }
      mockedScenariosApi.listRuns.mockResolvedValue({
        items: [{ ...RUN, status: 'FAILED', completed_attacks: 1 }],
        pagination: { limit: 25, has_more: false },
      })
      mockedScenariosApi.resumeRun.mockResolvedValueOnce(failedRun)
      renderHistory()
      await user.click(await screen.findByRole('button', { name: /Resume foundry/ }))

      const message = error || 'The resumed run failed. Finished results remain available.'
      expect(await screen.findByText(message)).toBeInTheDocument()
      expect(await screen.findByRole('row', { name: /foundry.red_team.*Failed/ })).toHaveTextContent('1/2 attacks complete')
      await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2))
      expect(mockQueueRetry).toHaveBeenCalledTimes(1)
      expect(mockedScenariosApi.resumeRun).toHaveBeenCalledTimes(1)
      expect(defaultProps.onOpenRun).not.toHaveBeenCalled()

      mockedScenariosApi.resumeRun.mockResolvedValueOnce({ ...failedRun, status: 'QUEUED', error: null })
      mockedScenariosApi.listRuns.mockResolvedValueOnce({
        items: [{ ...RUN, status: 'QUEUED', completed_attacks: 1 }],
        pagination: { limit: 25, has_more: false },
      })
      await user.click(screen.getByRole('button', { name: /Resume foundry/ }))
      await screen.findByRole('row', { name: /foundry.red_team.*Queued/ })

      expect(screen.queryByText(message)).not.toBeInTheDocument()
      expect(mockedScenariosApi.resumeRun).toHaveBeenCalledTimes(2)
    },
  )

  it.each<[number, string]>([
    [404, 'Scenario run not found.'],
    [409, 'This run is already active or lacks safe saved configuration.'],
    [400, 'Saved configuration no longer matches the registered scenario.'],
    [500, 'Unable to resume this run.'],
  ])('keeps HTTP %s resume feedback visible during and after state refresh', async (status: number, detail: string) => {
    const user = userEvent.setup()
    let resolveRefresh: ((response: ScenarioRunListResponse) => void) | undefined
    mockedScenariosApi.listRuns
      .mockResolvedValueOnce({
        items: [{ ...RUN, status: 'FAILED' }],
        pagination: { limit: 25, has_more: false },
      })
      .mockImplementationOnce(() => new Promise<ScenarioRunListResponse>((resolve) => {
        resolveRefresh = resolve
      }))
    mockedScenariosApi.resumeRun.mockRejectedValueOnce({
      isAxiosError: true, response: { status, data: { detail } },
    })
    renderHistory()
    await user.click(await screen.findByRole('button', { name: /Resume foundry/ }))

    expect(await screen.findByText(detail)).toBeInTheDocument()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2))
    expect(mockQueueRetry).toHaveBeenCalledTimes(1)

    await act(async () => {
      resolveRefresh?.({
        items: status === 404 ? [] : [{ ...RUN, status: 'IN_PROGRESS' }],
        pagination: { limit: 25, has_more: false },
      })
    })

    expect(screen.getByText(detail)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Resume foundry/ })).not.toBeInTheDocument()
    expect(mockedScenariosApi.resumeRun).toHaveBeenCalledTimes(1)
    expect(defaultProps.onOpenRun).not.toHaveBeenCalled()
  })

  it.each<ScenarioRunState>(['CREATED', 'QUEUED', 'IN_PROGRESS', 'COMPLETED', 'CANCELLED'])(
    'does not offer resume for %s history runs',
    async (status: ScenarioRunState) => {
      mockedScenariosApi.listRuns.mockResolvedValue({
        items: [{ ...RUN, status }],
        pagination: { limit: 25, has_more: false },
      })
      renderHistory()
      await screen.findByRole('table', { name: 'Scanner history' })
      expect(screen.queryByRole('button', { name: /Resume/ })).not.toBeInTheDocument()
      expect(mockedScenariosApi.resumeRun).not.toHaveBeenCalled()
    },
  )

  it('shows runs whose datasets are still preparing, and offers no resume once they stop before execution', async () => {
    const pending = { ...RUN, dataset_preparation_pending: true, total_attacks: null, completed_attacks: 0 }
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [
        { ...pending, scenario_result_id: 'preparing', status: 'IN_PROGRESS', completed_at: null },
        { ...pending, scenario_result_id: 'stopped', status: 'FAILED', error: 'Synthetic provider failed' },
        { ...RUN, scenario_result_id: 'resumable', status: 'FAILED', dataset_preparation_pending: false },
      ],
      pagination: { limit: 25, has_more: false },
    })
    renderHistory()
    await screen.findByRole('table', { name: 'Scanner history' })

    const preparing = screen.getByTestId('scenario-history-row-preparing')
    expect(within(preparing).getByText('Preparing datasets')).toBeInTheDocument()
    const stopped = screen.getByTestId('scenario-history-row-stopped')
    expect(within(stopped).getByText('Failed')).toBeInTheDocument()
    expect(within(stopped).getByText('Stopped before execution')).toBeInTheDocument()
    expect(screen.queryByTestId('scenario-history-resume-stopped')).not.toBeInTheDocument()
    expect(screen.queryByTestId('scenario-history-resume-preparing')).not.toBeInTheDocument()
    expect(screen.getByTestId('scenario-history-resume-resumable')).toBeEnabled()
  })

  it('keeps missing launch configuration conflicts visible after refresh without opening a dialog', async () => {
    const user = userEvent.setup()
    const detail = 'This run has no saved launch configuration and cannot be resumed.'
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{ ...RUN, status: 'FAILED' }],
      pagination: { limit: 25, has_more: false },
    })
    mockedScenariosApi.resumeRun.mockRejectedValueOnce({
      isAxiosError: true, response: { status: 409, data: { detail } },
    })
    renderHistory()
    await user.click(await screen.findByRole('button', { name: /Resume foundry/ }))

    expect(await screen.findByText(detail)).toBeInTheDocument()
    expect(await screen.findByRole('button', { name: /Resume foundry/ })).toBeEnabled()
    expect(mockedScenariosApi.resumeRun).toHaveBeenCalledWith('run-1')
    expect(mockedScenariosApi.resumeRun).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2))
    expect(mockQueueRetry).toHaveBeenCalledTimes(1)
    expect(defaultProps.onOpenRun).not.toHaveBeenCalled()
  })

  it('renders safe run metadata and opens rows by click or keyboard', async () => {
    const user = userEvent.setup()
    const onOpenRun = jest.fn()
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [RUN],
      pagination: { limit: 25, has_more: false },
    })
    renderHistory({ ...defaultProps, onOpenRun })

    const row = await screen.findByTestId('scenario-history-row-run-1')
    expect(screen.getAllByRole('main')).toHaveLength(1)
    expect(screen.getByText('foundry.red_team')).toBeInTheDocument()
    expect(screen.getByText('RedTeamScenario · v3')).toBeInTheDocument()
    expect(screen.getByText('gpt-4o')).toBeInTheDocument()
    expect(screen.getByTestId('scenario-history-scorer-run-1'))
      .toHaveTextContent('TrueFalseInverterScorer(SelfAskRefusalScorer)')
    expect(screen.getByText('1/2 (50%)')).toBeInTheDocument()
    expect(screen.getAllByRole('columnheader').map((header) => header.textContent)).toEqual([
      'Scenario',
      'State',
      'Operator',
      'Operation',
      'Target',
      'Scorer',
      'Timing',
      'Attack Success',
      'Errors / retries',
      'Labels',
      'Actions',
    ])
    expect(screen.getByText('55s')).toBeInTheDocument()
    expect(within(row).getByText('alice')).toBeInTheDocument()
    expect(within(row).getByText('nightly')).toBeInTheDocument()
    expect(within(row).getByText('team: safety')).toBeInTheDocument()
    expect(within(row).queryByText('operator: alice')).not.toBeInTheDocument()
    expect(within(row).queryByText('operation: nightly')).not.toBeInTheDocument()

    await user.click(row)
    expect(onOpenRun).toHaveBeenLastCalledWith('run-1')
    const link = screen.getByRole('link', { name: 'Open foundry.red_team scenario run' })
    expect(link).toHaveAttribute('href', '/scanner/history/run-1')
    link.focus()
    await user.keyboard('{Enter}')
    expect(onOpenRun).toHaveBeenCalledTimes(2)

    const modifiedClick = new MouseEvent('click', { bubbles: true, cancelable: true, ctrlKey: true })
    expect(link.dispatchEvent(modifiedClick)).toBe(true)
    expect(onOpenRun).toHaveBeenCalledTimes(2)
  })

  it('renders honest terminal legacy totals without redundant progress', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{
        ...RUN,
        planned_total_available: false,
        total_attacks: 1,
        completed_attacks: 1,
        successful_attacks: 1,
        objective_achieved_rate: 100,
      }],
      pagination: { limit: 25, has_more: false },
    })
    renderHistory()

    expect(await screen.findByText('Completed')).toBeInTheDocument()
    expect(screen.getByText('1/1 known results')).toBeInTheDocument()
    expect(screen.queryByText(/total unknown/i)).not.toBeInTheDocument()
    expect(screen.queryByText('1/1 (100%)')).not.toBeInTheDocument()
  })

  it('shows planned progress when a terminal run completes fewer attacks than planned', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{
        ...RUN,
        total_attacks: 2,
        completed_attacks: 1,
        successful_attacks: 1,
        objective_achieved_rate: 100,
      }],
      pagination: { limit: 25, has_more: false },
    })

    renderHistory()

    expect(await screen.findByText('Completed')).toBeInTheDocument()
    expect(screen.getByText('1/2 attacks complete')).toBeInTheDocument()
    expect(screen.getByText('1/1 (100%)')).toBeInTheDocument()
  })

  it('renders safe fallbacks when optional run metadata is unavailable', async () => {
    jest.spyOn(Date, 'now').mockReturnValue(Date.parse('2026-01-01T00:00:30Z'))
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{
        ...RUN,
        scenario_name: 'LegacyScenario',
        scenario_registry_name: null,
        scenario_version: 1,
        status: 'IN_PROGRESS',
        started_at: '2026-01-01T00:00:20Z',
        completed_at: null,
        total_attacks: 0,
        completed_attacks: 0,
        successful_attacks: 0,
        objective_achieved_rate: 0,
        error_attacks: 1,
        total_retries: 0,
        labels: {},
        operation_name: null,
        target: {
          target_type: 'TextTarget',
          endpoint: null,
          model_name: null,
        },
        scorer: null,
      }],
      pagination: { limit: 25, has_more: false },
    })

    renderHistory()

    expect(await screen.findByRole('link', {
      name: 'Open LegacyScenario scenario run',
    })).toBeInTheDocument()
    expect(screen.getByText('v1')).toBeInTheDocument()
    expect(screen.getAllByText('TextTarget')).toHaveLength(2)
    expect(screen.getByText('10s')).toBeInTheDocument()
    expect(screen.getByText('0/0 attacks complete')).toBeInTheDocument()
    expect(screen.getByText('0/0')).toBeInTheDocument()
    expect(screen.getByText('1 / 0')).toBeInTheDocument()
    expect(screen.getAllByText('Unavailable')).toHaveLength(3)
    expect(screen.getByTestId('scenario-history-scorer-run-1')).toHaveTextContent('Unavailable')
  })

  it('tells same-class scorers apart by their registered identity, not their class', async () => {
    const substring = (id: string, hash: string): ScenarioRunListItem => ({
      ...RUN,
      scenario_result_id: id,
      scorer: { scorer_type: 'SubStringScorer', display_type: 'SubStringScorer', identifier_hash: hash },
    })
    const registered = (name: string, hash: string): ScorerInstance => ({
      scorer_registry_name: name,
      identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash },
    })
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [substring('allow', 'allow-hash'), substring('refuse', 'refuse-hash'), substring('gone', 'gone-hash-0123456789')],
      pagination: { limit: 25, has_more: false },
    })
    const scorers = [registered('expect_allow_scorer', 'allow-hash'), registered('expect_refusal_scorer', 'refuse-hash')]
    const view = render(
      <FluentProvider theme={webLightTheme}>
        <ScenarioHistory {...defaultProps} scorers={scorers} scorersLoading />
      </FluentProvider>,
    )

    expect(await screen.findByTestId('scenario-history-scorer-gone')).toHaveTextContent(/^SubStringScorergone-hash-01$/)
    view.rerender(
      <FluentProvider theme={webLightTheme}>
        <ScenarioHistory {...defaultProps} scorers={scorers} scorersLoading={false} />
      </FluentProvider>,
    )

    expect(screen.getByTestId('scenario-history-scorer-allow')).toHaveTextContent(/^expect_allow_scorerSubStringScorer$/)
    expect(screen.getByTestId('scenario-history-scorer-refuse')).toHaveTextContent(/^expect_refusal_scorerSubStringScorer$/)
    expect(screen.getByTestId('scenario-history-scorer-gone'))
      .toHaveTextContent(/^SubStringScorerNot registered · gone-hash-01$/)
  })

  it('keeps the recorded scorer identity, not "Not registered", when the scorer lookup failed', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{
        ...RUN,
        scorer: { scorer_type: 'SubStringScorer', display_type: 'SubStringScorer', identifier_hash: 'kept-hash-0123456789' },
      }],
      pagination: { limit: 25, has_more: false },
    })
    // What App passes after the scorer catalog request is rejected: an empty list, loading finished, and the error.
    const lookupFailed = { ...defaultProps, scorers: [], scorersLoading: false, scorersError: 'Service unavailable' }
    renderHistory(lookupFailed)

    expect(await screen.findByTestId('scenario-history-scorer-run-1')).toHaveTextContent(/^SubStringScorerkept-hash-01$/)
    expect(screen.getByText(/^Could not load scorer registrations: Service unavailable/)).toBeInTheDocument()
  })

  it('reports an unreadable scorer record separately from a run that recorded none', async () => {
    const user = userEvent.setup()
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{ ...RUN, scorer: null, scorer_error: 'children: Input should be a valid dictionary' }],
      pagination: { limit: 25, has_more: false },
    })
    renderHistory()

    const cell = await screen.findByTestId('scenario-history-scorer-run-1')
    expect(cell).toHaveTextContent(/^Invalid scorer record$/)
    expect(screen.getByText('Completed')).toBeInTheDocument()
    await user.hover(within(cell).getByText('Invalid scorer record'))
    expect(await screen.findByText('children: Input should be a valid dictionary')).toBeInTheDocument()
  })

  it('does not display queue wait as execution elapsed time', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{
        ...RUN,
        status: 'QUEUED',
        started_at: null,
        completed_at: null,
      }],
      pagination: { limit: 25, has_more: false },
    })

    renderHistory()

    expect(await screen.findByText('Not started')).toBeInTheDocument()
    expect(screen.getByText('2 attacks planned')).toBeInTheDocument()
    expect(screen.queryByText(/\d+(?:s|m|h).*(?:elapsed|in progress)$/)).not.toBeInTheDocument()
  })

  it('shows truthful in-progress attack counts when the planned total is unknown', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{
        ...RUN,
        status: 'IN_PROGRESS',
        completed_at: null,
        planned_total_available: false,
        total_attacks: null,
        completed_attacks: 3,
      }],
      pagination: { limit: 25, has_more: false },
    })

    renderHistory()

    expect(await screen.findByText('3 complete / total unknown')).toBeInTheDocument()
  })

  it('shows the active run and queue order in the State column while preserving terminal states', async () => {
    const activeRun = {
      ...RUN,
      scenario_result_id: 'active-run',
      status: 'QUEUED' as const,
      completed_attacks: 1,
      completed_at: null,
    }
    const firstQueuedRun = {
      ...RUN,
      scenario_result_id: 'queued-run-1',
      status: 'QUEUED' as const,
      started_at: null,
      completed_at: null,
    }
    const secondQueuedRun = {
      ...firstQueuedRun,
      scenario_result_id: 'queued-run-2',
    }
    const terminalRun = {
      ...RUN,
      scenario_result_id: 'failed-run',
      status: 'FAILED' as const,
    }
    mockUseScenarioQueue.mockReturnValue({
      snapshot: {
        revision: 4,
        snapshot_at: '2026-01-01T00:00:00Z',
        active: {
          scenario_result_id: 'active-run',
          scenario_name: 'RedTeamScenario',
          scenario_registry_name: 'foundry.red_team',
          created_at: RUN.created_at,
          enqueued_at: RUN.created_at,
          started_at: RUN.started_at,
          state: 'IN_PROGRESS',
        },
        queued: [
          {
            scenario_result_id: 'queued-run-1',
            scenario_name: 'RedTeamScenario',
            scenario_registry_name: 'foundry.red_team',
            created_at: RUN.created_at,
            enqueued_at: RUN.created_at,
            state: 'QUEUED',
            position: 1,
          },
          {
            scenario_result_id: 'queued-run-2',
            scenario_name: 'RedTeamScenario',
            scenario_registry_name: 'foundry.red_team',
            created_at: RUN.created_at,
            enqueued_at: RUN.created_at,
            state: 'QUEUED',
            position: 2,
          },
          {
            scenario_result_id: 'failed-run',
            scenario_name: 'RedTeamScenario',
            scenario_registry_name: 'foundry.red_team',
            created_at: RUN.created_at,
            enqueued_at: RUN.created_at,
            state: 'QUEUED',
            position: 3,
          },
        ],
      },
      loading: false,
      stale: false,
      error: null,
      retry: jest.fn(),
    })
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [activeRun, firstQueuedRun, secondQueuedRun, terminalRun],
      pagination: { limit: 25, has_more: false },
    })

    renderHistory()

    const activeRow = await screen.findByTestId('scenario-history-row-active-run')
    expect(within(activeRow).getByText('In progress')).toBeInTheDocument()
    expect(within(activeRow).getByText('1/2 attacks complete')).toBeInTheDocument()
    expect(within(screen.getByTestId('scenario-history-row-queued-run-1')).getByText('Queued 1st'))
      .toBeInTheDocument()
    expect(within(screen.getByTestId('scenario-history-row-queued-run-2')).getByText('Queued 2nd'))
      .toBeInTheDocument()
    expect(within(screen.getByTestId('scenario-history-row-failed-run')).getByText('Failed'))
      .toBeInTheDocument()
    expect(screen.queryByText('Queued 3rd')).not.toBeInTheDocument()
    expect(screen.queryByTestId('scenario-queue')).not.toBeInTheDocument()
  })

  it('refreshes persisted run state when the queue revision changes', async () => {
    const inProgressRun = {
      ...RUN,
      status: 'IN_PROGRESS' as const,
      completed_at: null,
    }
    mockUseScenarioQueue.mockReturnValue({
      snapshot: {
        revision: 4,
        snapshot_at: '2026-01-01T00:00:00Z',
        active: {
          scenario_result_id: RUN.scenario_result_id,
          scenario_name: RUN.scenario_name,
          scenario_registry_name: RUN.scenario_registry_name,
          created_at: RUN.created_at,
          enqueued_at: RUN.created_at,
          started_at: RUN.started_at,
          state: 'IN_PROGRESS',
        },
        queued: [],
      },
      loading: false,
      stale: false,
      error: null,
      retry: jest.fn(),
    })
    mockedScenariosApi.listRuns
      .mockResolvedValueOnce({
        items: [inProgressRun],
        pagination: { limit: 25, has_more: false },
      })
      .mockResolvedValueOnce({
        items: [RUN],
        pagination: { limit: 25, has_more: false },
      })

    const history = renderHistory()
    expect(await screen.findByText('In progress')).toBeInTheDocument()

    mockUseScenarioQueue.mockReturnValue({
      snapshot: {
        revision: 5,
        snapshot_at: '2026-01-01T00:01:00Z',
        active: null,
        queued: [],
      },
      loading: false,
      stale: false,
      error: null,
      retry: jest.fn(),
    })
    history.rerender(
      <FluentProvider theme={webLightTheme}>
        <main>
          <ScenarioHistory {...defaultProps} />
        </main>
      </FluentProvider>,
    )

    expect(await screen.findByText('Completed')).toBeInTheDocument()
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
  })

  it('does not display queue wait for a terminal run that never started', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [{
        ...RUN,
        status: 'CANCELLED',
        started_at: null,
      }],
      pagination: { limit: 25, has_more: false },
    })

    renderHistory()

    expect(await screen.findByText('Execution time unavailable')).toBeInTheDocument()
    expect(screen.queryByText(/\d+(?:s|m|h).*(?:elapsed|in progress)$/)).not.toBeInTheDocument()
  })

  it('isolates option-loading failures from the primary history request', async () => {
    mockedScenariosApi.listCatalog.mockRejectedValueOnce(new Error('catalog unavailable'))
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [RUN],
      pagination: { limit: 25, has_more: false },
    })
    renderHistory()

    expect(await screen.findByTestId('scenario-history-table')).toBeInTheDocument()
    expect(screen.getByText('catalog unavailable')).toBeInTheDocument()
  })

  it('shows request errors and recovers automatically without a Retry control', async () => {
    mockedScenariosApi.listRuns
      .mockRejectedValueOnce(new Error('history unavailable'))
      .mockResolvedValueOnce({
        items: [RUN],
        pagination: { limit: 25, has_more: false },
      })
    renderHistory()

    expect(await screen.findByText('history unavailable')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument()
    await advanceAutoRefresh()
    expect(await screen.findByTestId('scenario-history-table')).toBeInTheDocument()
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
  })

  it('backs off automatic refreshes while history reads keep failing', async () => {
    mockedScenariosApi.listRuns.mockRejectedValue(new Error('history unavailable'))
    renderHistory()
    expect(await screen.findByText('history unavailable')).toBeInTheDocument()

    await advanceAutoRefresh()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2))
    await advanceAutoRefresh()
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
    await advanceAutoRefresh()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3))
  })

  it('does not grow the backoff while a slow retry is still pending', async () => {
    mockedScenariosApi.listRuns.mockRejectedValueOnce(new Error('history unavailable'))
    renderHistory()
    expect(await screen.findByText('history unavailable')).toBeInTheDocument()
    const slowRetry = deferred<ScenarioRunListResponse>()
    mockedScenariosApi.listRuns.mockReturnValueOnce(slowRetry.promise)
    mockedScenariosApi.listRuns.mockRejectedValue(new Error('history unavailable'))

    await advanceAutoRefresh()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2))
    for (let interval = 0; interval < 3; interval += 1) await advanceAutoRefresh()
    await act(async () => { slowRetry.reject(new Error('history unavailable')) })

    // One retry has run, so the next one is due two intervals after the slow read settles.
    await advanceAutoRefresh()
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
    await advanceAutoRefresh()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3))
  })

  it('leaves the next read to the backoff when the queue changes after a failed read', async () => {
    mockedScenariosApi.listRuns.mockRejectedValue(new Error('history unavailable'))
    const history = renderHistory()
    expect(await screen.findByText('history unavailable')).toBeInTheDocument()

    mockUseScenarioQueue.mockReturnValue({
      snapshot: { revision: 1, snapshot_at: '2026-01-01T00:01:00Z', active: null, queued: [] },
      loading: false, stale: false, error: null, retry: mockQueueRetry,
    })
    history.rerender(
      <FluentProvider theme={webLightTheme}>
        <main>
          <ScenarioHistory {...defaultProps} />
        </main>
      </FluentProvider>,
    )
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(1)
  })

  it('distinguishes unfiltered and filtered empty states', async () => {
    const user = userEvent.setup()
    const onNavigate = jest.fn()
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [],
      pagination: { limit: 25, has_more: false },
    })
    const first = renderHistory({ ...defaultProps, onNavigate })

    expect(await screen.findByText(/launch a scenario/i)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Browse scenarios' }))
    expect(onNavigate).toHaveBeenCalledWith('scenarios')
    first.unmount()

    renderHistory({
      ...defaultProps,
      filters: { ...DEFAULT_SCENARIO_HISTORY_FILTERS, statuses: ['FAILED'] },
    })
    expect(await screen.findByText('Try adjusting your filters.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Browse scenarios' })).not.toBeInTheDocument()
  })

  it('enables the single reset icon only when filters are active', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [RUN], pagination: { limit: 25, has_more: false },
    })
    const history = renderHistory()
    await screen.findByRole('table', { name: 'Scanner history' })
    expect(screen.getByRole('button', { name: 'Reset all filters' })).toHaveAttribute('aria-disabled', 'true')

    history.rerender(
      <FluentProvider theme={webLightTheme}>
        <ScenarioHistory
          {...defaultProps}
          filters={{ ...DEFAULT_SCENARIO_HISTORY_FILTERS, statuses: ['FAILED'] }}
        />
      </FluentProvider>,
    )

    await screen.findByRole('table', { name: 'Scanner history' })
    expect(screen.getByRole('button', { name: 'Reset all filters' })).not.toHaveAttribute('aria-disabled')
  })

  it('requests QUEUED runs from a QUEUED-only URL filter', async () => {
    mockedScenariosApi.listRuns.mockResolvedValue({
      items: [],
      pagination: { limit: 25, has_more: false },
    })
    renderHistory({
      ...defaultProps,
      filters: scenarioHistoryFiltersFromSearchParams(new URLSearchParams('status=QUEUED')),
    })

    await screen.findByTestId('scenario-history-empty')
    expect(mockedScenariosApi.listRuns).toHaveBeenCalledWith(
      expect.objectContaining({ run_statuses: ['QUEUED'] }),
    )
  })

  it('serializes filters, paginates by cursor, and refreshes from the first page', async () => {
    const user = userEvent.setup()
    const nextPage = deferred<ScenarioRunListResponse>()
    const filteredPage = deferred<ScenarioRunListResponse>()
    const filters: ScenarioHistoryFilters = {
      ...DEFAULT_SCENARIO_HISTORY_FILTERS,
      scenarioNames: ['foundry.red_team'],
      statuses: ['IN_PROGRESS', 'FAILED'],
      operator: ['alice'],
      operationId: ['id-nightly'],
      otherLabels: ['team:safety'],
    }
    const firstPageRequest = {
      limit: 25,
      cursor: undefined,
      scenario_names: ['foundry.red_team'],
      run_statuses: ['IN_PROGRESS', 'FAILED'],
      label: ['operator:alice', 'team:safety'],
      operation_id: ['id-nightly'],
    }
    mockedScenariosApi.listRuns
      .mockResolvedValueOnce({
        items: [RUN],
        pagination: { limit: 25, has_more: true, next_cursor: 'next-page' },
      })
      .mockReturnValueOnce(nextPage.promise)
      .mockReturnValueOnce(filteredPage.promise)
      .mockResolvedValue({
        items: [{ ...RUN, scenario_result_id: 'refreshed-run' }],
        pagination: { limit: 25, has_more: false },
      })
    const history = renderHistory({ ...defaultProps, filters })

    await screen.findByTestId('scenario-history-table')
    expect(mockedScenariosApi.listRuns).toHaveBeenNthCalledWith(1, firstPageRequest)
    expect(screen.getByTestId('scenario-operation-filter')).toHaveValue('Nightly')

    await user.click(screen.getByRole('button', { name: 'Next' }))
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenNthCalledWith(
      2,
      { ...firstPageRequest, cursor: 'next-page' },
    ))
    expect(screen.getByText('Loading scanner history...')).toBeVisible()
    expect(screen.queryByText('Page 1')).not.toBeInTheDocument()
    expect(screen.queryByText('Page 2')).not.toBeInTheDocument()

    nextPage.resolve({
      items: [{ ...RUN, scenario_result_id: 'run-2' }],
      pagination: { limit: 25, has_more: false },
    })
    expect(await screen.findByText('Page 2')).toBeVisible()
    expect(screen.getByTestId('scenario-history-row-run-2')).toBeInTheDocument()

    history.rerender(
      <FluentProvider theme={webLightTheme}>
        <main>
          <ScenarioHistory
            {...defaultProps}
            filters={{
              ...filters,
              statuses: ['COMPLETED'],
            }}
          />
        </main>
      </FluentProvider>,
    )
    const filteredRequest = { ...firstPageRequest, run_statuses: ['COMPLETED'] }
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenNthCalledWith(
      3,
      filteredRequest,
    ))
    expect(screen.getByText('Loading scanner history...')).toBeVisible()
    expect(screen.queryByText('Page 2')).not.toBeInTheDocument()
    await act(async () => {
      filteredPage.resolve({
        items: [RUN],
        pagination: { limit: 25, has_more: false },
      })
    })
    expect(await screen.findByText('Page 1')).toBeVisible()

    await advanceAutoRefresh()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenNthCalledWith(
      4,
      filteredRequest,
    ))
    expect(await screen.findByTestId('scenario-history-row-refreshed-run')).toBeInTheDocument()
    expect(screen.getByText('Page 1')).toBeVisible()
    expect(screen.getByTestId('scenario-operation-filter')).toHaveValue('Nightly')
  })

  it('hides stale pagination while changed filters are loading', async () => {
    let resolveFilteredRequest: ((value: Awaited<ReturnType<typeof scenariosApi.listRuns>>) => void) | undefined
    mockedScenariosApi.listRuns
      .mockResolvedValueOnce({
        items: [RUN],
        pagination: { limit: 25, has_more: true, next_cursor: 'stale-cursor' },
      })
      .mockImplementationOnce(() => new Promise((resolve) => {
        resolveFilteredRequest = resolve
      }))

    const history = renderHistory()
    expect(await screen.findByRole('button', { name: 'Next' })).toBeEnabled()

    history.rerender(
      <FluentProvider theme={webLightTheme}>
        <main>
          <ScenarioHistory
            {...defaultProps}
            filters={{ ...DEFAULT_SCENARIO_HISTORY_FILTERS, statuses: ['FAILED'] }}
          />
        </main>
      </FluentProvider>,
    )

    expect(screen.queryByRole('button', { name: 'Next' })).not.toBeInTheDocument()
    expect(screen.getByText('Loading scanner history...')).toBeInTheDocument()
    await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2))
    expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(
      expect.objectContaining({ cursor: undefined, run_statuses: ['FAILED'] }),
    )

    await act(async () => {
      resolveFilteredRequest?.({
        items: [RUN],
        pagination: { limit: 25, has_more: false },
      })
    })
    expect(await screen.findByTestId('scenario-history-table')).toBeInTheDocument()
    expect(mockedScenariosApi.listCatalog).toHaveBeenCalledTimes(1)
  })

  describe('pagination across filter visits', () => {
    const FILTERS_A = { ...DEFAULT_SCENARIO_HISTORY_FILTERS }
    const FILTERS_B = { ...DEFAULT_SCENARIO_HISTORY_FILTERS, statuses: ['FAILED' as const] }
    const PAGE_TWO_RUN: ScenarioRunListItem = { ...RUN, scenario_result_id: 'run-2' }
    const FILTERED_RUN: ScenarioRunListItem = { ...RUN, scenario_result_id: 'run-b', status: 'FAILED' }

    type ListRunsParams = Parameters<typeof scenariosApi.listRuns>[0]

    function mockListRuns({ pendingFiltered = false } = {}) {
      mockedScenariosApi.listRuns.mockImplementation((params: ListRunsParams = {}) => {
        if (params.run_statuses?.includes('FAILED')) {
          if (pendingFiltered) return new Promise<ScenarioRunListResponse>(() => {})
          return Promise.resolve({ items: [FILTERED_RUN], pagination: { limit: 25, has_more: false } })
        }
        if (params.cursor === 'a-page-2') {
          return Promise.resolve({ items: [PAGE_TWO_RUN], pagination: { limit: 25, has_more: false } })
        }
        return Promise.resolve({
          items: [RUN],
          pagination: { limit: 25, has_more: true, next_cursor: 'a-page-2' },
        })
      })
    }

    function renderWithFilters(filters: typeof FILTERS_A) {
      return (
        <FluentProvider theme={webLightTheme}>
          <main>
            <ScenarioHistory {...defaultProps} filters={filters} />
          </main>
        </FluentProvider>
      )
    }

    async function openPageTwo(user: ReturnType<typeof userEvent.setup>) {
      await screen.findByTestId('scenario-history-row-run-1')
      expect(screen.getByText('Page 1')).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'First' })).toBeDisabled()
      await user.click(screen.getByRole('button', { name: 'Next' }))
      expect(await screen.findByTestId('scenario-history-row-run-2')).toBeInTheDocument()
      expect(screen.getByText('Page 2')).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'First' })).toBeEnabled()
    }

    async function expectFirstPageOfA() {
      expect(await screen.findByTestId('scenario-history-row-run-1')).toBeInTheDocument()
      expect(screen.queryByTestId('scenario-history-row-run-2')).not.toBeInTheDocument()
      expect(screen.getByText('Page 1')).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'First' })).toBeDisabled()
      const lastCall = mockedScenariosApi.listRuns.mock.calls.at(-1)?.[0]
      expect(lastCall).toEqual(expect.objectContaining({ cursor: undefined, run_statuses: undefined }))
    }

    it('retains the current page during a quiet refresh failure and resets on the next filter visit', async () => {
      const user = userEvent.setup()
      mockListRuns()
      const history = render(renderWithFilters(FILTERS_A))
      await openPageTwo(user)

      const refresh = deferred<ScenarioRunListResponse>()
      mockedScenariosApi.listRuns.mockReturnValueOnce(refresh.promise)
      await advanceAutoRefresh()
      expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: 'a-page-2' }),
      )
      expect(screen.getByTestId('scenario-history-row-run-2')).toBeInTheDocument()
      expect(screen.getByText('Page 2')).toBeInTheDocument()
      expect(screen.queryByText('Loading scanner history...')).not.toBeInTheDocument()

      await act(async () => { refresh.reject(new Error('Refresh unavailable')) })
      expect(screen.getByText('Refresh unavailable')).toBeInTheDocument()
      expect(screen.getByTestId('scenario-history-row-run-2')).toBeInTheDocument()
      expect(screen.getByText('Page 2')).toBeInTheDocument()

      history.rerender(renderWithFilters(FILTERS_B))
      expect(screen.getByText('Loading scanner history...')).toBeInTheDocument()
      expect(await screen.findByTestId('scenario-history-row-run-b')).toBeInTheDocument()
      expect(screen.getByText('Page 1')).toBeInTheDocument()
      history.rerender(renderWithFilters(FILTERS_A))
      await expectFirstPageOfA()
    })

    it('waits for the pending page before reloading it for a queue update', async () => {
      const user = userEvent.setup()
      mockListRuns()
      const history = render(renderWithFilters(FILTERS_A))
      await screen.findByTestId('scenario-history-row-run-1')
      const nextPage = deferred<ScenarioRunListResponse>()
      const reloadedPage = deferred<ScenarioRunListResponse>()
      mockedScenariosApi.listRuns
        .mockReturnValueOnce(nextPage.promise)
        .mockReturnValueOnce(reloadedPage.promise)
      await user.click(screen.getByRole('button', { name: 'Next' }))

      mockUseScenarioQueue.mockReturnValue({
        snapshot: { revision: 1, snapshot_at: '2026-01-01T00:01:00Z', active: null, queued: [] },
        loading: false, stale: false, error: null, retry: mockQueueRetry,
      })
      history.rerender(renderWithFilters(FILTERS_A))
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
      expect(screen.getByText('Loading scanner history...')).toBeInTheDocument()
      expect(screen.queryByTestId('scenario-history-row-run-1')).not.toBeInTheDocument()

      await act(async () => {
        nextPage.resolve({ items: [RUN], pagination: { limit: 25, has_more: false } })
      })
      await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3))
      expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: 'a-page-2' }),
      )
      expect(screen.getByText('Page 2')).toBeInTheDocument()
      await act(async () => {
        reloadedPage.resolve({ items: [PAGE_TWO_RUN], pagination: { limit: 25, has_more: false } })
      })
      expect(screen.getByTestId('scenario-history-row-run-2')).toBeInTheDocument()
      expect(screen.getByText('Page 2')).toBeInTheDocument()
    })

    it('keeps the page label and First button in sync with rows during first/next navigation', async () => {
      const user = userEvent.setup()
      mockListRuns()
      renderHistory()

      await openPageTwo(user)
      expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: 'a-page-2' }),
      )

      await user.click(screen.getByRole('button', { name: 'First' }))
      await expectFirstPageOfA()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3)
    })

    it('starts A on the first page again after an A-to-B-to-A change once B has loaded', async () => {
      const user = userEvent.setup()
      mockListRuns()
      const history = render(renderWithFilters(FILTERS_A))
      await openPageTwo(user)

      history.rerender(renderWithFilters(FILTERS_B))
      expect(await screen.findByTestId('scenario-history-row-run-b')).toBeInTheDocument()
      expect(screen.getByText('Page 1')).toBeInTheDocument()
      expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: undefined, run_statuses: ['FAILED'] }),
      )

      history.rerender(renderWithFilters(FILTERS_A))
      await expectFirstPageOfA()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(4)
    })

    it('starts A on the first page again after an A-to-B-to-A change while B is still loading', async () => {
      const user = userEvent.setup()
      mockListRuns({ pendingFiltered: true })
      const history = render(renderWithFilters(FILTERS_A))
      await openPageTwo(user)

      history.rerender(renderWithFilters(FILTERS_B))
      expect(screen.getByText('Loading scanner history...')).toBeInTheDocument()
      await waitFor(() => expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3))

      history.rerender(renderWithFilters(FILTERS_A))
      await expectFirstPageOfA()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(4)
    })
  })

  describe('runtime changes', () => {
    const history = () => (
      <FluentProvider theme={webLightTheme}>
        <main>
          <ScenarioHistory {...defaultProps} />
        </main>
      </FluentProvider>
    )
    const emptyPage: ScenarioRunListResponse = { items: [], pagination: { limit: 25, has_more: false } }

    it('waits for the runtime before loading runs and filter options', async () => {
      runtimeReady = false
      mockedScenariosApi.listRuns.mockResolvedValue({ items: [RUN], pagination: { limit: 25, has_more: false } })
      const view = render(history())
      await advanceAutoRefresh()

      expect(mockedScenariosApi.listRuns).not.toHaveBeenCalled()
      expect(mockedScenariosApi.listCatalog).not.toHaveBeenCalled()
      expect(mockedLabelsApi.getLabels).not.toHaveBeenCalled()
      expect(mockedOperationsApi.list).not.toHaveBeenCalled()
      expect(screen.getByText('Loading scanner history...')).toBeInTheDocument()

      runtimeReady = true
      runtimeGeneration = 'gen-1'
      view.rerender(history())

      expect(await screen.findByTestId('scenario-history-row-run-1')).toBeInTheDocument()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(1)
      expect(mockedScenariosApi.listCatalog).toHaveBeenCalledTimes(1)
      expect(mockedLabelsApi.getLabels).toHaveBeenCalledTimes(1)
      expect(mockedOperationsApi.list).toHaveBeenCalledTimes(1)
    })

    it('clears populated filter choices until the new runtime options finish loading', async () => {
      const user = userEvent.setup()
      runtimeGeneration = 'gen-1'
      mockedScenariosApi.listRuns.mockResolvedValue(emptyPage)
      const view = render(history())
      const choices = [
        ['Registered scenario', 'Foundry.red team', 'Next.scenario'],
        ['Operator', 'Alice', 'Bob'],
        ['Operation', 'Nightly', 'Weekly'],
        ['Other labels', 'Team:safety', 'Team:security'],
      ] as const
      for (const [label, previous] of choices) {
        await user.click(screen.getByRole('combobox', { name: label, exact: true }))
        expect(await screen.findByRole('menuitemcheckbox', { name: previous, exact: true })).toBeInTheDocument()
        await user.keyboard('{Escape}')
      }

      const catalog = deferred<Awaited<ReturnType<typeof scenariosApi.listCatalog>>>()
      const labels = deferred<Awaited<ReturnType<typeof labelsApi.getLabels>>>()
      const operations = deferred<Awaited<ReturnType<typeof operationsApi.list>>>()
      mockedScenariosApi.listCatalog.mockReturnValueOnce(catalog.promise)
      mockedLabelsApi.getLabels.mockReturnValueOnce(labels.promise)
      mockedOperationsApi.list.mockReturnValueOnce(operations.promise)
      runtimeGeneration = 'gen-2'
      view.rerender(history())

      for (const [label, previous] of choices) {
        await user.click(screen.getByRole('combobox', { name: label, exact: true }))
        expect(screen.queryByRole('menuitemcheckbox', { name: previous, exact: true })).not.toBeInTheDocument()
        await user.keyboard('{Escape}')
      }

      await act(async () => {
        catalog.resolve({
          items: [makeScenario({ scenario_name: 'next.scenario' })],
          pagination: { limit: 100, has_more: false },
        })
        labels.resolve({ source: 'scenarios', labels: { operator: ['bob'], team: ['security'] } })
        operations.resolve({
          items: [{ id: 'id-weekly', name: 'Weekly', created_at: RUN.created_at, finding_counts: {} }],
        })
      })

      for (const [label, previous, next] of choices) {
        await user.click(screen.getByRole('combobox', { name: label, exact: true }))
        expect(await screen.findByRole('menuitemcheckbox', { name: next, exact: true })).toBeInTheDocument()
        expect(screen.queryByRole('menuitemcheckbox', { name: previous, exact: true })).not.toBeInTheDocument()
        await user.keyboard('{Escape}')
      }
    })

    it('clears errors from the previous runtime and reloads the first page once the new one is ready', async () => {
      runtimeGeneration = 'gen-1'
      mockedScenariosApi.listRuns.mockRejectedValueOnce(new Error('Old runtime history error'))
      mockedLabelsApi.getLabels.mockRejectedValueOnce(new Error('Old runtime options error'))
      const view = render(history())
      expect(await screen.findByText('Old runtime history error')).toBeInTheDocument()
      expect(await screen.findByText('Old runtime options error')).toBeInTheDocument()

      runtimeReady = false
      runtimeGeneration = 'gen-2'
      view.rerender(history())

      expect(screen.queryByText('Old runtime history error')).not.toBeInTheDocument()
      expect(screen.queryByText('Old runtime options error')).not.toBeInTheDocument()
      await advanceAutoRefresh()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(1)
      expect(mockedLabelsApi.getLabels).toHaveBeenCalledTimes(1)

      mockedScenariosApi.listRuns.mockResolvedValueOnce({ items: [RUN], pagination: { limit: 25, has_more: false } })
      runtimeReady = true
      view.rerender(history())

      expect(await screen.findByTestId('scenario-history-row-run-1')).toBeInTheDocument()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
      expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(expect.objectContaining({ cursor: undefined }))
      expect(mockedLabelsApi.getLabels).toHaveBeenCalledTimes(2)
    })

    it('reloads for a new runtime and ignores a late response from the previous one', async () => {
      runtimeGeneration = 'gen-1'
      const oldPage = deferred<ScenarioRunListResponse>()
      mockedScenariosApi.listRuns.mockReturnValueOnce(oldPage.promise).mockResolvedValueOnce(emptyPage)
      const view = render(history())
      await act(async () => {})
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(1)

      runtimeGeneration = 'gen-2'
      view.rerender(history())
      await act(async () => {})
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
      expect(mockedLabelsApi.getLabels).toHaveBeenCalledTimes(2)
      await act(async () => {
        oldPage.resolve({ items: [RUN], pagination: { limit: 25, has_more: false } })
        await oldPage.promise
      })

      expect(await screen.findByTestId('scenario-history-empty')).toBeInTheDocument()
      expect(screen.queryByTestId('scenario-history-row-run-1')).not.toBeInTheDocument()
    })

    it('keeps the current page when the reload after an interruption fails', async () => {
      const user = userEvent.setup()
      runtimeGeneration = 'gen-1'
      mockedScenariosApi.listRuns
        .mockResolvedValueOnce({ items: [RUN], pagination: { limit: 25, has_more: true, next_cursor: 'page-2' } })
        .mockResolvedValueOnce({
          items: [{ ...RUN, scenario_result_id: 'run-2' }], pagination: { limit: 25, has_more: false },
        })
        .mockRejectedValueOnce(new Error('history unavailable'))
      const view = render(history())
      await screen.findByTestId('scenario-history-row-run-1')
      await user.click(screen.getByRole('button', { name: 'Next' }))
      await screen.findByTestId('scenario-history-row-run-2')

      runtimeReady = false
      view.rerender(history())
      runtimeReady = true
      view.rerender(history())

      expect(await screen.findByText('history unavailable')).toBeInTheDocument()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3)
      expect(mockedScenariosApi.listRuns).toHaveBeenLastCalledWith(expect.objectContaining({ cursor: 'page-2' }))
      expect(screen.getByTestId('scenario-history-row-run-2')).toBeInTheDocument()
      expect(screen.getByText('Page 2')).toBeInTheDocument()
    })

    it('reloads for a queue update that arrives during the reload after an interruption', async () => {
      runtimeGeneration = 'gen-1'
      const reload = deferred<ScenarioRunListResponse>()
      mockedScenariosApi.listRuns
        .mockResolvedValueOnce(emptyPage)
        .mockReturnValueOnce(reload.promise)
        .mockResolvedValueOnce({ items: [RUN], pagination: { limit: 25, has_more: false } })
      const view = render(history())
      await screen.findByTestId('scenario-history-empty')

      runtimeReady = false
      view.rerender(history())
      runtimeReady = true
      view.rerender(history())
      mockUseScenarioQueue.mockReturnValue({
        snapshot: { revision: 1, snapshot_at: '2026-01-01T00:01:00Z', active: null, queued: [] },
        loading: false, stale: false, error: null, retry: mockQueueRetry,
      })
      view.rerender(history())
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)
      await act(async () => { reload.resolve(emptyPage) })

      expect(await screen.findByTestId('scenario-history-row-run-1')).toBeInTheDocument()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3)
    })

    it('does not grow the backoff while the runtime is unavailable', async () => {
      runtimeGeneration = 'gen-1'
      mockedScenariosApi.listRuns.mockRejectedValue(new Error('history unavailable'))
      const view = render(history())
      expect(await screen.findByText('history unavailable')).toBeInTheDocument()

      runtimeReady = false
      view.rerender(history())
      await advanceAutoRefresh()
      await advanceAutoRefresh()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(1)
      runtimeReady = true
      view.rerender(history())
      await act(async () => {})
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(2)

      // No retry ran in between, so the next one is due after a single interval.
      await advanceAutoRefresh()
      expect(mockedScenariosApi.listRuns).toHaveBeenCalledTimes(3)
    })
  })
})

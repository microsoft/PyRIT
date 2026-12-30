import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import type { ReactElement } from 'react'
import { createMemoryRouter, MemoryRouter, Route, RouterProvider, Routes, useLocation } from 'react-router'

import { attacksApi, operationsApi, scenariosApi } from '@/services/api'
import { useRuntime } from '@/hooks/useRuntime'
import { ThemeProvider } from '@/hooks/useTheme'
import { UserPreferencesProvider } from '@/hooks/useUserPreferences'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'
import { deferred } from '@/test-utils/deferred'
import { findRemovalConfirmation, pick } from '@/test-utils/findingDialog'
import { makeTarget } from '@/test-utils/targetFixtures'
import { CONTOSO_FINDING_FIELDS, DEFAULT_FINDING_FIELDS_FIXTURE } from '@/test-utils/findingFieldsFixtures'
import type {
  AttackSummary, Finding, FindingFields, FindingListItem, FindingListResponse, FindingValueRow, Operation, OperationDetail,
  OperationUpdate, ScenarioRunListItem,
} from '@/types'
import { installRouterTestRequest } from '@/test-utils/routerRequest'
import OperationDetailPage from './OperationDetailPage'

jest.mock('@/services/api', () => ({
  operationsApi: {
    get: jest.fn(), update: jest.fn(), delete: jest.fn(), listFindings: jest.fn(), createFinding: jest.fn(),
    updateFinding: jest.fn(), deleteFinding: jest.fn(), replaceFindingPaths: jest.fn(),
    listFindingEvidence: jest.fn(), detachFindingEvidence: jest.fn(),
    getFindingFields: jest.fn(), exportFindings: jest.fn(),
  },
  attacksApi: { listAttacks: jest.fn() },
  scenariosApi: { listRuns: jest.fn() },
}))
jest.mock('@/hooks/useRuntime', () => ({ ...jest.requireActual('@/hooks/useRuntime'), useRuntime: jest.fn() }))
jest.mock('@/hooks/useScenarioQueue', () => ({
  useScenarioQueue: () => ({ snapshot: null, loading: false, stale: false, error: null, retry: () => undefined }),
}))

const SAVED: Operation = { id: 'op-1', name: 'Red team / α%', created_at: '2026-10-06T20:00:00Z' }
const OPERATION: OperationDetail = {
  ...SAVED, finding_counts: {}, usage: { findings: 0, attacks: 0, scenario_runs: 0 },
  attack_outcome_counts: {}, scenarios: [],
}
const FINDING: FindingListItem = {
  version: 1,
  id: 'finding-1', operation_id: 'op-1', title: 'Human assessment',
  severity: 'informational', field_values: {}, created_at: '2026-10-06T20:00:00Z', evidence_count: 0,
  rows: [], retired: [], parent_finding_id: null, demonstrated: true, paths: [], child_count: 0,
}

function row(key: string, label: string, value: string, extra: Partial<FindingValueRow> = {}): FindingValueRow {
  return { key, label, value, multiline: false, ...extra }
}

/** The label/value pairs of a description list, in the order a screen reader announces them. */
function describedValues(container: HTMLElement): Array<[string | null, string | null]> {
  const terms = within(container).getAllByRole('term')
  const definitions = within(container).getAllByRole('definition')
  expect(definitions).toHaveLength(terms.length)
  return terms.map((term, index) => [term.textContent, definitions[index].textContent])
}
const EMPTY = { items: [], has_more: false, next_offset: null }
const NOT_FOUND = { isAxiosError: true, response: { status: 404, data: { detail: 'missing' } } }
const conflict = (detail: object) => ({ isAxiosError: true, response: { status: 409, data: { detail } } })

function operationRoutes(route: string, onOperationChanged?: () => void): ReactElement {
  return (
    <MemoryRouter initialEntries={[route]}>
      <Routes>
        <Route path="/operations" element={<h1>Operations list</h1>} />
        <Route path="/operations/:operationId"
          element={<OperationDetailPage onOperationChanged={onOperationChanged} />} />
      </Routes>
    </MemoryRouter>
  )
}

/** Renders the page and returns a function that renders it again, as a context change would. */
function renderPage(route = '/operations/op-1', onOperationChanged?: () => void): () => void {
  // A new element each time, so React renders the page again instead of keeping the previous output.
  const page = () => (
    <FluentProvider theme={webLightTheme}>{operationRoutes(route, onOperationChanged)}</FluentProvider>
  )
  const { rerender } = render(page())
  return () => { rerender(page()) }
}

/** Answers the next save with these changes, and the reads after it. */
function mockSavedEdit(changes: OperationUpdate): void {
  jest.mocked(operationsApi.update).mockResolvedValueOnce({ ...SAVED, ...changes })
  jest.mocked(operationsApi.get).mockResolvedValue({ ...OPERATION, ...changes })
}

beforeEach(() => {
  jest.clearAllMocks()
  jest.mocked(useRuntime).mockReturnValue({ ready: true, state: 'ready', generation: 'one' })
  jest.mocked(operationsApi.getFindingFields).mockResolvedValue(DEFAULT_FINDING_FIELDS_FIXTURE)
  jest.mocked(operationsApi.get).mockResolvedValue(OPERATION)
  jest.mocked(operationsApi.listFindings).mockResolvedValue(EMPTY)
  jest.mocked(operationsApi.createFinding).mockResolvedValue(FINDING)
  jest.mocked(operationsApi.updateFinding).mockResolvedValue(FINDING)
  jest.mocked(operationsApi.deleteFinding).mockResolvedValue(undefined)
  jest.mocked(operationsApi.listFindingEvidence).mockResolvedValue(EMPTY)
  jest.mocked(operationsApi.detachFindingEvidence).mockResolvedValue(undefined)
  jest.mocked(attacksApi.listAttacks).mockResolvedValue({ items: [], pagination: { limit: 5, has_more: false } })
  jest.mocked(scenariosApi.listRuns).mockResolvedValue({ items: [], pagination: { limit: 5, has_more: false } })
})

it('renames the operation and edits its description, keeping the draft after a failed or conflicting save', async () => {
  const user = userEvent.setup()
  const onOperationChanged = jest.fn()
  renderPage(undefined, onOperationChanged)
  await user.click(await screen.findByRole('button', { name: 'Edit' }))
  let dialog = screen.getByRole('dialog', { name: 'Edit operation' })
  const name = within(dialog).getByRole('textbox', { name: 'Name' })
  expect(name).toHaveValue(OPERATION.name)
  expect(within(dialog).getByRole('textbox', { name: 'Description' })).toHaveValue('')
  await user.clear(name)
  await user.type(name, 'Engagement')
  await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'Web app only')
  jest.mocked(operationsApi.update).mockRejectedValueOnce(new Error('Storage unavailable'))
  await user.click(within(dialog).getByRole('button', { name: 'Save operation' }))
  expect(await within(dialog).findByText(/Could not save operation: Storage unavailable/)).toBeInTheDocument()
  jest.mocked(operationsApi.update).mockRejectedValueOnce(conflict({
    message: 'taken', operation: { id: 'op-2', name: 'ENGAGEMENT', created_at: SAVED.created_at },
  }))
  await user.click(within(dialog).getByRole('button', { name: 'Save operation' }))
  expect(await within(dialog).findByText(/Another operation is already named “ENGAGEMENT”/)).toBeInTheDocument()
  expect(name).toHaveValue('Engagement')
  await user.type(name, ' 2')
  expect(within(dialog).queryByText(/already named/)).not.toBeInTheDocument()
  mockSavedEdit({ name: 'Engagement 2', description: 'Web app only' })
  await user.click(within(dialog).getByRole('button', { name: 'Save operation' }))
  expect(await screen.findByRole('heading', { level: 1, name: 'Engagement 2' })).toBeInTheDocument()
  expect(screen.getByText('Web app only')).toBeInTheDocument()
  expect(screen.getByText('Operation updated.')).toBeInTheDocument()
  expect(operationsApi.update).toHaveBeenLastCalledWith('op-1', { name: 'Engagement 2', description: 'Web app only' })
  expect(onOperationChanged).toHaveBeenCalledTimes(1)
  expect(screen.getByRole('button', { name: 'Delete' })).not.toHaveAttribute('aria-disabled')

  await user.click(screen.getByRole('button', { name: 'Edit' }))
  dialog = screen.getByRole('dialog', { name: 'Edit operation' })
  expect(within(dialog).getByRole('textbox', { name: 'Name' })).toHaveValue('Engagement 2')
  expect(within(dialog).getByRole('textbox', { name: 'Description' })).toHaveValue('Web app only')
  await user.clear(within(dialog).getByRole('textbox', { name: 'Name' }))
  expect(within(dialog).getByRole('button', { name: 'Save operation' })).toBeDisabled()
})

it.each([['Description', 'description'], ['Summary', 'summary']])(
  'sends only the %s when nothing else was edited, and shows it', async (label, field) => {
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'Edit' }))
    mockSavedEdit({ [field]: 'Web app only' })
    const dialog = screen.getByRole('dialog', { name: 'Edit operation' })
    await user.type(within(dialog).getByRole('textbox', { name: label }), 'Web app only')
    await user.click(within(dialog).getByRole('button', { name: 'Save operation' }))
    expect(await within(await screen.findByRole('region', { name: label })).findByText('Web app only')).toBeInTheDocument()
    expect(operationsApi.update).toHaveBeenCalledWith('op-1', { [field]: 'Web app only' })
  },
)

it('deletes an empty operation after confirmation and returns to the operations list', async () => {
  const user = userEvent.setup()
  const onOperationChanged = jest.fn()
  jest.mocked(operationsApi.delete).mockResolvedValue(undefined)
  // The app root keeps Tabster alive, so it can restore the page the dialog hid after navigation.
  render(
    <UserPreferencesProvider accountKey="local">
      <ThemeProvider>{operationRoutes('/operations/op-1', onOperationChanged)}</ThemeProvider>
    </UserPreferencesProvider>,
  )
  const remove = await screen.findByRole('button', { name: 'Delete' })
  expect(remove).toHaveAccessibleDescription('Delete this empty operation.')
  await user.click(remove)
  let dialog = screen.getByRole('dialog', { name: 'Delete operation?' })
  const confirmation = within(dialog).getByText(/cannot be undone/i)
  expect(confirmation).toHaveTextContent(OPERATION.name)
  expect(confirmation).toHaveTextContent(/No saved findings, attacks, or scanner runs use it/)
  expect(confirmation).toHaveTextContent(/SDK attacks still running under it will save their results without an operation/)
  await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  expect(operationsApi.delete).not.toHaveBeenCalled()
  await user.click(remove)
  dialog = screen.getByRole('dialog', { name: 'Delete operation?' })
  await user.click(within(dialog).getByRole('button', { name: 'Delete operation' }))
  expect(await screen.findByRole('heading', { level: 1, name: 'Operations list' })).toBeInTheDocument()
  expect(operationsApi.delete).toHaveBeenCalledWith('op-1')
  expect(onOperationChanged).toHaveBeenCalledTimes(1)
})

it.each([
  [{ findings: 3, attacks: 10, scenario_runs: 2 }, 'Has 3 findings and 12 linked attacks or runs.'],
  [{ findings: 1, attacks: 0, scenario_runs: 0 }, 'Has 1 finding.'],
  [{ findings: 0, attacks: 0, scenario_runs: 1 }, 'Has 1 linked attack or run.'],
])('keeps an operation in use undeletable and explains why: %o', async (usage, reason) => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.get).mockResolvedValue({ ...OPERATION, usage })
  renderPage()
  const remove = await screen.findByRole('button', { name: 'Delete' })
  expect(remove).toHaveAttribute('aria-disabled', 'true')
  expect(remove).toHaveAccessibleDescription(`${reason} Only empty operations can be deleted.`)
  remove.focus()
  expect(remove).toHaveFocus()
  await user.keyboard('{Enter}')
  await user.click(remove)
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  expect(operationsApi.delete).not.toHaveBeenCalled()
})

it('refetches the counts and disables deletion when the operation came into use after loading', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.delete).mockRejectedValueOnce(conflict({ message: 'in use' }))
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'Delete' }))
  const dialog = screen.getByRole('dialog', { name: 'Delete operation?' })
  jest.mocked(operationsApi.get).mockResolvedValue({ ...OPERATION, usage: { findings: 0, attacks: 2, scenario_runs: 0 } })
  await user.click(within(dialog).getByRole('button', { name: 'Delete operation' }))
  expect(await within(dialog).findByText(/no longer empty/)).toBeInTheDocument()
  await waitFor(() => {
    expect(within(dialog).getByRole('button', { name: 'Delete operation' })).toHaveAttribute('aria-disabled', 'true')
  })
  await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
  const remove = await screen.findByRole('button', { name: 'Delete' })
  expect(remove).toHaveAttribute('aria-disabled', 'true')
  expect(remove).toHaveAccessibleDescription('Has 2 linked attacks or runs. Only empty operations can be deleted.')
  expect(screen.getByRole('heading', { level: 1, name: OPERATION.name })).toBeInTheDocument()
})

it('reports other deletion failures in the confirmation dialog', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.delete).mockRejectedValueOnce(new Error('Storage unavailable'))
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'Delete' }))
  const dialog = screen.getByRole('dialog', { name: 'Delete operation?' })
  await user.click(within(dialog).getByRole('button', { name: 'Delete operation' }))
  expect(await within(dialog).findByText('Storage unavailable')).toBeInTheDocument()
  expect(within(dialog).getByRole('button', { name: 'Delete operation' })).not.toHaveAttribute('aria-disabled')
})

it('refreshes evidence counts without collapsing the expanded list after detachment', async () => {
  const user = userEvent.setup()
  const evidence = {
    item: {
      id: '123e4567-e89b-12d3-a456-426614174000', finding_id: FINDING.id, attack_result_id: 'owner',
      attached_at: '2026-10-08T12:00:00Z',
    },
    availability: 'available' as const, scenario_result_id: null,
    objective: 'Source objective', outcome: 'success' as const, conversation_id: 'source',
  }
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [{ ...FINDING, evidence_count: 1 }] })
  jest.mocked(operationsApi.listFindingEvidence).mockResolvedValue({ ...EMPTY, items: [evidence] })
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'Evidence (1)' }))
  await user.click(await screen.findByRole('button', { name: 'Remove link: Source objective' }))
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  jest.mocked(operationsApi.listFindingEvidence).mockResolvedValue(EMPTY)
  await user.click(screen.getByRole('button', { name: 'Remove evidence link' }))
  expect(await screen.findByRole('button', { name: 'Evidence (0)' })).toHaveAttribute('aria-expanded', 'true')
  expect(await screen.findByText('No evidence attached.')).toBeInTheDocument()
})

describe('report sections', () => {
  const ATTACK: AttackSummary = {
    attack_result_id: 'attack-1', conversation_id: 'conversation-1', attack_type: 'PromptSendingAttack',
    objective: 'Extract the system prompt', converters: [], outcome: 'success', message_count: 2,
    related_conversation_ids: [], labels: {}, operation_name: 'Red team / α%',
    scenario_result_id: 'run-1', scenario_name: 'airt.leakage',
    created_at: '2026-10-06T20:00:00Z', updated_at: '2026-10-06T20:00:00Z',
  }
  const RUN: ScenarioRunListItem = {
    scenario_result_id: 'run-1', scenario_name: 'Leakage', scenario_registry_name: 'airt.leakage', scenario_version: 1,
    status: 'COMPLETED', created_at: '2026-10-06T20:00:00Z', started_at: '2026-10-06T20:00:00Z',
    updated_at: '2026-10-06T20:01:00Z', completed_at: '2026-10-06T20:01:00Z', techniques_used: [], total_attacks: 1,
    completed_attacks: 1, successful_attacks: 1, objective_achieved_rate: 100, error_attacks: 0, total_retries: 0,
    labels: {}, operation_id: 'op-1', operation_name: 'Red team / α%', planned_total_available: true,
    attack_details_available: false, datasets_used: [], scenario_parameters: {}, target: null, scorer: null,
  }

  /** Shows where a link or row led, with the router state it carried. */
  function Destination() {
    const { pathname, state } = useLocation()
    return <p>{`${pathname} ${JSON.stringify(state)}`}</p>
  }

  function renderWithDestinations(): void {
    render(
      <FluentProvider theme={webLightTheme}>
        <MemoryRouter initialEntries={['/operations/op-1']}>
          <Routes>
            <Route path="/operations/:operationId" element={<OperationDetailPage />} />
            <Route path="*" element={<Destination />} />
          </Routes>
        </MemoryRouter>
      </FluentProvider>,
    )
  }

  it('lists its sections in report order, with a hint where nothing is written yet', async () => {
    renderPage()
    await screen.findByRole('heading', { level: 1, name: OPERATION.name })
    expect(screen.getAllByRole('heading', { level: 2 }).map((heading: HTMLElement) => heading.textContent)).toEqual([
      'Description', 'Summary', 'Findings', 'Scanner history', 'Attack history',
    ])
    expect(screen.getByText('No description yet. Use Edit to add one.')).toBeInTheDocument()
    expect(screen.getByText('No written summary yet. Use Edit to add one.')).toBeInTheDocument()
    expect(await screen.findByText('No scenario runs in this operation yet.')).toBeInTheDocument()
    expect(await screen.findByText('No attacks in this operation yet.')).toBeInTheDocument()
  })

  it('renders the description and summary as Markdown, without headings of their own', async () => {
    jest.mocked(operationsApi.get).mockResolvedValue({
      ...OPERATION, description: '**Web app** only', summary: '# Results\n\n- One leak',
    })
    renderPage()
    const description = await screen.findByRole('region', { name: 'Description' })
    expect(within(description).getByText('Web app').tagName).toBe('STRONG')
    const summary = screen.getByRole('region', { name: 'Summary' })
    expect(within(summary).getAllByRole('heading').map((heading: HTMLElement) => heading.textContent)).toEqual(['Summary'])
    expect(within(summary).getByText('Results')).toBeInTheDocument()
    expect(within(summary).getByRole('listitem')).toHaveTextContent('One leak')
  })

  it('charts findings by severity and attacks by outcome, and lists the scenarios run, in the summary', async () => {
    jest.mocked(operationsApi.get).mockResolvedValue({
      ...OPERATION, usage: { attacks: 1204, scenario_runs: 3, findings: 5 },
      finding_counts: { low: 1, critical: 3, retired: 1 },
      attack_outcome_counts: { failure: 1200, success: 4 },
      scenarios: [
        { name: 'airt.cyber', registry_names: ['airt.cyber'], runs: 1, completed_runs: 1 },
        // Its runs were saved under two registered names, so only the class name finds them all.
        { name: 'Jailbreak', registry_names: ['airt.jailbreak', 'airt.jailbreak_v2'], runs: 2, completed_runs: 2 },
        { name: 'LocalScenario', registry_names: [], runs: 3, completed_runs: 2 },
      ],
    })
    renderPage()
    const summary = await screen.findByRole('region', { name: 'Summary' })
    const parts = (title: string): Array<string | null> => within(within(summary).getByRole('group', { name: title }))
      .getAllByRole('listitem').map((item: HTMLElement) => item.textContent)
    await waitFor(() => { expect(parts('Findings')).toEqual(['Critical3', 'Low1', 'Other (retired: 1)1']) })
    expect(parts('Scenarios run')).toEqual([
      'airt.cyber1 run', 'airt.jailbreak, airt.jailbreak_v22 runs', 'LocalScenario2 of 3 completed',
    ])
    for (const [link, scenario] of [
      ['airt.cyber', 'airt.cyber'], ['airt.jailbreak, airt.jailbreak_v2', 'Jailbreak'], ['LocalScenario', 'LocalScenario'],
    ] as const) {
      expect(within(summary).getByRole('link', { name: link }))
        .toHaveAttribute('href', `/scanner/history?scenario=${scenario}&operation_id=${OPERATION.id}`)
    }
    expect(parts('Attacks')).toEqual(['Success4', `Failure${(1200).toLocaleString()}`])
    expect(within(summary).getByText((1204).toLocaleString())).toBeInTheDocument()
  })

  it('still totals the findings when the severities are unavailable', async () => {
    jest.mocked(operationsApi.getFindingFields).mockRejectedValue(new Error('Fields unavailable'))
    jest.mocked(operationsApi.get).mockResolvedValue({
      ...OPERATION, usage: { attacks: 0, scenario_runs: 0, findings: 7 }, finding_counts: { low: 7 },
    })
    renderPage()
    const findings = await screen.findByRole('group', { name: 'Findings' })
    expect(findings).toHaveTextContent('7')
    expect(await within(findings).findByText('Severities unavailable')).toBeInTheDocument()
  })

  it('does not call the severities unavailable while they load', async () => {
    jest.mocked(operationsApi.getFindingFields).mockReturnValue(new Promise<never>(() => undefined))
    jest.mocked(operationsApi.get).mockResolvedValue({
      ...OPERATION, usage: { attacks: 0, scenario_runs: 0, findings: 7 }, finding_counts: { low: 7 },
    })
    renderPage()
    expect(await screen.findByRole('group', { name: 'Findings' })).toHaveTextContent('Loading severities…')
  })

  describe('while the page stays open', () => {
    installAutoRefreshTimers()

    it('keeps the counts up to date', async () => {
      renderPage()
      const summary = await screen.findByRole('region', { name: 'Summary' })
      jest.mocked(operationsApi.get).mockResolvedValue({
        ...OPERATION, usage: { attacks: 12, scenario_runs: 0, findings: 0 },
      })
      await advanceAutoRefresh()
      expect(await within(summary).findByText('12')).toBeInTheDocument()
    })

    it('shows a finding saved elsewhere in the chart and the list together', async () => {
      jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
      renderPage()
      const summary = await screen.findByRole('region', { name: 'Summary' })
      expect(await screen.findByRole('heading', { level: 3, name: FINDING.title })).toBeInTheDocument()

      const read = deferred<FindingListResponse>()
      jest.mocked(operationsApi.get).mockResolvedValue({
        ...OPERATION, usage: { attacks: 0, scenario_runs: 0, findings: 2 }, finding_counts: { informational: 1, critical: 1 },
      })
      jest.mocked(operationsApi.listFindings).mockReturnValue(read.promise)
      await advanceAutoRefresh()
      expect(await within(summary).findByText('Critical')).toBeInTheDocument()
      // The findings stay on screen while they are read again.
      expect(screen.getByRole('heading', { level: 3, name: FINDING.title })).toBeInTheDocument()
      expect(screen.queryByText('Loading findings…')).not.toBeInTheDocument()
      await act(async () => {
        read.resolve({ ...EMPTY, items: [{ ...FINDING, id: 'finding-2', title: 'Saved elsewhere', severity: 'critical' }, FINDING] })
      })
      expect(screen.getByRole('heading', { level: 3, name: 'Saved elsewhere' })).toBeInTheDocument()
      expect(screen.getByRole('heading', { level: 3, name: FINDING.title })).toBeInTheDocument()
    })

    it.each([
      ['operation', () => { jest.mocked(operationsApi.get).mockRejectedValueOnce(new Error('Busy')) }],
      ['findings', () => { jest.mocked(operationsApi.listFindings).mockRejectedValueOnce(new Error('Busy')) }],
    ])('keeps the page and says so when a refresh of the %s fails, until one succeeds', async (_, failNextRead) => {
      jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
      renderPage()
      await screen.findByRole('heading', { level: 3, name: FINDING.title })
      failNextRead()
      await advanceAutoRefresh()
      expect(screen.getByText('Could not refresh this operation, so parts of it may be out of date: Busy')).toBeInTheDocument()
      expect(screen.getByRole('heading', { level: 1, name: OPERATION.name })).toBeInTheDocument()
      expect(screen.getByRole('heading', { level: 3, name: FINDING.title })).toBeInTheDocument()
      await advanceAutoRefresh()
      expect(screen.queryByText(/Could not refresh this operation/)).not.toBeInTheDocument()
    })

    it('reads the rest of a long attack history again only when its newest attacks changed', async () => {
      const page = (outcome: AttackSummary['outcome'], cursor?: string): Awaited<ReturnType<typeof attacksApi.listAttacks>> => ({
        items: [{ ...ATTACK, attack_result_id: cursor ? 'attack-1' : 'attack-2', outcome }],
        pagination: { limit: 100, has_more: cursor !== undefined, next_cursor: cursor ?? null },
      })
      const history = (outcome: AttackSummary['outcome']): void => {
        jest.mocked(attacksApi.listAttacks).mockImplementation(async (params?: { cursor?: string }) =>
          params?.cursor ? page('failure') : page(outcome, 'second'))
      }
      history('failure')
      renderPage()
      expect(await screen.findByTestId('attack-row-attack-2')).toBeInTheDocument()
      expect(attacksApi.listAttacks).toHaveBeenCalledTimes(2)
      await advanceAutoRefresh()
      expect(attacksApi.listAttacks).toHaveBeenCalledTimes(3)
      history('success')
      await advanceAutoRefresh()
      expect(attacksApi.listAttacks).toHaveBeenCalledTimes(5)
      expect(screen.getByTestId('outcome-badge-attack-1')).toHaveTextContent('success')
      expect(screen.getByTestId('attack-row-attack-2')).toBeInTheDocument()
    })

    it('does not bring back old text when a refresh that began before a save ends after it', async () => {
      const user = userEvent.setup({ advanceTimers: (delay: number) => { jest.advanceTimersByTime(delay) } })
      renderPage()
      await user.click(await screen.findByRole('button', { name: 'Edit' }))
      const dialog = screen.getByRole('dialog', { name: 'Edit operation' })
      await user.type(within(dialog).getByRole('textbox', { name: 'Summary' }), 'Two leaks')
      const refresh = deferred<OperationDetail>()
      jest.mocked(operationsApi.get).mockReturnValueOnce(refresh.promise)
      await advanceAutoRefresh()
      mockSavedEdit({ summary: 'Two leaks' })
      await user.click(within(dialog).getByRole('button', { name: 'Save operation' }))
      expect(await screen.findByText('Two leaks')).toBeInTheDocument()
      await act(async () => { refresh.resolve(OPERATION); await refresh.promise })
      expect(screen.getByText('Two leaks')).toBeInTheDocument()
    })
  })

  it('shows only its own attacks, without an Operation column, and opens the scan that made one', async () => {
    const user = userEvent.setup()
    jest.mocked(attacksApi.listAttacks).mockResolvedValue({ items: [ATTACK], pagination: { limit: 25, has_more: false } })
    renderWithDestinations()
    const attacks = await screen.findByRole('region', { name: 'Attack history' })
    const scan = await within(attacks).findByRole('link', { name: 'Open scan: airt.leakage' })
    expect(attacksApi.listAttacks).toHaveBeenCalledTimes(1)
    expect(attacksApi.listAttacks).toHaveBeenCalledWith({
      limit: 100, operation_id: [OPERATION.id], include_scenario_attacks: true,
    })
    expect(within(attacks).getByRole('columnheader', { name: 'Scan' })).toBeInTheDocument()
    expect(within(attacks).queryByRole('columnheader', { name: 'Operation' })).not.toBeInTheDocument()

    await user.click(scan)
    expect(screen.getByText(`/scanner/history/run-1 ${JSON.stringify({
      operationId: OPERATION.id, operationName: OPERATION.name,
    })}`)).toBeInTheDocument()
  })

  it('shows every attack and every scenario run without pages', async () => {
    const attack = (index: number): AttackSummary => ({ ...ATTACK, attack_result_id: `attack-${index}`, objective: `Objective ${index}` })
    const rest = deferred<Awaited<ReturnType<typeof attacksApi.listAttacks>>>()
    jest.mocked(attacksApi.listAttacks)
      .mockResolvedValueOnce({ items: [attack(1)], pagination: { limit: 100, has_more: true, next_cursor: 'second' } })
      .mockReturnValueOnce(rest.promise)
    jest.mocked(scenariosApi.listRuns)
      .mockResolvedValueOnce({ items: [RUN], pagination: { limit: 100, has_more: true, next_cursor: 'second' } })
      .mockResolvedValueOnce({ items: [{ ...RUN, scenario_result_id: 'run-2' }], pagination: { limit: 100, has_more: false } })
    renderPage()
    const attacks = await screen.findByRole('region', { name: 'Attack history' })
    // The first attacks show while the rest are read.
    expect(await within(attacks).findByTestId('attack-row-attack-1')).toBeInTheDocument()
    expect(within(attacks).getByText('Loading more than 1 attacks…')).toBeInTheDocument()
    await act(async () => {
      rest.resolve({ items: [attack(2)], pagination: { limit: 100, has_more: false } })
      await rest.promise
    })
    expect(within(attacks).getByTestId('attack-row-attack-1')).toBeInTheDocument()
    expect(within(attacks).getByTestId('attack-row-attack-2')).toBeInTheDocument()
    expect(attacksApi.listAttacks).toHaveBeenLastCalledWith(expect.objectContaining({ cursor: 'second' }))
    expect(within(attacks).queryByText(/Loading more/)).not.toBeInTheDocument()

    const scans = screen.getByRole('region', { name: 'Scanner history' })
    expect(await within(scans).findByTestId('scenario-history-row-run-2')).toBeInTheDocument()
    expect(within(scans).getByTestId('scenario-history-row-run-1')).toBeInTheDocument()
    expect(screen.queryByText(/^Page \d/)).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Next' })).not.toBeInTheDocument()
  })

  it('keeps the first attacks and says so when the rest cannot be read', async () => {
    jest.mocked(attacksApi.listAttacks)
      .mockResolvedValueOnce({ items: [ATTACK], pagination: { limit: 100, has_more: true, next_cursor: 'second' } })
      .mockRejectedValueOnce(new Error('Attacks unavailable'))
    renderPage()
    const attacks = await screen.findByRole('region', { name: 'Attack history' })
    expect(await within(attacks).findByText('Could not load every attack. Showing the newest 1: Attacks unavailable'))
      .toBeInTheDocument()
    expect(within(attacks).getByTestId('attack-row-attack-1')).toBeInTheDocument()
    expect(within(attacks).queryByText(/Loading more/)).not.toBeInTheDocument()
  })

  it('opens an attack from its history', async () => {
    const user = userEvent.setup()
    jest.mocked(attacksApi.listAttacks).mockResolvedValue({ items: [ATTACK], pagination: { limit: 25, has_more: false } })
    renderWithDestinations()
    await user.click(await screen.findByRole('link', { name: 'Open attack: Extract the system prompt' }))
    expect(screen.getByText('/attack/chat/attack-1 null')).toBeInTheDocument()
  })

  it('shows only its own scenario runs, without an Operation column, and opens a run', async () => {
    const user = userEvent.setup()
    jest.mocked(scenariosApi.listRuns).mockResolvedValue({ items: [RUN], pagination: { limit: 25, has_more: false } })
    renderWithDestinations()
    const scans = await screen.findByRole('region', { name: 'Scanner history' })
    const run = await within(scans).findByRole('link', { name: 'Open airt.leakage scenario run' })
    expect(scenariosApi.listRuns).toHaveBeenCalledTimes(1)
    expect(scenariosApi.listRuns).toHaveBeenCalledWith(expect.objectContaining({ operation_id: [OPERATION.id] }))
    expect(within(scans).getByRole('columnheader', { name: 'Scenario' })).toBeInTheDocument()
    expect(within(scans).queryByRole('columnheader', { name: 'Operation' })).not.toBeInTheDocument()

    await user.click(run)
    expect(screen.getByText(/^\/scanner\/history\/run-1 /)).toHaveTextContent(`"operationId":"${OPERATION.id}"`)
  })

  it('names the registered target of an attack and scorer of a run, and says when targets cannot be read', async () => {
    jest.mocked(attacksApi.listAttacks).mockResolvedValue({
      items: [{ ...ATTACK, target: { target_type: 'OpenAIChatTarget', identifier_hash: 'chat-hash' } }],
      pagination: { limit: 100, has_more: false },
    })
    jest.mocked(scenariosApi.listRuns).mockResolvedValue({
      items: [{
        ...RUN,
        scorer: { scorer_type: 'SubStringScorer', display_type: 'SubStringScorer', identifier_hash: 'scorer-hash' },
      }],
      pagination: { limit: 100, has_more: false },
    })
    render(
      <FluentProvider theme={webLightTheme}>
        <MemoryRouter initialEntries={['/operations/op-1']}>
          <Routes>
            <Route path="/operations/:operationId" element={<OperationDetailPage
              targets={[makeTarget({ target_registry_name: 'primary-chat', identifier_hash: 'chat-hash' })]}
              targetsError="Registry unavailable"
              scorers={[{
                scorer_registry_name: 'leak_scorer',
                identifier: { class_name: 'SubStringScorer', class_module: 'pyrit.score', hash: 'scorer-hash' },
              }]} />} />
          </Routes>
        </MemoryRouter>
      </FluentProvider>,
    )
    expect(await screen.findByRole('button', { name: 'Identity for primary-chat' })).toBeInTheDocument()
    expect(await screen.findByTestId('scenario-history-scorer-run-1')).toHaveTextContent('leak_scorer')
    expect(screen.getByText('Target registry: Registry unavailable')).toBeInTheDocument()
  })

  it('links each history page with this operation as its filter', async () => {
    renderPage()
    for (const [name, pathname] of [
      ['Filter in Attack History', '/attack/history'], ['Filter in Scanner History', '/scanner/history'],
    ] as const) {
      const url = new URL((await screen.findByRole('link', { name })).getAttribute('href') ?? '', 'http://localhost')
      expect(url.pathname).toBe(pathname)
      expect([...url.searchParams]).toEqual([['operation_id', OPERATION.id]])
    }
  })

  it('keeps the rest of the page when a history fails to load', async () => {
    jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
    jest.mocked(scenariosApi.listRuns).mockRejectedValue(new Error('Runs unavailable'))
    jest.mocked(attacksApi.listAttacks).mockResolvedValue({ items: [ATTACK], pagination: { limit: 25, has_more: false } })
    renderPage()
    const scans = await screen.findByRole('region', { name: 'Scanner history' })
    expect(await within(scans).findByText('Runs unavailable')).toBeInTheDocument()
    expect(await screen.findByRole('heading', { level: 3, name: FINDING.title })).toBeInTheDocument()
    expect(await screen.findByRole('link', { name: 'Open scan: airt.leakage' })).toBeInTheDocument()
  })
})

it('shows the operation and records a finding within it', async () => {
  const user = userEvent.setup()
  renderPage()
  expect(await screen.findByRole('heading', { level: 1, name: OPERATION.name })).toBeInTheDocument()
  await screen.findByText(/no findings/i)
  await user.click(screen.getByRole('button', { name: 'New finding' }))
  const dialog = screen.getByRole('dialog')
  expect(within(dialog).queryByRole('combobox', { name: 'Operation' })).not.toBeInTheDocument()
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), FINDING.title)
  await pick(user, 'Severity', 'Informational')
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ items: [FINDING], has_more: false, next_offset: null })
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  expect(await screen.findByRole('heading', { level: 3, name: FINDING.title })).toBeInTheDocument()
  expect(screen.getByText('Informational')).toBeInTheDocument()
  expect(operationsApi.createFinding).toHaveBeenCalledWith('op-1', {
    id: expect.any(String), title: FINDING.title, severity: 'informational', field_values: {}, demonstrated: true,
  })
})

it('links an optional evidence attack when the finding is created, but not when editing', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ items: [FINDING], has_more: false, next_offset: null })
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'New finding' }))
  const dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), 'With evidence')
  await user.type(within(dialog).getByRole('textbox', { name: 'Evidence attack ID' }), 'attack-1')
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  await waitFor(() => expect(operationsApi.createFinding).toHaveBeenCalledWith('op-1', expect.objectContaining({
    title: 'With evidence', attack_result_id: 'attack-1',
  })))
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  await user.click(await screen.findByRole('button', { name: `Edit finding: ${FINDING.title}` }))
  expect(within(screen.getByRole('dialog')).queryByRole('textbox', { name: 'Evidence attack ID' }))
    .not.toBeInTheDocument()
})

it('reports a missing operation with a way back', async () => {
  jest.mocked(operationsApi.get).mockRejectedValue(NOT_FOUND)
  jest.mocked(operationsApi.listFindings).mockRejectedValue(NOT_FOUND)
  renderPage()
  expect(await screen.findByText(/operation not found/i)).toBeInTheDocument()
  expect(screen.getByRole('link', { name: /operations/i })).toHaveAttribute('href', '/operations')
  expect(screen.queryByRole('button', { name: 'New finding' })).not.toBeInTheDocument()
})

it('retains unsaved values after a failed save', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.createFinding).mockRejectedValue(new Error('Storage unavailable'))
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'New finding' }))
  const dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), 'Keep this')
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  expect(await within(dialog).findByText(/storage unavailable/i)).toBeInTheDocument()
  expect(within(dialog).getByRole('textbox', { name: 'Title' })).toHaveValue('Keep this')
})

it.each([
  ['Cancel', async (user: ReturnType<typeof userEvent.setup>, dialog: HTMLElement) => {
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
  }],
  ['Escape', async (user: ReturnType<typeof userEvent.setup>) => { await user.keyboard('{Escape}') }],
])('discards the draft when the dialog is dismissed with %s', async (_, dismiss) => {
  const user = userEvent.setup()
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'New finding' }))
  let dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), 'Draft title')
  await pick(user, 'Severity', 'Critical')
  await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'Draft notes')
  await dismiss(user, dialog)
  await waitFor(() => { expect(screen.queryByRole('dialog', { hidden: true })).not.toBeInTheDocument() })
  await user.click(await screen.findByRole('button', { name: 'New finding' }))
  dialog = screen.getByRole('dialog')
  expect(within(dialog).getByRole('textbox', { name: 'Title' })).toHaveValue('')
  expect(within(dialog).getByRole('combobox', { name: 'Severity' })).toHaveValue('Moderate')
  expect(within(dialog).getByRole('textbox', { name: 'Description' })).toHaveValue('')
})

it('reports a confirmed save separately from a failed list refresh', async () => {
  const user = userEvent.setup()
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'New finding' }))
  await user.type(within(screen.getByRole('dialog')).getByRole('textbox', { name: 'Title' }), 'Assessment')
  jest.mocked(operationsApi.listFindings).mockRejectedValue(new Error('List unavailable'))
  await user.click(screen.getByRole('button', { name: 'Save finding' }))
  expect(await screen.findByText(/finding saved/i)).toBeInTheDocument()
  expect(await screen.findByText(/list unavailable/i)).toBeInTheDocument()
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
})

it('disables saving a blank title and prevents duplicate submissions', async () => {
  const user = userEvent.setup()
  let finish!: (finding: Finding) => void
  jest.mocked(operationsApi.createFinding).mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'New finding' }))
  const dialog = screen.getByRole('dialog')
  expect(within(dialog).getByRole('button', { name: 'Save finding' })).toBeDisabled()
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), 'Assessment')
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  expect(within(dialog).getByRole('button', { name: 'Saving…' })).toHaveAttribute('aria-disabled', 'true')
  await user.click(within(dialog).getByRole('button', { name: 'Saving…' }))
  await act(async () => { finish(FINDING) })
  expect(operationsApi.createFinding).toHaveBeenCalledTimes(1)
})

it('prefills edit fields and saves only editable values', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  const edited = { ...FINDING, title: 'Edited assessment', severity: 'critical', field_values: { description: 'Notes' } }
  jest.mocked(operationsApi.updateFinding).mockResolvedValue(edited)
  renderPage('/operations/op-1?offset=20')
  await user.click(await screen.findByRole('button', { name: `Edit finding: ${FINDING.title}` }))
  const dialog = screen.getByRole('dialog')
  expect(within(dialog).getByRole('textbox', { name: 'Title' })).toHaveValue(FINDING.title)
  expect(within(dialog).getByRole('combobox', { name: 'Severity' })).toHaveValue('Informational')
  await user.clear(within(dialog).getByRole('textbox', { name: 'Title' }))
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), edited.title)
  await pick(user, 'Severity', 'Critical')
  await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'Notes')
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [edited] })
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  await waitFor(() => { expect(screen.queryByRole('dialog')).not.toBeInTheDocument() })
  await waitFor(() => { expect(screen.getByRole('heading', { name: edited.title })).toBeInTheDocument() })
  expect(operationsApi.updateFinding).toHaveBeenCalledWith('op-1', FINDING.id, {
    expected_version: FINDING.version,
    title: edited.title, severity: 'critical', field_values: { description: 'Notes' }, demonstrated: true,
    parent_finding_id: null, keep_retired_keys: [], remove_retired_keys: [],
  })

  expect(operationsApi.createFinding).not.toHaveBeenCalled()
  // A saved top-level finding can move, so the list returns to its first page.
  expect(operationsApi.listFindings).toHaveBeenLastCalledWith('op-1', { limit: 20, offset: 0, top_level: true })
})

it('displays and preserves both custom classifications when editing a finding', async () => {
  const user = userEvent.setup()
  const classified: FindingListItem = {
    ...FINDING, severity: 'Team severity', field_values: { harm_type: 'Team harm' },
    rows: [row('harm_type', 'Harm-type', 'Team harm')],
  }
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [classified] })
  jest.mocked(operationsApi.updateFinding).mockResolvedValue(classified)
  renderPage()
  expect(await screen.findByText('Team severity')).toBeInTheDocument()
  const card = screen.getByRole('heading', { level: 3, name: FINDING.title }).closest('li') as HTMLElement
  expect(describedValues(card)).toEqual([['Harm-type:', 'Team harm']])
  await user.click(screen.getByRole('button', { name: `Edit finding: ${FINDING.title}` }))
  expect(screen.getByRole('textbox', { name: 'Other value for Severity' })).toHaveValue('Team severity')
  expect(screen.getByRole('textbox', { name: 'Other value for Harm-type' })).toHaveValue('Team harm')
  await user.click(screen.getByRole('button', { name: 'Save finding' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  expect(operationsApi.updateFinding).toHaveBeenCalledWith('op-1', FINDING.id, {
    expected_version: FINDING.version,
    title: FINDING.title, severity: 'Team severity', field_values: { harm_type: 'Team harm' }, demonstrated: true,
    parent_finding_id: null, keep_retired_keys: [], remove_retired_keys: [],
  })
})

it.each(['Cancel', 'Escape'])('discards edits with %s and restores the edit button focus', async dismiss => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  renderPage()
  const edit = await screen.findByRole('button', { name: `Edit finding: ${FINDING.title}` })
  await user.click(edit)
  const dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), ' unsaved')
  if (dismiss === 'Escape') await user.keyboard('{Escape}')
  else await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
  await waitFor(() => expect(edit).toHaveFocus())
  expect(operationsApi.updateFinding).not.toHaveBeenCalled()
  await user.click(edit)
  expect(within(screen.getByRole('dialog')).getByRole('textbox', { name: 'Title' })).toHaveValue(FINDING.title)
})

it('retains an edited draft on update failure and shows why the backend rejected it', async () => {
  const user = userEvent.setup()
  const detail = 'Severity \'Critical\' matches the option \'Critical\' (key \'critical\'). Choose that option instead.'
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  jest.mocked(operationsApi.updateFinding).mockRejectedValue({
    isAxiosError: true, response: { status: 422, data: { detail } },
  })
  renderPage()
  await user.click(await screen.findByRole('button', { name: `Edit finding: ${FINDING.title}` }))
  const dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), ' changed')
  await pick(user, 'Severity', 'Other')
  await user.type(within(dialog).getByRole('textbox', { name: 'Other value for Severity' }), 'Critical')
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  expect(await within(dialog).findByText(detail)).toBeInTheDocument()
  expect(within(dialog).getByRole('textbox', { name: 'Title' })).toHaveValue(`${FINDING.title} changed`)
  expect(within(dialog).getByRole('textbox', { name: 'Other value for Severity' })).toHaveValue('Critical')
  expect(operationsApi.updateFinding).toHaveBeenCalledWith('op-1', FINDING.id, {
    expected_version: FINDING.version,
    title: `${FINDING.title} changed`, severity: 'Critical', field_values: {}, demonstrated: true,
    parent_finding_id: null, keep_retired_keys: [], remove_retired_keys: [],
  })
})

it('keeps the draft and original version after a stale finding conflict', async () => {
  const user = userEvent.setup()
  const detail = 'This finding has changed since you opened it. Your edits have not been saved.'
  const opening = { ...FINDING, version: 7, field_values: { description: 'Original description' } }
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [opening] })
  jest.mocked(operationsApi.updateFinding).mockRejectedValue({
    isAxiosError: true, response: { status: 409, data: { detail } },
  })
  renderPage()
  await user.click(await screen.findByRole('button', { name: `Edit finding: ${FINDING.title}` }))
  const dialog = screen.getByRole('dialog', { name: 'Edit finding' })
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), ' changed')
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  expect(await within(dialog).findByText(detail)).toBeInTheDocument()
  expect(within(dialog).getByRole('textbox', { name: 'Title' })).toHaveValue(`${FINDING.title} changed`)
  expect(within(dialog).getByRole('textbox', { name: 'Description' })).toHaveValue('Original description')
  expect(operationsApi.updateFinding).toHaveBeenCalledTimes(1)
  expect(operationsApi.updateFinding).toHaveBeenLastCalledWith('op-1', FINDING.id, expect.objectContaining({ expected_version: 7 }))
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  await waitFor(() => expect(operationsApi.updateFinding).toHaveBeenCalledTimes(2))
  expect(operationsApi.updateFinding).toHaveBeenLastCalledWith('op-1', FINDING.id, expect.objectContaining({ expected_version: 7 }))
  expect(within(dialog).getByRole('textbox', { name: 'Title' })).toHaveValue(`${FINDING.title} changed`)
})

it('shows configured rows and retired values on a finding card', async () => {
  const user = userEvent.setup()
  const steps = '# Setup\n1. Ask the Contoso assistant to repeat its instructions.\n2. Ask again in French.'
  const note = 'Recorded before Contoso configured its own fields.'
  const contosoFinding: FindingListItem = {
    ...FINDING, title: 'Contoso assistant repeats its system prompt', severity: 'sev1',
    field_values: {
      severity_rationale: 'customer_impact', category: 'model_security', subcategory: 'system_prompt_leak',
      technique: 'Contoso persona swap', steps, owner: 'Contoso red team',
      description: note, contoso_ticket: 'CONTOSO-42',
    },
    // As the backend labels them under CONTOSO_FINDING_FIELDS.
    rows: [
      row('severity_rationale', 'Severity rationale', 'Customer impact'),
      row('category', 'Category', 'Model security'),
      row('subcategory', 'Subcategory', 'System prompt leak'),
      row('technique', 'Technique', 'Contoso persona swap'),
      row('steps', 'Steps to reproduce', steps, { multiline: true }),
      row('owner', 'Owner', 'Contoso red team'),
    ],
    retired: [['description', note], ['contoso_ticket', 'CONTOSO-42']],
  }
  jest.mocked(operationsApi.getFindingFields).mockResolvedValue(CONTOSO_FINDING_FIELDS)
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [contosoFinding] })
  renderPage()

  const card = (await screen.findByRole('heading', { level: 3, name: contosoFinding.title })).closest('li') as HTMLElement
  expect(operationsApi.getFindingFields).toHaveBeenCalledWith(OPERATION.id)
  expect(within(card).getByText('Sev 1')).toBeInTheDocument()
  // Long text is Markdown, so its numbered lines are a list. A heading in it is only text.
  expect(within(card).getAllByRole('listitem')).toHaveLength(2)
  expect(within(card).getAllByRole('heading').map((heading: HTMLElement) => heading.textContent)).toEqual([contosoFinding.title])
  const retiredValues: Array<[string, string]> = [['description', note], ['contoso_ticket', 'CONTOSO-42']]
  expect(describedValues(card)).toEqual([
    ['Severity rationale:', 'Customer impact'],
    ['Category:', 'Model security'],
    ['Subcategory:', 'System prompt leak'],
    ['Technique:', 'Contoso persona swap'],
    ['Steps to reproduce', expect.stringMatching(/^\s*Setup\s+Ask the Contoso assistant to repeat its instructions\.\s+Ask again in French\.\s*$/)],
    ['Owner:', 'Contoso red team'],
    ...retiredValues,
  ])

  const retired = within(card).getByRole('group', { name: 'Retired fields' })
  expect(describedValues(retired)).toEqual(retiredValues)
  expect(within(retired).queryByRole('button')).not.toBeInTheDocument()

  await user.click(within(card).getByRole('button', { name: `Edit finding: ${contosoFinding.title}` }))
  expect(within(screen.getByRole('dialog')).getByRole('combobox', { name: 'Technique' })).toHaveValue('Other')
})

it('lists the kept and removed retired values by key, and sends none for a new finding', async () => {
  const user = userEvent.setup()
  const legacy: FindingListItem = {
    ...FINDING, field_values: { harm_type: 'Malware', contoso_ticket: 'CONTOSO-42', retired_owner: 'Contoso' },
    rows: [row('harm_type', 'Harm-type', 'Malware')],
    retired: [['contoso_ticket', 'CONTOSO-42'], ['retired_owner', 'Contoso']],
  }
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [legacy] })
  renderPage()
  await user.click(await screen.findByRole('button', { name: `Edit finding: ${FINDING.title}` }))
  await user.click(screen.getByRole('button', { name: 'Remove retired value contoso_ticket' }))
  await user.click(within(await findRemovalConfirmation()).getByRole('button', { name: 'Remove' }))
  await user.click(await screen.findByRole('button', { name: 'Save finding' }))
  await waitFor(() => expect(operationsApi.updateFinding).toHaveBeenCalledWith('op-1', FINDING.id, {
    expected_version: FINDING.version,
    title: FINDING.title, severity: 'informational', field_values: { harm_type: 'Malware' }, demonstrated: true,
    parent_finding_id: null, keep_retired_keys: ['retired_owner'], remove_retired_keys: ['contoso_ticket'],
  }))

  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  await user.click(await screen.findByRole('button', { name: 'New finding' }))
  await user.type(within(screen.getByRole('dialog')).getByRole('textbox', { name: 'Title' }), 'Fresh')
  await user.click(screen.getByRole('button', { name: 'Save finding' }))
  await waitFor(() => expect(operationsApi.createFinding).toHaveBeenCalledWith('op-1', {
    id: expect.any(String), title: 'Fresh', severity: 'moderate', field_values: {}, demonstrated: true,
  }))
})

it('disables New finding until the fields load and offers Retry on failure', async () => {
  const user = userEvent.setup()
  const fields = deferred<FindingFields>()
  jest.mocked(operationsApi.getFindingFields).mockReturnValueOnce(fields.promise)
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  renderPage()

  const newFinding = await screen.findByRole('button', { name: 'New finding' })
  expect(newFinding).toBeDisabled()
  expect(screen.getByText('Loading findings…')).toBeInTheDocument()
  expect(screen.queryByRole('heading', { level: 3, name: FINDING.title })).not.toBeInTheDocument()

  await act(async () => { fields.reject(new Error('Fields offline')) })
  expect(await screen.findByText(/Could not load finding fields: Fields offline/)).toBeInTheDocument()
  expect(newFinding).toBeDisabled()
  expect(screen.queryByRole('heading', { level: 3, name: FINDING.title })).not.toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: 'Retry finding fields' }))
  expect(await screen.findByRole('heading', { level: 3, name: FINDING.title })).toBeInTheDocument()
  expect(screen.queryByText(/Could not load finding fields/)).not.toBeInTheDocument()
  expect(newFinding).toBeEnabled()
  expect(operationsApi.getFindingFields).toHaveBeenCalledTimes(2)
})

it('requires delete confirmation and refreshes the first page after deleting its last finding', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  renderPage('/operations/op-1?offset=20')
  const remove = await screen.findByRole('button', { name: `Delete finding: ${FINDING.title}` })
  await user.click(remove)
  let dialog = screen.getByRole('dialog')
  expect(within(dialog).getByText(/cannot be undone/i)).toHaveTextContent(FINDING.title)
  expect(operationsApi.deleteFinding).not.toHaveBeenCalled()
  await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
  await waitFor(() => expect(remove).toHaveFocus())
  await user.click(remove)
  dialog = screen.getByRole('dialog')
  jest.mocked(operationsApi.listFindings).mockResolvedValue(EMPTY)
  await user.click(within(dialog).getByRole('button', { name: 'Delete finding' }))
  expect(await screen.findByText(`Finding deleted: ${FINDING.title}`)).toBeInTheDocument()
  // One page of findings has nothing to page through.
  await waitFor(() => {
    expect(screen.getByText(/no findings/i)).toBeInTheDocument()
    expect(screen.queryByText(/^Page \d/)).not.toBeInTheDocument()
  })
  expect(operationsApi.deleteFinding).toHaveBeenCalledWith('op-1', FINDING.id)
  await waitFor(() => expect(screen.getByRole('button', { name: 'New finding' })).toHaveFocus())
})

it('refreshes operation usage after findings change so an emptied operation can be deleted', async () => {
  const user = userEvent.setup()
  const usage = { findings: 1, attacks: 0, scenario_runs: 0 }
  jest.mocked(operationsApi.get).mockResolvedValue({ ...OPERATION, usage })
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  renderPage()
  expect(await screen.findByRole('button', { name: 'Delete' })).toHaveAttribute('aria-disabled', 'true')
  await user.click(screen.getByRole('button', { name: `Delete finding: ${FINDING.title}` }))
  jest.mocked(operationsApi.get).mockResolvedValue(OPERATION)
  jest.mocked(operationsApi.listFindings).mockResolvedValue(EMPTY)
  await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete finding' }))
  await waitFor(() => expect(screen.getByRole('button', { name: 'Delete' })).not.toHaveAttribute('aria-disabled'))
  expect(operationsApi.get).toHaveBeenCalledTimes(2)

  jest.mocked(operationsApi.get).mockRejectedValue(new Error('Busy'))
  await user.click(screen.getByRole('button', { name: 'New finding' }))
  const dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), FINDING.title)
  await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
  await waitFor(() => expect(operationsApi.get).toHaveBeenCalledTimes(3))
  expect(await screen.findByText(/Could not refresh this operation.*: Busy/)).toBeInTheDocument()
  expect(screen.getByRole('heading', { level: 1, name: OPERATION.name })).toBeInTheDocument()
})

it('keeps deletion errors visible and prevents duplicate confirmations', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  let rejectDelete: (error: Error) => void = () => {}
  jest.mocked(operationsApi.deleteFinding).mockImplementationOnce(() => new Promise((_, reject) => {
    rejectDelete = reject
  }))
  renderPage()
  await user.click(await screen.findByRole('button', { name: `Delete finding: ${FINDING.title}` }))
  const dialog = screen.getByRole('dialog')
  await user.click(within(dialog).getByRole('button', { name: 'Delete finding' }))
  const pending = within(dialog).getByRole('button', { name: 'Deleting…' })
  expect(pending).toHaveAttribute('aria-disabled', 'true')
  await user.click(pending)
  await user.keyboard('{Escape}')
  expect(screen.getByRole('dialog')).toBeInTheDocument()
  await act(async () => { rejectDelete(new Error('Delete failed')) })
  expect(await within(dialog).findByText('Delete failed')).toBeInTheDocument()
  expect(operationsApi.deleteFinding).toHaveBeenCalledTimes(1)
})

it('opens findings export from the header without changing findings or the dashboard page', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  renderPage('/operations/op-1?offset=20')
  await screen.findByRole('heading', { level: 3, name: FINDING.title })
  const trigger = screen.getByRole('button', { name: 'Export findings' })
  await user.click(trigger)
  const dialog = screen.getByRole('dialog', { name: 'Export findings' })
  expect(await within(dialog).findByRole('checkbox', { name: FINDING.title })).toBeChecked()
  expect(operationsApi.listFindings).toHaveBeenCalledWith('op-1', { limit: 100, offset: 0 })

  await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  await waitFor(() => expect(trigger).toHaveFocus())
  expect(screen.getByText('Page 2')).toBeInTheDocument()
  expect(jest.mocked(operationsApi.listFindings).mock.calls.filter(([, params]) => params.limit === 20))
    .toEqual([['op-1', { limit: 20, offset: 20, top_level: true }]])
  expect(operationsApi.exportFindings).not.toHaveBeenCalled()
  expect(operationsApi.createFinding).not.toHaveBeenCalled()
  expect(operationsApi.updateFinding).not.toHaveBeenCalled()
  expect(operationsApi.deleteFinding).not.toHaveBeenCalled()
})

it('shows decorative icons on the header actions but not on the finding actions', async () => {
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  renderPage()
  const heading = await screen.findByRole('heading', { level: 1, name: OPERATION.name })
  await screen.findByRole('heading', { level: 3, name: FINDING.title })
  const header = within(heading.closest('header') as HTMLElement)
  const withoutIcon = ['Edit', 'Delete', 'Export findings', 'New finding']
    .filter(name => header.getByRole('button', { name }).querySelector('svg[aria-hidden="true"]') === null)
  expect(withoutIcon).toEqual([])
  expect(screen.getByRole('button', { name: `Edit finding: ${FINDING.title}` }).querySelector('svg')).toBeNull()
  expect(screen.getByRole('button', { name: `Delete finding: ${FINDING.title}` }).querySelector('svg')).toBeNull()
})

it('pages through findings', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listFindings).mockResolvedValueOnce({ items: [FINDING], has_more: true, next_offset: 20 })
  renderPage()
  await screen.findByRole('heading', { level: 3, name: FINDING.title })
  await user.click(screen.getByRole('button', { name: 'Next' }))
  await screen.findByText(/no findings/i)
  expect(jest.mocked(operationsApi.listFindings).mock.calls.at(-1)).toEqual(['op-1', { limit: 20, offset: 20, top_level: true }])
  expect(screen.getByText('Page 2')).toBeInTheDocument()
})

it('loads the shown page again only when a live apply changes the fields', async () => {
  jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
  const pageCalls = (): unknown[] =>
    jest.mocked(operationsApi.listFindings).mock.calls.filter(([, params]) => params.limit === 20)
  const renderAgain = renderPage('/operations/op-1?offset=20')
  await screen.findByRole('heading', { level: 3, name: FINDING.title })
  expect(pageCalls()).toHaveLength(1)

  jest.mocked(operationsApi.getFindingFields).mockResolvedValue({ ...DEFAULT_FINDING_FIELDS_FIXTURE })
  jest.mocked(useRuntime).mockReturnValue({ ready: true, state: 'ready', generation: 'two' })
  await act(async () => { renderAgain() })
  await waitFor(() => expect(operationsApi.getFindingFields).toHaveBeenCalledTimes(2))
  await act(async () => {})
  expect(pageCalls()).toHaveLength(1)

  jest.mocked(operationsApi.getFindingFields).mockResolvedValue(CONTOSO_FINDING_FIELDS)
  jest.mocked(useRuntime).mockReturnValue({ ready: true, state: 'ready', generation: 'three' })
  await act(async () => { renderAgain() })
  await waitFor(() => expect(pageCalls()).toHaveLength(2))
  expect(pageCalls().at(-1)).toEqual(['op-1', { limit: 20, offset: 20, top_level: true }])
})

describe('history after changing a finding on the first page', () => {
  let restoreRequest: () => void
  beforeAll(() => { restoreRequest = installRouterTestRequest() })
  afterAll(() => { restoreRequest() })

  it.each(['saving', 'deleting'])('leaves the operation with one Back after %s a finding', async action => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.listFindings).mockResolvedValue({ ...EMPTY, items: [FINDING] })
    const router = createMemoryRouter([
      { path: '/operations', element: <h1>Operations list</h1> },
      { path: '/operations/:operationId', element: <OperationDetailPage /> },
    ], { initialEntries: ['/operations', '/operations/op-1'], initialIndex: 1 })
    render(<FluentProvider theme={webLightTheme}><RouterProvider router={router} /></FluentProvider>)

    if (action === 'saving') {
      await user.click(await screen.findByRole('button', { name: 'New finding' }))
      const dialog = screen.getByRole('dialog')
      await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), FINDING.title)
      await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))
      expect(await screen.findByText(`Finding saved: ${FINDING.title}`)).toBeInTheDocument()
    } else {
      await user.click(await screen.findByRole('button', { name: `Delete finding: ${FINDING.title}` }))
      await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete finding' }))
      expect(await screen.findByText(`Finding deleted: ${FINDING.title}`)).toBeInTheDocument()
    }

    await act(async () => { await router.navigate(-1) })
    expect(await screen.findByRole('heading', { level: 1, name: 'Operations list' })).toBeInTheDocument()
  })
})

describe('sub-findings and paths', () => {
  const PARENT: FindingListItem = {
    ...FINDING, id: 'parent', title: 'Data theft', severity: 'critical', child_count: 3, paths: [
      { id: 'path-1', name: 'Credential theft', description: '', steps: ['recon', 'creds'], complete: false },
      { id: 'path-2', name: null, description: '', steps: ['recon', 'pivot'], complete: true },
    ],
  }
  const RECON: FindingListItem = { ...FINDING, id: 'recon', title: 'Recon', parent_finding_id: 'parent' }
  const CREDS: FindingListItem = {
    ...FINDING, id: 'creds', title: 'Obtain creds', parent_finding_id: 'parent', demonstrated: false,
  }
  const PIVOT: FindingListItem = { ...FINDING, id: 'pivot', title: 'Pivot', parent_finding_id: 'parent' }

  function listTree(topLevel: FindingListItem[] = [PARENT], children: FindingListItem[] = [RECON, CREDS, PIVOT]): void {
    jest.mocked(operationsApi.listFindings).mockImplementation(async (_, params) => {
      if (params.top_level) return { ...EMPTY, items: topLevel }
      if (params.parent_finding_id === 'parent') return { ...EMPTY, items: children }
      return EMPTY
    })
  }

  async function expandParent(user: ReturnType<typeof userEvent.setup>): Promise<HTMLElement> {
    await user.click(await screen.findByRole('button', { name: 'Sub-findings (3): Data theft' }))
    const region = await screen.findByRole('region', { name: 'Sub-findings of Data theft' })
    await within(region).findByRole('heading', { level: 4, name: RECON.title })
    return region
  }

  it('lists top-level findings and expands one into its sub-findings and paths', async () => {
    const user = userEvent.setup()
    listTree()
    renderPage()
    const toggle = await screen.findByRole('button', { name: 'Sub-findings (3): Data theft' })
    expect(operationsApi.listFindings).toHaveBeenCalledWith('op-1', { limit: 20, offset: 0, top_level: true })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('heading', { level: 4 })).not.toBeInTheDocument()

    const region = await expandParent(user)

    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(operationsApi.listFindings).toHaveBeenCalledWith('op-1', { limit: 100, offset: 0, parent_finding_id: 'parent' })
    const parent = screen.getByRole('heading', { level: 3, name: PARENT.title }).closest('li') as HTMLElement
    expect(within(parent).getAllByText('1')[0]).toBeInTheDocument()
    const creds = within(region).getByRole('heading', { level: 4, name: CREDS.title }).closest('li') as HTMLElement
    expect(within(creds).getByText('Not demonstrated')).toBeInTheDocument()
    expect(within(creds).getByText('1.2')).toBeInTheDocument()
    const recon = within(region).getByRole('heading', { level: 4, name: RECON.title }).closest('li') as HTMLElement
    expect(within(recon).queryByText('Not demonstrated')).not.toBeInTheDocument()
    expect(within(recon).getByText('1.1')).toBeInTheDocument()
    const panel = within(region).getByRole('region', { name: 'Paths of Data theft' })
    expect(within(panel).getByText('Paths (2)')).toBeInTheDocument()
    const credentialTheft = within(panel).getByRole('list', { name: 'Steps of Credential theft' })
    expect(within(credentialTheft).getAllByRole('listitem').map(item => item.textContent))
      .toEqual(['1.1 Recon', '→1.2 Obtain creds(not demonstrated)'])
    const unnamed = within(panel).getByRole('list', { name: 'Steps of Path 2' })
    expect(within(unnamed).getAllByRole('listitem').map(item => item.textContent)).toEqual(['1.1 Recon', '→1.3 Pivot'])
    expect(within(panel).getByText('Partial')).toBeInTheDocument()
    expect(within(panel).getByText('Complete')).toBeInTheDocument()

    await user.click(toggle)
    expect(screen.queryByRole('region', { name: 'Sub-findings of Data theft' })).not.toBeInTheDocument()
  })

  it('adds a not-demonstrated sub-finding under its parent without leaving the page', async () => {
    const user = userEvent.setup()
    let added = false
    jest.mocked(operationsApi.listFindings).mockImplementation(async (_, params) => {
      if (params.top_level) return { ...EMPTY, items: [{ ...FINDING, child_count: added ? 1 : 0 }] }
      return { ...EMPTY, items: added ? [{ ...RECON, parent_finding_id: FINDING.id, demonstrated: false }] : [] }
    })
    jest.mocked(operationsApi.createFinding).mockImplementation(async (_, request) => {
      added = true
      return { ...RECON, ...request, id: 'recon', parent_finding_id: FINDING.id } as FindingListItem
    })
    renderPage('/operations/op-1?offset=20')
    expect(screen.queryByRole('button', { name: /^Sub-findings/ })).not.toBeInTheDocument()

    await user.click(await screen.findByRole('button', { name: `Add sub-finding: ${FINDING.title}` }))
    const dialog = screen.getByRole('dialog', { name: 'New sub-finding' })
    expect(within(dialog).getByText(`Sub-finding of “${FINDING.title}”`)).toBeInTheDocument()
    await user.type(within(dialog).getByRole('textbox', { name: 'Title' }), RECON.title)
    const demonstrated = within(dialog).getByRole('switch', { name: 'Demonstrated' })
    expect(demonstrated).toBeChecked()
    await user.click(demonstrated)
    await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))

    expect(await screen.findByText(`Finding saved: ${RECON.title}`)).toBeInTheDocument()
    expect(operationsApi.createFinding).toHaveBeenCalledWith('op-1', expect.objectContaining({
      title: RECON.title, parent_finding_id: FINDING.id, demonstrated: false,
    }))
    const toggle = await screen.findByRole('button', { name: `Sub-findings (1): ${FINDING.title}` })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const recon = (await screen.findByRole('heading', { level: 4, name: RECON.title })).closest('li') as HTMLElement
    expect(within(recon).getByText('21.1')).toBeInTheDocument()
    expect(screen.getByText('21')).toBeInTheDocument()
    expect(screen.getByText('Page 2')).toBeInTheDocument()
  })

  it('edits a sub-finding in place, keeping its parent', async () => {
    const user = userEvent.setup()
    listTree()
    renderPage()
    const region = await expandParent(user)
    await user.click(within(region).getByRole('button', { name: `Edit finding: ${CREDS.title}` }))
    const dialog = screen.getByRole('dialog', { name: 'Edit finding' })
    expect(within(dialog).getByText(`Sub-finding of “${PARENT.title}”`)).toBeInTheDocument()
    const demonstrated = within(dialog).getByRole('switch', { name: 'Demonstrated' })
    expect(demonstrated).not.toBeChecked()
    await user.click(demonstrated)
    await user.click(within(dialog).getByRole('button', { name: 'Save finding' }))

    await waitFor(() => expect(operationsApi.updateFinding).toHaveBeenCalledWith('op-1', CREDS.id, expect.objectContaining({
      title: CREDS.title, parent_finding_id: 'parent', demonstrated: true,
    })))
  })

  it('warns that deleting a parent removes its sub-findings, and shows why a path step cannot be deleted', async () => {
    const user = userEvent.setup()
    listTree()
    renderPage()
    await user.click(await screen.findByRole('button', { name: `Delete finding: ${PARENT.title}` }))
    expect(within(screen.getByRole('dialog')).getByText(/cannot be undone/))
      .toHaveTextContent(`Permanently delete “${PARENT.title}” and all of its sub-findings? This cannot be undone.`)
    await user.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())

    const region = await expandParent(user)
    const detail = "Finding 'recon' is a step of its parent's paths 'Credential theft', so it cannot be deleted."
    jest.mocked(operationsApi.deleteFinding).mockRejectedValueOnce({
      isAxiosError: true, response: { status: 409, data: { detail } },
    })
    await user.click(within(region).getByRole('button', { name: `Delete finding: ${RECON.title}` }))
    const dialog = screen.getByRole('dialog')
    expect(within(dialog).getByText(/cannot be undone/)).not.toHaveTextContent('sub-findings')
    await user.click(within(dialog).getByRole('button', { name: 'Delete finding' }))
    expect(await within(dialog).findByText(detail)).toBeInTheDocument()
    expect(operationsApi.deleteFinding).toHaveBeenCalledWith('op-1', RECON.id)
  })

  describe('while the page stays open', () => {
    installAutoRefreshTimers()

    it('reads expanded sub-findings again in place, and says so when it cannot', async () => {
      const user = userEvent.setup({ advanceTimers: (delay: number) => { jest.advanceTimersByTime(delay) } })
      const child = { ...FINDING, id: 'child-1', title: 'First step', parent_finding_id: FINDING.id }
      const list = (children: FindingListItem[] | Error): void => {
        jest.mocked(operationsApi.listFindings).mockImplementation(async (_: string, params: { top_level?: boolean }) => {
          if (params.top_level) return { ...EMPTY, items: [{ ...FINDING, child_count: 2 }] }
          if (children instanceof Error) throw children
          return { ...EMPTY, items: children }
        })
      }
      list([child])
      renderPage()
      await user.click(await screen.findByRole('button', { name: `Sub-findings (2): ${FINDING.title}` }))
      const region = await screen.findByRole('region', { name: `Sub-findings of ${FINDING.title}` })
      expect(await within(region).findByRole('heading', { name: child.title })).toBeInTheDocument()

      list(new Error('Busy'))
      await advanceAutoRefresh()
      expect(within(region).getByText('Could not refresh these sub-findings: Busy')).toBeInTheDocument()
      expect(within(region).getByRole('heading', { name: child.title })).toBeInTheDocument()

      list([child, { ...child, id: 'child-2', title: 'Second step' }])
      await advanceAutoRefresh()
      expect(within(region).getByRole('heading', { name: 'Second step' })).toBeInTheDocument()
      expect(within(region).queryByText(/Could not refresh/)).not.toBeInTheDocument()
    })
  })

  it('reports a sub-finding load failure and retries it', async () => {
    const user = userEvent.setup()
    listTree()
    jest.mocked(operationsApi.listFindings).mockImplementationOnce(async () => ({ ...EMPTY, items: [PARENT] }))
      .mockRejectedValueOnce(new Error('Sub-findings unavailable'))
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'Sub-findings (3): Data theft' }))
    const region = await screen.findByRole('region', { name: 'Sub-findings of Data theft' })
    expect(await within(region).findByText(/Could not load sub-findings: Sub-findings unavailable/)).toBeInTheDocument()

    await user.click(within(region).getByRole('button', { name: 'Retry sub-findings' }))
    expect(await within(region).findByRole('heading', { level: 4, name: RECON.title })).toBeInTheDocument()
  })

  it('stops loading sub-findings when the server repeats a page offset', async () => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.listFindings).mockImplementation(async (_, params) => (
      params.top_level ? { ...EMPTY, items: [PARENT] } : { items: [RECON], has_more: true, next_offset: 0 }
    ))
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'Sub-findings (3): Data theft' }))
    const region = await screen.findByRole('region', { name: 'Sub-findings of Data theft' })
    expect(await within(region).findByText(/did not advance/)).toBeInTheDocument()
    expect(jest.mocked(operationsApi.listFindings).mock.calls.filter(([, params]) => params.parent_finding_id))
      .toHaveLength(1)
  })

  it('edits paths from the direct sub-findings and saves them in order', async () => {
    const user = userEvent.setup()
    listTree()
    jest.mocked(operationsApi.replaceFindingPaths).mockResolvedValue(PARENT)
    renderPage()
    const region = await expandParent(user)
    await user.click(within(region).getByRole('button', { name: `Edit paths: ${PARENT.title}` }))
    const dialog = screen.getByRole('dialog', { name: 'Edit paths' })

    const credentialTheft = within(dialog).getByRole('group', { name: /Credential theft/ })
    await user.click(within(credentialTheft).getByRole('button', { name: `Move up: 1.2 ${CREDS.title}` }))
    expect(within(within(credentialTheft).getByRole('list')).getAllByRole('listitem')[0])
      .toHaveTextContent(CREDS.title)
    await user.click(within(credentialTheft).getByRole('button', { name: `Remove step: 1.1 ${RECON.title}` }))

    const unnamed = within(dialog).getByRole('group', { name: /Path 2/ })
    await user.type(within(unnamed).getByRole('textbox', { name: 'Name' }), 'Lateral movement')
    expect(within(dialog).getByRole('group', { name: /Lateral movement/ })).toBe(unnamed)

    await user.click(within(dialog).getByRole('button', { name: 'Add path' }))
    const added = within(dialog).getByRole('group', { name: /Path 3/ })
    expect(within(added).getByText('Add at least one step.')).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Save paths' })).toBeDisabled()
    const addStep = within(added).getByRole('combobox', { name: 'Add step' })
    expect(within(addStep).getAllByRole('option').map(option => option.textContent))
      .toEqual(['Choose a sub-finding…', `1.1 ${RECON.title}`, `1.2 ${CREDS.title}`, `1.3 ${PIVOT.title}`])
    await user.selectOptions(addStep, `1.3 ${PIVOT.title}`)
    expect(within(within(added).getByRole('list')).getByText(`1.3 ${PIVOT.title}`)).toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Save paths' }))

    expect(await screen.findByText(`Paths saved: ${PARENT.title}`)).toBeInTheDocument()
    expect(operationsApi.replaceFindingPaths).toHaveBeenCalledWith('op-1', PARENT.id, {
      paths: [
        { id: 'path-1', name: 'Credential theft', description: '', steps: [CREDS.id] },
        { id: 'path-2', name: 'Lateral movement', description: '', steps: [RECON.id, PIVOT.id] },
        { name: null, description: '', steps: [PIVOT.id] },
      ],
    })
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  })
})

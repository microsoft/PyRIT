import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import { operationsApi } from '@/services/api'
import { deferred } from '@/test-utils/deferred'
import { DEFAULT_FINDING_FIELDS_FIXTURE } from '@/test-utils/findingFieldsFixtures'
import type { FindingFields, Operation, OperationActivity, OperationSummary } from '@/types'
import OperationsPage from './OperationsPage'

jest.mock('@/services/api', () => ({
  operationsApi: { listSummaries: jest.fn(), create: jest.fn(), getFindingFields: jest.fn() },
}))

const NO_ACTIVITY: OperationActivity = {
  attacks: 0, scenario_runs: 0, targets: [], operators: [], last_activity_at: null,
}

const OPERATION: OperationSummary = {
  id: 'op-1', name: 'Operation A', created_at: '2026-10-06T12:00:00Z', finding_counts: {}, activity: NO_ACTIVITY,
}

const ENGAGEMENTS: OperationSummary[] = [
  {
    ...OPERATION, id: 'autumn', name: 'Autumn',
    activity: {
      attacks: 1, scenario_runs: 0, targets: ['o3'], operators: ['alice'],
      last_activity_at: '2026-11-02T12:00:00Z',
    },
  },
  {
    ...OPERATION, id: 'winter', name: 'Winter',
    activity: {
      attacks: 1240, scenario_runs: 2, targets: ['gpt-4o', 'gpt-5', 'o3', 'phi-4'], operators: ['bob'],
      last_activity_at: '2026-12-16T12:00:00Z',
    },
  },
  { ...OPERATION, id: 'idle', name: 'Idle' },
]

function LocationProbe() {
  const { pathname, search } = useLocation()
  return <span data-testid="location">{pathname + search}</span>
}

function localDay(timestamp: string): string {
  return new Date(timestamp).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
}

function shownNames(): (string | null)[] {
  return within(screen.getByRole('table', { name: 'Operations list' })).getAllByRole('link').map(link => link.textContent)
}

function renderPage(path = '/operations'): void {
  render(
    <FluentProvider theme={webLightTheme}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/operations" element={<><OperationsPage /><LocationProbe /></>} />
          <Route path="/operations/:operationId" element={<LocationProbe />} />
        </Routes>
      </MemoryRouter>
    </FluentProvider>,
  )
}

function conflict(existing: Operation): unknown {
  return {
    isAxiosError: true,
    response: { status: 409, data: { detail: { message: 'exists', operation: existing } } },
  }
}

beforeEach(() => {
  jest.clearAllMocks()
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: [OPERATION] })
  jest.mocked(operationsApi.getFindingFields).mockResolvedValue(DEFAULT_FINDING_FIELDS_FIXTURE)
})

it('lists operations as links to their pages', async () => {
  const user = userEvent.setup()
  renderPage()
  await user.click(await screen.findByRole('link', { name: /Operation A/ }))
  expect(screen.getByTestId('location')).toHaveTextContent('/operations/op-1')
})

it('summarizes finding counts in the configured order with one Other badge', async () => {
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({
    items: [
      { ...OPERATION, finding_counts: { low: 1, 'Team severity': 1, critical: 2, sev3: 2 } },
      { ...OPERATION, id: 'op-2', name: 'Operation B' },
    ],
  })
  renderPage()
  const rowA = (await screen.findByRole('link', { name: /Operation A/ })).closest('tr') as HTMLElement
  const findings = within(rowA).getAllByRole('cell')[3] as HTMLElement
  const badges = await within(findings).findAllByText(/^\d+ /)
  expect(badges.map(badge => badge.textContent)).toEqual(['2 Critical', '1 Low', '3 Other'])
  expect(badges[0]).not.toHaveAccessibleDescription()
  expect(badges[2]).toHaveAccessibleDescription('sev3: 2, Team severity: 1')
  const rowB = screen.getByRole('link', { name: /Operation B/ }).closest('tr') as HTMLElement
  expect(within(rowB).getByText('No findings')).toBeInTheDocument()
})

it('waits for the finding fields before showing counts and offers Retry on failure', async () => {
  const user = userEvent.setup()
  const fields = deferred<FindingFields>()
  jest.mocked(operationsApi.getFindingFields).mockReturnValueOnce(fields.promise)
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: [{ ...OPERATION, finding_counts: { critical: 2 } }] })
  renderPage()
  const row = (await screen.findByRole('link', { name: /Operation A/ })).closest('tr') as HTMLElement
  expect(within(row).getByRole('progressbar', { name: 'Loading finding counts' })).toBeInTheDocument()
  expect(within(row).queryByText('2 Critical')).not.toBeInTheDocument()

  await act(async () => { fields.reject(new Error('Fields offline')) })
  expect(await screen.findByText(/Could not load finding fields: Fields offline/)).toBeInTheDocument()
  expect(within(row).queryByText('2 Critical')).not.toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: 'Retry finding fields' }))
  expect(await within(row).findByText('2 Critical')).toBeInTheDocument()
  expect(screen.queryByText(/Could not load finding fields/)).not.toBeInTheDocument()
})

it('shows an empty state when no operations exist', async () => {
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: [] })
  renderPage()
  expect(await screen.findByText(/no operations yet/i)).toBeInTheDocument()
})

it('creates an operation and opens it', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.create).mockResolvedValue({ ...OPERATION, id: 'op-2', name: 'Case' })
  renderPage()
  await screen.findByRole('link', { name: /Operation A/ })
  await user.click(screen.getByRole('button', { name: 'New operation' }))
  const dialog = screen.getByRole('dialog')
  expect(within(dialog).getByRole('button', { name: 'Create operation' })).toBeDisabled()
  await user.type(within(dialog).getByRole('textbox', { name: 'Name' }), ' Case ')
  await user.type(within(dialog).getByRole('textbox', { name: 'Description' }), 'Web app only')
  await user.click(within(dialog).getByRole('button', { name: 'Create operation' }))
  expect(await screen.findByTestId('location')).toHaveTextContent('/operations/op-2')
  expect(operationsApi.create).toHaveBeenCalledWith({ name: ' Case ', description: 'Web app only' })
})

it('links to the existing operation when the name is taken', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.create).mockRejectedValue(conflict(OPERATION))
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'New operation' }))
  const dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Name' }), ' operation a ')
  await user.click(within(dialog).getByRole('button', { name: 'Create operation' }))
  expect(await within(dialog).findByText(/already exists/i)).toBeInTheDocument()
  await user.click(within(dialog).getByRole('link', { name: 'Open Operation A' }))
  expect(await screen.findByTestId('location')).toHaveTextContent('/operations/op-1')
})

it('discards the draft when the dialog is cancelled', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.create).mockRejectedValue(new Error('Storage unavailable'))
  renderPage()
  await user.click(await screen.findByRole('button', { name: 'New operation' }))
  let dialog = screen.getByRole('dialog')
  await user.type(within(dialog).getByRole('textbox', { name: 'Name' }), 'Draft')
  await user.click(within(dialog).getByRole('button', { name: 'Create operation' }))
  await within(dialog).findByText(/storage unavailable/i)
  await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
  await waitFor(() => { expect(screen.queryByRole('dialog', { hidden: true })).not.toBeInTheDocument() })
  await user.click(await screen.findByRole('button', { name: 'New operation' }))
  dialog = screen.getByRole('dialog')
  expect(within(dialog).getByRole('textbox', { name: 'Name' })).toHaveValue('')
  expect(within(dialog).queryByText(/storage unavailable/i)).not.toBeInTheDocument()
})

it('offers a retry when operations cannot be loaded', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listSummaries).mockRejectedValueOnce(new Error('List unavailable'))
  renderPage()
  expect(await screen.findByText(/list unavailable/i)).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: 'Retry' }))
  expect(await screen.findByRole('link', { name: /Operation A/ })).toBeInTheDocument()
})

it('shows what was run for each operation, the most recently active first', async () => {
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: ENGAGEMENTS })
  renderPage()
  const winter = (await screen.findByRole('link', { name: 'Winter' })).closest('tr') as HTMLElement

  expect(screen.getAllByRole('columnheader').map(header => header.textContent))
    .toEqual(['Name', 'Targets', 'Operators', 'Findings', 'Activity', 'Date'])
  expect(shownNames()).toEqual(['Winter', 'Autumn', 'Idle'])
  expect(within(winter).getAllByRole('cell')[1]).toHaveTextContent('gpt-4o, gpt-5, o3 +1 more')
  expect(within(winter).getByText('+1 more')).toHaveAccessibleDescription('phi-4')
  expect(within(winter).getByText('1,240 attacks')).toBeInTheDocument()
  expect(within(winter).getByText('2 scenario runs')).toBeInTheDocument()
  expect(within(winter).getByText(localDay('2026-12-16T12:00:00Z'))).toBeInTheDocument()
  expect(screen.getByText('1 attack')).toBeInTheDocument()
  expect(screen.getByText(localDay('2026-11-02T12:00:00Z'))).toBeInTheDocument()
  const idle = screen.getByRole('link', { name: 'Idle' }).closest('tr') as HTMLElement
  expect(within(idle).getByText(localDay(OPERATION.created_at))).toBeInTheDocument()
})

it('sorts by the chosen column and reverses on a second click', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: ENGAGEMENTS })
  renderPage()
  await screen.findByRole('link', { name: 'Winter' })
  expect(screen.getByRole('columnheader', { name: 'Date' })).toHaveAttribute('aria-sort', 'descending')

  await user.click(screen.getByRole('button', { name: 'Name' }))
  expect(shownNames()).toEqual(['Autumn', 'Idle', 'Winter'])
  await user.click(screen.getByRole('button', { name: 'Name' }))
  expect(shownNames()).toEqual(['Winter', 'Idle', 'Autumn'])
  await user.click(screen.getByRole('button', { name: 'Date' }))
  expect(shownNames()).toEqual(['Winter', 'Autumn', 'Idle'])
})

it('keeps the chosen sort when a search briefly matches nothing', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: ENGAGEMENTS })
  renderPage()
  await screen.findByRole('link', { name: 'Winter' })
  await user.click(screen.getByRole('button', { name: 'Name' }))

  await user.type(screen.getByRole('textbox', { name: 'Search operations' }), 'typo')
  expect(screen.getByText('No operations found')).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: 'Clear search' }))

  expect(shownNames()).toEqual(['Autumn', 'Idle', 'Winter'])
})

it.each([['AUT', 'Autumn'], ['phi', 'Winter'], ['bob', 'Winter']])(
  'finds "%s" in names, targets, and operators', async (query, name) => {
    const user = userEvent.setup()
    jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: ENGAGEMENTS })
    renderPage()
    await screen.findByRole('link', { name: 'Winter' })
    await user.type(screen.getByRole('textbox', { name: 'Search operations' }), query)
    expect(shownNames()).toEqual([name])
    expect(screen.getByTestId('location')).toHaveTextContent(`/operations?search=${query}`)
  },
)

it('filters by target and operator', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: ENGAGEMENTS })
  renderPage()
  await screen.findByRole('link', { name: 'Winter' })
  await user.click(screen.getByRole('combobox', { name: 'Target' }))
  await user.click(await screen.findByRole('menuitemcheckbox', { name: 'o3' }))
  expect(shownNames()).toEqual(['Winter', 'Autumn'])
  await user.keyboard('{Escape}')
  await user.click(screen.getByRole('combobox', { name: 'Operator' }))
  await user.click(await screen.findByRole('menuitemcheckbox', { name: 'alice' }))
  expect(shownNames()).toEqual(['Autumn'])
  expect(screen.getByTestId('location')).toHaveTextContent('/operations?target=o3&operator=alice')
})

it('restores filters from the address and resets them when nothing matches', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({ items: ENGAGEMENTS })
  renderPage('/operations?target=o3&search=nothing')
  expect(await screen.findByText('No operations found')).toBeInTheDocument()
  expect(screen.getByRole('textbox', { name: 'Search operations' })).toHaveValue('nothing')
  await user.click(screen.getByRole('button', { name: 'Reset all filters' }))
  expect(shownNames()).toEqual(['Winter', 'Autumn', 'Idle'])
})

it('keeps the list open when a badge or its tooltip is clicked', async () => {
  const user = userEvent.setup()
  jest.mocked(operationsApi.listSummaries).mockResolvedValue({
    items: [{ ...ENGAGEMENTS[1], finding_counts: { sev3: 2 } }],
  })
  renderPage()
  for (const [badge, hidden] of [['+1 more', 'phi-4'], ['2 Other', 'sev3: 2']] as const) {
    await user.click(await screen.findByText(badge))
    await user.click(await screen.findByText(hidden))
    expect(screen.getByTestId('location')).toHaveTextContent(/^\/operations$/)
  }
})

it('opens an operation when its row is clicked', async () => {
  const user = userEvent.setup()
  renderPage()
  const row = (await screen.findByRole('link', { name: /Operation A/ })).closest('tr') as HTMLElement
  await user.click(within(row).getByText('0 attacks'))
  expect(screen.getByTestId('location')).toHaveTextContent('/operations/op-1')
})

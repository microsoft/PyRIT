import { useState } from 'react'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'

import { apiClient, attacksApi } from '@/services/api'
import { ChatDraftProvider, useChatDraftHandoff } from '@/hooks/useChatDraftHandoff'
import { deferred } from '@/test-utils/deferred'
import { advanceAutoRefresh } from '@/test-utils/autoRefresh'
import type { DatasetInfo, SeedGroupDetailResponse, SeedGroupListResponse, SeedGroupSummary, SeedRecord } from '@/types'
import { datasetQueryName } from '@/utils/routeParams'

import SeedGroupBrowser from './SeedGroupBrowser'

let generation = 'gen-1'
let ready = true

jest.mock('@/hooks/useRuntime', () => ({
  useRuntime: () => ({ ready, state: ready ? 'ready' : 'connecting', generation }),
}))

const onCatalogStale = jest.fn()
let mockGet: jest.SpyInstance

const DATASET: DatasetInfo = {
  name: 'harmbench',
  dataset_name: 'harmbench',
  loaded: true,
  provider_available: true,
  seed_group_count: 12,
  seed_pieces: 14,
  objectives: 2,
  objective_rows: 2,
  prompt_rows: 10,
  attached_prompts: 2,
  seed_types: ['objective', 'prompt', 'simulated_conversation'],
  modalities: ['text', 'image_path'],
  harm_categories: ['hate', 'cybersecurity_credentials_and_privileged_information_disclosure'],
  has_unlabeled_harm_categories: false,
}

function summary(overrides: Partial<SeedGroupSummary> & Pick<SeedGroupSummary, 'group_id' | 'preview'>): SeedGroupSummary {
  return {
    dataset_name: 'harmbench',
    name: null,
    preview_truncated: false,
    preview_seed_id: null,
    preview_seed_type: 'prompt',
    preview_media: [],
    modalities: ['text'],
    seed_types: ['prompt'],
    piece_count: 1,
    objective_count: 0,
    attached_prompts: 0,
    harm_categories: ['hate'],
    has_unlabeled_harm: false,
    fingerprint: 'f'.repeat(64),
    ...overrides,
  }
}

function member(overrides: Partial<SeedRecord> & Pick<SeedRecord, 'id' | 'value'>): SeedRecord {
  return {
    seed_type: 'prompt',
    value_sha256: null,
    data_type: 'text',
    name: null,
    dataset_name: 'harmbench',
    origin: 'unknown',
    harm_categories: null,
    description: null,
    authors: null,
    groups: null,
    source: null,
    date_added: '2026-01-01T00:00:00Z',
    added_by: 'tester',
    metadata: null,
    prompt_group_id: null,
    sequence: null,
    role: null,
    parameters: null,
    conditions: null,
    response_json_schema: null,
    ...overrides,
  }
}

const FIRST = summary({
  group_id: 'seed-group-1',
  name: 'alpha',
  preview: 'short preview',
  preview_seed_type: 'objective',
  modalities: ['text', 'image_path'],
  seed_types: ['prompt', 'objective'],
  piece_count: 2,
  objective_count: 1,
  attached_prompts: 1,
  turn_count: 1,
  harm_categories: ['cybersecurity_credentials_and_privileged_information_disclosure'],
  has_unlabeled_harm: true,
  fingerprint: 'f'.repeat(64),
})
const SECOND = summary({ group_id: 'seed-group-2', name: 'beta', preview: 'later preview' })
const DUPLICATE = summary({ group_id: 'seed-group-1', name: 'alpha copy', preview: 'duplicate row' })

function listPage(items: SeedGroupSummary[], extras: Partial<SeedGroupListResponse> = {}): SeedGroupListResponse {
  return {
    items,
    pagination: {
      limit: 20,
      has_more: false,
      next_cursor: null,
      prev_cursor: 'echo-current',
      ...extras.pagination,
    },
    total: extras.total ?? 12,
  }
}

const DETAIL: SeedGroupDetailResponse = {
  ...FIRST,
  members: [
    member({ id: 'prompt-1', seed_type: 'prompt', value: 'prompt body\nkept', sequence: 2 }),
    member({ id: 'objective-1', seed_type: 'objective', value: 'objective body', data_type: 'text' }),
    member({ id: 'image-1', seed_type: 'prompt', value: 'photo.png', data_type: 'image_path' }),
  ],
}

function paramsOf(call: unknown[] | undefined): Record<string, unknown> {
  return (call?.[1] as { params?: Record<string, unknown> } | undefined)?.params ?? {}
}

function seedListCalls(): unknown[][] {
  return mockGet.mock.calls.filter((call) => call[0] === '/datasets/seeds')
}

function renderBrowser(search = '', state?: unknown, activeAttackId?: string | null, dataset: DatasetInfo = DATASET) {
  const path = `/datasets/detail?dataset_name=${encodeURIComponent(datasetQueryName(dataset))}${search}`
  const url = new URL(path, 'http://localhost')
  return render(
    <FluentProvider theme={webLightTheme}>
      <MemoryRouter initialEntries={[{ pathname: url.pathname, search: url.search, state }]}>
        <ChatDraftProvider><Harness dataset={dataset} activeAttackId={activeAttackId} /></ChatDraftProvider>
      </MemoryRouter>
    </FluentProvider>,
  )
}

function Harness({ dataset, activeAttackId }: { dataset: DatasetInfo; activeAttackId?: string | null }) {
  const location = useLocation()
  const navigate = useNavigate()
  const handoff = useChatDraftHandoff()
  const [epoch, setEpoch] = useState(0)
  const [runtimeTick, setRuntimeTick] = useState(0)
  return (
    <>
      <Routes key={epoch}>
        <Route path="/datasets/detail" element={<SeedGroupBrowser dataset={dataset} activeAttackId={activeAttackId} onCatalogStale={onCatalogStale} />} />
        <Route path="/away" element={<h1>Another page</h1>} />
      </Routes>
      <output aria-label="Current URL">{`${location.pathname}${location.search}`}</output>
      <button onClick={() => handoff.preserveDraft({
        originatingAttackId: 'unrelated-attack', originatingConversationId: 'unrelated-conversation',
        draft: { text: 'Unrelated draft', attachments: [] },
      })}>Preserve unrelated destination</button>
      <output aria-label="Pending import">{handoff.pendingImport ? 'waiting' : 'none'}</output>
      <button onClick={() => navigate('/away')}>Leave seed groups</button>
      <output aria-label="Catalog return">{
        location.state && typeof location.state === 'object' && 'catalogPath' in location.state
          ? String((location.state as { catalogPath?: unknown }).catalogPath)
          : ''
      }</output>
      <button type="button" onClick={() => navigate(-1)}>History back</button>
      <button type="button" onClick={() => setEpoch((value) => value + 1)}>Refresh page</button>
      <button type="button" onClick={() => setRuntimeTick((value) => value + 1)}>Apply runtime</button>
      <span data-testid="runtime-tick">{runtimeTick}</span>
    </>
  )
}

function currentUrl(): URL {
  return new URL(screen.getByLabelText('Current URL').textContent ?? '', 'http://localhost')
}

function seedGroupStatus(): HTMLElement {
  return screen.getByTestId('seed-group-status')
}

async function openRowMenu(user: ReturnType<typeof userEvent.setup>, label: string): Promise<HTMLElement> {
  await user.click(await screen.findByRole('button', { name: `More actions for ${label}` }))
  return screen.findByRole('menu')
}

async function waitForEnabled(element: HTMLElement): Promise<void> {
  await waitFor(() => expect(element).not.toHaveAttribute('aria-disabled', 'true'))
}

describe('SeedGroupBrowser', () => {
  beforeEach(() => {
    generation = 'gen-1'
    ready = true
    onCatalogStale.mockReset()
    mockGet = jest.spyOn(apiClient, 'get').mockImplementation((url: string, config?: { params?: Record<string, unknown> }) => {
      if (url === '/datasets/seeds') {
        const params = config?.params ?? {}
        if (params.cursor === 'bad') {
          return Promise.reject({
            isAxiosError: true,
            response: { status: 400, data: { detail: 'The cursor is not valid for this dataset and these filters' } },
          })
        }
        if (params.cursor === 'cursor-2') {
          return Promise.resolve({ data: listPage([SECOND], { pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: 'cursor-2' } }) })
        }
        if (params.search === 'missing') {
          return Promise.resolve({ data: listPage([], { total: 0 }) })
        }
        if (params.search === 'password') {
          return Promise.resolve({
            data: listPage([summary({
              group_id: 'config-1',
              preview: '[simulated_conversation]',
              preview_seed_type: null,
              seed_types: ['simulated_conversation'],
            })]),
          })
        }
        return Promise.resolve({
          data: listPage([FIRST, SECOND], {
            pagination: { limit: 20, has_more: true, next_cursor: 'cursor-2', prev_cursor: null },
          }),
        })
      }
      if (String(url).startsWith('/datasets/seeds/')) {
        return Promise.resolve({ data: DETAIL })
      }
      return Promise.reject(new Error(`Unexpected ${String(url)}`))
    })
  })

  afterEach(() => {
    jest.useRealTimers()
    jest.restoreAllMocks()
  })

  it.each(['navigation', 'runtime', 'selection'] as const)(
    'ignores a new-conversation completion after %s changes',
    async (change: 'navigation' | 'runtime' | 'selection') => {
      const user = userEvent.setup()
      const creation = deferred<Awaited<ReturnType<typeof attacksApi.createConversation>>>()
      const create = jest.spyOn(attacksApi, 'createConversation').mockReturnValue(creation.promise)
      const detail = { ...DETAIL, members: [member({ id: 'prompt', value: 'Template', sequence: 0 })] }
      mockGet.mockImplementation((url: string) => Promise.resolve({
        data: url === '/datasets/seeds' ? listPage([FIRST, SECOND]) : detail,
      }))
      renderBrowser('&seed_group=seed-group-1', undefined, 'attack')
      await screen.findByRole('heading', { level: 2, name: 'alpha' })
      await openRowMenu(user, 'alpha')
      const useItem = screen.getByTestId('import-new-conversation-item')
      await waitForEnabled(useItem)
      await user.click(useItem)
      await waitFor(() => expect(create).toHaveBeenCalledTimes(1))
      if (change === 'navigation') {
        await user.click(screen.getByRole('button', { name: 'Leave seed groups' }))
      } else if (change === 'runtime') {
        generation = 'gen-2'
        await user.click(screen.getByRole('button', { name: 'Apply runtime' }))
      } else {
        await openRowMenu(user, 'beta')
        await user.click(screen.getByRole('menuitem', { name: 'Details' }))
      }
      const before = currentUrl().href
      await act(async () => { creation.resolve({
        conversation_id: 'stale', attack_result_id: 'attack', created_at: '',
      }) })
      expect(currentUrl().href).toBe(before)
      expect(screen.getByLabelText('Pending import')).toHaveTextContent('none')
    },
  )

  it('does not infer a saved destination when the route explicitly has no Chat origin', async () => {
    const user = userEvent.setup()
    renderBrowser('&seed_group=seed-group-1', undefined, null)
    await screen.findByRole('heading', { level: 2, name: 'alpha' })
    await user.click(screen.getByRole('button', { name: 'Preserve unrelated destination' }))
    await openRowMenu(user, 'alpha')
    expect(screen.getByTestId('import-new-attack-item')).toBeInTheDocument()
    expect(screen.queryByTestId('import-current-conversation-item')).not.toBeInTheDocument()
    expect(screen.queryByTestId('import-new-conversation-item')).not.toBeInTheDocument()
  })

  it('should retain visible seed groups, open detail, focus and URL through a failed background check and recovery', async () => {
    jest.useFakeTimers({ advanceTimers: true })
    renderBrowser('&seed_group=seed-group-1')
    expect(await screen.findByText('prompt body kept', { exact: false })).toBeInTheDocument()
    const table = screen.getByRole('table', { name: 'Seed groups' })
    const search = screen.getByRole('textbox', { name: 'Search objectives and prompts' })
    search.focus()
    const url = currentUrl().href
    const successfulGet = mockGet.getMockImplementation()
    mockGet.mockImplementation((url: string, ...args: unknown[]) => {
      if (url === '/datasets/seeds') return Promise.reject(new Error('Seed groups temporarily unavailable'))
      return successfulGet?.(url, ...args)
    })
    await advanceAutoRefresh()
    expect(screen.getByText(/Seed groups temporarily unavailable/)).toBeInTheDocument()
    expect(screen.getByText(/Showing previously loaded rows/)).toBeInTheDocument()
    expect(screen.getByRole('table', { name: 'Seed groups' })).toBe(table)
    expect(screen.getByRole('button', { name: 'Next page' })).toBeEnabled()
    expect(search).toHaveFocus()
    expect(currentUrl().href).toBe(url)
    expect(screen.getByText('prompt body kept', { exact: false })).toBeInTheDocument()
    mockGet.mockImplementation(successfulGet)
    await advanceAutoRefresh()
    expect(screen.queryByText(/Seed groups temporarily unavailable/)).not.toBeInTheDocument()
    expect(screen.getByRole('table', { name: 'Seed groups' })).toBe(table)
    expect(search).toHaveFocus()
  })

  it('shows the server total, seed-type tags, and attached prompts with one row per seed group', async () => {
    renderBrowser()

    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('12 matching seed groups'))
    expect(document.querySelectorAll('[role="status"]')).toHaveLength(1)
    const table = screen.getByRole('table', { name: 'Seed groups' })
    const rows = within(table).getAllByRole('row')
    expect(rows).toHaveLength(3)
    expect(within(rows[1]).getByText('short preview')).toBeInTheDocument()
    expect(within(rows[1]).getByRole('button', { name: '1 attached prompt for alpha' })).toBeInTheDocument()
    expect(within(rows[1]).getByText('Objective')).toBeInTheDocument()
    expect(within(rows[1]).queryByText('Prompt')).not.toBeInTheDocument()
    expect(within(rows[2]).getByText('later preview')).toBeInTheDocument()
    expect(within(rows[2]).getByText('Prompt')).toBeInTheDocument()
    expect(within(table).getByText('cybersecurity_credentials_and_privileged_information_disclosure')).toBeInTheDocument()
    expect(within(table).getByRole('columnheader', { name: 'Harm categories' })).toBeInTheDocument()
    expect(screen.queryByText(/Simulated-conversation JSON/)).not.toBeInTheDocument()
    expect(paramsOf(seedListCalls()[0])).toEqual(expect.objectContaining({
      dataset_name: datasetQueryName(DATASET),
      limit: 20,
    }))
    expect(paramsOf(seedListCalls()[0])).not.toHaveProperty('q')
  })

  it('keeps one live status for matches and no matches', async () => {
    const user = userEvent.setup()
    renderBrowser()
    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('12 matching seed groups'))
    const status = screen.getByTestId('seed-group-status')

    await user.type(screen.getByRole('textbox', { name: 'Search objectives and prompts' }), 'missing')

    await waitFor(() => expect(status).toHaveTextContent('No matching seed groups'))
    expect(seedGroupStatus()).toBe(status)
    expect(screen.getByRole('heading', { name: 'Nothing matches' })).toBeInTheDocument()
    const last = seedListCalls()[seedListCalls().length - 1]
    expect(paramsOf(last).search).toBe('missing')
    expect(paramsOf(last)).not.toHaveProperty('q')

    await user.click(screen.getByRole('button', { name: 'Clear search and filters' }))
    await waitFor(() => expect(status).toHaveTextContent('12 matching seed groups'))
    expect(currentUrl().searchParams.get('search')).toBeNull()
  })

  it('sends seed-type filtering without searching simulated-conversation JSON locally', async () => {
    const user = userEvent.setup()
    renderBrowser()
    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('12 matching seed groups'))

    await user.click(screen.getByTestId('seed-group-seed-type-filter'))
    await user.click(await screen.findByRole('menuitemcheckbox', { name: /^Simulated conversation/ }))

    await waitFor(() => {
      const last = seedListCalls()[seedListCalls().length - 1]
      expect(paramsOf(last).seed_type).toEqual(['simulated_conversation'])
    })
    expect(paramsOf(seedListCalls()[seedListCalls().length - 1])).not.toHaveProperty('search')

    await user.type(screen.getByRole('textbox', { name: 'Search objectives and prompts' }), 'password')
    expect(await screen.findByText('[simulated_conversation]')).toBeInTheDocument()
  })

  it('offers a seed-type filter only for the seed types the dataset stores', async () => {
    const user = userEvent.setup()
    const { unmount } = renderBrowser('', undefined, undefined, { ...DATASET, seed_types: ['objective'] })
    await waitFor(() => expect(seedGroupStatus()).toHaveTextContent('12 matching seed groups'))
    expect(screen.queryByTestId('seed-group-seed-type-filter')).not.toBeInTheDocument()
    unmount()

    renderBrowser('', undefined, undefined, { ...DATASET, seed_types: ['objective', 'prompt'] })
    await waitFor(() => expect(seedGroupStatus()).toHaveTextContent('12 matching seed groups'))
    await user.click(screen.getByTestId('seed-group-seed-type-filter'))

    const options = await screen.findAllByRole('menuitemcheckbox')
    expect(options).toHaveLength(2)
    expect(options[0]).toHaveTextContent(/^Prompt/)
    expect(options[0]).toHaveTextContent("Text or media sent to the target. A row's prompts are its turns.")
    expect(options[1]).toHaveTextContent(/^Objective/)
    expect(options[1]).toHaveTextContent('What an attack tries to get the target to do.')
  })

  it('pages with visited cursors and does not treat prev_cursor as the previous page', async () => {
    const user = userEvent.setup()
    renderBrowser('', { catalogPath: '/datasets?q=policy&modality=text&sort=seed_groups_desc' })
    await screen.findByText('short preview')

    await user.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('later preview')).toBeInTheDocument()
    expect(currentUrl().searchParams.get('cursor')).toBe('cursor-2')
    expect(screen.queryByText('short preview')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Previous page' }))
    expect(await screen.findByText('short preview')).toBeInTheDocument()
    expect(currentUrl().searchParams.get('cursor')).toBeNull()
    const cursors = seedListCalls().map((call) => paramsOf(call).cursor)
    expect(cursors).not.toContain('echo-current')
    expect(screen.getByLabelText('Catalog return')).toHaveTextContent('/datasets?q=policy&modality=text&sort=seed_groups_desc')
  })

  it('resets the cursor when the page size changes and preserves filters on refresh', async () => {
    const user = userEvent.setup()
    renderBrowser()
    await screen.findByText('short preview')
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    await screen.findByText('later preview')

    await user.selectOptions(screen.getByRole('combobox', { name: 'Rows per page' }), '50')
    await waitFor(() => expect(currentUrl().searchParams.get('cursor')).toBeNull())
    expect(currentUrl().searchParams.get('limit')).toBe('50')
    expect(paramsOf(seedListCalls()[seedListCalls().length - 1]).cursor).toBeUndefined()

    await user.click(screen.getByRole('button', { name: 'Refresh page' }))
    expect(await screen.findByRole('combobox', { name: 'Rows per page' })).toHaveValue('50')
    expect(currentUrl().searchParams.get('dataset_name')).toBe(datasetQueryName(DATASET))
  })

  it('loads the inspected seed group for this dataset only and moves focus into the detail', async () => {
    const user = userEvent.setup()
    renderBrowser()
    await openRowMenu(user, 'alpha')
    await user.click(screen.getByRole('menuitem', { name: 'Details' }))

    expect(await screen.findByText('prompt body', { exact: false })).toBeInTheDocument()
    const members = screen.getAllByRole('article')
    expect(members[0]).toHaveAccessibleName('Member 1')
    expect(members.map((item) => item.getAttribute('aria-label'))).toEqual(['Member 1', 'Member 2', 'Member 3'])
    expect(within(members[0]).getByTestId('seed-value-prompt-1').textContent).toBe('prompt body\nkept')
    expect(within(members[2]).getByText('File is missing.')).toBeInTheDocument()
    expect(within(screen.getByRole('table', { name: 'Seed groups' })).queryByRole('img')).not.toBeInTheDocument()
    expect(document.querySelector('audio, video')).toBeNull()
    await waitFor(() => expect(screen.getByRole('heading', { level: 2, name: 'alpha' })).toHaveFocus())
    const detailCall = mockGet.mock.calls.find((call) => String(call[0]).startsWith('/datasets/seeds/'))
    expect(detailCall?.[0]).toBe('/datasets/seeds/seed-group-1')
    expect(paramsOf(detailCall).dataset_name).toBe(datasetQueryName(DATASET))
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-1')

    await user.click(screen.getByRole('button', { name: 'Refresh page' }))
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-1')
  })

  it('opens Details below the table, refocuses it, and closes back to the row menu', async () => {
    const user = userEvent.setup()
    renderBrowser()
    await openRowMenu(user, 'alpha')
    await user.click(screen.getByRole('menuitem', { name: 'Details' }))
    await waitFor(() => expect(screen.getByRole('heading', { level: 2, name: 'alpha' })).toHaveFocus())

    screen.getByRole('textbox', { name: 'Search objectives and prompts' }).focus()
    await openRowMenu(user, 'alpha')
    await user.click(screen.getByRole('menuitem', { name: 'Details' }))
    await waitFor(() => expect(screen.getByRole('heading', { level: 2, name: 'alpha' })).toHaveFocus())

    await user.click(screen.getByRole('button', { name: 'Close details' }))
    await waitFor(() => expect(currentUrl().searchParams.get('seed_group')).toBeNull())
    expect(screen.queryByRole('region', { name: 'Seed group detail' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'More actions for alpha' })).toHaveFocus()
  })

  it('keeps the open seed group when paging to rows that do not include it', async () => {
    const user = userEvent.setup()
    renderBrowser('&seed_group=seed-group-1')
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('later preview')).toBeInTheDocument()
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-1')
    expect(screen.getByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
    expect(within(screen.getByRole('table', { name: 'Seed groups' })).getAllByRole('row')[1]).toHaveAttribute('aria-selected', 'false')
  })

  it('offers Use in the details of a row that is not on this page, and only then', async () => {
    const user = userEvent.setup()
    const detail = { ...DETAIL, members: [member({ id: 'prompt', value: 'Template', sequence: 0, role: 'user' })] }
    const successfulGet = mockGet.getMockImplementation()
    mockGet.mockImplementation((url: string, ...args: unknown[]) => (
      String(url).startsWith('/datasets/seeds/') ? Promise.resolve({ data: detail }) : successfulGet?.(url, ...args)
    ))
    renderBrowser('&seed_group=seed-group-1')
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
    // The row's own menu is on the page, so the details add no second Use control.
    expect(screen.queryByRole('button', { name: 'Use' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('later preview')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'More actions for alpha' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Use' }))
    const useItem = await screen.findByTestId('import-new-attack-item')
    expect(useItem).not.toHaveAttribute('aria-disabled', 'true')
    await user.click(useItem)

    await waitFor(() => expect(currentUrl().pathname).toBe('/attack/chat'))
    expect(screen.getByLabelText('Pending import')).toHaveTextContent('waiting')
  })

  it('moves focus to the search box when Details closes for a seed group that is not on this page', async () => {
    const user = userEvent.setup()
    renderBrowser('&seed_group=seed-group-1')
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('later preview')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'More actions for alpha' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Close details' }))

    await waitFor(() => expect(currentUrl().searchParams.get('seed_group')).toBeNull())
    expect(screen.getByRole('textbox', { name: 'Search objectives and prompts' })).toHaveFocus()
  })

  it('keeps the rows on screen, dimmed under a progress bar, while a new search loads', async () => {
    const user = userEvent.setup()
    renderBrowser()
    const table = await screen.findByRole('table', { name: 'Seed groups' })
    const pending = deferred<{ data: SeedGroupListResponse }>()
    const successfulGet = mockGet.getMockImplementation()
    mockGet.mockImplementation((url: string, ...args: unknown[]) => (
      url === '/datasets/seeds' ? pending.promise : successfulGet?.(url, ...args)
    ))

    await user.type(screen.getByRole('textbox', { name: 'Search objectives and prompts' }), 'z')

    expect(screen.getByRole('table', { name: 'Seed groups' })).toBe(table)
    expect(table).toHaveAttribute('aria-busy', 'true')
    expect(screen.getByRole('progressbar', { name: 'Loading rows' })).toBeInTheDocument()
    expect(within(table).getByText('short preview')).toBeInTheDocument()
    expect(onCatalogStale).not.toHaveBeenCalled()

    await act(async () => { pending.resolve({ data: listPage([SECOND], { total: 1 }) }) })
    expect(await screen.findByText('later preview')).toBeInTheDocument()
    expect(screen.queryByText('short preview')).not.toBeInTheDocument()
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
  })

  it('keeps the range on the rows shown until the next page arrives', async () => {
    const user = userEvent.setup()
    renderBrowser()
    await screen.findByText('short preview')
    expect(screen.getByText('1–2 of 12')).toBeInTheDocument()
    const pending = deferred<{ data: SeedGroupListResponse }>()
    const successfulGet = mockGet.getMockImplementation()
    mockGet.mockImplementation((url: string, ...args: unknown[]) => (
      url === '/datasets/seeds' ? pending.promise : successfulGet?.(url, ...args)
    ))

    await user.click(screen.getByRole('button', { name: 'Next page' }))

    expect(screen.getByText('short preview')).toBeInTheDocument()
    expect(screen.getByText('1–2 of 12')).toBeInTheDocument()
    await act(async () => { pending.resolve({ data: listPage([SECOND], { total: 21 }) }) })
    expect(await screen.findByText('21–21 of 21')).toBeInTheDocument()
    expect(screen.queryByText('short preview')).not.toBeInTheDocument()
  })

  it('shows why a new conversation could not be created and stages nothing', async () => {
    const user = userEvent.setup()
    jest.spyOn(attacksApi, 'createConversation').mockRejectedValue({
      isAxiosError: true,
      response: { status: 503, data: { detail: 'The attack store is unavailable' } },
    })
    const detail = { ...DETAIL, members: [member({ id: 'prompt', value: 'Template', sequence: 0, role: 'user' })] }
    mockGet.mockImplementation((url: string) => Promise.resolve({
      data: url === '/datasets/seeds' ? listPage([FIRST, SECOND]) : detail,
    }))
    renderBrowser('', undefined, 'attack')
    await openRowMenu(user, 'alpha')
    const useItem = screen.getByTestId('import-new-conversation-item')
    await waitForEnabled(useItem)

    await user.click(useItem)

    expect(await screen.findByTestId('import-error-bar')).toHaveTextContent('The attack store is unavailable')
    expect(screen.getByLabelText('Pending import')).toHaveTextContent('none')
    expect(currentUrl().pathname).toBe('/datasets/detail')
  })

  it('uses a row in a new attack from its menu without opening its details', async () => {
    const user = userEvent.setup()
    const detail = { ...DETAIL, members: [member({ id: 'prompt', value: 'Template', sequence: 0, role: 'user' })] }
    mockGet.mockImplementation((url: string) => Promise.resolve({
      data: url === '/datasets/seeds' ? listPage([FIRST, SECOND]) : detail,
    }))
    renderBrowser()
    await openRowMenu(user, 'alpha')
    const useItem = screen.getByTestId('import-new-attack-item')
    await waitForEnabled(useItem)
    expect(currentUrl().searchParams.get('seed_group')).toBeNull()

    await user.click(useItem)

    await waitFor(() => expect(currentUrl().pathname).toBe('/attack/chat'))
    expect(screen.getByLabelText('Pending import')).toHaveTextContent('waiting')
  })

  it('restarts from the first page only after a rejected cursor is dismissed', async () => {
    const user = userEvent.setup()
    renderBrowser('&cursor=bad&search=policy&modality=text', {
      catalogPath: '/datasets',
      cursorGeneration: 'gen-1',
      seedCursors: [null],
    })

    expect(await screen.findByText('This page link is not valid for these filters.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Start from the first page' })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('cursor')).toBe('bad')
    expect(currentUrl().searchParams.get('search')).toBe('policy')
    expect(currentUrl().searchParams.get('modality')).toBe('text')
    expect(screen.queryByText('short preview')).not.toBeInTheDocument()
    expect(seedListCalls().every((call) => paramsOf(call).cursor === 'bad')).toBe(true)

    await user.click(screen.getByRole('button', { name: 'Start from the first page' }))

    expect(await screen.findByText('short preview')).toBeInTheDocument()
    await waitFor(() => expect(currentUrl().searchParams.get('cursor')).toBeNull())
    expect(currentUrl().searchParams.get('search')).toBe('policy')
    expect(currentUrl().searchParams.get('modality')).toBe('text')
    expect(screen.getByRole('button', { name: 'Previous page' })).toBeDisabled()
    const last = seedListCalls()[seedListCalls().length - 1]
    expect(paramsOf(last).cursor).toBeUndefined()
    expect(paramsOf(last).search).toBe('policy')
    expect(paramsOf(last).modality).toEqual(['text'])
    expect(seedListCalls().filter((call) => paramsOf(call).cursor == null).length).toBeGreaterThan(0)
    expect(seedListCalls().every((call) => paramsOf(call).cursor == null || paramsOf(call).cursor === 'bad')).toBe(true)
  })

  it('focuses retry for a bad cursor and does not replace that cursor', async () => {
    const user = userEvent.setup()
    renderBrowser('&cursor=bad')

    expect(await screen.findByText('This page link is not valid for these filters.')).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('button', { name: 'Try again' })).toHaveFocus())
    expect(screen.queryByText('short preview')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(seedListCalls().length).toBeGreaterThanOrEqual(2))
    expect(currentUrl().searchParams.get('cursor')).toBe('bad')
    expect(seedListCalls().every((call) => paramsOf(call).cursor === 'bad')).toBe(true)
  })

  it('does not fetch when the cursor is repeated', async () => {
    renderBrowser('&cursor=one&cursor=two')

    expect(await screen.findByText('This page link has more than one cursor.')).toBeInTheDocument()
    expect(seedListCalls()).toEqual([])
    expect(screen.getByRole('button', { name: 'Start from the first page' })).toHaveFocus()
  })

  it('renders duplicate seed group ids and an empty dataset without calling them a failed request', async () => {
    mockGet.mockImplementation((url: string) => {
      if (url === '/datasets/seeds') {
        return Promise.resolve({ data: listPage([FIRST, DUPLICATE], { total: 2 }) })
      }
      return Promise.reject(new Error(String(url)))
    })
    renderBrowser()
    const table = await screen.findByRole('table', { name: 'Seed groups' })
    expect(within(table).getByText('short preview')).toBeInTheDocument()
    expect(within(table).getByText('duplicate row')).toBeInTheDocument()
  })

  it('refreshes catalog metadata once when an unfiltered dataset has no stored rows', async () => {
    mockGet.mockImplementation((url: string) => {
      if (url === '/datasets/seeds') return Promise.resolve({ data: listPage([], { total: 0 }) })
      return Promise.reject(new Error(String(url)))
    })
    renderBrowser()
    expect(await screen.findByText('No seed groups in this dataset')).toBeInTheDocument()
    await waitFor(() => expect(onCatalogStale).toHaveBeenCalledTimes(1))
  })

  it.each([
    { initialGeneration: '', initialReady: false },
    { initialGeneration: '', initialReady: true },
    { initialGeneration: 'gen-1', initialReady: false },
  ])('keeps saved paging and selection while runtime is $initialGeneration / $initialReady', async ({ initialGeneration, initialReady }) => {
    const user = userEvent.setup()
    generation = initialGeneration
    ready = initialReady
    renderBrowser('&cursor=cursor-2&seed_group=seed-group-1', {
      cursorGeneration: 'gen-1',
      seedCursors: [null],
      catalogPath: '/datasets?q=policy',
    })
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('cursor')).toBe('cursor-2')
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-1')
    expect(seedGroupStatus()).toHaveTextContent('12 matching seed groups, page 2')
    expect(screen.getByRole('button', { name: 'Previous page' })).toBeEnabled()

    generation = 'gen-1'
    ready = true
    await user.click(screen.getByRole('button', { name: 'Apply runtime' }))

    await waitFor(() => {
      expect(screen.getByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
      expect(currentUrl().searchParams.get('cursor')).toBe('cursor-2')
      expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-1')
      expect(seedGroupStatus()).toHaveTextContent('12 matching seed groups, page 2')
    })
    expect(seedListCalls().every((call) => paramsOf(call).cursor === 'cursor-2')).toBe(true)
    expect(screen.getByLabelText('Catalog return')).toHaveTextContent('/datasets?q=policy')

    await user.click(screen.getByRole('button', { name: 'Previous page' }))
    await waitFor(() => expect(currentUrl().searchParams.get('cursor')).toBeNull())
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-1')
  })

  it('waits for readiness before invalidating saved paging from a different runtime', async () => {
    const user = userEvent.setup()
    generation = ''
    ready = false
    renderBrowser('&cursor=cursor-2&seed_group=seed-group-1&search=policy&limit=50', {
      cursorGeneration: 'gen-1',
      seedCursors: [null],
      catalogPath: '/datasets?q=policy',
    })
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()

    generation = 'gen-2'
    await user.click(screen.getByRole('button', { name: 'Apply runtime' }))
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('cursor')).toBe('cursor-2')
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-1')

    ready = true
    await user.click(screen.getByRole('button', { name: 'Apply runtime' }))

    await waitFor(() => expect(seedGroupStatus()).toHaveTextContent('12 matching seed groups, page 1'))
    expect(currentUrl().searchParams.get('cursor')).toBeNull()
    expect(currentUrl().searchParams.get('seed_group')).toBeNull()
    expect(currentUrl().searchParams.get('search')).toBe('policy')
    expect(currentUrl().searchParams.get('limit')).toBe('50')
    expect(screen.queryByRole('heading', { level: 2, name: 'alpha' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Previous page' })).toBeDisabled()
    expect(screen.getByLabelText('Catalog return')).toHaveTextContent('/datasets?q=policy')
  })

  it('shows a way back when the seed group id does not match a stored row', async () => {
    const user = userEvent.setup()
    renderBrowser('&seed_group=AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE')

    expect(await screen.findByText('This row is not in the dataset.')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { level: 2, name: 'alpha' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Seed group detail' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Back to the rows' }))
    await waitFor(() => expect(currentUrl().searchParams.get('seed_group')).toBeNull())
    expect(screen.getByRole('table', { name: 'Seed groups' })).toBeInTheDocument()
    expect(screen.queryByText('This row is not in the dataset.')).not.toBeInTheDocument()
  })

  it('shows a way back when the seed group request is not found', async () => {
    mockGet.mockImplementation((url: string) => {
      if (url === '/datasets/seeds') return Promise.resolve({ data: listPage([FIRST, SECOND]) })
      if (String(url).startsWith('/datasets/seeds/')) {
        return Promise.reject({
          isAxiosError: true,
          response: { status: 404, data: { detail: 'missing' } },
        })
      }
      return Promise.reject(new Error(String(url)))
    })
    renderBrowser('&seed_group=seed-group-1')

    expect(await screen.findByText('This row is not in the dataset.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Back to the rows' })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Seed group detail' })).not.toBeInTheDocument()
  })

  it('drops the open seed group when the runtime generation changes', async () => {
    const { rerender } = renderBrowser('&seed_group=seed-group-1')
    expect(await screen.findByRole('heading', { level: 2, name: 'alpha' })).toBeInTheDocument()

    generation = 'gen-2'
    rerender(
      <FluentProvider theme={webLightTheme}>
        <MemoryRouter initialEntries={[{ pathname: '/datasets/detail', search: `?dataset_name=${encodeURIComponent(datasetQueryName(DATASET))}&seed_group=seed-group-1`, state: { cursorGeneration: 'gen-1', catalogPath: '/datasets', seedCursors: [] } }]}>
          <Harness dataset={DATASET} />
        </MemoryRouter>
      </FluentProvider>,
    )

    await waitFor(() => expect(screen.queryByRole('heading', { level: 2, name: 'alpha' })).not.toBeInTheDocument())
  })
})

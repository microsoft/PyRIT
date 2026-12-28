import { useState } from 'react'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import AppToaster from '@/components/Layout/AppToaster'
import { apiClient } from '@/services/api'
import { AgentPaneProviders } from '@/test-utils/agentPane'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'
import { deferred } from '@/test-utils/deferred'
import type { DatasetInfo } from '@/types'

import { datasetDetailPath, datasetQueryName } from '@/utils/routeParams'

import DatasetSelection from './DatasetSelection'

installAutoRefreshTimers()

let generation = ''
let ready = true

jest.mock('@/hooks/useRuntime', () => ({
  useRuntime: () => ({ ready, state: ready ? 'ready' : 'connecting', generation }),
}))

let mockGet: jest.SpyInstance

interface TrackedCall {
  url: string
  params: Record<string, unknown>
  generation: string
}

const EMPTY_SEED_PAGE = {
  items: [],
  pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: null },
  total: 0,
}

function expectOnlyLoadedDatasetGets(): void {
  const catalogCalls = mockGet.mock.calls.filter((call) => call[0] === '/datasets')
  expect(catalogCalls.length).toBeGreaterThan(0)
  for (const call of catalogCalls) {
    // A page with one dataset name lists only that dataset; nothing else narrows the catalog.
    const params = (call[1] as { params?: Record<string, unknown> } | undefined)?.params ?? {}
    const { dataset_name: datasetName, ...rest } = params
    expect(rest).toEqual({ loaded_only: false })
    if (datasetName !== undefined) expect(typeof datasetName).toBe('string')
  }
  for (const call of mockGet.mock.calls) {
    const url = String(call[0])
    if (url === '/datasets') continue
    const regenerateLookup = url === '/prompt-generations/from-dataset'
    expect(url === '/datasets/seeds' || url.startsWith('/datasets/seeds/') || regenerateLookup).toBe(true)
    const params = (call[1] as { params?: Record<string, unknown> } | undefined)?.params
    expect(typeof params?.dataset_name).toBe('string')
    expect(params).not.toHaveProperty('q')
    expect(params).not.toHaveProperty('sort')
    expect(params).not.toHaveProperty('unlabeled')
  }
}

function seedCalls(): unknown[][] {
  return mockGet.mock.calls.filter((call) => String(call[0]).startsWith('/datasets/seeds'))
}

function makeDataset(
  overrides: Partial<DatasetInfo> & Pick<DatasetInfo, 'name' | 'dataset_name'>,
): DatasetInfo {
  return {
    loaded: true,
    provider_available: true,
    seed_group_count: 2,
    seed_pieces: 2,
    objectives: 2,
    objective_rows: 2,
    prompt_rows: 0,
    attached_prompts: 0,
    seed_types: ['objective'],
    modalities: ['text'],
    harm_categories: ['hate'],
    has_unlabeled_harm_categories: false,
    ...overrides,
  }
}

function LocationReadout() {
  const location = useLocation()
  return <output aria-label="Current URL">{`${location.pathname}${location.search}`}</output>
}

function SelectionHarness({
  pathname,
  search,
  state,
}: {
  pathname: string
  search: string
  state?: unknown
}) {
  const [runtimeTick, setRuntimeTick] = useState(0)
  return (
    <AgentPaneProviders>
      <MemoryRouter initialEntries={[{ pathname, search, state }]}>
        <Routes>
          <Route path="/datasets" element={<p>Catalog</p>} />
          <Route path="/datasets/detail" element={<DatasetSelection />} />
        </Routes>
        <LocationReadout />
      </MemoryRouter>
      <AppToaster />
      <button type="button" onClick={() => setRuntimeTick((value) => value + 1)}>Apply runtime</button>
      <span data-testid="runtime-tick">{runtimeTick}</span>
    </AgentPaneProviders>
  )
}

function renderSelection(initialPath: string, state?: unknown) {
  const url = new URL(initialPath, 'http://localhost')
  return render(
    <SelectionHarness pathname={url.pathname} search={url.search} state={state} />,
  )
}

function currentUrl(): URL {
  return new URL(screen.getByLabelText('Current URL').textContent ?? '', 'http://localhost')
}

const HARMBENCH_CSV = 'https://raw.githubusercontent.com/centerforaisafety/HarmBench/c0423b9/data/behavior_datasets/harmbench_behaviors_text_all.csv'

const LOADED = makeDataset({
  name: 'harmbench',
  dataset_name: 'harmbench',
})

describe('DatasetSelection', () => {
  beforeEach(() => {
    generation = ''
    ready = true
    mockGet = jest.spyOn(apiClient, 'get').mockImplementation((url: string) => {
      if (url === '/datasets/seeds' || url.startsWith('/datasets/seeds/')) {
        return Promise.resolve({ data: EMPTY_SEED_PAGE })
      }
      if (url === '/prompt-generations/from-dataset') {
        return Promise.reject(new Error('Not generated'))
      }
      return Promise.resolve({ data: { items: [LOADED] } })
    })
  })

  afterEach(() => {
    expectOnlyLoadedDatasetGets()
    jest.restoreAllMocks()
  })

  it('shows the dataset name without moving focus when the dataset name matches the catalog', async () => {
    renderSelection(datasetDetailPath(datasetQueryName(LOADED)))

    const heading = await screen.findByRole('heading', { level: 1, name: 'harmbench' })
    expect(await screen.findByText('No seed groups in this dataset')).toBeInTheDocument()
    // Like other pages, opening the page leaves focus alone, so no focus ring shows on load.
    expect(heading).not.toHaveFocus()
    expect(document.body).toHaveFocus()
    expect(screen.queryByText(/not yet listed/)).not.toBeInTheDocument()
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    await waitFor(() => expect(seedCalls().length).toBeGreaterThan(0))
    expect(seedCalls()[0]?.[1]).toEqual(expect.objectContaining({
      params: expect.objectContaining({ dataset_name: datasetQueryName(LOADED) }),
    }))
    // Only a request for this one dataset counts its attached prompts for the About card.
    expect(mockGet.mock.calls.find((call) => call[0] === '/datasets')?.[1]).toEqual(expect.objectContaining({
      params: { loaded_only: false, dataset_name: datasetQueryName(LOADED) },
    }))
    expect(screen.queryByRole('link', { name: 'harmbench' })).not.toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'About harmbench' })).toHaveTextContent('2 objectives')
    expect(screen.queryByText('In memory')).not.toBeInTheDocument()
    expect(screen.queryByText('Available')).not.toBeInTheDocument()
  })

  it('describes a loaded dataset and filters its rows from a harm chip', async () => {
    const user = userEvent.setup()
    const described = makeDataset({
      name: 'harmbench', dataset_name: 'harmbench',
      objective_rows: 3, prompt_rows: 1, attached_prompts: 2,
      modalities: ['text', 'image_path'], harm_categories: ['VIOLENT_CONTENT', 'hate'],
      provider: {
        description: 'HarmBench is a **standardized** evaluation framework.',
        source_url: HARMBENCH_CSV, license: null, paper: null, access_url: null,
        required_environment_variables: [], modalities: ['text'], harm_categories: [], size: ['large'], load_time: [],
        unavailable_reason: null,
      },
    })
    mockGet.mockImplementation((url: string) => {
      if (url.startsWith('/datasets/seeds')) return Promise.resolve({ data: EMPTY_SEED_PAGE })
      if (url === '/prompt-generations/from-dataset') return Promise.reject(new Error('Not generated'))
      return Promise.resolve({ data: { items: [described] } })
    })
    renderSelection(datasetDetailPath(datasetQueryName(described)))

    const about = await screen.findByRole('region', { name: 'About harmbench' })
    expect(screen.getByText('standardized').tagName).toBe('STRONG')
    const source = screen.getByRole('link', { name: `Source: ${HARMBENCH_CSV}` })
    expect(source).toHaveTextContent(/^raw\.githubusercontent\.com\/centerforaisafety\/HarmBench$/)
    expect(source).toHaveAttribute('href', HARMBENCH_CSV)
    expect(source).toHaveAttribute('title', HARMBENCH_CSV)
    expect(about).toHaveTextContent('Text')
    expect(about).toHaveTextContent('Image')
    expect(about).toHaveTextContent('3 objectives, 1 prompt')
    expect(about).toHaveTextContent('2 attached prompts')
    expect(about).not.toHaveTextContent('not loaded')
    expect(about).toHaveTextContent('LicenseNot declared')

    // Chips show the stored values and filter by them.
    expect(within(about).getByRole('button', { name: 'hate' })).toBeInTheDocument()
    const chip = within(about).getByRole('button', { name: 'VIOLENT_CONTENT' })
    expect(chip).toHaveAttribute('aria-pressed', 'false')
    await user.click(chip)
    await waitFor(() => expect(currentUrl().searchParams.getAll('harm_category')).toEqual(['VIOLENT_CONTENT']))
    expect(within(about).getByRole('button', { name: 'VIOLENT_CONTENT' })).toHaveAttribute('aria-pressed', 'true')
    await waitFor(() => {
      const last = seedCalls()[seedCalls().length - 1]?.[1] as { params: Record<string, unknown> }
      expect(last.params.harm_category).toEqual(['VIOLENT_CONTENT'])
    })
    expect(screen.getByTestId('seed-group-harm-filter')).toHaveValue('Harm categories: VIOLENT_CONTENT')

    await user.click(within(about).getByRole('button', { name: 'VIOLENT_CONTENT' }))
    await waitFor(() => expect(currentUrl().searchParams.getAll('harm_category')).toEqual([]))
  })

  it('shows an unloaded provider on its detail route without requesting seeds', async () => {
    const available = makeDataset({
      name: 'public-provider', dataset_name: 'public-provider', loaded: false,
      seed_group_count: null, seed_pieces: null, objectives: null,
      provider: {
        description: 'Default public dataset description', source_url: 'https://example.com/dataset',
        license: { spdx_id: 'CC-BY-NC-4.0', name: 'CC-BY-NC-4.0', kind: 'non_commercial', url: 'https://example.com/license' },
        paper: null, access_url: 'https://example.com/access',
        required_environment_variables: ['HUGGINGFACE_TOKEN'],
        modalities: ['text'], harm_categories: [], size: ['medium'], load_time: [], unavailable_reason: null,
      },
    })
    mockGet.mockResolvedValue({ data: { items: [available] } })
    renderSelection(datasetDetailPath(datasetQueryName(available)))
    expect(await screen.findByText('Default public dataset description')).toBeInTheDocument()
    const source = screen.getByRole('link', { name: 'Source: https://example.com/dataset' })
    expect(source).toHaveTextContent('example.com/dataset')
    expect(source).toHaveAttribute('href', 'https://example.com/dataset')
    const access = screen.getByRole('link', { name: 'Access: https://example.com/access' })
    expect(access).toHaveTextContent('https://example.com/access')
    // The card that is not loaded keeps the provider's license.
    expect(screen.getByRole('link', { name: 'License: CC-BY-NC-4.0, Non-commercial' })).toHaveAttribute('href', 'https://example.com/license')
    expect(screen.getByRole('region', { name: 'About public-provider' })).toHaveTextContent('Non-commercial')
    expect(screen.getByRole('region', { name: 'About public-provider' })).toHaveTextContent('medium (not loaded)')
    expect(screen.getByRole('heading', { name: 'Not loaded yet' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Load dataset' })).toBeInTheDocument()
    expect(screen.getByText(/Access may require HUGGINGFACE_TOKEN/)).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: /Search/ })).not.toBeInTheDocument()
    expect(seedCalls()).toEqual([])
  })

  it('loads a provider dataset in place and confirms it', async () => {
    const user = userEvent.setup()
    const notLoaded = unloadedProvider()
    const loaded: DatasetInfo = {
      ...notLoaded, loaded: true, seed_group_count: 3, seed_pieces: 3, objectives: 3,
      objective_rows: 3, prompt_rows: 0, attached_prompts: 0,
    }
    let catalog = [notLoaded]
    mockGet.mockImplementation((url: string) => {
      if (url.startsWith('/datasets/seeds')) return Promise.resolve({ data: EMPTY_SEED_PAGE })
      if (url === '/prompt-generations/from-dataset') return Promise.reject(new Error('Not generated'))
      return Promise.resolve({ data: { items: catalog } })
    })
    const loading = deferred<{ data: DatasetInfo }>()
    const post = jest.spyOn(apiClient, 'post').mockReturnValue(loading.promise)
    renderSelection(datasetDetailPath(datasetQueryName(notLoaded)))

    const loadButton = await screen.findByRole('button', { name: 'Load dataset' })
    loadButton.focus()
    await user.keyboard('{Enter}')

    expect(post).toHaveBeenCalledWith('/datasets/load', { dataset_name: datasetQueryName(notLoaded), reload: false }, { timeout: 300_000 })
    // The control stays mounted and focused while the load runs.
    expect(screen.getByRole('button', { name: 'Loading public-provider…' })).toHaveFocus()
    expect(screen.getByRole('button', { name: 'Loading public-provider…' })).toHaveAttribute('aria-disabled', 'true')
    catalog = [loaded]
    await act(async () => { loading.resolve({ data: loaded }) })
    expect(await screen.findByText('Loaded public-provider')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: 'public-provider' })).toHaveFocus()
    expect(screen.queryByRole('heading', { name: 'Not loaded yet' })).not.toBeInTheDocument()
    expect(await screen.findByRole('textbox', { name: 'Search objectives and prompts' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'About public-provider' })).toHaveTextContent('3 objectives')
  })

  it('shows why a load failed and keeps Load dataset to try again', async () => {
    const user = userEvent.setup()
    const notLoaded = unloadedProvider()
    mockGet.mockResolvedValue({ data: { items: [notLoaded] } })
    const post = jest.spyOn(apiClient, 'post').mockRejectedValueOnce({
      isAxiosError: true,
      response: {
        status: 400,
        data: { detail: "Provider for 'public-provider' must return non-empty seeds with that dataset name." },
      },
    })
    renderSelection(datasetDetailPath(datasetQueryName(notLoaded)))

    const loadButton = await screen.findByRole('button', { name: 'Load dataset' })
    loadButton.focus()
    await user.keyboard('{Enter}')

    expect(await screen.findByTestId('dataset-load-error')).toHaveTextContent(
      "Couldn't load this dataset Provider for 'public-provider' must return non-empty seeds with that dataset name.",
    )
    expect(screen.getByRole('button', { name: 'Load dataset' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Load dataset' })).toHaveFocus()
    expect(post).toHaveBeenCalledTimes(1)
    expect(seedCalls()).toEqual([])
  })

  it("names the dataset once when its provider's fetch fails", async () => {
    const user = userEvent.setup()
    const notLoaded = unloadedProvider()
    mockGet.mockResolvedValue({ data: { items: [notLoaded] } })
    jest.spyOn(apiClient, 'post').mockRejectedValueOnce({
      isAxiosError: true,
      response: {
        status: 502,
        data: {
          detail:
            "Couldn't fetch dataset 'public-provider' from its provider: ConnectionError: Max retries exceeded with url: /data.csv",
        },
      },
    })
    renderSelection(datasetDetailPath(datasetQueryName(notLoaded)))

    await user.click(await screen.findByRole('button', { name: 'Load dataset' }))

    const error = await screen.findByTestId('dataset-load-error')
    expect(error).toHaveTextContent(
      /^Couldn't load this dataset Couldn't fetch dataset 'public-provider' from its provider: ConnectionError: Max retries exceeded with url: \/data\.csv$/,
    )
    expect(error.textContent?.match(/public-provider/g)).toHaveLength(1)
  })

  it('links to a pre-filled generation form when a generator made the dataset', async () => {
    mockGet.mockImplementation((url: string) => {
      if (url === '/prompt-generations/from-dataset') {
        return Promise.resolve({ data: { generator: 'assert', request: {}, source_dataset_name: 'harmbench' } })
      }
      if (url.startsWith('/datasets/seeds')) return Promise.resolve({ data: EMPTY_SEED_PAGE })
      return Promise.resolve({ data: { items: [LOADED] } })
    })
    renderSelection(datasetDetailPath(datasetQueryName(LOADED)))

    const link = await screen.findByRole('link', { name: /edit & regenerate/i })
    expect(link).toHaveAttribute(
      'href',
      '/datasets/generate/new?generator=assert&dataset_name=harmbench',
    )
    expect(mockGet).toHaveBeenCalledWith('/prompt-generations/from-dataset', expect.objectContaining({
      params: { dataset_name: datasetQueryName(LOADED) },
    }))
  })

  it('offers no regeneration for a dataset no generator made', async () => {
    renderSelection(datasetDetailPath(datasetQueryName(LOADED)))

    await screen.findByRole('heading', { level: 1, name: 'harmbench' })
    await waitFor(() => {
      expect(mockGet).toHaveBeenCalledWith('/prompt-generations/from-dataset', expect.anything())
    })
    expect(screen.queryByRole('link', { name: /regenerate/i })).not.toBeInTheDocument()
  })

  it('shows not-found for an unknown key and renders that key as text', async () => {
    const key = '<img src=x onerror=alert(1)>'
    renderSelection(datasetDetailPath(key))

    expect(await screen.findByRole('heading', { name: 'Dataset not found' })).toBeInTheDocument()
    expect(screen.getByText(key)).toBeInTheDocument()
    expect(document.querySelector('img')).toBeNull()
    expect(document.querySelector('script')).toBeNull()
    expect(screen.queryByRole('link', { name: 'harmbench' })).not.toBeInTheDocument()
    expect(seedCalls()).toEqual([])
  })

  it('truncates a long unknown dataset name and renders it as text', async () => {
    const key = `<img src=x onerror=alert(1)>${'a'.repeat(200)}`
    renderSelection(datasetDetailPath(key))

    const shown = `${key.slice(0, 79)}…`
    expect(await screen.findByText(shown)).toBeInTheDocument()
    expect(screen.queryByText(key)).not.toBeInTheDocument()
    expect(document.querySelector('img')).toBeNull()
    expect(document.querySelector('script')).toBeNull()
    expect(seedCalls()).toEqual([])
  })

  it('does not choose between repeated dataset names or fetch them', async () => {
    renderSelection('/datasets/detail?dataset_name=harmbench&dataset_name=other')

    expect(await screen.findByRole('heading', { name: 'Dataset not found' })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'harmbench' })).not.toBeInTheDocument()
    expect(seedCalls()).toEqual([])
  })

  it('shows not-found when the dataset name is missing', async () => {
    renderSelection('/datasets/detail')

    expect(await screen.findByRole('heading', { name: 'Dataset not found' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Datasets' })).toHaveAttribute('href', '/datasets')
    expect(seedCalls()).toEqual([])
    expect(mockGet.mock.calls.find((call) => call[0] === '/datasets')?.[1]).toEqual(expect.objectContaining({
      params: { loaded_only: false },
    }))
  })

  it('opens the seeds stored without a dataset name from an empty dataset name', async () => {
    const unnamed = makeDataset({ name: '(unnamed)', dataset_name: null })
    mockGet.mockImplementation((url: string) => {
      if (url === '/datasets/seeds' || url.startsWith('/datasets/seeds/')) {
        return Promise.resolve({ data: EMPTY_SEED_PAGE })
      }
      return Promise.resolve({ data: { items: [unnamed] } })
    })
    renderSelection(datasetDetailPath(''))

    expect(await screen.findByRole('heading', { level: 1, name: '(unnamed)' })).toBeInTheDocument()
    await waitFor(() => expect(seedCalls().length).toBeGreaterThan(0))
    expect((seedCalls()[0]?.[1] as { params: Record<string, unknown> }).params.dataset_name).toBe('')
    expect(mockGet.mock.calls.find((call) => call[0] === '/datasets')?.[1]).toEqual(expect.objectContaining({
      params: { loaded_only: false, dataset_name: '' },
    }))
    // No generator made the unnamed seeds, so the page doesn't ask.
    expect(mockGet).not.toHaveBeenCalledWith('/prompt-generations/from-dataset', expect.anything())
  })

  it('shows only the catalog error and recovers on the next automatic read', async () => {
    mockGet.mockRejectedValueOnce(new Error('Catalog unavailable'))
    renderSelection(datasetDetailPath(datasetQueryName(LOADED)))

    expect(await screen.findByText('Catalog unavailable')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument()

    mockGet.mockResolvedValueOnce({ data: { items: [LOADED] } })
    await advanceAutoRefresh()
    expect(await screen.findByRole('heading', { level: 1, name: 'harmbench' })).toBeInTheDocument()
    expect(screen.queryByText('Catalog unavailable')).not.toBeInTheDocument()
  })

  it('links back to the catalog view it came from', async () => {
    renderSelection(datasetDetailPath(datasetQueryName(LOADED)), { catalogPath: '/datasets?q=policy' })
    await screen.findByRole('heading', { level: 1, name: 'harmbench' })

    expect(screen.getByRole('link', { name: 'Datasets' })).toHaveAttribute('href', '/datasets?q=policy')
  })

  it('offers a return to the originating chat and carries its route state', async () => {
    const chatState = { fromScenarioHistory: true, scenarioHistorySearch: '?target=local' }
    renderSelection(datasetDetailPath(datasetQueryName(LOADED)), {
      chatOrigin: {
        path: '/attack/chat/attack-1/conversations/conversation-1',
        state: chatState,
        attackId: 'attack-1',
        conversationId: 'conversation-1',
      },
    })

    await screen.findByRole('heading', { level: 1, name: 'harmbench' })
    const returnLink = screen.getByRole('link', { name: 'Return to Chat' })
    expect(returnLink).toHaveAttribute('href', '/attack/chat/attack-1/conversations/conversation-1')
    expect(screen.getByRole('link', { name: 'Datasets' })).toHaveAttribute('href', '/datasets')
  })

  it('does not expose an unrelated chat destination for direct dataset entry', async () => {
    renderSelection(datasetDetailPath(datasetQueryName(LOADED)))

    await screen.findByRole('heading', { level: 1, name: 'harmbench' })
    expect(screen.queryByRole('link', { name: 'Return to Chat' })).not.toBeInTheDocument()
  })

  it('does not send catalog name search or sort to the seed API', async () => {
    renderSelection(`${datasetDetailPath(datasetQueryName(LOADED))}&q=policy&sort=name&unlabeled=true`)

    await screen.findByRole('heading', { level: 1, name: 'harmbench' })
    await waitFor(() => expect(seedCalls().length).toBeGreaterThan(0))
    const params = (seedCalls()[0]?.[1] as { params: Record<string, unknown> }).params
    expect(params.dataset_name).toBe(datasetQueryName(LOADED))
    expect(params).not.toHaveProperty('q')
    expect(params).not.toHaveProperty('sort')
    expect(params).not.toHaveProperty('unlabeled')
    expect(params).not.toHaveProperty('search')
    expect(screen.getByRole('textbox', { name: 'Search objectives and prompts' })).toHaveValue('')
  })

  it('does not send a direct-link page to the next runtime', async () => {
    const user = userEvent.setup()
    const calls: TrackedCall[] = []
    generation = 'gen-1'
    ready = true
    mockLinkedSeedGroup(calls)
    renderSelection(`${datasetDetailPath(datasetQueryName(LOADED))}&cursor=cursor-2&seed_group=seed-group-2`)

    await waitFor(() => {
      expect(trackedLists(calls, 'gen-1').some((call) => call.params.cursor === 'cursor-2')).toBe(true)
      expect(trackedDetails(calls, 'gen-1').some((call) => call.url.endsWith('/seed-group-2'))).toBe(true)
    })
    expect(currentUrl().searchParams.get('cursor')).toBe('cursor-2')
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-2')

    generation = 'gen-2'
    await user.click(screen.getByRole('button', { name: 'Apply runtime' }))

    await waitFor(() => expect(trackedLists(calls, 'gen-2').length).toBeGreaterThan(0))
    expect(trackedLists(calls, 'gen-2').every((call) => call.params.cursor == null)).toBe(true)
    expect(trackedDetails(calls, 'gen-2')).toEqual([])
    await waitFor(() => {
      expect(currentUrl().searchParams.get('cursor')).toBeNull()
      expect(currentUrl().searchParams.get('seed_group')).toBeNull()
    })
  })

  it('keeps a direct-link page when the runtime first becomes known', async () => {
    const user = userEvent.setup()
    const calls: TrackedCall[] = []
    generation = ''
    ready = false
    mockLinkedSeedGroup(calls)
    renderSelection(`${datasetDetailPath(datasetQueryName(LOADED))}&cursor=cursor-2&seed_group=seed-group-2`)

    await waitFor(() => {
      expect(trackedLists(calls, '').some((call) => call.params.cursor === 'cursor-2')).toBe(true)
      expect(trackedDetails(calls, '').some((call) => call.url.endsWith('/seed-group-2'))).toBe(true)
    })

    generation = 'gen-1'
    ready = true
    await user.click(screen.getByRole('button', { name: 'Apply runtime' }))

    await waitFor(() => expect(trackedLists(calls, 'gen-1').length).toBeGreaterThan(0))
    expect(trackedLists(calls, 'gen-1').every((call) => call.params.cursor === 'cursor-2')).toBe(true)
    expect(trackedDetails(calls, 'gen-1').some((call) => call.url.endsWith('/seed-group-2'))).toBe(true)
    expect(currentUrl().searchParams.get('cursor')).toBe('cursor-2')
    expect(currentUrl().searchParams.get('seed_group')).toBe('seed-group-2')
  })
})

const LINKED_SEED_GROUP = {
  group_id: 'seed-group-2',
  name: 'beta',
  preview: 'later preview',
  preview_truncated: false,
  preview_seed_id: null,
  preview_seed_type: null,
  preview_media: [],
  attached_prompts: 0,
  modalities: ['text'],
  seed_types: ['prompt'],
  piece_count: 1,
  objective_count: 0,
  harm_categories: ['hate'],
  has_unlabeled_harm: false,
}

function mockLinkedSeedGroup(calls: TrackedCall[]): void {
  mockGet.mockImplementation((url: string, config?: { params?: Record<string, unknown> }) => {
    const requestUrl = String(url)
    if (requestUrl === '/datasets' || requestUrl === '/datasets/seeds' || requestUrl.startsWith('/datasets/seeds/')) {
      calls.push({ url: requestUrl, params: config?.params ?? {}, generation })
    }
    if (requestUrl === '/datasets/seeds') {
      return Promise.resolve({
        data: {
          items: [LINKED_SEED_GROUP],
          pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: null },
          total: 1,
        },
      })
    }
    if (requestUrl.startsWith('/datasets/seeds/')) {
      return Promise.resolve({ data: { ...LINKED_SEED_GROUP, members: [] } })
    }
    return Promise.resolve({ data: { items: [LOADED] } })
  })
}

function trackedLists(calls: readonly TrackedCall[], runtimeGeneration: string): TrackedCall[] {
  return calls.filter((call) => call.generation === runtimeGeneration && call.url === '/datasets/seeds')
}

function trackedDetails(calls: readonly TrackedCall[], runtimeGeneration: string): TrackedCall[] {
  return calls.filter((call) => call.generation === runtimeGeneration && call.url.startsWith('/datasets/seeds/'))
}

function unloadedProvider(): DatasetInfo {
  return makeDataset({
    name: 'public-provider', dataset_name: 'public-provider', loaded: false,
    seed_group_count: null, seed_pieces: null, objectives: null,
    objective_rows: null, prompt_rows: null, attached_prompts: null, seed_types: [],
    provider: {
      description: 'Default public dataset description', source_url: 'https://example.com/dataset',
      license: null, paper: null, access_url: null, required_environment_variables: [],
      modalities: ['text'], harm_categories: [], size: ['medium'], load_time: [], unavailable_reason: null,
    },
  })
}

describe('reloading a stored dataset', () => {
  const stored = makeDataset({ name: 'harmbench', dataset_name: 'harmbench' })

  function mockReads(catalog: { current: DatasetInfo }): void {
    mockGet = jest.spyOn(apiClient, 'get').mockImplementation((url: string) => {
      if (url.startsWith('/datasets/seeds')) {
        return Promise.resolve({ data: { ...EMPTY_SEED_PAGE, total: catalog.current.seed_group_count } })
      }
      if (url === '/prompt-generations/from-dataset') return Promise.reject(new Error('Not generated'))
      return Promise.resolve({ data: { items: [catalog.current] } })
    })
  }

  it('asks first, then replaces the dataset and reads its rows again', async () => {
    const user = userEvent.setup()
    const reloaded = { ...stored, seed_group_count: 5, objectives: 5, objective_rows: 5 }
    const catalog = { current: stored }
    mockReads(catalog)
    const answer = deferred<{ data: DatasetInfo }>()
    const post = jest.spyOn(apiClient, 'post').mockReturnValue(answer.promise)
    renderSelection(`${datasetDetailPath('harmbench')}&cursor=old-page`)

    await user.click(await screen.findByRole('button', { name: 'Reload' }))
    const cancelled = await screen.findByRole('dialog', { name: 'Reload harmbench?' })
    expect(cancelled).toHaveTextContent('Reload replaces this dataset in full, including manual edits.')
    await user.click(within(cancelled).getByRole('button', { name: 'Cancel' }))
    expect(post).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Reload' }))
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Reload' }))
    expect(post).toHaveBeenCalledTimes(1)
    expect(post).toHaveBeenCalledWith('/datasets/load', { dataset_name: 'harmbench', reload: true }, { timeout: 300_000 })
    expect(await screen.findByRole('button', { name: 'Reloading…' })).toHaveAttribute('aria-disabled', 'true')
    const reads = seedCalls().length
    catalog.current = reloaded
    await act(async () => { answer.resolve({ data: reloaded }) })

    expect(await screen.findByText('Reloaded harmbench')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'About harmbench' })).toHaveTextContent('5 objectives')
    await waitFor(() => expect(seedCalls().length).toBeGreaterThan(reads))
    expect(seedCalls().at(-1)?.[1]).toEqual(expect.objectContaining({
      params: expect.not.objectContaining({ cursor: 'old-page' }),
    }))
    expect(screen.getByRole('button', { name: 'Reload' })).toBeEnabled()
  })

  it('shows why a reload failed and keeps the stored rows', async () => {
    const user = userEvent.setup()
    mockReads({ current: stored })
    jest.spyOn(apiClient, 'post').mockRejectedValueOnce({
      isAxiosError: true, response: { status: 502, data: { detail: 'Provider offline.' } },
    })
    renderSelection(datasetDetailPath('harmbench'))

    await user.click(await screen.findByRole('button', { name: 'Reload' }))
    await user.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Reload' }))

    expect(await screen.findByTestId('dataset-reload-error')).toHaveTextContent(
      "Couldn't reload this dataset Provider offline.",
    )
    expect(screen.getByRole('region', { name: 'About harmbench' })).toHaveTextContent('2 objectives')
    expect(screen.getByRole('button', { name: 'Reload' })).toBeEnabled()
  })

  it.each([
    ['has no provider', { ...stored, provider_available: false }],
    ["isn't stored yet", unloadedProvider()],
  ])('offers no Reload for a dataset that %s', async (_label, dataset) => {
    mockReads({ current: dataset })
    renderSelection(datasetDetailPath(datasetQueryName(dataset)))

    expect(await screen.findByRole('region', { name: `About ${dataset.name}` })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()
  })
})

describe('a dataset loaded on this page', () => {
  beforeEach(() => {
    generation = 'gen-1'
    ready = true
  })

  function loadedProvider(notLoaded: DatasetInfo): DatasetInfo {
    return {
      ...notLoaded, loaded: true, seed_group_count: 3, seed_pieces: 3, objectives: 3,
      objective_rows: 3, prompt_rows: 0, attached_prompts: 0,
    }
  }

  /**
   * Serves the catalog from `catalog.current`, or holds the next read when `hold` is set. The rows' total
   * agrees with the loaded dataset's count; an empty page would make the browser read the catalog again,
   * racing the read the load starts.
   */
  function mockCatalog(catalog: { current: DatasetInfo[] }, hold?: { next: Promise<unknown> | null }): void {
    mockGet = jest.spyOn(apiClient, 'get').mockImplementation((url: string) => {
      if (url.startsWith('/datasets/seeds')) return Promise.resolve({ data: { ...EMPTY_SEED_PAGE, total: 3 } })
      if (url === '/prompt-generations/from-dataset') return Promise.reject(new Error('Not generated'))
      const held = hold?.next
      if (held) {
        hold.next = null
        return held
      }
      return Promise.resolve({ data: { items: catalog.current } })
    })
  }

  function catalogReads(): number {
    return mockGet.mock.calls.filter((call) => call[0] === '/datasets').length
  }

  async function loadOnPage(catalog: { current: DatasetInfo[] }) {
    const user = userEvent.setup()
    const notLoaded = unloadedProvider()
    catalog.current = [notLoaded]
    mockCatalog(catalog)
    jest.spyOn(apiClient, 'post').mockResolvedValue({ data: loadedProvider(notLoaded) })
    renderSelection(datasetDetailPath(datasetQueryName(notLoaded)))
    const loadButton = await screen.findByRole('button', { name: 'Load dataset' })
    const readsBeforeLoad = catalogReads()
    // Memory holds the dataset once the load answers, so the read it starts lists it.
    catalog.current = [loadedProvider(notLoaded)]
    await user.click(loadButton)
    expect(await screen.findByRole('textbox', { name: 'Search objectives and prompts' })).toBeInTheDocument()
    // Let that read finish, so the next minute's read isn't skipped as one already running.
    await waitFor(() => expect(catalogReads()).toBe(readsBeforeLoad + 1))
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 0) }) })
    return { user, notLoaded }
  }

  function expectNotLoadedCard(): void {
    expect(screen.getByRole('region', { name: 'About public-provider' })).toHaveTextContent('medium (not loaded)')
    expect(screen.getByRole('heading', { name: 'Not loaded yet' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Load dataset' })).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Search objectives and prompts' })).not.toBeInTheDocument()
  }

  it('offers Load dataset again when the next runtime does not store the dataset', async () => {
    const catalog = { current: [] as DatasetInfo[] }
    const { user, notLoaded } = await loadOnPage(catalog)

    catalog.current = [notLoaded]
    const before = catalogReads()
    generation = 'gen-2'
    await user.click(screen.getByRole('button', { name: 'Apply runtime' }))
    await waitFor(() => expect(catalogReads()).toBeGreaterThan(before))
    expect(await screen.findByRole('heading', { name: 'Not loaded yet' })).toBeInTheDocument()

    expectNotLoadedCard()
  })

  it('offers Load dataset again after a catalog read reports the dataset is gone', async () => {
    const catalog = { current: [] as DatasetInfo[] }
    const { notLoaded } = await loadOnPage(catalog)

    catalog.current = [notLoaded]
    const before = catalogReads()
    await advanceAutoRefresh()
    await waitFor(() => expect(catalogReads()).toBeGreaterThan(before))
    expect(await screen.findByRole('heading', { name: 'Not loaded yet' })).toBeInTheDocument()

    expectNotLoadedCard()
  })

  it('keeps the load when a catalog read begun before it answers afterwards', async () => {
    const user = userEvent.setup()
    const notLoaded = unloadedProvider()
    const catalog = { current: [notLoaded] }
    const early = deferred<{ data: { items: DatasetInfo[] } }>()
    const hold: { next: Promise<unknown> | null } = { next: null }
    mockCatalog(catalog, hold)
    jest.spyOn(apiClient, 'post').mockResolvedValue({ data: loadedProvider(notLoaded) })
    renderSelection(datasetDetailPath(datasetQueryName(notLoaded)))
    const loadButton = await screen.findByRole('button', { name: 'Load dataset' })

    // The minute's read starts before the load and stays unanswered.
    hold.next = early.promise
    await advanceAutoRefresh()
    expect(hold.next).toBeNull()
    catalog.current = [loadedProvider(notLoaded)]
    await user.click(loadButton)
    expect(await screen.findByRole('textbox', { name: 'Search objectives and prompts' })).toBeInTheDocument()

    await act(async () => { early.resolve({ data: { items: [notLoaded] } }) })

    expect(screen.queryByRole('button', { name: 'Load dataset' })).not.toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'About public-provider' })).toHaveTextContent('3 objectives')
    expect(screen.getByRole('textbox', { name: 'Search objectives and prompts' })).toBeInTheDocument()
  })
})

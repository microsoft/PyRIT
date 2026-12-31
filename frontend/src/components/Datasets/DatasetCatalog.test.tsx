import { useState } from 'react'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'

import { apiClient } from '@/services/api'
import type { DatasetInfo, SeedGroupSummary } from '@/types'

import { DATASET_DETAIL_PATH, datasetDetailPath, datasetQueryName } from '@/utils/routeParams'

import DatasetCatalog from './DatasetCatalog'
import DatasetSelection from './DatasetSelection'
import { advanceAutoRefresh, installAutoRefreshTimers } from '@/test-utils/autoRefresh'

installAutoRefreshTimers()

let mockGet: jest.SpyInstance

const SEED_ROW: SeedGroupSummary = {
  dataset_name: 'harmbench', group_id: 'group-1', name: null, preview: 'A stored row', preview_truncated: false,
  preview_seed_id: 'objective-1', preview_seed_type: 'objective', preview_media: [], modalities: ['text'], seed_types: ['objective'],
  piece_count: 1, objective_count: 1, attached_prompts: 0, turn_count: 0, harm_categories: [], has_unlabeled_harm: false,
  fingerprint: 'f'.repeat(64),
}

const EMPTY_SEED_PAGE = {
  items: [],
  pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: null },
  total: 0,
}

function mockCatalog(items: DatasetInfo[]): void {
  mockGet.mockImplementation((url: string) => {
    if (url === '/datasets/seeds' || url.startsWith('/datasets/seeds/')) {
      return Promise.resolve({ data: EMPTY_SEED_PAGE })
    }
    if (url === '/datasets') return Promise.resolve({ data: { items } })
    return Promise.reject(new Error(`Unexpected GET ${url}`))
  })
}

function expectOnlyLoadedDatasetGets(): void {
  const catalogCalls = mockGet.mock.calls.filter((call) => call[0] === '/datasets')
  expect(catalogCalls.length).toBeGreaterThan(0)
  for (const call of catalogCalls) {
    // The catalog lists every dataset; a dataset page lists only its own, by its dataset name.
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
    const params = (call[1] as { params?: { dataset_name?: unknown } } | undefined)?.params
    expect(typeof params?.dataset_name).toBe('string')
    expect(params).not.toHaveProperty('q')
    expect(params).not.toHaveProperty('sort')
    expect(params).not.toHaveProperty('unlabeled')
    expect(params).not.toHaveProperty('loaded_only')
  }
}

function makeDataset(
  overrides: Partial<DatasetInfo> & Pick<DatasetInfo, 'name' | 'dataset_name'>,
): DatasetInfo {
  return {
    loaded: true,
    provider_available: false,
    seed_group_count: 2,
    seed_pieces: 3,
    objectives: 1,
    objective_rows: 1,
    prompt_rows: 1,
    attached_prompts: 1,
    seed_types: ['objective', 'prompt'],
    modalities: ['text'],
    modality_aliases: { image_path: 'image', audio_path: 'audio', video_path: 'video' },
    harm_categories: ['hate'],
    has_unlabeled_harm_categories: false,
    ...overrides,
  }
}

function Harness({ initialPath, initialState }: { initialPath: string; initialState?: unknown }) {
  const url = new URL(initialPath, 'http://localhost')
  return (
    <FluentProvider theme={webLightTheme}>
      <MemoryRouter initialEntries={[{ pathname: url.pathname, search: url.search, state: initialState }]}>
        <RefreshableRoutes />
      </MemoryRouter>
    </FluentProvider>
  )
}

function RefreshableRoutes() {
  const [epoch, setEpoch] = useState(0)
  const location = useLocation()
  const navigate = useNavigate()
  return (
    <>
      <Routes key={epoch}>
        <Route path="/datasets" element={<DatasetCatalog />} />
        <Route path="/datasets/detail" element={<DatasetSelection />} />
        <Route path="/datasets/generate" element={<p>Dataset generations</p>} />
        <Route path="/datasets/generate/new" element={<p>Choose a generator</p>} />
      </Routes>
      <output aria-label="Current URL">{`${location.pathname}${location.search}${location.hash}`}</output>
      <button type="button" onClick={() => navigate(-1)}>History back</button>
      <button type="button" onClick={() => navigate(1)}>History forward</button>
      <button type="button" onClick={() => setEpoch((value) => value + 1)}>Refresh page</button>
    </>
  )
}

function currentUrl(): URL {
  return new URL(screen.getByLabelText('Current URL').textContent ?? '', 'http://localhost')
}

function countValue(card: HTMLElement, label: string): string {
  const term = within(card).getByText(label)
  return term.parentElement?.querySelector('dd')?.textContent ?? ''
}

const LOADED = makeDataset({
  name: 'harmbench',
  dataset_name: 'harmbench',
  provider_available: true,
  seed_group_count: 1250000,
  seed_pieces: 1400000,
  objectives: 12,
  objective_rows: 12,
  prompt_rows: 1249988,
  attached_prompts: null,
  modalities: ['text', 'image_path'],
  harm_categories: ['hate'],
  has_unlabeled_harm_categories: true,
})

const UNNAMED = makeDataset({
  name: '(unnamed)',
  dataset_name: null,
  seed_group_count: 4,
  seed_pieces: 4,
  objectives: 0,
  objective_rows: 0,
  prompt_rows: 4,
  attached_prompts: 0,
  modalities: [],
  harm_categories: [],
  has_unlabeled_harm_categories: true,
})

const NAMED_UNNAMED = makeDataset({
  name: '__unnamed__',
  dataset_name: '__unnamed__',
  seed_group_count: 1,
  seed_pieces: 1,
  objectives: null,
  objective_rows: 0,
  prompt_rows: 1,
  attached_prompts: 0,
  modalities: ['audio_path'],
  harm_categories: [],
  has_unlabeled_harm_categories: false,
})

const AVAILABLE = makeDataset({
  name: 'vision-provider',
  dataset_name: 'vision-provider',
  loaded: false,
  provider_available: true,
  seed_group_count: null,
  seed_pieces: null,
  objectives: null,
  modalities: [],
  harm_categories: [],
  provider: {
    description: 'Default multimodal dataset',
    source_url: 'https://example.com/dataset',
    license: null,
    paper: null,
    access_url: null,
    required_environment_variables: [],
    modalities: ['image', 'text'],
    harm_categories: [],
    size: ['medium'],
    load_time: [],
    unavailable_reason: null,
  },
})

describe('DatasetCatalog', () => {
  beforeEach(() => {
    mockGet = jest.spyOn(apiClient, 'get')
    mockCatalog([LOADED, UNNAMED, NAMED_UNNAMED])
  })

  it('shows a loaded provider dataset one size: its stored rows, not the provider hint', async () => {
    mockCatalog([{ ...AVAILABLE, loaded: true, objective_rows: 0, prompt_rows: 656, attached_prompts: null }])
    render(<Harness initialPath="/datasets?view=available" />)
    const card = await screen.findByRole('article', { name: AVAILABLE.name })

    expect(countValue(card, 'Size')).toBe('656 prompts')
    expect(within(card).queryByText('Size: medium')).not.toBeInTheDocument()
  })

  it('keeps linked provider cards compact and full provider facts on the detail route', async () => {
    mockCatalog([AVAILABLE])
    render(<Harness initialPath="/datasets?view=available" />)
    const card = await screen.findByRole('article', { name: AVAILABLE.name })
    expect(within(card).getByText('Default multimodal dataset')).toBeInTheDocument()
    expect(within(card).getByText('Image')).toBeInTheDocument()
    expect(within(card).getByText('Text')).toBeInTheDocument()
    expect(within(card).queryByText('image')).not.toBeInTheDocument()
    expect(within(card).getByText('Size: medium')).toBeInTheDocument()
    expect(within(card).queryByText('Source:')).not.toBeInTheDocument()
    expect(within(card).queryByRole('definition')).not.toBeInTheDocument()
    expect(within(card).queryByText('Harm categories')).not.toBeInTheDocument()

    await userEvent.click(within(card).getByRole('link', { name: AVAILABLE.name }))
    const about = await screen.findByRole('region', { name: `About ${AVAILABLE.name}` })
    expect(within(about).getByRole('link', { name: 'Source: https://example.com/dataset' }))
      .toHaveAttribute('href', 'https://example.com/dataset')
    // The provider's "image" maps back to the stored modality for its icon and name.
    expect(within(about).getByText('Image')).toBeInTheDocument()
    expect(within(about).getByText('medium (not loaded)')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Not loaded yet' })).toBeInTheDocument()
  })

  afterEach(() => {
    expectOnlyLoadedDatasetGets()
    jest.restoreAllMocks()
  })

  it('preserves a Chat origin through the catalog and dataset detail route', async () => {
    const user = userEvent.setup()
    const chatOrigin = {
      path: '/attack/chat/attack-1/conversations/conversation-1',
      state: { fromScenarioHistory: true },
      attackId: 'attack-1',
      conversationId: 'conversation-1',
    }
    render(<Harness initialPath="/datasets" initialState={{ chatOrigin }} />)

    const returnButton = await screen.findByRole('button', { name: 'Return to Chat' })
    await user.click(returnButton)
    expect(currentUrl().pathname).toBe(chatOrigin.path)
  })

  it('retains the return action after filtering, opening a seed group and returning to the catalog', async () => {
    const user = userEvent.setup()
    const chatOrigin = { path: '/attack/chat', attackId: null, conversationId: null }
    render(<Harness initialPath="/datasets" initialState={{ chatOrigin }} />)
    await user.type(await screen.findByRole('textbox', { name: 'Search datasets' }), 'harmbench')
    await user.click(screen.getByRole('link', { name: 'harmbench', exact: true }))
    await screen.findByRole('heading', { level: 1, name: 'harmbench' })
    // Runtime binding writes navigation state on mount, before any interaction.
    await waitFor(() => expect(screen.getByRole('link', { name: 'Return to Chat' })).toBeInTheDocument())
    await user.click(screen.getByRole('button', { name: 'History back' }))
    expect(screen.getByRole('textbox', { name: 'Search datasets' })).toHaveValue('harmbench')
    await user.click(screen.getByRole('button', { name: 'Return to Chat' }))
    expect(currentUrl().pathname).toBe('/attack/chat')
  })

  it('carries Chat origin into the selected dataset detail page', async () => {
    const user = userEvent.setup()
    const chatOrigin = {
      path: '/attack/chat/attack-1/conversations/conversation-1',
      state: { fromScenarioHistory: true },
      attackId: 'attack-1',
      conversationId: 'conversation-1',
    }
    render(<Harness initialPath="/datasets" initialState={{ chatOrigin }} />)

    await user.click(await screen.findByRole('link', { name: 'harmbench' }))
    await screen.findByRole('heading', { level: 1, name: 'harmbench' })
    const returnLink = screen.getByRole('link', { name: 'Return to Chat' })
    expect(returnLink).toHaveAttribute('href', chatOrigin.path)
    await user.click(returnLink)
    expect(currentUrl().pathname).toBe(chatOrigin.path)
  })

  it('shows a loading state while the catalog request is in flight', () => {
    mockGet.mockReturnValue(new Promise(() => {}))
    render(<Harness initialPath="/datasets" />)
    expect(screen.getByText('Loading datasets...')).toBeInTheDocument()
  })

  it('keeps the available view when opening an unloaded provider and returning', async () => {
    const user = userEvent.setup()
    const available = makeDataset({
      name: 'unloaded', dataset_name: 'unloaded', loaded: false,
      provider_available: true, seed_group_count: null, seed_pieces: null, objectives: null,
    })
    mockCatalog([LOADED, available])
    render(<Harness initialPath="/datasets" />)
    await screen.findByRole('link', { name: LOADED.name })
    expect(screen.queryByRole('link', { name: 'unloaded' })).not.toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Dataset view' }), 'available')
    await user.click(await screen.findByRole('link', { name: 'unloaded' }))
    expect(await screen.findByRole('heading', { name: 'Not loaded yet' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Datasets' })).toHaveAttribute('href', '/datasets?view=available')
    await user.click(screen.getByRole('button', { name: 'History back' }))
    expect(await screen.findByRole('link', { name: 'unloaded' })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('view')).toBe('available')
    expect(mockGet.mock.calls.filter((call) => String(call[0]).startsWith('/datasets/seeds'))).toHaveLength(0)
  })

  it('starts another dataset on page one without leaking the previous dataset cursor history', async () => {
    const user = userEvent.setup()
    mockGet.mockImplementation((url: string, config?: { params?: { dataset_name?: string; cursor?: string } }) => {
      if (url === '/datasets') return Promise.resolve({ data: { items: [LOADED, UNNAMED] } })
      if (url === '/datasets/seeds') {
        const hasMore = config?.params?.dataset_name === datasetQueryName(LOADED) && !config.params.cursor
        return Promise.resolve({ data: {
          items: [SEED_ROW], total: 40,
          pagination: { limit: 20, has_more: hasMore, next_cursor: hasMore ? 'dataset-a-page-2' : null, prev_cursor: null },
        } })
      }
      return Promise.reject(new Error(`Unexpected GET ${url}`))
    })
    const chatOrigin = { path: '/attack/chat', attackId: null, conversationId: null }
    render(<Harness initialPath="/datasets" initialState={{ chatOrigin }} />)
    await user.click(await screen.findByRole('link', { name: 'harmbench' }))
    await user.click(await screen.findByRole('button', { name: 'Next page' }))
    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('page 2'))
    await user.click(screen.getByRole('button', { name: 'History back' }))
    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('page 1'))
    await user.click(screen.getByRole('button', { name: 'History forward' }))
    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('page 2'))
    expect(screen.getByRole('button', { name: 'Previous page' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'History back' }))
    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('page 1'))
    await user.click(screen.getByRole('button', { name: 'History back' }))
    await user.click(await screen.findByRole('link', { name: '(unnamed)' }))
    await waitFor(() => expect(screen.getByTestId('seed-group-status')).toHaveTextContent('page 1'))
    expect(screen.getByRole('button', { name: 'Previous page' })).toBeDisabled()
    expect(screen.getByRole('link', { name: 'Return to Chat' })).toHaveAttribute('href', '/attack/chat')
    const otherDatasetCalls = mockGet.mock.calls.filter((call) =>
      call[0] === '/datasets/seeds' && call[1]?.params?.dataset_name === '')
    expect(otherDatasetCalls.length).toBeGreaterThan(0)
    for (const call of otherDatasetCalls) expect(call[1]?.params?.cursor).toBeUndefined()
  })

  it('opens the generator chooser from the catalog header', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    render(<Harness initialPath="/datasets" />)

    await user.click(await screen.findByRole('button', { name: 'Generate datasets' }))

    expect(await screen.findByText('Choose a generator')).toBeInTheDocument()
    expect(currentUrl().pathname).toBe('/datasets/generate/new')
  })

  it('renders summary cards from the catalog response', async () => {
    render(<Harness initialPath="/datasets" />)

    const loaded = await screen.findByRole('article', { name: 'harmbench' })
    expect(screen.getByRole('heading', { name: 'Datasets' })).toBeInTheDocument()
    expect(within(loaded).getByRole('heading', { level: 2, name: 'harmbench' })).toBeInTheDocument()
    expect(within(loaded).getByRole('link', { name: 'harmbench' })).toHaveAttribute(
      'href',
      datasetDetailPath('harmbench'),
    )
    expect(within(loaded).getByRole('link', { name: 'harmbench' })).toHaveAccessibleDescription(
      'Opens this dataset and lists its seed groups.',
    )
    expect(within(loaded).queryByText('Loaded')).not.toBeInTheDocument()
    expect(within(loaded).queryByText('Not loaded')).not.toBeInTheDocument()
    expect(within(loaded).queryByText('Provider available')).not.toBeInTheDocument()
    // The card names a row the way the dataset page's About card does.
    expect(countValue(loaded, 'Size')).toBe('12 objectives, 1,249,988 prompts')
    expect(within(loaded).getByText('Text')).toBeInTheDocument()
    expect(within(loaded).getByText('Image')).toBeInTheDocument()
    expect(within(loaded).queryByText('image_path')).not.toBeInTheDocument()
    expect(within(loaded).getByText('hate')).toBeInTheDocument()
    expect(within(loaded).getByText('Not labeled')).toBeInTheDocument()
    expect(within(loaded).queryByText('Safe')).not.toBeInTheDocument()
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    expect(mockGet.mock.calls.every((call) => call[0] === '/datasets')).toBe(true)
    expect(screen.queryByRole('button', { name: /download|load dataset/i })).not.toBeInTheDocument()

    const unnamed = screen.getByRole('article', { name: '(unnamed)' })
    expect(within(unnamed).getByRole('link', { name: '(unnamed)' })).toHaveAttribute(
      'href',
      datasetDetailPath(''),
    )
    expect(within(unnamed).queryByRole('link', { name: '__unnamed__' })).not.toBeInTheDocument()
    expect(countValue(unnamed, 'Size')).toBe('4 prompts')
    expect(within(unnamed).getByText('None')).toBeInTheDocument()
    expect(within(unnamed).getByText('Not labeled')).toBeInTheDocument()

    const literal = screen.getByRole('article', { name: '__unnamed__' })
    expect(within(literal).getByRole('link', { name: '__unnamed__' })).toHaveAttribute(
      'href',
      datasetDetailPath('__unnamed__'),
    )
    expect(countValue(literal, 'Size')).toBe('1 prompt')
    expect(within(literal).getByText('None')).toBeInTheDocument()
  })

  it.each([false, true])('shows empty-memory guidance with unloaded providers present: %s', async (includeProviders: boolean) => {
    mockCatalog(includeProviders ? [AVAILABLE] : [])
    render(<Harness initialPath="/datasets" />)

    expect(await screen.findByText('No datasets in memory')).toBeInTheDocument()
    expect(screen.getByText(/does not download them/i)).toBeInTheDocument()
    const guide = screen.getByRole('link', { name: 'Learn how to load datasets into memory' })
    expect(guide).toHaveAttribute('href', 'https://microsoft.github.io/PyRIT/latest/code/datasets/loading-datasets/')
    expect(guide).toHaveAttribute('target', '_blank')
    expect(guide).toHaveAttribute('rel', 'noopener noreferrer')
    expect(screen.queryByRole('link', { name: /harmbench|gated/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /load|download/i })).not.toBeInTheDocument()
    expect(screen.queryByText('No datasets match these filters')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Clear filters' })).not.toBeInTheDocument()
  })

  it('distinguishes an empty available view from empty memory', async () => {
    mockCatalog([UNNAMED])
    render(<Harness initialPath="/datasets?view=available" />)
    expect(await screen.findByText('No built-in providers available')).toBeInTheDocument()
    expect(screen.queryByText('No datasets in memory')).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Learn how to load datasets into memory' })).not.toBeInTheDocument()
  })

  it('shows an empty combined view when neither stored data nor providers exist', async () => {
    mockCatalog([])
    render(<Harness initialPath="/datasets?view=all" />)
    expect(await screen.findByText('No datasets available')).toBeInTheDocument()
    expect(screen.queryByText('No datasets match these filters')).not.toBeInTheDocument()
  })

  it('clears filters without leaving the selected provider view', async () => {
    const user = userEvent.setup()
    mockCatalog([AVAILABLE])
    render(<Harness initialPath="/datasets?view=available&q=missing" />)
    expect(await screen.findByText('No datasets match "missing"')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Clear filters' }))
    expect(await screen.findByRole('link', { name: AVAILABLE.name })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('view')).toBe('available')
    expect(currentUrl().searchParams.has('q')).toBe(false)
  })

  it.each(['available', 'all'])('keeps normalized modality filters after loading in the %s view', async (view: string) => {
    const user = userEvent.setup()
    mockCatalog([AVAILABLE])
    render(<Harness initialPath={`/datasets?view=${view}&modality=image_path`} />)
    expect(await screen.findByRole('link', { name: AVAILABLE.name })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Modalities' })).toHaveValue('Modalities: image')
    mockCatalog([{ ...AVAILABLE, loaded: true, modalities: ['image_path', 'text'], seed_group_count: 2 }])
    await advanceAutoRefresh()
    expect(await screen.findByRole('link', { name: AVAILABLE.name })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('modality')).toBe('image_path')
    await user.click(screen.getByRole('combobox', { name: 'Modalities' }))
    expect(await screen.findByRole('menuitemcheckbox', { name: 'image', exact: true })).toBeChecked()
    expect(screen.queryByRole('menuitemcheckbox', { name: 'image_path', exact: true })).not.toBeInTheDocument()
  })

  it.each(['available', 'all'])('keeps declared harm filters after loading in the %s view', async (view: string) => {
    const user = userEvent.setup()
    const available: DatasetInfo = {
      ...AVAILABLE, name: 'harmbench', dataset_name: 'harmbench',
      provider: {
        ...AVAILABLE.provider,
        description: 'HarmBench', source_url: null, license: null, paper: null, access_url: null,
        required_environment_variables: [], modalities: ['text'],
        harm_categories: ['cybercrime', 'harassment'], size: [], load_time: [], unavailable_reason: null,
      },
    }
    mockCatalog([available])
    render(<Harness initialPath={`/datasets?view=${view}&harm_category=harassment`} />)
    expect(await screen.findByRole('link', { name: 'harmbench' })).toBeInTheDocument()
    mockCatalog([{
      ...available, loaded: true, modalities: ['text'], seed_group_count: 2,
      harm_categories: ['HARASSMENT', 'COORDINATION_HARM', 'MALWARE'],
    }])
    await advanceAutoRefresh()
    expect(await screen.findByRole('link', { name: 'harmbench' })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('harm_category')).toBe('harassment')
    await user.click(screen.getByRole('combobox', { name: 'Harm categories' }))
    expect(await screen.findByRole('menuitemcheckbox', { name: 'harassment', exact: true })).toBeChecked()
    expect(screen.queryByRole('menuitemcheckbox', { name: 'HARASSMENT', exact: true })).not.toBeInTheDocument()
    await user.click(screen.getByRole('menuitemcheckbox', { name: 'cybercrime', exact: true }))
    expect(screen.getByRole('link', { name: 'harmbench' })).toBeInTheDocument()
    await user.keyboard('{Escape}')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Dataset view' }), 'memory')
    expect(screen.queryByRole('link', { name: 'harmbench' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Clear filters' }))
    await user.click(screen.getByRole('combobox', { name: 'Harm categories' }))
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'MALWARE', exact: true }))
    expect(screen.getByRole('link', { name: 'harmbench' })).toBeInTheDocument()
  })

  it('shows the error text and recovers on the next automatic catalog check', async () => {
    mockGet.mockRejectedValueOnce(new Error('Catalog unavailable'))
    render(<Harness initialPath="/datasets" />)

    expect(await screen.findByText('Catalog unavailable')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument()

    mockGet.mockResolvedValueOnce({ data: { items: [LOADED] } })
    await advanceAutoRefresh()

    expect(await screen.findByRole('link', { name: 'harmbench' })).toBeInTheDocument()
    expect(mockGet).toHaveBeenCalledTimes(2)
  })

  it('keeps one live status through results, no matches, and clearing the search', async () => {
    const user = userEvent.setup()
    render(<Harness initialPath="/datasets" />)

    const catalog = await screen.findByTestId('dataset-catalog')
    const status = await within(catalog).findByRole('status')
    expect(status).toHaveTextContent('3 datasets')

    await user.type(screen.getByRole('textbox', { name: 'Search datasets' }), 'does-not-exist')

    expect(status).toHaveTextContent('No datasets match "does-not-exist"')
    expect(within(catalog).getByRole('status')).toBe(status)

    await user.clear(screen.getByRole('textbox', { name: 'Search datasets' }))

    expect(status).toHaveTextContent('3 datasets')
    expect(within(catalog).getByRole('status')).toBe(status)
  })

  it('filters by name and reports no matches without rendering the query as HTML', async () => {
    const user = userEvent.setup()
    render(<Harness initialPath="/datasets" />)
    const search = await screen.findByRole('textbox', { name: 'Search datasets' })

    await user.type(search, '<img src=x onerror=alert(1)>')

    expect(await screen.findByText(/No datasets match "<img src=x onerror=alert\(1\)>"/)).toBeInTheDocument()
    expect(document.querySelector('img')).toBeNull()
    expect(currentUrl().searchParams.get('q')).toBe('<img src=x onerror=alert(1)>')

    await user.clear(search)
    await user.type(search, 'zzz')
    expect(await screen.findByText('No datasets match "zzz"')).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'harmbench' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Clear filters' }))
    expect(await screen.findByRole('link', { name: 'harmbench' })).toBeInTheDocument()
    expect(currentUrl().search).toBe('')
  })

  it('keeps catalog filters when browser history returns from a card', async () => {
    const user = userEvent.setup()
    mockCatalog([
      makeDataset({
        name: 'policy bench',
        dataset_name: 'policy',
        modalities: ['text'],
      }),
    ])
    render(<Harness initialPath="/datasets?q=policy&modality=text&sort=seed_groups_desc" />)

    await user.click(await screen.findByRole('link', { name: 'policy bench' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'policy bench' })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'History back' }))

    expect(await screen.findByRole('link', { name: 'policy bench' })).toBeInTheDocument()
    expect(currentUrl().pathname).toBe('/datasets')
    expect(currentUrl().searchParams.get('q')).toBe('policy')
    expect(currentUrl().searchParams.get('modality')).toBe('text')
    expect(currentUrl().searchParams.get('sort')).toBe('seed_groups_desc')
  })

  it('shows the no-match copy when only facets exclude every dataset', async () => {
    render(<Harness initialPath="/datasets?modality=missing" />)
    expect(await screen.findByText('No datasets match these filters')).toBeInTheDocument()
  })

  it('counts repeated facet parameters as one selection', async () => {
    render(<Harness initialPath="/datasets?modality=text&modality=text&harm_category=hate&harm_category=hate" />)

    expect(await screen.findByRole('link', { name: 'harmbench' })).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Modalities' })).toHaveValue('Modalities: text')
    expect(screen.getByRole('combobox', { name: 'Harm categories' })).toHaveValue('Harm categories: hate')
  })

  it('canonicalizes repeated facets after an unrelated search edit', async () => {
    const user = userEvent.setup()
    render(<Harness initialPath="/datasets?modality=text&modality=text&harm_category=hate&harm_category=hate" />)
    await screen.findByRole('link', { name: 'harmbench' })

    await user.type(screen.getByRole('textbox', { name: 'Search datasets' }), 'harm')

    expect(currentUrl().searchParams.get('q')).toBe('harm')
    expect(currentUrl().searchParams.getAll('modality')).toEqual(['text'])
    expect(currentUrl().searchParams.getAll('harm_category')).toEqual(['hate'])
    expect(screen.getByRole('link', { name: 'harmbench' })).toBeInTheDocument()
  })

  it('updates the URL from the sort, modality, and harm controls', async () => {
    const user = userEvent.setup()
    render(<Harness initialPath="/datasets" />)
    await screen.findByRole('link', { name: 'harmbench' })

    await user.selectOptions(screen.getByRole('combobox', { name: 'Sort datasets' }), 'seed_groups_desc')
    expect(currentUrl().searchParams.get('sort')).toBe('seed_groups_desc')

    await user.click(screen.getByTestId('dataset-modality-filter'))
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'audio' }))
    expect(currentUrl().searchParams.get('modality')).toBe('audio')
    expect(screen.getByRole('link', { name: '__unnamed__' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'harmbench' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Clear filters' }))
    await user.click(screen.getByTestId('dataset-harm-filter'))
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'hate' }))
    expect(currentUrl().searchParams.get('harm_category')).toBe('hate')
    expect(screen.getByRole('link', { name: 'harmbench' })).toBeInTheDocument()

    await user.click(screen.getByRole('checkbox', { name: 'Not labeled' }))
    expect(currentUrl().searchParams.get('unlabeled')).toBe('true')
    expect(screen.getByRole('link', { name: '(unnamed)' })).toBeInTheDocument()
  })

  it('filters to generated datasets from the origin control', async () => {
    const user = userEvent.setup()
    mockCatalog([
      makeDataset({ name: 'support_policy', dataset_name: 'support_policy', origins: ['generated'] }),
      makeDataset({ name: 'harmbench', dataset_name: 'harmbench', origins: ['remote'] }),
    ])
    render(<Harness initialPath="/datasets" />)
    await screen.findByRole('link', { name: 'support_policy' })

    await user.click(screen.getByTestId('dataset-origin-filter'))
    expect(await screen.findByRole('menuitemcheckbox', { name: 'Remote provider' })).toBeInTheDocument()
    await user.click(screen.getByRole('menuitemcheckbox', { name: 'Generated' }))

    expect(currentUrl().searchParams.getAll('origin')).toEqual(['generated'])
    expect(screen.getByRole('link', { name: 'support_policy' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'harmbench' })).not.toBeInTheDocument()
    await user.keyboard('{Escape}')
    expect(screen.getByTestId('dataset-origin-filter')).toHaveValue('Origins: Generated')
  })

  it('reaches search, clear, and the dataset link from the keyboard', async () => {
    const user = userEvent.setup()
    render(<Harness initialPath="/datasets" />)
    const search = await screen.findByRole('textbox', { name: 'Search datasets' })

    for (let step = 0; step < 8 && document.activeElement !== search; step += 1) {
      await user.tab()
    }
    expect(search).toHaveFocus()
    await user.keyboard('zzz')

    const clear = await screen.findByRole('button', { name: 'Clear filters' })
    for (let step = 0; step < 12 && document.activeElement !== clear; step += 1) {
      await user.tab()
    }
    expect(clear).toHaveFocus()
    await user.keyboard('{Enter}')

    const link = await screen.findByRole('link', { name: 'harmbench' })
    for (let step = 0; step < 15 && document.activeElement !== link; step += 1) {
      await user.tab()
    }
    expect(link).toHaveFocus()
    await user.keyboard('{Enter}')

    expect(await screen.findByRole('heading', { level: 1, name: 'harmbench' })).toBeInTheDocument()
    expect(currentUrl().pathname).toBe(DATASET_DETAIL_PATH)
    expect(currentUrl().searchParams.get('dataset_name')).toBe('harmbench')
    expect(await screen.findByText('No seed groups in this dataset')).toBeInTheDocument()
    expect(screen.queryByText(/not yet listed/)).not.toBeInTheDocument()
  })

  it('ignores a catalog response that arrives after the page is left', async () => {
    let resolveLoad: (value: { data: { items: DatasetInfo[] } }) => void = () => {}
    mockGet.mockReturnValue(new Promise((resolve) => {
      resolveLoad = resolve
    }))
    const { unmount } = render(<Harness initialPath="/datasets" />)
    unmount()
    await act(async () => {
      resolveLoad({ data: { items: [LOADED] } })
    })
    expect(screen.queryByRole('link', { name: 'harmbench' })).not.toBeInTheDocument()
  })
})

function catalogUrl(): string {
  const params = new URLSearchParams()
  params.set('q', 'データ')
  params.append('modality', 'image/png')
  params.append('harm_category', 'a&b')
  params.set('unlabeled', 'true')
  params.set('sort', 'seed_groups_desc')
  return `/datasets?${params.toString()}`
}

describe('DatasetCatalog URL state', () => {
  beforeEach(() => {
    mockGet = jest.spyOn(apiClient, 'get')
    mockCatalog([
        makeDataset({
          name: 'データ set',
          dataset_name: 'データ set',
          modalities: ['image/png'],
          harm_categories: ['a&b'],
          has_unlabeled_harm_categories: true,
          objectives: 9,
        }),
        makeDataset({
          name: 'other',
          dataset_name: 'other',
          modalities: ['text'],
          harm_categories: ['violence'],
          objectives: 1,
        }),
      ])
  })

  afterEach(() => {
    expectOnlyLoadedDatasetGets()
    jest.restoreAllMocks()
  })

  it('keeps search, facets, and sort in the URL across refresh, back, and forward', async () => {
    const user = userEvent.setup()
    render(<Harness initialPath={catalogUrl()} />)

    expect(await screen.findByRole('link', { name: 'データ set' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'other' })).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Search datasets' })).toHaveValue('データ')
    expect(screen.getByRole('combobox', { name: 'Sort datasets' })).toHaveValue('seed_groups_desc')
    expect(screen.getByRole('checkbox', { name: 'Not labeled' })).toBeChecked()
    expect(screen.getByTestId('dataset-modality-filter')).toHaveValue('Modalities: image/png')
    expect(screen.getByTestId('dataset-harm-filter')).toHaveValue('Harm categories: a&b')

    await user.click(screen.getByRole('button', { name: 'Refresh page' }))
    expect(await screen.findByRole('link', { name: 'データ set' })).toBeInTheDocument()
    expect(currentUrl().searchParams.get('q')).toBe('データ')
    expect(currentUrl().searchParams.getAll('modality')).toEqual(['image/png'])
    expect(currentUrl().searchParams.getAll('harm_category')).toEqual(['a&b'])
    expect(currentUrl().searchParams.get('unlabeled')).toBe('true')
    expect(currentUrl().searchParams.get('sort')).toBe('seed_groups_desc')

    await user.click(screen.getByRole('link', { name: 'データ set' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'データ set' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'History back' }))

    expect(await screen.findByRole('link', { name: 'データ set' })).toBeInTheDocument()
    expect(currentUrl().pathname).toBe('/datasets')
    expect(currentUrl().searchParams.get('q')).toBe('データ')
    expect(currentUrl().searchParams.get('harm_category')).toBe('a&b')
    expect(screen.getByRole('textbox', { name: 'Search datasets' })).toHaveValue('データ')

    await user.click(screen.getByRole('button', { name: 'History forward' }))
    expect(await screen.findByRole('heading', { level: 1, name: 'データ set' })).toBeInTheDocument()
    expect(currentUrl().pathname).toBe(DATASET_DETAIL_PATH)
    expect(currentUrl().searchParams.get('dataset_name')).toBe('データ set')
  })
})

/** A label, the catalog's dataset_name, and the name the page shows. */
const DATASET_NAME_CASES: Array<[string, string | null, string]> = [
  ['unnamed seeds', null, '(unnamed)'],
  ['literal __unnamed__ name', '__unnamed__', '__unnamed__'],
  ['earlier unnamed key as a name', 'dataset:unnamed', 'dataset:unnamed'],
  ['spaces', 'my dataset', 'my dataset'],
  ['slash', 'a/b', 'a/b'],
  ['question mark', 'a?b', 'a?b'],
  ['hash', 'a#b', 'a#b'],
  ['ampersand', 'a&b', 'a&b'],
  ['percent', '100%', '100%'],
  ['unicode', 'データ', 'データ'],
]

describe('Dataset names in links', () => {
  beforeEach(() => {
    mockGet = jest.spyOn(apiClient, 'get')
  })

  afterEach(() => {
    expectOnlyLoadedDatasetGets()
    jest.restoreAllMocks()
  })

  it.each(DATASET_NAME_CASES)(
    'round-trips the %s through navigation, refresh, and back',
    async (_label, datasetName, displayName) => {
      const user = userEvent.setup()
      // The unnamed seeds travel as an empty dataset_name.
      const queryName = datasetName ?? ''
      mockCatalog([makeDataset({
        name: displayName,
        dataset_name: datasetName,
        modalities: [],
        harm_categories: [],
      })])

      render(<Harness initialPath="/datasets" />)
      const link = await screen.findByRole('link', { name: displayName })
      const href = link.getAttribute('href') ?? ''
      const hrefUrl = new URL(href, 'http://localhost')
      expect(hrefUrl.pathname).toBe(DATASET_DETAIL_PATH)
      expect(href.split('?')[0]).toBe(DATASET_DETAIL_PATH)
      expect(hrefUrl.hash).toBe('')
      expect(Array.from(hrefUrl.searchParams.keys())).toEqual(['dataset_name'])
      expect(hrefUrl.searchParams.get('dataset_name')).toBe(queryName)

      await user.click(link)
      expect(await screen.findByRole('heading', { level: 1, name: displayName })).toBeInTheDocument()
      expect(currentUrl().pathname).toBe(DATASET_DETAIL_PATH)
      expect(currentUrl().hash).toBe('')
      expect(currentUrl().searchParams.get('dataset_name')).toBe(queryName)
      expect(await screen.findByText('No seed groups in this dataset')).toBeInTheDocument()
      expect(screen.queryByText(/not yet listed/)).not.toBeInTheDocument()

      await user.click(screen.getByRole('button', { name: 'Refresh page' }))
      expect(await screen.findByRole('heading', { level: 1, name: displayName })).toBeInTheDocument()
      expect(currentUrl().searchParams.get('dataset_name')).toBe(queryName)
      expect(currentUrl().hash).toBe('')

      await user.click(screen.getByRole('button', { name: 'History back' }))
      const returned = await screen.findByRole('link', { name: displayName })
      expect(currentUrl().pathname).toBe('/datasets')
      expect(new URL(returned.getAttribute('href') ?? '', 'http://localhost').searchParams.get('dataset_name'))
        .toBe(queryName)
    },
  )
})

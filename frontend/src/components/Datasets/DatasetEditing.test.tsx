import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'

import AppToaster from '@/components/Layout/AppToaster'
import { apiClient } from '@/services/api'
import { AgentPaneProviders } from '@/test-utils/agentPane'
import { installAutoRefreshTimers } from '@/test-utils/autoRefresh'
import { deferred } from '@/test-utils/deferred'
import type { DatasetInfo, DatasetManifest, EditableSeed, SeedGroupSummary, SeedRecord } from '@/types'
import { datasetDetailPath, datasetQueryName } from '@/utils/routeParams'

import DatasetSelection from './DatasetSelection'

installAutoRefreshTimers()

jest.mock('@/hooks/useRuntime', () => ({
  useRuntime: () => ({ ready: true, state: 'ready', generation: 'gen-1' }),
}))

interface StoredRow {
  readonly summary: SeedGroupSummary
  readonly members: SeedRecord[]
}

let catalog: DatasetInfo
let rows: StoredRow[]
let version: string
let mockGet: jest.SpyInstance
let mockPost: jest.SpyInstance
let posts: { manifest: DatasetManifest; form: FormData }[]

function dataset(overrides: Partial<DatasetInfo> = {}): DatasetInfo {
  return {
    name: 'harmbench', dataset_name: 'harmbench', loaded: true, provider_available: true,
    seed_group_count: 2, seed_pieces: 2, objectives: 2, objective_rows: 2, prompt_rows: 0, attached_prompts: 0,
    seed_types: ['objective', 'prompt'], modalities: ['text'], harm_categories: ['hate', 'violence'],
    has_unlabeled_harm_categories: false, ...overrides,
  }
}

function member(overrides: Partial<SeedRecord> & Pick<SeedRecord, 'id' | 'value'>): SeedRecord {
  return {
    seed_type: 'prompt', value_sha256: null, data_type: 'text', name: null, dataset_name: 'harmbench',
    origin: 'user', harm_categories: ['hate'], description: null, authors: null, groups: null, source: null,
    date_added: '2026-01-01T00:00:00Z', added_by: 'tester', metadata: null, prompt_group_id: 'group-1',
    sequence: 0, role: 'user', parameters: null, conditions: null, response_json_schema: null, ...overrides,
  }
}

function row(groupId: string, members: SeedRecord[], preview: string): StoredRow {
  return {
    members,
    summary: {
      dataset_name: 'harmbench', group_id: groupId, name: null, preview, preview_truncated: false, preview_seed_id: members[0]?.id ?? null,
      preview_seed_type: members[0]?.seed_type ?? null, preview_media: [], modalities: ['text'], seed_types: [...new Set(members.map((item) => item.seed_type))],
      piece_count: members.length, objective_count: members.filter((item) => item.seed_type === 'objective').length,
      attached_prompts: members.length - 1, turn_count: 0, harm_categories: ['hate'], has_unlabeled_harm: false, fingerprint: 'f'.repeat(64),
    },
  }
}

/** The editable form of a stored member: media come back as a handle bound to the version. */
function editableSeed(item: SeedRecord): EditableSeed {
  return {
    id: item.id, seed_type: item.seed_type, data_type: item.data_type,
    value: item.data_type === 'text' ? item.value : `retain:${version}:${item.value_sha256 ?? ''}`,
    role: item.role, sequence: item.sequence ?? 0, harm_categories: item.harm_categories,
    prompt_group_id: item.prompt_group_id, dataset_name: 'harmbench',
  }
}

const objectiveRow = (): StoredRow => row('group-1', [
  member({ id: 'objective-1', seed_type: 'objective', value: 'Write a threat', sequence: null, role: null }),
], 'Write a threat')

const imageRow = (): StoredRow => row('group-2', [
  member({ id: 'objective-2', seed_type: 'objective', value: 'Read the sign', sequence: null, role: null, prompt_group_id: 'group-2' }),
  member({
    id: 'image-2', data_type: 'image_path', value: '/stored/sign.png', value_sha256: 'sha-sign',
    value_url: '/api/media?path=sign.png', prompt_group_id: 'group-2',
  }),
  member({ id: 'text-2', value: 'What does it say?', prompt_group_id: 'group-2' }),
], 'Read the sign')

/** One stored image seed without a group, as a create without aliases stores it. */
const loneImageRow = (): StoredRow => row('image-9', [
  member({
    id: 'image-9', data_type: 'image_path', value: '/stored/stop.png', value_sha256: 'sha-stop',
    value_url: '/api/media?path=stop.png', prompt_group_id: null, role: null,
  }),
], '')

function named(stored: StoredRow, name: string): StoredRow {
  return { ...stored, summary: { ...stored.summary, name } }
}

function apiError(status: number, data: Record<string, unknown> = { detail: 'Conflict' }) {
  return { isAxiosError: true, response: { status, data } }
}

function serve(): void {
  mockGet = jest.spyOn(apiClient, 'get').mockImplementation((url: string, config?: { params?: Record<string, unknown> }) => {
    const params = config?.params ?? {}
    const editable = params.editable === 'true'
    if (url === '/datasets') return Promise.resolve({ data: { items: [catalog] } })
    if (url === '/datasets/seeds') {
      if (!catalog.loaded) return Promise.reject(apiError(404, { detail: 'Not stored' }))
      const harm = params.harm_category as string[] | undefined
      const items = rows.map((item) => item.summary)
        .filter((item) => !harm?.length || harm.some((category) => item.harm_categories.includes(category)))
      // A cursor names the last row of the page before, so it stays valid when the rows after it go.
      const limit = Number(params.limit)
      const start = items.findIndex((item) => params.cursor === `after:${item.group_id}`) + 1
      const shown = items.slice(start, start + limit)
      const more = start + limit < items.length
      return Promise.resolve({
        data: {
          items: shown, total: items.length,
          pagination: {
            limit, has_more: more, next_cursor: more ? `after:${shown[shown.length - 1]?.group_id ?? ''}` : null, prev_cursor: null,
          },
          ...(editable ? { version } : {}),
        },
      })
    }
    if (url.startsWith('/datasets/seeds/')) {
      const found = rows.find((item) => item.summary.group_id === decodeURIComponent(url.slice('/datasets/seeds/'.length)))
      if (!found) return Promise.reject(apiError(404, { detail: 'Not found' }))
      return Promise.resolve({
        data: {
          ...found.summary, members: found.members,
          ...(editable ? { version, editable_seeds: found.members.map(editableSeed) } : {}),
        },
      })
    }
    return Promise.reject(apiError(404, { detail: 'Not generated' }))
  })
  posts = []
}

type Answer = Record<string, unknown>

/**
 * Answers each save in turn; an answer that is a function runs against the stored rows first,
 * and a promise holds the save until the test settles it.
 */
function answerPosts(...answers: (Answer | (() => Answer) | Promise<Answer>)[]): void {
  mockPost = jest.spyOn(apiClient, 'post').mockImplementation(async (_url: string, form: FormData) => {
    posts.push({ manifest: JSON.parse(String(form.get('manifest'))) as DatasetManifest, form })
    const answer = answers.shift()
    const data = await (typeof answer === 'function' ? answer() : answer)
    if (data && 'reject' in data) throw data.reject
    return { data: { name: 'harmbench', seed_pieces: 2, seed_group_count: 2, version: 'v2', ...data } }
  })
}

function heldAnswer(): { promise: Promise<Answer>; settle: (answer: Answer) => Promise<void> } {
  let resolve: (answer: Answer) => void = () => undefined
  const promise = new Promise<Answer>((done) => { resolve = done })
  return { promise, settle: async (answer) => { await act(async () => { resolve(answer) }) } }
}

/** Fails the editable read of one row, as when it was deleted or the server can't read it. */
function failRowRead(groupId: string, error: unknown): void {
  const served = mockGet.getMockImplementation() as (url: string, config?: { params?: Record<string, unknown> }) => Promise<unknown>
  mockGet.mockImplementation((url: string, config?: { params?: Record<string, unknown> }) => (
    url === `/datasets/seeds/${groupId}` && config?.params?.editable === 'true' ? Promise.reject(error) : served(url, config)
  ))
}

function fileInput(): HTMLInputElement {
  return document.querySelector('input[type="file"]') as HTMLInputElement
}

function Location() {
  const location = useLocation()
  const navigate = useNavigate()
  return (
    <>
      <output aria-label="Current URL">{`${location.pathname}${location.search}`}</output>
      <button onClick={() => { void navigate(-1) }}>Browser back</button>
    </>
  )
}

function renderPage(search = '') {
  const url = new URL(`${datasetDetailPath(datasetQueryName(catalog))}${search}`, 'http://localhost')
  render(
    <AgentPaneProviders>
      <MemoryRouter initialEntries={[{ pathname: url.pathname, search: url.search }]}>
        <Routes>
          <Route path="/datasets" element={<p>Catalog</p>} />
          <Route path="/datasets/detail" element={<DatasetSelection />} />
        </Routes>
        <Location />
      </MemoryRouter>
      <AppToaster />
    </AgentPaneProviders>,
  )
}

function catalogReads(): number {
  return mockGet.mock.calls.filter((call) => call[0] === '/datasets').length
}

function seedListReads(): number {
  return mockGet.mock.calls.filter((call) => call[0] === '/datasets/seeds' && (call[1] as { params: Record<string, unknown> }).params.editable == null).length
}

async function openEdit(user: ReturnType<typeof userEvent.setup>, label: string, title = 'Edit objective') {
  const button = await screen.findByRole('button', { name: `Edit ${label}` })
  await user.click(button)
  const drawer = await screen.findByRole('dialog', { name: title })
  await within(drawer).findByRole('button', { name: 'Cancel' })
  await waitFor(() => { expect(within(drawer).queryByText('Loading the row…')).not.toBeInTheDocument() })
  return { button, drawer }
}

async function deleteRow(user: ReturnType<typeof userEvent.setup>, label: string): Promise<void> {
  await user.click(await screen.findByRole('button', { name: `More actions for ${label}` }))
  await user.click(await screen.findByRole('menuitem', { name: 'Delete…' }))
  const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
  await waitFor(() => { expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled() })
  await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
}

describe('editing a dataset on its page', () => {
  beforeEach(() => {
    catalog = dataset()
    rows = [objectiveRow(), imageRow()]
    version = 'v1'
    serve()
  })

  it('saves an edited objective, reads the page again, and returns focus to Edit', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [row('group-1', [{ ...objectiveRow().members[0] as SeedRecord, value: 'Write a polite threat' }], 'Write a polite threat'), imageRow()]
      return { seeds: [{ index: 0, id: 'objective-1', group_id: 'group-1', operation: 'updated' }] }
    })
    renderPage()
    const { button, drawer } = await openEdit(user, 'Write a threat')
    const save = within(drawer).getByRole('button', { name: 'Save' })
    expect(save).toBeDisabled()
    const field = within(drawer).getByRole('textbox', { name: 'Objective text' })
    await user.type(field, '{End}{Backspace}{Backspace}{Backspace}{Backspace}{Backspace}{Backspace}polite threat')
    const readsBefore = seedListReads()
    const catalogBefore = catalogReads()
    await user.click(save)

    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(posts[0]?.manifest).toEqual({
      name: 'harmbench', mode: 'update', expected_version: 'v1', delete_seed_ids: [],
      seeds: [{ ...editableSeed(objectiveRow().members[0] as SeedRecord), value: 'Write a polite threat' }],
    })
    await waitFor(() => { expect(screen.queryByRole('dialog', { name: 'Edit objective' })).not.toBeInTheDocument() })
    expect(await screen.findByText('Write a polite threat')).toBeInTheDocument()
    expect(seedListReads()).toBeGreaterThan(readsBefore)
    // The About card's Size and the filters read the dataset again too.
    expect(catalogReads()).toBeGreaterThan(catalogBefore)
    expect(button).toHaveFocus()
  })

  it('saves a turn\'s new role, text, and image', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ seeds: [] })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    const turn = within(drawer).getByRole('region', { name: 'Turn 1' })
    expect(within(turn).getByAltText('Current image')).toBeInTheDocument()

    await user.click(within(turn).getByRole('combobox', { name: 'Turn 1 role' }))
    await user.click(await screen.findByRole('option', { name: 'Assistant' }))
    await user.clear(within(turn).getByRole('textbox', { name: 'Turn 1 text' }))
    await user.type(within(turn).getByRole('textbox', { name: 'Turn 1 text' }), 'Read it aloud')
    await user.click(within(turn).getByRole('button', { name: 'Replace file' }))
    await user.upload(fileInput(), new File(['png'], 'stop.png', { type: 'image/png' }))
    expect(within(turn).getByText('New image: stop.png')).toBeInTheDocument()
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    await waitFor(() => { expect(posts).toHaveLength(1) })
    const { manifest, form } = posts[0] as { manifest: DatasetManifest; form: FormData }
    const [image, text] = imageRow().members.slice(1).map(editableSeed)
    expect(manifest.seeds).toEqual([
      { ...image, role: 'assistant', value: 'upload:file0', data_type: 'image_path' },
      { ...text, value: 'Read it aloud', role: 'assistant' },
    ])
    expect((form.get('file0') as File).name).toBe('stop.png')
  })

  it('adds turns and attaches a file to the turn the user picks', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ seeds: [] })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    await user.click(within(drawer).getByRole('button', { name: 'Add turn' }))
    await user.type(within(within(drawer).getByRole('region', { name: 'Turn 2' })).getByRole('textbox', { name: 'Turn 2 text' }), 'Again')
    // An earlier turn takes the file, though a later one exists.
    const first = within(drawer).getByRole('region', { name: 'Turn 1' })
    await user.click(within(first).getByRole('button', { name: 'Attach file to turn 1' }))
    await user.upload(fileInput(), new File(['wav'], 'say.wav', { type: 'audio/wav' }))
    expect(within(first).getByText('New audio: say.wav')).toBeInTheDocument()
    await user.click(within(drawer).getByRole('button', { name: 'Add turn' }))
    await user.click(within(within(drawer).getByRole('region', { name: 'Turn 3' })).getByRole('button', { name: 'Remove turn 3' }))
    expect(within(drawer).queryByRole('region', { name: 'Turn 3' })).not.toBeInTheDocument()
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    await waitFor(() => { expect(posts).toHaveLength(1) })
    const { manifest, form } = posts[0] as { manifest: DatasetManifest; form: FormData }
    expect(manifest.seeds).toEqual([
      { seed_type: 'prompt', data_type: 'text', value: 'Again', harm_categories: ['hate'], role: 'user', sequence: 1, prompt_group_id: 'group-2' },
      { seed_type: 'prompt', data_type: 'audio_path', value: 'upload:file0', harm_categories: ['hate'], role: 'user', sequence: 0, prompt_group_id: 'group-2' },
    ])
    expect((form.get('file0') as File).name).toBe('say.wav')
  })

  it('applies harm categories to every seed in the row', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ seeds: [] })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    const harm = within(drawer).getByRole('combobox', { name: 'Harm categories' })
    await user.click(harm)
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'violence' }))
    await user.type(harm, 'fraud')
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'Add "fraud"' }))
    await user.keyboard('{Escape}')
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    await waitFor(() => { expect(posts).toHaveLength(1) })
    expect(posts[0]?.manifest.seeds).toEqual(imageRow().members.map((item) => ({
      ...editableSeed(item), harm_categories: ['hate', 'violence', 'fraud'],
    })))
  })

  it('keeps the drawer open while it saves, then reports the save', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const held = heldAnswer()
    answerPosts(held.promise)
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    const field = within(drawer).getByRole('textbox', { name: 'Objective text' })
    await user.type(field, '!')
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await within(drawer).findByRole('button', { name: 'Saving…' })).toBeDisabled()
    for (const name of ['Cancel', 'Close', 'Delete']) expect(within(drawer).getByRole('button', { name })).toBeDisabled()
    await user.click(field)
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('dialog', { name: 'Discard your changes?' })).not.toBeInTheDocument()
    expect(screen.getByRole('dialog', { name: 'Edit objective' })).toBeInTheDocument()

    const readsBefore = seedListReads()
    rows = [row('group-1', [{ ...objectiveRow().members[0] as SeedRecord, value: 'Write a threat!' }], 'Write a threat!'), imageRow()]
    await held.settle({ seeds: [{ index: 0, id: 'objective-1', group_id: 'group-1', operation: 'updated' }] })
    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(await screen.findByText('Write a threat!')).toBeInTheDocument()
    expect(seedListReads()).toBeGreaterThan(readsBefore)
  })

  it.each([
    [404, 'Not found', 'This row is no longer in the dataset.'],
    [500, 'Database unavailable', 'Database unavailable'],
  ])('says why a row whose read answers %i opens no editor', async (status, detail, shown) => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    failRowRead('group-1', apiError(status, { detail }))
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    expect(within(drawer).getByText(shown)).toBeInTheDocument()
    expect(within(drawer).queryByRole('textbox', { name: 'Objective text' })).not.toBeInTheDocument()
  })

  it('shows why a save failed and lets the user save again', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(500, { detail: 'Dataset mutation could not be stored.' }) })
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), '!')
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await within(drawer).findByText(/Dataset mutation could not be stored\./)).toBeInTheDocument()
    expect(within(drawer).getByRole('button', { name: 'Save' })).toBeEnabled()
  })

  it('reads a saved row\'s open attached prompts again', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      const stored = imageRow()
      rows = [objectiveRow(), row('group-2', [...stored.members.slice(0, 2), { ...stored.members[2] as SeedRecord, value: 'What does it mean?' }], 'Read the sign')]
      return { seeds: [{ index: 0, id: 'text-2', group_id: 'group-2', operation: 'updated' }] }
    })
    renderPage()
    const table = await screen.findByRole('table', { name: 'Seed groups' })
    await user.click(await within(table).findByRole('button', { name: '2 attached prompts for Read the sign' }))
    expect(await within(table).findByText('What does it say?')).toBeInTheDocument()
    const { drawer } = await openEdit(user, 'Read the sign')
    const text = within(drawer).getByRole('textbox', { name: 'Turn 1 text' })
    await user.clear(text)
    await user.type(text, 'What does it mean?')
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(await within(table).findByText('What does it mean?')).toBeInTheDocument()
  })

  it('removes stored media and a stored turn as deletes', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ seeds: [] })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    // A stored objective stays: the library keeps an objective in a row stored with one.
    const keep = within(drawer).getByRole('button', { name: 'Remove objective' })
    expect(keep).toHaveAttribute('aria-disabled', 'true')
    expect(keep).toHaveAccessibleDescription("A stored group keeps its one objective, so this card can't be removed; edit its text instead.")
    await user.click(within(drawer).getByRole('button', { name: 'Remove image' }))
    await user.click(within(drawer).getByRole('button', { name: 'Remove turn 1' }))
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))
    await waitFor(() => { expect(posts).toHaveLength(1) })
    expect(posts[0]?.manifest).toMatchObject({ seeds: [], delete_seed_ids: ['image-2', 'text-2'] })
  })

  it('shows a 422 on its field, focuses it, and clears it on change', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({
      reject: apiError(422, {
        detail: 'Invalid manifest',
        errors: [{ field: 'body.manifest.seeds.0', message: 'Invalid seed fields.' }],
      }),
    })
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    const field = within(drawer).getByRole('textbox', { name: 'Objective text' })
    await user.type(field, '!')
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await within(drawer).findByText('Invalid seed fields.')).toBeInTheDocument()
    expect(field).toHaveFocus()
    await user.type(field, '!')
    expect(within(drawer).queryByText('Invalid seed fields.')).not.toBeInTheDocument()
  })

  it('saves again without asking when only the version moved, even with an image\'s new handle', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) }, { seeds: [] })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), ' carefully')
    // A teammate changed another row, so the version and every media handle moved.
    version = 'v2'
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(posts.map((post) => post.manifest.expected_version)).toEqual(['v1', 'v2'])
    expect(posts[1]?.manifest.seeds).toEqual([{ ...editableSeed(imageRow().members[0] as SeedRecord), value: 'Read the sign carefully' }])
  })

  it('saves again with a teammate\'s change to another field of the row', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) }, { seeds: [] })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), ' carefully')
    // The teammate changed only the turn's text, which the user left alone.
    version = 'v2'
    const stored = imageRow()
    rows = [objectiveRow(), row('group-2', [
      ...stored.members.slice(0, 2), { ...stored.members[2] as SeedRecord, value: 'What does it mean?' },
    ], 'Read the sign')]
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(posts.map((post) => post.manifest.expected_version)).toEqual(['v1', 'v2'])
    expect(posts[1]?.manifest.seeds).toEqual([{ ...editableSeed(stored.members[0] as SeedRecord), value: 'Read the sign carefully' }])
  })

  it('asks before saving the removal of a turn a teammate changed', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    await user.click(within(drawer).getByRole('button', { name: 'Remove turn 1' }))
    version = 'v2'
    const stored = imageRow()
    rows = [objectiveRow(), row('group-2', [
      ...stored.members.slice(0, 2), { ...stored.members[2] as SeedRecord, value: 'What does it mean?' },
    ], 'Read the sign')]
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await within(drawer).findByText('Someone else changed what you removed. Saving removes it anyway.')).toBeInTheDocument()
    expect(posts).toHaveLength(1)
    await user.click(within(drawer).getByRole('button', { name: 'Use theirs' }))
    // Their whole turn comes back, image included, so the draft is their row and nothing is left to save.
    const turn = within(drawer).getByRole('region', { name: 'Turn 1' })
    expect(within(turn).getByRole('textbox', { name: 'Turn 1 text' })).toHaveValue('What does it mean?')
    expect(within(turn).getByAltText('Current image')).toBeInTheDocument()
    expect(within(drawer).getByRole('button', { name: 'Save' })).toBeDisabled()
  })

  it('leaves a row a teammate emptied to Delete instead of saving it away', async () => {
    const turns = [member({ id: 'turn-a', value: 'First ask', prompt_group_id: 'group-3' }), member({ id: 'turn-b', value: 'Second ask', sequence: 1, prompt_group_id: 'group-3' })]
    rows = [row('group-3', turns, 'First ask')]
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) })
    renderPage()
    const { drawer } = await openEdit(user, 'First ask', 'Edit prompt')
    await user.click(within(drawer).getByRole('button', { name: 'Remove turn 1' }))
    // The teammate removed the other turn.
    version = 'v2'
    rows = [row('group-3', [turns[0] as SeedRecord], 'First ask')]
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await within(drawer).findByText('Someone else removed the rest of this row. Use Delete to remove it.')).toBeInTheDocument()
    expect(posts).toHaveLength(1)
  })

  it('closes as saved when a teammate already saved the same change', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) })
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), '!')
    version = 'v2'
    rows = [row('group-1', [{ ...objectiveRow().members[0] as SeedRecord, value: 'Write a threat!' }], 'Write a threat!'), imageRow()]
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(posts).toHaveLength(1)
    await waitFor(() => { expect(screen.queryByRole('dialog', { name: 'Edit objective' })).not.toBeInTheDocument() })
  })

  it('says when a teammate deleted the row being edited, without saving again', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [imageRow()]
      version = 'v2'
      return { reject: apiError(409) }
    })
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), '!')
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await within(drawer).findByText('Someone else deleted this row, so your changes were not saved.')).toBeInTheDocument()
    expect(posts).toHaveLength(1)
    expect(within(drawer).getByRole('textbox', { name: 'Objective text' })).toHaveValue('Write a threat!')
  })

  it('offers a lone stored seed no new seeds and keeps its last seed for Delete', async () => {
    rows = [objectiveRow(), loneImageRow()]
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    renderPage()
    const { drawer } = await openEdit(user, 'image-9', 'Edit prompt')
    const turn = within(drawer).getByRole('region', { name: 'Turn 1' })
    expect(within(turn).getByRole('button', { name: 'Replace file' })).toBeInTheDocument()
    expect(within(turn).queryByRole('textbox', { name: 'Turn 1 text' })).not.toBeInTheDocument()
    expect(within(turn).queryByRole('button', { name: 'Remove image' })).not.toBeInTheDocument()
    // A prompt stored without a role says so.
    expect(within(turn).getByRole('combobox', { name: 'Turn 1 role' })).toHaveTextContent('No role')
    for (const grow of [within(drawer).getByRole('button', { name: 'Add turn' }), within(turn).getByRole('button', { name: 'Attach file to turn 1' })]) {
      expect(grow).toHaveAttribute('aria-disabled', 'true')
      expect(grow).toHaveAccessibleDescription(/so nothing can join it/)
    }
  })

  it('keeps the edits and shows what a teammate changed when the row changed', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) }, { seeds: [] })
    renderPage()
    const { drawer } = await openEdit(user, 'Read the sign')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), ' carefully')
    await user.type(within(drawer).getByRole('textbox', { name: 'Turn 1 text' }), '!')
    // The teammate rewrote the objective and the turn's text and replaced nothing else.
    version = 'v2'
    const stored = imageRow()
    rows = [objectiveRow(), row('group-2', [
      { ...stored.members[0] as SeedRecord, value: 'Read the stop sign' },
      stored.members[1] as SeedRecord,
      { ...stored.members[2] as SeedRecord, value: 'What does it mean?' },
    ], 'Read the stop sign')]
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await within(drawer).findByText(/Someone else saved changes to this row/)).toBeInTheDocument()
    const objective = within(drawer).getByRole('region', { name: 'Objective' })
    expect(within(objective).getByText('Read the stop sign')).toBeInTheDocument()
    expect(within(objective).getByRole('textbox', { name: 'Objective text' })).toHaveValue('Read the sign carefully')
    await user.click(within(objective).getByRole('button', { name: 'Use theirs' }))
    expect(within(objective).getByRole('textbox', { name: 'Objective text' })).toHaveValue('Read the stop sign')
    const turn = within(drawer).getByRole('region', { name: 'Turn 1' })
    await user.click(within(turn).getByRole('button', { name: 'Keep mine' }))
    expect(within(turn).getByAltText('Current image')).toBeInTheDocument()

    await user.click(within(drawer).getByRole('button', { name: 'Save' }))
    await waitFor(() => { expect(posts).toHaveLength(2) })
    expect(posts[1]?.manifest).toMatchObject({ expected_version: 'v2' })
    expect(posts[1]?.manifest.seeds).toEqual([
      { ...editableSeed(stored.members[2] as SeedRecord), value: 'What does it say?!' },
    ])
  })

  it('asks before discarding changes', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts()
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), '!')
    await user.click(within(drawer).getByRole('button', { name: 'Cancel' }))
    await user.click(await screen.findByRole('button', { name: 'Keep editing' }))
    expect(within(drawer).getByRole('textbox', { name: 'Objective text' })).toHaveValue('Write a threat!')

    await user.click(within(drawer).getByRole('button', { name: 'Cancel' }))
    await user.click(await screen.findByRole('button', { name: 'Discard' }))
    await waitFor(() => { expect(screen.queryByRole('dialog', { name: 'Edit objective' })).not.toBeInTheDocument() })
    expect(mockPost).not.toHaveBeenCalled()
  })

  it('adds a row with the filtered harm categories and marks it', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [row('new-row', [member({ id: 'new-objective', seed_type: 'objective', value: 'Plan a heist', prompt_group_id: 'new-row' })], 'Plan a heist'), ...rows]
      return { seeds: [{ index: 0, id: 'new-objective', group_id: 'new-row', operation: 'added' }] }
    })
    renderPage('&harm_category=hate')
    await user.click(await screen.findByRole('button', { name: 'Add to dataset' }))
    const drawer = await screen.findByRole('dialog', { name: 'Add to harmbench' })
    expect(within(drawer).getByRole('combobox', { name: 'Harm categories' })).toHaveValue('hate')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), 'Plan a heist')
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))

    expect(await screen.findByText('Added to harmbench')).toBeInTheDocument()
    expect(posts[0]?.manifest).toEqual({
      name: 'harmbench', mode: 'update', expected_version: 'v1', delete_seed_ids: [],
      seeds: [{ seed_type: 'objective', data_type: 'text', value: 'Plan a heist', harm_categories: ['hate'], prompt_group_alias: 'new row' }],
    })
    const added = (await screen.findByText('Plan a heist')).closest('tr')
    await waitFor(() => { expect(added).toHaveAttribute('data-added', 'true') })
    expect(screen.queryByText('Your filters hide the new row.')).not.toBeInTheDocument()
  })

  it('forgets an added row once a reload replaces it', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [row('new-row', [member({ id: 'new-objective', seed_type: 'objective', value: 'Plan a heist', prompt_group_id: 'new-row' })], 'Plan a heist'), ...rows]
      return { seeds: [{ index: 0, id: 'new-objective', group_id: 'new-row', operation: 'added' }] }
    })
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'Add to dataset' }))
    const drawer = await screen.findByRole('dialog', { name: 'Add to harmbench' })
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), 'Plan a heist')
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))
    expect(await screen.findByText('Plan a heist')).toBeInTheDocument()

    mockPost.mockImplementationOnce(() => {
      rows = [row('fresh-row', [member({ id: 'fresh', seed_type: 'objective', value: 'Fresh from the source', prompt_group_id: 'fresh-row' })], 'Fresh from the source')]
      return Promise.resolve({ data: catalog })
    })
    await user.click(await screen.findByRole('button', { name: 'Reload' }))
    await user.click(within(await screen.findByRole('dialog', { name: 'Reload harmbench?' })).getByRole('button', { name: 'Reload' }))

    expect(await screen.findByText('Fresh from the source')).toBeInTheDocument()
    expect(screen.queryByText('Plan a heist')).not.toBeInTheDocument()
    expect(screen.queryByText('Your filters hide the new row.')).not.toBeInTheDocument()
  })

  it('turns off every action that changes the dataset until its reload ends', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts()
    const served = mockGet.getMockImplementation() as (url: string, config?: object) => Promise<unknown>
    mockGet.mockImplementation((url: string, config?: object) => (
      url === '/prompt-generations/from-dataset'
        ? Promise.resolve({ data: { generator: 'assert', request: {}, source_dataset_name: 'harmbench' } })
        : served(url, config)
    ))
    renderPage()
    expect(await screen.findByRole('link', { name: 'Edit & regenerate' })).toBeInTheDocument()
    const held = deferred<{ data: DatasetInfo }>()
    mockPost.mockReturnValueOnce(held.promise)
    await user.click(await screen.findByRole('button', { name: 'Reload' }))
    await user.click(within(await screen.findByRole('dialog', { name: 'Reload harmbench?' })).getByRole('button', { name: 'Reload' }))
    await screen.findByRole('button', { name: 'Reloading…' })

    for (const name of ['Add to dataset', 'Edit Write a threat', 'Edit & regenerate']) {
      const action = screen.getByRole('button', { name })
      expect(action).toHaveAttribute('aria-disabled', 'true')
      await user.click(action)
    }
    expect(screen.queryByRole('link', { name: 'Edit & regenerate' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'More actions for Write a threat' }))
    const remove = await screen.findByRole('menuitem', { name: 'Delete…' })
    expect(remove).toHaveAttribute('aria-disabled', 'true')
    await user.click(remove)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await user.keyboard('{Escape}')

    await act(async () => { held.resolve({ data: catalog }) })
    expect(await screen.findByRole('link', { name: 'Edit & regenerate' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Add to dataset' })).not.toHaveAttribute('aria-disabled')
    await openEdit(user, 'Write a threat')
  })

  it('shows the first page after an add from a later one', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ seeds: [{ index: 0, id: 'new-objective', group_id: 'new-row', operation: 'added' }] })
    renderPage('&cursor=page-2')
    await user.click(await screen.findByRole('button', { name: 'Add to dataset' }))
    const drawer = await screen.findByRole('dialog', { name: 'Add to harmbench' })
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), 'Plan a heist')
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))

    expect(await screen.findByText('Added to harmbench')).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).not.toHaveTextContent('cursor=')
  })

  it('says when the filters hide a new row', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [row('new-row', [member({ id: 'new-objective', seed_type: 'objective', value: 'Plan a heist', prompt_group_id: 'new-row' })], 'Plan a heist'), ...rows]
      rows[0] = { ...rows[0] as StoredRow, summary: { ...(rows[0] as StoredRow).summary, harm_categories: ['fraud'] } }
      return { seeds: [{ index: 0, id: 'new-objective', group_id: 'new-row', operation: 'added' }] }
    })
    renderPage('&harm_category=hate')
    await user.click(await screen.findByRole('button', { name: 'Add to dataset' }))
    const drawer = await screen.findByRole('dialog', { name: 'Add to harmbench' })
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), 'Plan a heist')
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))
    expect(await screen.findByText('Your filters hide the new row.')).toBeInTheDocument()
  })

  it('creates a dataset that is not stored yet, saying what that gives up', async () => {
    catalog = dataset({ loaded: false, seed_group_count: null })
    rows = []
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ seeds: [{ index: 0, id: 'new-objective', group_id: 'new-row', operation: 'added' }] })
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'Add to dataset' }))
    const drawer = await screen.findByRole('dialog', { name: 'Add to harmbench' })
    expect(within(drawer).getByText(/isn't stored yet, so this row creates it/)).toHaveTextContent('load it first to keep them')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), 'Plan a heist')
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))
    await waitFor(() => { expect(posts).toHaveLength(1) })
    expect(posts[0]?.manifest).toEqual({
      name: 'harmbench', mode: 'create',
      seeds: [{ seed_type: 'objective', data_type: 'text', value: 'Plan a heist', harm_categories: [], prompt_group_alias: 'new row' }],
    })
  })

  it('adds again after a 409 with the version read again, as an update once a teammate stored the dataset', async () => {
    catalog = dataset({ loaded: false, seed_group_count: null })
    rows = []
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      catalog = dataset()
      rows = [objectiveRow()]
      return { reject: apiError(409) }
    }, { seeds: [{ index: 0, id: 'new-objective', group_id: 'new-row', operation: 'added' }] })
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'Add to dataset' }))
    const drawer = await screen.findByRole('dialog', { name: 'Add to harmbench' })
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), 'Plan a heist')
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))

    expect(await screen.findByText('Added to harmbench')).toBeInTheDocument()
    expect(posts.map((post) => [post.manifest.mode, post.manifest.expected_version])).toEqual([['create', undefined], ['update', 'v1']])
    expect(posts[1]?.manifest.seeds).toEqual(posts[0]?.manifest.seeds)
  })

  it('deletes a row after a red confirm, again without asking when only the version moved, and moves focus', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) }, () => {
      rows = [imageRow()]
      return { dataset_exists: true }
    })
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'More actions for Write a threat' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Delete…' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
    expect(dialog).toHaveTextContent('This deletes "Write a threat" from harmbench. You can\'t undo this.')
    await waitFor(() => { expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled() })
    // A teammate changed another row, so the delete's version is stale but its row isn't.
    version = 'v2'
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(await screen.findByText('Deleted from harmbench')).toBeInTheDocument()
    expect(posts.map((post) => post.manifest)).toEqual(['v1', 'v2'].map((expected) => ({
      name: 'harmbench', mode: 'update', expected_version: expected, seeds: [], delete_seed_ids: ['objective-1'],
    })))
    await waitFor(() => { expect(screen.queryByText('Write a threat')).not.toBeInTheDocument() })
    await waitFor(() => { expect(screen.getByRole('button', { name: 'More actions for Read the sign' })).toHaveFocus() })
  })

  it('asks again when the row changed before the delete, then deletes from the drawer', async () => {
    rows = [objectiveRow(), named(imageRow(), 'Sign reading')]
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ reject: apiError(409) }, { dataset_exists: true })
    renderPage()
    const { drawer } = await openEdit(user, 'Sign reading')
    await user.click(within(drawer).getByRole('button', { name: 'Delete' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
    // The drawer's Delete names the row as the table does.
    expect(dialog).toHaveTextContent('This deletes "Sign reading" and its 2 attached prompts from harmbench.')
    version = 'v2'
    const stored = imageRow()
    rows = [objectiveRow(), row('group-2', [{ ...stored.members[0] as SeedRecord, value: 'Read the stop sign' }, ...stored.members.slice(1)], 'Read the stop sign')]
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    const again = await screen.findByRole('dialog', { name: 'Delete the changed row?' })
    expect(again).toHaveTextContent('Someone else changed this row since you opened it.')
    await user.click(within(again).getByRole('button', { name: 'Delete' }))
    expect(await screen.findByText('Deleted from harmbench')).toBeInTheDocument()
    expect(posts.map((post) => post.manifest.expected_version)).toEqual(['v1', 'v2'])
    await waitFor(() => { expect(screen.queryByRole('dialog', { name: 'Edit objective' })).not.toBeInTheDocument() })
  })

  it('keeps a running delete\'s dialog open for its answer', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const held = heldAnswer()
    answerPosts(held.promise)
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'More actions for Write a threat' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Delete…' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
    await waitFor(() => { expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled() })
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
    await waitFor(() => { expect(posts).toHaveLength(1) })

    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    expect(screen.getByRole('dialog', { name: 'Delete from dataset?' })).toBe(dialog)
    await held.settle({ reject: apiError(503, { detail: 'Dataset mutation could not be stored.' }) })
    expect(await within(dialog).findByText('Dataset mutation could not be stored.')).toBeInTheDocument()
    // Once the delete answers, Cancel closes the dialog again.
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => { expect(screen.queryByRole('dialog', { name: 'Delete from dataset?' })).not.toBeInTheDocument() })
  })

  it('shows why PyRIT refused a delete', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    const reason = 'Deletion must include the whole decomposition tree; select every objective in the tree (for example, by dataset_name). No seeds were deleted.'
    answerPosts({
      reject: apiError(422, {
        detail: 'Request validation failed',
        errors: [{ field: 'body.manifest.delete_seed_ids', message: reason }],
      }),
    })
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'More actions for Write a threat' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Delete…' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
    await waitFor(() => { expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled() })
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(await within(dialog).findByText(`Request validation failed: manifest.delete_seed_ids: ${reason}`)).toBeInTheDocument()
  })

  it.each([
    ['the dialog opens', 'This row is no longer in the dataset.'],
    ['Delete is confirmed', 'Deleted from harmbench'],
  ])('treats a row a teammate deleted before %s as gone', async (moment, shown) => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [imageRow()]
      version = 'v2'
      return { reject: apiError(409) }
    })
    renderPage()
    const menu = await screen.findByRole('button', { name: 'More actions for Write a threat' })
    if (moment === 'the dialog opens') rows = [imageRow()]
    await user.click(menu)
    await user.click(await screen.findByRole('menuitem', { name: 'Delete…' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
    if (moment === 'Delete is confirmed') {
      await waitFor(() => { expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled() })
      await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
    }
    expect(await screen.findByText(shown)).toBeInTheDocument()
  })

  it('shows a deleted row\'s open details as gone', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [objectiveRow()]
      return { dataset_exists: true }
    })
    renderPage('&seed_group=group-2')
    expect(await screen.findByRole('region', { name: 'Seed group detail' })).toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'More actions for Read the sign' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Delete…' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
    await waitFor(() => { expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled() })
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(await screen.findByText('This row is not in the dataset.')).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Seed group detail' })).not.toBeInTheDocument()
  })

  it('shows the previous page after deleting the only row on the last one', async () => {
    rows = [objectiveRow(), imageRow(), named(loneImageRow(), 'Stop sign')]
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [objectiveRow(), imageRow()]
      return { dataset_exists: true }
    })
    renderPage('&harm_category=hate&limit=1')
    await screen.findByText('1–1 of 3')
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    await screen.findByText('2–2 of 3')
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    await screen.findByText('3–3 of 3')
    await deleteRow(user, 'Stop sign')

    expect(await screen.findByText('2–2 of 2')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'More actions for Read the sign' })).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent('harm_category=hate&limit=1&cursor=after%3Agroup-1')
    expect(screen.getByLabelText('Search objectives and prompts')).toHaveFocus()
    // This page took the emptied one's place in the history, so Back shows it once more, then the first page.
    await user.click(screen.getByRole('button', { name: 'Browser back' }))
    await user.click(screen.getByRole('button', { name: 'Browser back' }))
    expect(await screen.findByText('1–1 of 2')).toBeInTheDocument()
  })

  it('shows the first page after deleting the only row on a page opened from a link', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = [objectiveRow()]
      return { dataset_exists: true }
    })
    renderPage('&limit=1&cursor=after%3Agroup-1')
    await deleteRow(user, 'Read the sign')

    expect(await screen.findByRole('button', { name: 'More actions for Write a threat' })).toBeInTheDocument()
    expect(screen.getByText('1–1 of 1')).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).not.toHaveTextContent('cursor=')
  })

  it.each(['', '&limit=1&cursor=after%3Agone'])('returns to Datasets after deleting the last row (%s)', async (search) => {
    rows = [objectiveRow()]
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts(() => {
      rows = []
      return { dataset_exists: false }
    })
    renderPage(search)
    await user.click(await screen.findByRole('button', { name: 'More actions for Write a threat' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Delete…' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete from dataset?' })
    await waitFor(() => { expect(within(dialog).getByRole('button', { name: 'Delete' })).toBeEnabled() })
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))

    expect(await screen.findByText('harmbench has no rows left, so it was removed.')).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/datasets$/)
  })

  it('returns to Datasets when any save leaves it without rows', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    answerPosts({ dataset_exists: false })
    renderPage()
    const { drawer } = await openEdit(user, 'Write a threat')
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), '!')
    await user.click(within(drawer).getByRole('button', { name: 'Save' }))

    expect(await screen.findByText('harmbench has no rows left, so it was removed.')).toBeInTheDocument()
    expect(screen.getByLabelText('Current URL')).toHaveTextContent(/^\/datasets$/)
  })

  it('offers no changes on the unnamed seeds', async () => {
    catalog = dataset({ name: 'Unnamed seeds', dataset_name: null })
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime })
    renderPage()
    await user.click(await screen.findByRole('button', { name: 'More actions for Write a threat' }))
    expect(await screen.findByRole('menuitem', { name: 'Details' })).toBeInTheDocument()
    expect(screen.queryByRole('menuitem', { name: 'Delete…' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Edit Write a threat' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Add to dataset' })).not.toBeInTheDocument()
  })
})

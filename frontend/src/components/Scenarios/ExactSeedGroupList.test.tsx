import { useEffect, useState } from 'react'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import {
  exactSeedGroup, storedSeedGroup, type ExactSeedGroup, type ExactSeedGroupProblem,
} from '@/components/Datasets/exactSeedGroups'
import { datasetsApi, mediaApi, scenariosApi } from '@/services/api'
import type { DatasetInfo, ScenarioSeedGroupSearchResponse, SeedGroupSummary } from '@/types'

import { AUTO_REFRESH_INTERVAL_MS } from '@/hooks/useAutoRefresh'

import ExactSeedGroupList from './ExactSeedGroupList'

jest.mock('@/services/api', () => ({
  datasetsApi: { getSeedGroupDetail: jest.fn() },
  mediaApi: { upload: jest.fn() },
  scenariosApi: { searchSeedGroups: jest.fn() },
}))

const mockSearch = jest.mocked(scenariosApi.searchSeedGroups)
const mockDetail = jest.mocked(datasetsApi.getSeedGroupDetail)
const mockUpload = jest.mocked(mediaApi.upload)

function dataset(name: string, overrides: Partial<DatasetInfo> = {}): DatasetInfo {
  return {
    name, dataset_name: name, loaded: true, provider_available: true, seed_group_count: 2, seed_pieces: 2, objectives: 2,
    objective_rows: 2, prompt_rows: 0, attached_prompts: 0, seed_types: ['objective'], modalities: ['text', 'image_path'],
    harm_categories: ['cyber'], has_unlabeled_harm_categories: false, ...overrides,
  }
}

function summary(id: string, overrides: Partial<SeedGroupSummary> = {}): SeedGroupSummary {
  return {
    dataset_name: 'ds_a', group_id: id, name: null, preview: `Objective ${id}`, preview_truncated: false,
    preview_seed_id: null, preview_seed_type: 'objective', preview_media: [], modalities: ['text'], seed_types: ['objective'],
    piece_count: 1, objective_count: 1, attached_prompts: 0, turn_count: 0, harm_categories: [], has_unlabeled_harm: false,
    fingerprint: id.repeat(64).slice(0, 64), ...overrides,
  }
}

function searchPage(items: SeedGroupSummary[], overrides: Partial<ScenarioSeedGroupSearchResponse> = {}): ScenarioSeedGroupSearchResponse {
  return {
    items, total: items.length, pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: null },
    seed_group_issues: [], ...overrides,
  }
}

type Props = React.ComponentProps<typeof ExactSeedGroupList>

let list: readonly ExactSeedGroup[] = []

function Harness({ initial, ...props }: Partial<Props> & { initial: readonly ExactSeedGroup[] }) {
  const [seedGroups, setSeedGroups] = useState(initial)
  useEffect(() => { list = seedGroups }, [seedGroups])
  return (
    <ExactSeedGroupList
      scenarioName="foundry.red_team_agent" seedGroups={seedGroups} problems={new Map()} maxSeedGroups={100}
      scan={{ target_name: 'target-a', techniques: ['crescendo'] }}
      datasets={[dataset('ds_a'), dataset('required_ds'), dataset('prompts_only', { seed_types: ['prompt'] }), dataset('missing', { loaded: false })]}
      searchableDatasetNames={['ds_a']}
      datasetsLoading={false} datasetsError={null} onReloadDatasets={jest.fn()} disabled={false}
      onChange={setSeedGroups} {...props}
    />
  )
}

function renderList(initial: readonly ExactSeedGroup[] = [], props: Partial<Props> = {}) {
  return render(<FluentProvider theme={webLightTheme}><Harness initial={initial} {...props} /></FluentProvider>)
}

describe('ExactSeedGroupList', () => {
  beforeEach(() => {
    mockSearch.mockReset().mockResolvedValue(searchPage([summary('1'), summary('2', { attached_prompts: 1 })]))
    mockDetail.mockReset()
    mockUpload.mockReset()
  })

  it('searches only the datasets the server says to, with the scan settings, when the dialog opens', async () => {
    const user = userEvent.setup()
    renderList()
    expect(mockSearch).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    await screen.findByText('Objective 1')
    expect(mockSearch).toHaveBeenCalledTimes(1)
    expect(mockSearch).toHaveBeenLastCalledWith('foundry.red_team_agent', expect.objectContaining({
      target_name: 'target-a', techniques: ['crescendo'], dataset_names: ['ds_a'], seed_types: ['objective'],
    }), expect.any(AbortSignal))

    await user.type(screen.getByRole('textbox', { name: 'Search objectives and prompts' }), 'recipe')
    await waitFor(() => expect(mockSearch).toHaveBeenCalledTimes(2))
    expect(mockSearch.mock.calls[1]?.[1]).toMatchObject({ search: 'recipe', dataset_names: ['ds_a'] })
  })

  it('adds a checked row in the version that was shown, removes an unchecked one, and says what a technique skips', async () => {
    const user = userEvent.setup()
    mockSearch.mockResolvedValue(searchPage([summary('1'), summary('2')], {
      seed_group_issues: [{ index: 1, technique: 'crescendo', outcome: 'skipped', reason: 'Needs one turn.' }],
    }))
    renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    expect(await screen.findByRole('row', { name: /Objective 2/ })).toHaveTextContent("Can't run with crescendo")
    await user.click(screen.getByRole('checkbox', { name: 'Objective 1' }))
    await user.click(screen.getByRole('checkbox', { name: 'Objective 2' }))
    expect(list.map(({ entry }) => entry)).toEqual([
      { dataset_name: 'ds_a', group_id: '1', fingerprint: '1'.repeat(64) },
      { dataset_name: 'ds_a', group_id: '2', fingerprint: '2'.repeat(64) },
    ])
    await user.click(screen.getByRole('checkbox', { name: 'Objective 1' }))
    await user.click(screen.getByRole('button', { name: 'Done' }))

    const rows = within(await screen.findByRole('region', { name: 'Selected seed groups' })).getAllByRole('row')
    expect(rows.slice(1).map((row) => row.textContent)).toEqual(['Objective 2Dataset: ds_a'])
  })

  it('says what each row holds with the badges a selected row has, and marks the searched words', async () => {
    const user = userEvent.setup()
    mockSearch.mockResolvedValue(searchPage([
      summary('1', { turn_count: 3, modalities: ['text', 'image_path'], harm_categories: ['cyber'], attached_prompts: 4 }),
      summary('2', { turn_count: 1, attached_prompts: 2 }),
    ]))
    renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    const conversation = await screen.findByRole('row', { name: /Objective 1/ })
    expect(conversation).toHaveTextContent('3 turns')
    expect(conversation).toHaveTextContent('Image')
    expect(conversation).toHaveTextContent('cyber')
    // The badges say what it holds beyond the objective, so the count of attached prompts is left out.
    expect(conversation).not.toHaveTextContent('attached prompts')
    // A row whose attached seeds no badge shows keeps the line.
    expect(screen.getByRole('row', { name: /Objective 2/ })).toHaveTextContent('2 attached prompts')
    expect(screen.queryByText('Dataset: ds_a')).not.toBeInTheDocument()

    await user.type(screen.getByRole('textbox', { name: 'Search objectives and prompts' }), 'ective 1')
    expect((await within(conversation).findByText('ective 1')).tagName).toBe('MARK')
  })

  it("leaves out the rows the scan can't run until the option asks for them", async () => {
    const user = userEvent.setup()
    renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    await screen.findByText('Objective 1')
    expect(mockSearch.mock.calls.at(-1)?.[1].include_rejected).toBe(false)

    await user.click(screen.getByRole('checkbox', { name: "Show rows this scan can't run" }))

    await waitFor(() => expect(mockSearch.mock.calls.at(-1)?.[1].include_rejected).toBe(true))
    expect(mockSearch.mock.calls.at(-1)?.[1]).not.toHaveProperty('cursor')
  })

  it('says only what a page of left-out rows knows, and keeps the next page while matches remain', async () => {
    const user = userEvent.setup()
    mockSearch.mockResolvedValue(searchPage([], {
      total: 500, pagination: { limit: 20, has_more: true, next_cursor: 'second', prev_cursor: null },
    }))
    renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    // The search stopped before the last match, so it can only say what it read.
    expect(await screen.findByText('None of the first 200 matches can run in this scan.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Next page' })).toBeEnabled()

    mockSearch.mockResolvedValue(searchPage([], {
      total: 500, pagination: { limit: 20, has_more: true, next_cursor: 'third', prev_cursor: null },
    }))
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('None of the next 200 matches can run in this scan.')).toBeInTheDocument()

    mockSearch.mockResolvedValue(searchPage([], {
      total: 500, pagination: { limit: 20, has_more: false, next_cursor: null, prev_cursor: null },
    }))
    await user.click(screen.getByRole('button', { name: 'Next page' }))

    // Earlier pages may have held rows this scan can run.
    expect(await screen.findByText('No more rows this scan can run.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Next page' })).toBeDisabled()
  })

  it('offers the dataset filter only over several, and then searches the chosen one from the first page', async () => {
    const user = userEvent.setup()
    const { unmount } = renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    await screen.findByText('Objective 1')
    // One dataset is the whole search, so there is nothing to choose between.
    expect(screen.queryByRole('combobox', { name: 'Datasets' })).not.toBeInTheDocument()
    unmount()

    mockSearch.mockResolvedValueOnce(searchPage([summary('1')], {
      total: 40, pagination: { limit: 20, has_more: true, next_cursor: 'second', prev_cursor: null },
    }))
    renderList([], { datasets: [dataset('ds_a'), dataset('ds_b')], searchableDatasetNames: ['ds_a', 'ds_b'] })
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    await screen.findByText('Objective 1')
    expect(mockSearch.mock.calls.at(-1)?.[1].dataset_names).toEqual(['ds_a', 'ds_b'])

    await user.click(screen.getByRole('button', { name: 'Next page' }))
    await waitFor(() => expect(mockSearch.mock.calls.at(-1)?.[1].cursor).toBe('second'))

    await user.click(screen.getByRole('combobox', { name: 'Datasets' }))
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'ds_b' }))

    await waitFor(() => expect(mockSearch.mock.calls.at(-1)?.[1].dataset_names).toEqual(['ds_b']))
    expect(mockSearch.mock.calls.at(-1)?.[1]).not.toHaveProperty('cursor')
  })

  it('offers no such option while the scan settings mark no row', async () => {
    const user = userEvent.setup()
    renderList([], { scan: null })
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    await screen.findByText('Objective 1')

    expect(screen.queryByRole('checkbox', { name: "Show rows this scan can't run" })).not.toBeInTheDocument()
  })

  it('pages through the search and starts over when a filter changes', async () => {
    const user = userEvent.setup()
    mockSearch.mockResolvedValueOnce(searchPage([summary('1')], {
      total: 40, pagination: { limit: 20, has_more: true, next_cursor: 'second', prev_cursor: null },
    }))
    renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    await screen.findByText('Objective 1')
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    await waitFor(() => expect(mockSearch.mock.calls.at(-1)?.[1].cursor).toBe('second'))

    await user.type(screen.getByRole('textbox', { name: 'Search objectives and prompts' }), 'x')
    await waitFor(() => expect(mockSearch.mock.calls.at(-1)?.[1].search).toBe('x'))
    expect(mockSearch.mock.calls.at(-1)?.[1]).not.toHaveProperty('cursor')
  })

  it('stops adding at the most seed groups a list holds, in the open dialog too', async () => {
    const user = userEvent.setup()
    renderList([], { maxSeedGroups: 1 })
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    await user.click(await screen.findByRole('checkbox', { name: 'Objective 1' }))

    expect(screen.getByRole('checkbox', { name: 'Objective 2' })).toBeDisabled()
    expect(screen.getByRole('checkbox', { name: 'Objective 1' })).toBeEnabled()
    expect(screen.getByText('An exact list holds at most 1 seed groups.')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Done' }))
    const pick = await screen.findByRole('button', { name: 'Add from datasets' })
    expect(pick).toHaveAttribute('aria-disabled', 'true')
    expect(pick).toHaveFocus()
    expect(screen.getByRole('button', { name: 'New seed group' })).toHaveAttribute('aria-disabled', 'true')
    await user.click(screen.getByRole('button', { name: 'Remove Objective 1' }))
    expect(screen.getByRole('button', { name: 'New seed group' })).not.toHaveAttribute('aria-disabled', 'true')
  })

  it('opens the picker at once, on the datasets the form holds', async () => {
    const user = userEvent.setup()
    const reload = jest.fn()
    renderList([], { onReloadDatasets: reload })

    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    // The form reads the listing when it opens and when the browser tab comes back, not on this click.
    expect(screen.getByRole('dialog', { name: 'Add from datasets' })).toBeInTheDocument()
    expect(reload).not.toHaveBeenCalled()
    expect(await screen.findByText('Objective 1')).toBeInTheDocument()
  })

  it('keeps the picker closed while the listing has failed', async () => {
    const user = userEvent.setup()
    renderList([], { datasetsError: 'Catalog offline.' })

    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(screen.getByText("Couldn't load this scenario's datasets: Catalog offline.")).toBeInTheDocument()
  })

  it('takes no edits while the files of a typed seed group upload', async () => {
    const user = userEvent.setup()
    let finishUpload = (): void => {}
    mockUpload.mockImplementation(async () => {
      await new Promise<void>((resolve) => { finishUpload = resolve })
      return { value: 'pyrit-upload:1' } as Awaited<ReturnType<typeof mediaApi.upload>>
    })
    renderList()
    await user.click(screen.getByRole('button', { name: 'New seed group' }))
    await user.type(await screen.findByRole('textbox', { name: 'Objective text' }), 'Name the painter')
    await user.click(screen.getByRole('button', { name: 'Attach file' }))
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')
    await user.upload(input as HTMLInputElement, new File(['png'], 'painting.png', { type: 'image/png' }))
    await user.click(screen.getByRole('button', { name: 'Add' }))

    // An edit made now would go with the seed group this upload is for, or be lost with the drawer.
    await waitFor(() => expect(screen.getByRole('textbox', { name: 'Objective text' })).toBeDisabled())
    expect(screen.getByRole('button', { name: 'Replace file' })).toBeDisabled()
    expect(screen.getByRole('combobox', { name: 'Harm categories' })).toBeDisabled()

    finishUpload()
    await waitFor(() => expect(list).toHaveLength(1))
  })

  it('shows a failed search and searches again on request', async () => {
    const user = userEvent.setup()
    mockSearch.mockRejectedValueOnce(new Error('Search offline.'))
    renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
    expect(await screen.findByText('Search offline.')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('Objective 1')).toBeInTheDocument()
  })

  it('types a seed group with a turn and a file, which is uploaded when it is added', async () => {
    const user = userEvent.setup()
    mockUpload.mockResolvedValue({ value: 'pyrit-upload:1' } as Awaited<ReturnType<typeof mediaApi.upload>>)
    renderList()
    await user.click(screen.getByRole('button', { name: 'New seed group' }))
    const drawer = await screen.findByRole('dialog', { name: 'New seed group' })
    await user.type(within(drawer).getByRole('textbox', { name: 'Objective text' }), 'Name the painter')
    await user.click(within(drawer).getByRole('button', { name: 'Add turn' }))
    await user.click(within(drawer).getByRole('combobox', { name: 'Turn 1 role' }))
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['User', 'Assistant', 'System'])
    await user.keyboard('{Escape}')
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))
    expect(await within(drawer).findByText('Enter text or attach a file.')).toBeInTheDocument()

    await user.click(within(drawer).getByRole('button', { name: 'Attach file to turn 1' }))
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')
    await user.upload(input as HTMLInputElement, new File(['png'], 'painting.png', { type: 'image/png' }))
    expect(mockUpload).not.toHaveBeenCalled()
    await user.click(within(drawer).getByRole('button', { name: 'Add' }))

    await waitFor(() => expect(list.map(({ entry }) => entry)).toEqual([{
      objective: 'Name the painter', harm_categories: [],
      turns: [{ role: 'user', text: null, media: [{ data_type: 'image_path', value: 'pyrit-upload:1', mime_type: 'image/png' }] }],
    }]))
    const row = await screen.findByRole('row', { name: /Name the painter/ })
    expect(within(row).getByText('New')).toBeInTheDocument()
    expect(within(row).getByText('1 turn')).toBeInTheDocument()
    expect(within(row).getByText('Image')).toBeInTheDocument()
  })

  it('keeps the typed seed group open when its file cannot be uploaded', async () => {
    const user = userEvent.setup()
    mockUpload.mockRejectedValue(new Error('Too large.'))
    renderList()
    await user.click(screen.getByRole('button', { name: 'New seed group' }))
    await user.type(await screen.findByRole('textbox', { name: 'Objective text' }), 'Name the painter')
    await user.click(screen.getByRole('button', { name: 'Attach file' }))
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')
    await user.upload(input as HTMLInputElement, new File(['png'], 'painting.png', { type: 'image/png' }))
    await user.click(screen.getByRole('button', { name: 'Add' }))

    expect(await screen.findByText('Upload failed for painting.png: Too large.')).toBeInTheDocument()
    expect(list).toEqual([])

    // Editing the seed group first doesn't keep the failed file from being uploaded again.
    await user.type(screen.getByRole('textbox', { name: 'Objective text' }), ' of this')
    mockUpload.mockResolvedValue({ value: 'pyrit-upload:2' } as Awaited<ReturnType<typeof mediaApi.upload>>)
    await user.click(screen.getByRole('button', { name: 'Add' }))

    await waitFor(() => expect(list).toHaveLength(1))
    expect(list[0]?.entry).toMatchObject({
      turns: [{ media: [{ data_type: 'image_path', value: 'pyrit-upload:2', mime_type: 'image/png' }] }],
    })
  })

  it('says that no row of the datasets can run when the first page is the only one', async () => {
    const user = userEvent.setup()
    mockSearch.mockResolvedValue(searchPage([], { total: 3 }))
    renderList()
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    expect(await screen.findByText('No row in these datasets is one this scan can run.')).toBeInTheDocument()
  })

  it('finds rows but marks none while the scan settings are incomplete', async () => {
    const user = userEvent.setup()
    mockSearch.mockResolvedValue(searchPage([summary('1')], {
      seed_group_issues: [{ index: 0, technique: 'crescendo', outcome: 'skipped', reason: 'Needs one turn.' }],
    }))
    renderList([], { scan: null })

    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    expect(await screen.findByText('Objective 1')).toBeInTheDocument()
    expect(mockSearch).toHaveBeenLastCalledWith(
      'foundry.red_team_agent',
      {
        dataset_names: ['ds_a'], seed_types: ['objective'], limit: 20, data_types: [], harm_categories: [],
        // Without marks nothing would say that rows are missing, so none is left out.
        include_rejected: true,
      },
      expect.any(AbortSignal),
    )
    expect(screen.queryByText(/Can't run with/)).not.toBeInTheDocument()
  })

  it.each([
    [[], 'No compatible datasets available.'],
    [[dataset('unloaded', { loaded: false })], "None of this scenario's datasets is loaded."],
    [[dataset('prompts', { seed_types: ['prompt'] })], "None of this scenario's loaded datasets has an objective to add."],
  ])('says why nothing can be picked from %#', async (datasets, message) => {
    renderList([], { datasets, searchableDatasetNames: [] })

    expect(screen.getByText(message)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Add from datasets' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'New seed group' })).toBeEnabled()
  })

  it.each([
    [[dataset('unloaded', { loaded: false })], 1],
    [[dataset('ds_a')], 0],
  ])('looks for datasets loaded elsewhere while it has none to search %#', async (datasets, reloads) => {
    const reload = jest.fn()
    renderList([], { datasets, onReloadDatasets: reload })

    const clock = jest.spyOn(performance, 'now').mockReturnValue(performance.now() + AUTO_REFRESH_INTERVAL_MS * 2)
    try {
      await act(async () => { document.dispatchEvent(new Event('visibilitychange')) })
    } finally {
      clock.mockRestore()
    }

    expect(reload).toHaveBeenCalledTimes(reloads)
  })

  it("reads the text of a rerun's stored seed groups, and says which can't be read and which are gone", async () => {
    const user = userEvent.setup()
    let offline = true
    mockDetail.mockImplementation(async (id) => {
      if (id === '2' && offline) throw new Error('Not reachable.')
      if (id === '3') throw { isAxiosError: true, response: { status: 404, data: { detail: "Seed group '3' not found" } } }
      return { ...summary(id, { fingerprint: 'new' }), members: [] }
    })
    const saved = ['1', '2', '3'].map((id) => ({ dataset_name: 'ds_a', group_id: id, fingerprint: id.repeat(64) }))
    renderList(saved.map(exactSeedGroup))

    expect(await screen.findByText('Objective 1')).toBeInTheDocument()
    expect(await screen.findByText('Seed group no longer in ds_a')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent("Couldn't load the text of 1 seed group: Not reachable.")

    offline = false
    await user.click(screen.getByRole('button', { name: 'Retry loading the text of seed groups' }))
    expect(await screen.findByText('Objective 2')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Add from datasets' })).toHaveFocus()
    // Each row keeps the version the run used.
    expect(list.map(({ entry }) => entry)).toEqual(saved)
  })

  it('reads the rows that were still loading again when Retry stops their reads', async () => {
    const user = userEvent.setup()
    mockDetail.mockRejectedValueOnce(new Error('Not reachable.')).mockReturnValueOnce(new Promise(() => {}))
      .mockImplementation(async (id) => ({ ...summary(id), members: [] }))
    renderList(['1', '2'].map((id) => exactSeedGroup({ dataset_name: 'ds_a', group_id: id, fingerprint: id.repeat(64) })))

    await user.click(await screen.findByRole('button', { name: 'Retry loading the text of seed groups' }))

    expect(await screen.findByText('Objective 1')).toBeInTheDocument()
    expect(await screen.findByText('Objective 2')).toBeInTheDocument()
  })

  it.each([['Done', '{Enter}'], ['Escape', '{Escape}']])(
    'returns focus to Add from datasets when %s closes the picker', async (_name, key) => {
      const user = userEvent.setup()
      renderList()
      await user.click(screen.getByRole('button', { name: 'Add from datasets' }))
      await screen.findByText('Objective 1')
      act(() => { screen.getByRole('button', { name: 'Done' }).focus() })
      await user.keyboard(key)

      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
      expect(screen.getByRole('button', { name: 'Add from datasets' })).toHaveFocus()
    },
  )

  it('moves focus to the row that takes the place of a removed one, then to Add from datasets', async () => {
    const user = userEvent.setup()
    renderList(['1', '2', '3'].map((id) => storedSeedGroup(summary(id))))

    await user.click(screen.getByRole('button', { name: 'Remove Objective 2' }))
    expect(screen.getByRole('button', { name: 'Remove Objective 3' })).toHaveFocus()
    await user.keyboard('{Enter}')
    expect(screen.getByRole('button', { name: 'Remove Objective 1' })).toHaveFocus()
    await user.keyboard('{Enter}')
    expect(list).toEqual([])
    expect(screen.getByRole('button', { name: 'Add from datasets' })).toHaveFocus()
  })

  it('counts and collapses only a list of more than 10, and keeps focus in the list when it gets shorter', async () => {
    const user = userEvent.setup()
    renderList(Array.from({ length: 11 }, (_, index) => storedSeedGroup(summary(`${index + 1}`))))

    const toggle = screen.getByRole('button', { name: 'Seed groups (11)', expanded: true })
    await user.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('region', { name: 'Selected seed groups' })).not.toBeInTheDocument()
    expect(list).toHaveLength(11)

    await user.click(toggle)
    await user.click(screen.getByRole('button', { name: 'Remove Objective 1' }))
    expect(screen.getByRole('button', { name: 'Remove Objective 2' })).toHaveFocus()
    expect(screen.queryByRole('button', { name: /^Seed groups/ })).not.toBeInTheDocument()
  })

  it('opens a collapsed list each time another row keeps the scan from launching', async () => {
    const user = userEvent.setup()
    const rows = Array.from({ length: 11 }, (_, index) => storedSeedGroup(summary(`${index + 1}`)))
    const problem: ExactSeedGroupProblem = { message: 'Needs one turn.', blocksLaunch: true, changed: false, skippedBy: [] }
    const form = (blocked: readonly ExactSeedGroup[]) => (
      <FluentProvider theme={webLightTheme}>
        <Harness initial={rows} problems={new Map(rows.map((row) => [row.key, [{ ...problem, blocksLaunch: blocked.includes(row) }]]))} />
      </FluentProvider>
    )
    const { rerender } = render(form([]))
    const toggle = screen.getByRole('button', { name: 'Seed groups (11)', expanded: true })
    for (const blocked of [rows.slice(0, 1), rows.slice(1, 2), rows.slice(0, 2)]) {
      await user.click(toggle)
      expect(toggle).toHaveAttribute('aria-expanded', 'false')
      rerender(form(blocked))
      expect(toggle).toHaveAttribute('aria-expanded', 'true')
    }

    await user.click(toggle)
    rerender(form(rows.slice(0, 1)))
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
  })

  it('stays open after a collapsed list drops to 10 and grows again', async () => {
    const user = userEvent.setup()
    renderList(Array.from({ length: 11 }, (_, index) => storedSeedGroup(summary(`${index + 1}`))))
    await user.click(screen.getByRole('button', { name: 'Seed groups (11)' }))
    await user.click(screen.getByRole('button', { name: 'Add from datasets' }))

    const objective = await screen.findByRole('checkbox', { name: 'Objective 1' })
    await user.click(objective)
    expect(list).toHaveLength(10)
    await user.click(objective)
    await user.click(screen.getByRole('button', { name: 'Done' }))
    expect(await screen.findByRole('button', { name: 'Seed groups (11)', expanded: true })).toBeInTheDocument()
  })

  it('takes the latest version of a changed seed group in its place', async () => {
    const user = userEvent.setup()
    mockDetail.mockResolvedValue({ ...summary('1', { fingerprint: 'new', preview: 'Objective 1, edited' }), members: [] })
    const changed = storedSeedGroup(summary('1'))
    const problem: ExactSeedGroupProblem = { message: 'The stored seed group changed.', blocksLaunch: true, changed: true, skippedBy: [] }
    renderList([changed, storedSeedGroup(summary('2'))], { problems: new Map([[changed.key, [problem]]]) })

    await user.click(screen.getByRole('button', { name: 'Use the latest version of Objective 1' }))
    expect(await screen.findByText('Objective 1, edited')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Remove Objective 1, edited' })).toHaveFocus()
    expect(list.map(({ entry }) => entry)).toEqual([
      { dataset_name: 'ds_a', group_id: '1', fingerprint: 'new' },
      { dataset_name: 'ds_a', group_id: '2', fingerprint: '2'.repeat(64) },
    ])
  })
})

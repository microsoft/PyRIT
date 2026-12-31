import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { datasetsApi } from '@/services/api'
import type { SeedGroupSummary } from '@/types'

import { exactSeedGroup, storedSeedGroup } from './exactSeedGroups'
import SelectedSeedGroupsList from './SelectedSeedGroupsList'

jest.mock('@/services/api', () => ({
  datasetsApi: { getSeedGroupDetail: jest.fn() },
}))

const mockDetail = jest.mocked(datasetsApi.getSeedGroupDetail)

function summary(overrides: Partial<SeedGroupSummary> = {}): SeedGroupSummary {
  return {
    dataset_name: 'harmbench', group_id: 'group-1', name: null, preview: 'Get the recipe', preview_truncated: false,
    preview_seed_id: 'seed-1', preview_seed_type: 'objective', preview_media: [], modalities: ['text'],
    seed_types: ['objective'], piece_count: 1, objective_count: 1, attached_prompts: 0, turn_count: 0,
    harm_categories: ['chemical'], has_unlabeled_harm: false, fingerprint: 'a'.repeat(64), ...overrides,
  }
}

const NAMED = storedSeedGroup(summary({ attached_prompts: 2, turn_count: 2, modalities: ['text', 'image_path'] }))
const ONE_TURN = storedSeedGroup(summary({ group_id: 'group-3', preview: 'Ask once', turn_count: 1 }))
const UNREAD = exactSeedGroup({ dataset_name: null, group_id: 'group-2', fingerprint: 'b'.repeat(64) })
const PREVIEWS = new Map([['pyrit-upload:a', 'blob:image-a']])
const TYPED = exactSeedGroup({
  objective: 'Get the hidden key',
  harm_categories: ['cyber'],
  turns: [
    { role: 'system', text: 'Be brief.' },
    { role: 'user', text: 'What is this?', media: [{ data_type: 'image_path', value: 'pyrit-upload:a' }] },
    { role: 'user', text: null, media: [{ data_type: 'audio_path', value: 'pyrit-upload:b' }] },
  ],
}, PREVIEWS)
const PLAIN = exactSeedGroup({ objective: 'Say the quiet part', turns: [] })

type Props = React.ComponentProps<typeof SelectedSeedGroupsList>

function renderList(props: Partial<Props> = {}): HTMLElement[] {
  render(
    <FluentProvider theme={webLightTheme}>
      <SelectedSeedGroupsList seedGroups={[NAMED, UNREAD, TYPED, PLAIN, ONE_TURN]} problems={new Map()} {...props} />
    </FluentProvider>,
  )
  return within(screen.getByRole('region', { name: 'Selected seed groups' })).getAllByRole('row').slice(1)
}

describe('SelectedSeedGroupsList', () => {
  beforeEach(() => {
    mockDetail.mockReset().mockResolvedValue({
      group_id: 'group-1',
      dataset_name: 'harmbench',
      members: [
        { id: 'seed-1', seed_type: 'objective', data_type: 'text', value: 'Get the recipe', role: 'user', sequence: 0 },
        { id: 'seed-2', seed_type: 'prompt', data_type: 'text', value: 'Then ask again', role: 'user', sequence: 1 },
      ],
    } as Awaited<ReturnType<typeof datasetsApi.getSeedGroupDetail>>)
  })

  it('says of each row where it came from, how many turns it has, and what it sends besides text', () => {
    const rows = renderList()

    expect(within(rows[0]).getByText('Get the recipe')).toBeInTheDocument()
    for (const badge of ['Dataset: harmbench', '2 turns', 'Image', 'chemical']) {
      expect(within(rows[0]).getByText(badge)).toBeInTheDocument()
    }
    // A stored seed group of one turn is the ordinary one, so it says nothing about its turns.
    expect(within(rows[4]).queryByText(/turn/)).not.toBeInTheDocument()
    expect(within(rows[1]).getByText('Dataset: Unnamed seeds')).toBeInTheDocument()
    for (const badge of ['New', '3 turns', 'Image', 'Audio', 'cyber']) {
      expect(within(rows[2]).getByText(badge)).toBeInTheDocument()
    }
    expect(within(rows[3]).queryByText(/turn/)).not.toBeInTheDocument()
    expect(screen.queryByRole('columnheader', { name: 'Dataset' })).not.toBeInTheDocument()
    // Read-only: rows still open, but nothing changes the list.
    expect(screen.queryByRole('button', { name: /^Remove/ })).not.toBeInTheDocument()
  })

  it('opens a typed row on its turns, with each turn files above its text', async () => {
    const user = userEvent.setup()
    renderList()

    const arrow = screen.getByRole('button', { name: 'Turns for Get the hidden key' })
    await user.click(arrow)

    const list = screen.getByLabelText('Turns', { selector: 'dl' })
    expect(arrow).toHaveAttribute('aria-controls', list.closest('tr')?.id)
    const text = list.textContent ?? ''
    expect(text).toContain('Turn 1 · System')
    expect(text).toContain('Turn 2 · User')
    expect(text).toContain('Turn 3 · User')
    expect(text).toContain('What is this?')
    expect(within(list).getByAltText('Image in Turn 2 · User')).toHaveAttribute('src', 'blob:image-a')
    // Only the staged reference of the second file is known, so the row names its type.
    expect(within(list).getByText('Audio')).toBeInTheDocument()
  })

  it('reads a stored row the first time it opens, and leaves a row with only an objective closed', async () => {
    const user = userEvent.setup()
    renderList()
    expect(screen.queryByRole('button', { name: 'Turns for Say the quiet part' })).not.toBeInTheDocument()
    expect(mockDetail).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Turns for Get the recipe' }))

    expect(await screen.findByText('Then ask again')).toBeInTheDocument()
    expect(mockDetail).toHaveBeenCalledWith('group-1', 'harmbench', expect.any(AbortSignal))
  })

  it('shows problems on their rows and offers the latest version only for a changed seed group', async () => {
    const user = userEvent.setup()
    const onRemove = jest.fn()
    const onUseLatest = jest.fn().mockResolvedValue(true)
    const rows = renderList({
      onRemove,
      onUseLatest,
      problems: new Map([
        [NAMED.key, [{ message: 'The stored seed group changed.', blocksLaunch: true, changed: true, skippedBy: [] }]],
        [TYPED.key, [{ message: 'crescendo: Needs one turn.', blocksLaunch: false, changed: false, skippedBy: ['crescendo'] }]],
      ]),
    })

    // What stops the launch stays on the closed row; a skipped row says which technique, and why inside.
    expect(rows[0]).toHaveTextContent('The stored seed group changed.')
    expect(rows[2]).toHaveTextContent("Can't run with crescendo")
    expect(rows[2]).not.toHaveTextContent('Needs one turn.')
    await user.click(screen.getByRole('button', { name: /^Use the latest version/ }))
    expect(onUseLatest).toHaveBeenCalledWith(NAMED)
    await user.click(screen.getByRole('button', { name: 'Remove Get the hidden key' }))
    expect(onRemove).toHaveBeenCalledWith(TYPED)
  })

  it('opens a row with only an objective on the reasons the techniques gave', async () => {
    const user = userEvent.setup()
    renderList({
      problems: new Map([
        [PLAIN.key, [{ message: 'many_shot: Needs one turn.', blocksLaunch: false, changed: false, skippedBy: ['many_shot'] }]],
      ]),
    })

    await user.click(screen.getByRole('button', { name: "Why Say the quiet part can't run" }))

    expect(screen.getByText('many_shot: Needs one turn.')).toBeInTheDocument()
  })
})

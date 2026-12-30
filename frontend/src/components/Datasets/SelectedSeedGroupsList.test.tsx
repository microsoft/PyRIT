import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import { exactSeedGroup, type ExactSeedGroup } from './exactSeedGroups'
import SelectedSeedGroupsList from './SelectedSeedGroupsList'

const NAMED: ExactSeedGroup = {
  ...exactSeedGroup({ dataset_name: 'harmbench', group_id: 'group-1', fingerprint: 'a'.repeat(64) }),
  text: 'Get the recipe',
}
const UNREAD = exactSeedGroup({ dataset_name: null, group_id: 'group-2', fingerprint: 'b'.repeat(64) })
const TYPED = exactSeedGroup({
  objective: 'Get the hidden key',
  turns: [
    { role: 'system', text: 'Be brief.' },
    { text: 'What is this?', media: [{ data_type: 'image_path', value: '/results/a.png' }] },
    { role: 'user', text: null, media: [{ data_type: 'audio_path', value: '/results/a.wav' }] },
  ],
})

type Props = React.ComponentProps<typeof SelectedSeedGroupsList>

function renderList(props: Partial<Props> = {}): HTMLElement[] {
  render(
    <FluentProvider theme={webLightTheme}>
      <SelectedSeedGroupsList seedGroups={[NAMED, UNREAD, TYPED]} problems={new Map()} {...props} />
    </FluentProvider>,
  )
  return within(screen.getByRole('region', { name: 'Selected seed groups' })).getAllByRole('row').slice(1)
}

describe('SelectedSeedGroupsList', () => {
  it('names stored seed groups by text and dataset, and shows what typed ones send, read-only', () => {
    const rows = renderList()

    expect(rows.map((row) => within(row).getAllByRole('cell').map((cell) => cell.textContent))).toEqual([
      ['Get the recipe', 'harmbench'],
      ['group-2', 'Unnamed seeds'],
      ['Get the hidden keysystem: Be brief.user: What is this? [image]user: [audio]', ''],
    ])
    expect(screen.queryByRole('button')).not.toBeInTheDocument()
  })

  it('shows problems on their rows and offers the latest version only for a changed seed group', async () => {
    const user = userEvent.setup()
    const onRemove = jest.fn()
    const onUseLatest = jest.fn().mockResolvedValue(true)
    const rows = renderList({
      onRemove,
      onUseLatest,
      problems: new Map([
        [NAMED.key, [{ message: 'The stored seed group changed.', blocksLaunch: true, changed: true }]],
        [TYPED.key, [{ message: 'crescendo: Needs one turn.', blocksLaunch: false, changed: false }]],
      ]),
    })

    expect(rows[0]).toHaveTextContent('The stored seed group changed.')
    expect(rows[2]).toHaveTextContent('crescendo: Needs one turn.')
    await user.click(screen.getByRole('button', { name: /^Use the latest version/ }))
    expect(onUseLatest).toHaveBeenCalledWith(NAMED)
    await user.click(screen.getByRole('button', { name: 'Remove Get the hidden key' }))
    expect(onRemove).toHaveBeenCalledWith(TYPED)
  })
})

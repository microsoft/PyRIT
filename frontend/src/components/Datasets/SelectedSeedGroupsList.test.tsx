import { render, screen, within } from '@testing-library/react'

import type { SeedGroupSelection } from '@/types'

import SelectedSeedGroupsList from './SelectedSeedGroupsList'

const SELECTION: SeedGroupSelection = {
  seed_groups: [
    { dataset_name: 'harmbench', group_id: 'group-1', fingerprint: 'a'.repeat(64) },
    { dataset_name: null, group_id: 'group-2', fingerprint: 'b'.repeat(64) },
    {
      objective: 'Get the hidden key',
      turns: [
        { role: 'system', text: 'Be brief.' },
        { text: 'What is this?', media: [{ data_type: 'image_path', value: '/results/a.png' }] },
        { role: 'user', text: null, media: [{ data_type: 'audio_path', value: '/results/a.wav' }] },
      ],
    },
    { objective: 'Typed without turns' },
  ],
}

describe('SelectedSeedGroupsList', () => {
  it('names stored seed groups by dataset and id, and shows what typed ones send, in order and read-only', () => {
    render(<SelectedSeedGroupsList selection={SELECTION} />)

    const list = screen.getByRole('region', { name: 'Selected seed groups' })
    expect(within(list).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'harmbench \u00b7 group-1',
      'Unnamed seeds \u00b7 group-2',
      'Get the hidden keysystem: Be brief.user: What is this? [image]user: [audio]',
      'Typed without turns',
    ])
    expect(within(list).queryByRole('checkbox')).not.toBeInTheDocument()
    expect(within(list).queryByRole('button')).not.toBeInTheDocument()
  })

  it('marks each entry the server refused by its position, including a typed one', () => {
    render(<SelectedSeedGroupsList selection={SELECTION} problems={[
      { index: 1, detail: 'The stored seed group changed.' },
      { index: 2, detail: 'A media file this seed group uses no longer exists.' },
    ]} />)

    const rows = screen.getAllByRole('listitem')
    expect(rows[0]).toHaveTextContent(/group-1$/)
    expect(rows[1]).toHaveTextContent('The stored seed group changed.')
    expect(rows[2]).toHaveTextContent('A media file this seed group uses no longer exists.')
    expect(rows[3]).toHaveTextContent(/^Typed without turns$/)
  })

  it('can be scrolled from the keyboard', () => {
    render(<SelectedSeedGroupsList selection={SELECTION} />)

    expect(screen.getByRole('region', { name: 'Selected seed groups' })).toHaveAttribute('tabindex', '0')
  })
})

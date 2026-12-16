import { render, screen, within } from '@testing-library/react'

import SelectedExamplesList, { selectedExampleIdentity } from './SelectedExamplesList'

describe('SelectedExamplesList', () => {
  it('names each example by the dataset it was browsed under and its stored id', () => {
    expect(selectedExampleIdentity({
      selection_key: 'dataset:named:harmbench', example_id: 'ex-1', fingerprint: 'a'.repeat(64),
    })).toBe('harmbench \u00b7 ex-1')
    expect(selectedExampleIdentity({
      selection_key: 'dataset:unnamed', example_id: 'ex-2', fingerprint: 'b'.repeat(64),
    })).toBe('Unnamed seeds \u00b7 ex-2')
    // A key the catalog doesn't define stays readable as sent.
    expect(selectedExampleIdentity({
      selection_key: 'dataset:named:', example_id: 'ex-3', fingerprint: 'c'.repeat(64),
    })).toBe('dataset:named: \u00b7 ex-3')
  })

  it('lists the selected examples in order, read-only', () => {
    render(<SelectedExamplesList selection={{
      examples: [
        { selection_key: 'dataset:named:harmbench', example_id: 'ex-1', fingerprint: 'a'.repeat(64) },
        { selection_key: 'dataset:named:xstest', example_id: 'ex-2', fingerprint: 'b'.repeat(64) },
      ],
    }} />)

    const list = screen.getByRole('list', { name: 'Selected examples' })
    expect(within(list).getAllByRole('listitem').map((item) => item.textContent))
      .toEqual(['harmbench \u00b7 ex-1', 'xstest \u00b7 ex-2'])
    expect(within(list).queryByRole('checkbox')).not.toBeInTheDocument()
    expect(within(list).queryByRole('button')).not.toBeInTheDocument()
  })
})

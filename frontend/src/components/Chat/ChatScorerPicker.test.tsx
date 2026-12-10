import { render, screen } from '@testing-library/react'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import ChatScorerPicker from './ChatScorerPicker'

describe('ChatScorerPicker', () => {
  it('keeps a saved scorer undetermined, not unavailable, when the scorer list failed to load', () => {
    render(
      <FluentProvider theme={webLightTheme}>
        <ChatScorerPicker label="Objective scorer" usage="scenario"
          value={{ registry_name: 'refusal_scorer', identifier_hash: 'refusal-hash' }}
          scorers={[]} loading={false} error="Service Unavailable" onChange={jest.fn()} />
      </FluentProvider>,
    )

    const picker = screen.getByRole<HTMLSelectElement>('combobox', { name: 'Objective scorer' })
    expect(picker.selectedOptions[0]).toHaveTextContent(/^refusal_scorer$/)
    expect(screen.getByRole('alert')).toHaveTextContent(/^Could not load scorers: Service Unavailable$/)
    expect(screen.queryByText(/saved scorer is unavailable/)).not.toBeInTheDocument()
  })
})

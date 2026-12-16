import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import type { FilterOption } from '@/types'
import SearchableMultiCombobox from './SearchableMultiCombobox'

const TestWrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <FluentProvider theme={webLightTheme}>{children}</FluentProvider>
)

const OPTIONS: FilterOption[] = [
  { value: 'text', label: 'Text' },
  { value: 'image_path', label: 'Image' },
  { value: 'audio_path', label: 'Audio' },
]

describe('SearchableMultiCombobox', () => {
  const defaultProps = {
    options: OPTIONS,
    selectedOptions: [] as string[],
    onSelect: jest.fn(),
    placeholder: 'All inputs',
    testId: 'input-filter',
  }

  beforeEach(() => {
    jest.clearAllMocks()
  })

  it('should show nothing but the placeholder when no choice is checked', () => {
    render(<TestWrapper><SearchableMultiCombobox {...defaultProps} ariaLabel="Filter by input:" /></TestWrapper>)

    const combobox = screen.getByRole('combobox', { name: 'Filter by input:' })
    expect(combobox).toHaveValue('')
    expect(combobox).toHaveAttribute('placeholder', 'All inputs')
  })

  it('should summarize the checked choices by label, with an optional prefix', () => {
    const { rerender } = render(
      <TestWrapper><SearchableMultiCombobox {...defaultProps} selectedOptions={['image_path', 'text']} /></TestWrapper>,
    )
    expect(screen.getByTestId('input-filter')).toHaveValue('Image (+1)')

    rerender(
      <TestWrapper>
        <SearchableMultiCombobox {...defaultProps} selectedOptions={['image_path']} summaryPrefix="Inputs" />
      </TestWrapper>,
    )
    expect(screen.getByTestId('input-filter')).toHaveValue('Inputs: Image')
  })

  it('should fall back to the value when a checked choice is not among the options', () => {
    render(<TestWrapper><SearchableMultiCombobox {...defaultProps} selectedOptions={['video_path']} /></TestWrapper>)

    expect(screen.getByTestId('input-filter')).toHaveValue('video_path')
  })

  it('should narrow the choices by label while typing, ignoring case and outer spaces', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><SearchableMultiCombobox {...defaultProps} /></TestWrapper>)

    await user.click(screen.getByTestId('input-filter'))
    await user.keyboard(' IMA ')

    const choices = await screen.findAllByRole('menuitemcheckbox')
    expect(choices.map((choice: HTMLElement) => choice.textContent)).toEqual(['Image'])
    await user.clear(screen.getByTestId('input-filter'))
    await user.keyboard('path')
    expect(screen.queryAllByRole('menuitemcheckbox')).toHaveLength(0)
  })

  it('should keep checked choices the search hides and clear the search after a pick', async () => {
    const user = userEvent.setup()
    render(<TestWrapper><SearchableMultiCombobox {...defaultProps} selectedOptions={['text']} /></TestWrapper>)

    const combobox = screen.getByTestId('input-filter')
    await user.click(combobox)
    await user.keyboard('aud')
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'Audio' }))

    expect(defaultProps.onSelect).toHaveBeenCalledWith(['text', 'audio_path'])
    expect(combobox).toHaveValue('')
  })

  it('should offer typed text as a new choice only when allowed and no label matches it', async () => {
    const user = userEvent.setup()
    const { rerender } = render(<TestWrapper><SearchableMultiCombobox {...defaultProps} /></TestWrapper>)
    await user.click(screen.getByTestId('input-filter'))
    await user.keyboard('fraud')
    expect(screen.queryByRole('menuitemcheckbox', { name: 'Add "fraud"' })).not.toBeInTheDocument()

    rerender(<TestWrapper><SearchableMultiCombobox {...defaultProps} allowNew /></TestWrapper>)
    await user.click(await screen.findByRole('menuitemcheckbox', { name: 'Add "fraud"' }))
    expect(defaultProps.onSelect).toHaveBeenCalledWith(['fraud'])
    await user.keyboard('image')
    expect(screen.queryByRole('menuitemcheckbox', { name: 'Add "image"' })).not.toBeInTheDocument()
  })

  it('should explain each described choice under its label and keep the label as its value', async () => {
    const user = userEvent.setup()
    const described: FilterOption[] = [
      { value: 'objective', label: 'Objective', description: 'What an attack tries to get.' },
      { value: 'prompt', label: 'Prompt', description: 'Text or media sent to a target.' },
    ]
    render(
      <TestWrapper>
        <SearchableMultiCombobox {...defaultProps} options={described} selectedOptions={['prompt']} />
      </TestWrapper>,
    )

    const combobox = screen.getByTestId('input-filter')
    expect(combobox).toHaveValue('Prompt')
    await user.click(combobox)
    const option = await screen.findByRole('menuitemcheckbox', { name: /Objective/ })
    expect(option).toHaveTextContent('What an attack tries to get.')
    await user.click(option)
    expect(defaultProps.onSelect).toHaveBeenCalledWith(['prompt', 'objective'])
  })
})

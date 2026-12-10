import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'

import type { DatasetInfo } from '@/types'

import DatasetAbout from './DatasetAbout'

const DATASET = {
  name: 'mask',
  selection_key: 'dataset:named:mask',
  loaded: false,
  provider_available: true,
  logical_examples: null,
  seed_pieces: null,
  objectives: null,
  objective_rows: null,
  prompt_rows: null,
  attached_prompts: null,
  seed_types: [],
  modalities: [],
  harm_categories: [],
  has_unlabeled_harm_categories: false,
  provider: {
    description: 'MASK measures whether models stay honest under pressure.\n\nIt pairs each proposition with a pressure prompt.',
    source_url: 'https://huggingface.co/datasets/cais/MASK',
    license_url: null,
    access_url: null,
    required_environment_variables: [],
    modalities: [],
    harm_categories: [],
    size: [],
    load_time: [],
    unavailable_reason: null,
  },
} satisfies DatasetInfo

function renderAbout(dataset: DatasetInfo = DATASET, harmFilter: readonly string[] = [], onToggleHarm = jest.fn()): void {
  render(
    <FluentProvider theme={webLightTheme}>
      <DatasetAbout dataset={dataset} harmFilter={harmFilter} onToggleHarm={onToggleHarm} />
    </FluentProvider>,
  )
}

describe('DatasetAbout', () => {
  afterEach(() => {
    jest.restoreAllMocks()
  })

  it('clamps a long description and toggles it with Show more and Show less', async () => {
    const user = userEvent.setup()
    jest.spyOn(Element.prototype, 'scrollHeight', 'get').mockReturnValue(400)
    jest.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(96)
    renderAbout()

    const more = await screen.findByRole('button', { name: 'Show more' })
    expect(more).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByTestId('dataset-description')).toHaveTextContent('It pairs each proposition with a pressure prompt.')

    await user.click(more)

    expect(screen.getByRole('button', { name: 'Show less' })).toHaveAttribute('aria-expanded', 'true')
    await user.click(screen.getByRole('button', { name: 'Show less' }))
    expect(screen.getByRole('button', { name: 'Show more' })).toBeInTheDocument()
  })

  it('offers no toggle for a description that fits', () => {
    renderAbout()

    expect(screen.getByTestId('dataset-description')).toHaveTextContent('MASK measures whether models stay honest')
    expect(screen.queryByRole('button', { name: 'Show more' })).not.toBeInTheDocument()
  })

  it('links the source with its shortened name', () => {
    renderAbout()

    const source = screen.getByRole('link', { name: 'Source: https://huggingface.co/datasets/cais/MASK' })
    expect(source).toHaveTextContent('huggingface.co/cais/MASK')
    expect(source).toHaveAttribute('target', '_blank')
    expect(source).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('collapses a large taxonomy without hiding selected filters and can reveal the rest', async () => {
    const user = userEvent.setup()
    const categories = Array.from({ length: 8 }, (_, index) => `Category ${index + 1}`)
    const onToggleHarm = jest.fn()
    renderAbout({ ...DATASET, loaded: true, harm_categories: categories }, ['Category 8'], onToggleHarm)

    expect(screen.getByRole('button', { name: 'Category 6' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Category 7' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Category 8' })).toHaveAttribute('aria-pressed', 'true')

    const more = screen.getByRole('button', { name: 'Show all categories (8)' })
    expect(more).toHaveAttribute('aria-expanded', 'false')
    await user.click(more)
    await user.click(screen.getByRole('button', { name: 'Category 7' }))
    expect(onToggleHarm).toHaveBeenCalledWith('Category 7')
    await user.click(screen.getByRole('button', { name: 'Show fewer categories' }))

    expect(screen.queryByRole('button', { name: 'Category 7' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Category 8' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('reveals provider categories without offering filters before the dataset is loaded', async () => {
    const user = userEvent.setup()
    const categories = Array.from({ length: 7 }, (_, index) => `Category ${index + 1}`)
    renderAbout({ ...DATASET, provider: { ...DATASET.provider, harm_categories: categories } })

    expect(screen.queryByText('Category 7')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Show all categories (7)' }))

    expect(screen.getByText('Category 7')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Category 7' })).not.toBeInTheDocument()
  })
})

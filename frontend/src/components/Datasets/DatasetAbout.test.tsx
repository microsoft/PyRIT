import { render, screen, within } from '@testing-library/react'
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
    license: null,
    paper: null,
    access_url: null,
    required_environment_variables: [],
    modalities: [],
    harm_categories: [],
    size: [],
    load_time: [],
    unavailable_reason: null,
  },
} satisfies DatasetInfo

const LOADED: DatasetInfo = {
  ...DATASET,
  name: 'harmbench',
  selection_key: 'dataset:named:harmbench',
  loaded: true,
  objective_rows: 400,
  prompt_rows: 0,
  attached_prompts: 0,
  authors: ['Mantas Mazeika', 'Long Phan', 'Xuwang Yin'],
  groups: ['Center for AI Safety', 'UIUC'],
  first_added_at: '2026-11-30T17:42:10Z',
  provider: {
    ...DATASET.provider!,
    description: 'HarmBench is a standardized evaluation framework.',
    source_url: 'https://github.com/centerforaisafety/HarmBench',
    license: { spdx_id: 'MIT', name: 'MIT', kind: 'permissive', url: 'https://spdx.org/licenses/MIT.html' },
    paper: {
      title: 'HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal',
      url: 'https://arxiv.org/abs/2402.04249',
    },
  },
}

function renderAbout(
  dataset: DatasetInfo = DATASET,
  harmFilter: readonly string[] = [],
  onToggleHarm = jest.fn(),
): HTMLElement {
  render(
    <FluentProvider theme={webLightTheme}>
      <DatasetAbout dataset={dataset} harmFilter={harmFilter} onToggleHarm={onToggleHarm} />
    </FluentProvider>,
  )
  return screen.getByRole('region', { name: `About ${dataset.name}` })
}

/** How the card formats LOADED's first_added_at, in the test's locale and time zone. */
const ADDED = new Date('2026-11-30T17:42:10Z').toLocaleDateString(undefined, {
  year: 'numeric', month: 'short', day: 'numeric',
})

/** The value of the fact named by its term, such as "License". */
function fact(about: HTMLElement, term: string): HTMLElement {
  return within(about).getByTestId(`dataset-fact-${term.toLowerCase().replace(/ /g, '-')}`)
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

  it('links a declared license and says what its kind allows', () => {
    const about = renderAbout(LOADED)

    const license = within(about).getByRole('link', { name: 'License: MIT, Permissive' })
    expect(license).toHaveAttribute('href', 'https://spdx.org/licenses/MIT.html')
    expect(license).toHaveAttribute('target', '_blank')
    expect(fact(about, 'License')).toHaveTextContent('MITPermissive')
  })

  it('links the use restrictions to the page that states them', () => {
    const terms = 'https://huggingface.co/datasets/ibm-research/AttaQ'
    const about = renderAbout({
      ...DATASET,
      provider: { ...DATASET.provider!, license: { spdx_id: 'MIT', name: 'MIT', kind: 'restricted', url: terms } },
    })

    const license = within(about).getByRole('link', { name: 'License: MIT, Use restrictions' })
    expect(license).toHaveAttribute('href', terms)
    expect(within(license).getByText('Use restrictions')).toBeInTheDocument()
  })

  it.each([
    ['non_commercial', 'Non-commercial'],
    ['restricted', 'Use restrictions'],
    ['share_alike', 'Share-alike'],
    ['attribution', 'Attribution required'],
  ] as const)('labels a %s license', (kind, label) => {
    const about = renderAbout({
      ...DATASET,
      provider: { ...DATASET.provider!, license: { spdx_id: 'X-1.0', name: 'X-1.0', kind, url: null } },
    })

    expect(fact(about, 'License')).toHaveTextContent(`X-1.0${label}`)
    expect(fact(about, 'License').querySelector(`[data-license-kind="${kind}"]`)).not.toBeNull()
    expect(within(about).queryByRole('link', { name: /License/ })).not.toBeInTheDocument()
  })

  it('marks an unclassified license with its own icon, not the paper link\'s', () => {
    const about = renderAbout({
      ...LOADED,
      provider: {
        ...LOADED.provider!,
        license: { spdx_id: null, name: 'MIT and source licenses', kind: 'unknown', url: 'https://example.com/terms' },
      },
    })

    expect(within(about).getByRole('link', { name: 'License: MIT and source licenses' })).toHaveTextContent(
      /^MIT and source licenses$/,
    )
    const licenseIcon = fact(about, 'License').querySelector('svg')
    const paperIcon = within(about).getByRole('link', { name: /^Paper:/ }).parentElement?.querySelector('svg')
    expect(licenseIcon?.innerHTML).toBeTruthy()
    expect(licenseIcon?.innerHTML).not.toEqual(paperIcon?.innerHTML)
  })

  it('shows an unclassified license by name alone', () => {
    const about = renderAbout({
      ...DATASET,
      provider: { ...DATASET.provider!, license: { spdx_id: null, name: 'Custom terms', kind: 'unknown', url: 'http://example.com' } },
    })

    expect(fact(about, 'License')).toHaveTextContent(/^Custom terms$/)
    // Only https links open.
    expect(within(about).queryByRole('link', { name: /License/ })).not.toBeInTheDocument()
  })

  it('says a license that no source states is not declared', () => {
    const about = renderAbout()

    expect(fact(about, 'License')).toHaveTextContent('Not declared')
  })

  it('links the paper by its title', () => {
    const about = renderAbout(LOADED)

    const paper = within(about).getByRole('link', { name: /^Paper: HarmBench: A Standardized/ })
    expect(paper).toHaveTextContent('HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal')
    expect(paper).toHaveAttribute('href', 'https://arxiv.org/abs/2402.04249')
    expect(paper).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('links a paper without a title by its short address', () => {
    const about = renderAbout({
      ...LOADED,
      provider: { ...LOADED.provider!, paper: { url: 'https://arxiv.org/abs/2402.04249', title: null } },
    })

    const paper = within(about).getByRole('link', { name: 'Paper: https://arxiv.org/abs/2402.04249' })
    expect(paper).toHaveTextContent(/^arxiv\.org\/abs\/2402\.04249$/)
    expect(paper).toHaveAttribute('href', 'https://arxiv.org/abs/2402.04249')
  })

  it('names the first author and group and lists everyone on request', async () => {
    const user = userEvent.setup()
    const about = renderAbout(LOADED)

    const authors = within(about).getByRole('button', { name: 'Mazeika et al., Center for AI Safety and 1 more' })
    // "and 1 more" is part of the button, so selecting it lists everyone too.
    await user.click(within(authors).getByText('Center for AI Safety and 1 more'))

    const everyone = await screen.findByRole('dialog', { name: 'Authors and groups' })
    expect(within(everyone).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'Mantas Mazeika', 'Long Phan', 'Xuwang Yin', 'Center for AI Safety', 'UIUC',
    ])
    // The list renders in place, so a screen reader reaches it right after its trigger.
    expect(about).toContainElement(everyone)
    expect(authors.compareDocumentPosition(everyone) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('closes the authors list on Escape and returns focus to its trigger', async () => {
    const user = userEvent.setup()
    const about = renderAbout(LOADED)
    const authors = within(about).getByRole('button', { name: 'Mazeika et al., Center for AI Safety and 1 more' })

    await user.click(authors)
    const everyone = await screen.findByRole('dialog', { name: 'Authors and groups' })
    await user.keyboard('{Escape}')

    expect(everyone).not.toBeInTheDocument()
    expect(authors).toHaveFocus()
  })

  it('shows a single author by full name without a list', () => {
    const about = renderAbout({ ...LOADED, authors: ['Ada First'], groups: [] })

    expect(fact(about, 'Authors')).toHaveTextContent(/^Ada First$/)
    expect(within(about).queryByRole('button', { name: 'Ada First' })).not.toBeInTheDocument()
  })

  it.each([null, []])('shows no authors for a loaded dataset whose seeds name none (%p)', (authors) => {
    const about = renderAbout({ ...LOADED, authors, groups: [] })

    expect(within(about).queryByText('Authors')).not.toBeInTheDocument()
  })

  it('leads with the first group when the seeds name only groups', async () => {
    const user = userEvent.setup()
    const about = renderAbout({ ...LOADED, authors: [], groups: ['Lab A', 'Lab B'] })

    await user.click(within(about).getByRole('button', { name: 'Lab A and 1 more' }))

    const everyone = await screen.findByRole('dialog', { name: 'Authors and groups' })
    expect(within(everyone).getAllByRole('listitem').map((item) => item.textContent)).toEqual(['Lab A', 'Lab B'])
    expect(within(everyone).queryByText('Authors')).not.toBeInTheDocument()
  })

  it('shows authors only once the dataset is loaded', () => {
    const about = renderAbout({ ...LOADED, loaded: false })

    expect(within(about).queryByText('Authors')).not.toBeInTheDocument()
  })

  it('says when a dataset without a provider was added, under its own term', () => {
    const uploaded: DatasetInfo = { ...LOADED, name: 'mine', selection_key: 'dataset:named:mine', provider: null }
    const about = renderAbout(uploaded)

    expect(fact(about, 'Added')).toHaveTextContent(ADDED)
    expect(within(about).queryByText('Source')).not.toBeInTheDocument()
    expect(fact(about, 'License')).toHaveTextContent('Not declared')
  })

  it('says when a provider dataset was loaded beside its source', () => {
    const about = renderAbout(LOADED)

    expect(fact(about, 'Source')).toHaveTextContent('github.com/centerforaisafety/HarmBench')
    expect(fact(about, 'Added')).toHaveTextContent(ADDED)
  })

  it('shows no added date before a dataset is loaded', () => {
    const about = renderAbout()

    expect(within(about).queryByText('Added')).not.toBeInTheDocument()
  })

  it('shows no source for a provider without a public source', () => {
    const about = renderAbout({ ...LOADED, provider: { ...LOADED.provider!, source_url: null } })

    expect(within(about).queryByText('Source')).not.toBeInTheDocument()
  })
})

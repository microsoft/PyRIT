import { useCallback, useState } from 'react'

import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter } from 'react-router'

import { scenariosApi } from '@/services/api'
import type {
  DatasetInfo, ScenarioDatasetOptions, ScenarioDatasetSettings, ScenarioSeedGroupSearchResponse, SeedGroupQuery,
} from '@/types'

import type { DatasetSettingProblem } from './datasetPresentation'
import ScenarioDatasetFields from './ScenarioDatasetFields'

jest.mock('@/services/api', () => ({ scenariosApi: { searchSeedGroups: jest.fn() } }))

const mockSearch = jest.mocked(scenariosApi.searchSeedGroups)

const DEFAULTS: ScenarioDatasetSettings = {
  required_datasets: [], dataset_names: ['stored'], harm_categories: [], data_types: [], max_seed_groups: 4,
}
const OPTIONS: ScenarioDatasetOptions = {
  mode: 'any', allowed_names: [], total_limit: true, supports_overrides: true, filters: true,
}
const STORED: DatasetInfo = {
  name: 'stored', dataset_name: 'stored', loaded: true, provider_available: false,
  origins: ['local'], seed_group_count: 8, seed_pieces: 8, objectives: 8,
  objective_rows: 8, prompt_rows: 0, attached_prompts: null, seed_types: ['objective'],
  modalities: ['text'], harm_categories: ['hate', 'violence'], has_unlabeled_harm_categories: false,
}
const REMOTE: DatasetInfo = {
  ...STORED, name: 'remote', dataset_name: 'remote', loaded: false,
  provider_available: true, seed_group_count: null, origins: [], modalities: [], harm_categories: [],
  objective_rows: null, prompt_rows: null, seed_types: [],
}
const OTHER: DatasetInfo = {
  ...STORED, name: 'other', dataset_name: 'other', seed_group_count: 5,
  modalities: ['text', 'image_path'], harm_categories: ['fraud'],
}
const DATASETS = [STORED, REMOTE, OTHER]

interface HarnessProps {
  options?: ScenarioDatasetOptions
  defaults?: ScenarioDatasetSettings
  datasets?: DatasetInfo[]
  initialRequest?: SeedGroupQuery
  incompatibleDatasetNames?: string[]
  onChange?: jest.Mock
  loading?: boolean
  loadingNames?: string[]
  loadErrors?: Record<string, string>
  onRetryLoad?: jest.Mock
  differingNames?: string[]
  differenceCheckFailed?: boolean
  onRetryDifferenceCheck?: jest.Mock
  metadataError?: string | null
  onReload?: jest.Mock
  required?: boolean
  selectionError?: string | null
  onValidation?: jest.Mock
  scenarioName?: string
  loadsAtLaunch?: boolean
}
function Harness({
  options = OPTIONS, defaults = DEFAULTS, datasets = DATASETS, initialRequest = {}, onChange = jest.fn(),
  loading = false, loadingNames = [], loadErrors = {}, onRetryLoad = jest.fn(), differingNames = [],
  differenceCheckFailed = false, onRetryDifferenceCheck = jest.fn(), scenarioName,
  metadataError = null, onReload = jest.fn(), required = false, selectionError = null, onValidation, incompatibleDatasetNames,
  loadsAtLaunch = false,
}: HarnessProps) {
  const [request, setRequest] = useState<SeedGroupQuery>(initialRequest)
  const [validation, setValidation] = useState<DatasetSettingProblem[]>([])
  const reportValidation = useCallback((problems: DatasetSettingProblem[]) => {
    setValidation(problems)
    onValidation?.(problems)
  }, [onValidation])
  return <FluentProvider theme={webLightTheme}><MemoryRouter>
    <ScenarioDatasetFields request={request} defaults={defaults} options={options}
      incompatibleDatasetNames={incompatibleDatasetNames} {...(scenarioName ? { scenarioName } : {})}
      datasets={datasets} disabled={false} loading={loading} metadataError={metadataError}
      loadingNames={loadingNames} loadErrors={loadErrors} onRetryLoad={onRetryLoad}
      differingNames={differingNames} differenceCheckFailed={differenceCheckFailed}
      onRetryDifferenceCheck={onRetryDifferenceCheck}
      required={required} selectionError={selectionError} loadsAtLaunch={loadsAtLaunch}
      onReload={onReload} onValidationChange={reportValidation}
      onChange={(next) => { setRequest(next); onChange(next) }} />
    <button disabled={validation.length > 0}>Launch</button>
  </MemoryRouter></FluentProvider>
}

async function editMaximum(user: ReturnType<typeof userEvent.setup>, value: string): Promise<void> {
  const input = screen.getByRole('textbox', { name: 'Maximum total seed groups' })
  await user.clear(input)
  await user.type(input, value)
}

async function addDataset(user: ReturnType<typeof userEvent.setup>, name: string): Promise<void> {
  await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
  await user.click(screen.getByRole('option', { name, exact: true }))
}

/** The chip of one dataset, found by the name it shows. */
function chip(name: string): HTMLElement {
  const shown = within(screen.getByRole('group', { name: 'Datasets' }))
    .getByText(new RegExp(`^${name}( \\(|$)`))
  return shown.parentElement as HTMLElement
}

beforeEach(() => {
  mockSearch.mockReset()
  mockSearch.mockResolvedValue({
    items: [], total: 12, pagination: { limit: 1, has_more: true, next_cursor: null, prev_cursor: null },
    seed_group_issues: [],
  } as ScenarioSeedGroupSearchResponse)
})

describe('ScenarioDatasetFields', () => {
  it('shows a chip per dataset with its seed group count, beside the picker', () => {
    render(<Harness />)
    expect(within(chip('stored')).getByText('stored')).toBeInTheDocument()
    expect(within(chip('stored')).getByText('8')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeInTheDocument()
    // One divider separates the datasets and filters from the maximum.
    expect(screen.getAllByRole('separator')).toHaveLength(1)
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Reset datasets/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Browse datasets' })).not.toBeInTheDocument()
  })

  it('adds and removes datasets, keeping the last one', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    await addDataset(user, 'other')
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored', 'other'] })
    await user.click(screen.getByRole('button', { name: 'Remove other' }))
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored'] })
    // The last dataset can't be removed, since a scan needs one.
    expect(screen.queryByRole('button', { name: 'Remove stored' })).not.toBeInTheDocument()
  })

  it('offers only the datasets that are in memory, and links to Datasets when none is', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['other'])

    render(<Harness datasets={[REMOTE]} defaults={{ ...DEFAULTS, dataset_names: [] }} />)
    expect(screen.getAllByText("None of this scenario's datasets is loaded.", { exact: false })).not.toHaveLength(0)
    expect(screen.getAllByRole('link', { name: 'Datasets' })).not.toHaveLength(0)
  })

  it("offers the scenario's own dataset again after it is removed, though it isn't loaded", async () => {
    const user = userEvent.setup()
    const defaults = { ...DEFAULTS, dataset_names: ['stored', 'remote'] }
    const unloaded = { ...REMOTE, name: 'unloaded', dataset_name: 'unloaded' }
    const view = render(<Harness defaults={defaults} datasets={[...DATASETS, unloaded]} loadsAtLaunch />)
    await user.click(screen.getByRole('button', { name: 'Remove remote' }))
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['other', 'remote'])
    await user.click(screen.getByRole('option', { name: 'remote' }))
    expect(within(chip('remote')).getByText('Loads at launch')).toBeInTheDocument()

    // One the scenario can't use isn't worth putting back.
    view.rerender(<Harness defaults={defaults} incompatibleDatasetNames={['remote']} />)
    await user.click(screen.getByRole('button', { name: 'Remove remote' }))
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['other'])
  })

  it('says a dataset is still loading, not loaded, or ruled out by the scenario', () => {
    const defaults = { ...DEFAULTS, dataset_names: ['stored', 'remote'] }
    const view = render(<Harness defaults={defaults} loadingNames={['remote']} />)
    expect(within(chip('remote')).getByText('Loading...')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Loading datasets...')

    view.rerender(<Harness defaults={defaults} />)
    expect(within(chip('remote')).getByText('Not loaded')).toBeInTheDocument()

    // Launching reads the scan's datasets, so one with a provider is fetched then.
    view.rerender(<Harness defaults={defaults} loadsAtLaunch />)
    expect(within(chip('remote')).getByText('Loads at launch')).toBeInTheDocument()
    // A dataset no provider can fetch is not one of them; the section says to import it.
    view.rerender(<Harness defaults={{ ...DEFAULTS, dataset_names: ['stored', 'local_only'] }} loadsAtLaunch
      datasets={[...DATASETS, { ...REMOTE, name: 'local_only', dataset_name: 'local_only', provider_available: false }]} />)
    expect(within(chip('local_only')).getByText('Not loaded')).toBeInTheDocument()
  })

  it('says a dataset the scenario rules out can\'t be used by it', () => {
    render(<Harness initialRequest={{ dataset_names: ['stored', 'ruled_out'] }}
      incompatibleDatasetNames={['ruled_out']} />)
    expect(within(chip('ruled_out')).getByText("Can't be used by this scenario")).toBeInTheDocument()
    // It is stored, so there is nothing to import.
    expect(screen.queryByText(/into PyRIT first/)).not.toBeInTheDocument()
  })

  it('shows a stored dataset that a setting names, though the listing leaves it out', () => {
    render(<Harness datasets={[STORED]} incompatibleDatasetNames={['my_people']}
      defaults={{ ...DEFAULTS, required_datasets: ['my_people'], dataset_names: [] }} />)
    expect(within(chip('my_people')).getByText('Loaded')).toBeInTheDocument()
    // A dataset the scenario reads itself can't be removed.
    expect(screen.queryByRole('button', { name: 'Remove my_people' })).not.toBeInTheDocument()
    expect(screen.queryByText(/into PyRIT first/)).not.toBeInTheDocument()
  })

  it('names the datasets with no provider that must be imported first', () => {
    render(<Harness initialRequest={{ dataset_names: ['stored', 'manual'] }} />)
    expect(screen.getByText('Import manual into PyRIT first.')).toBeInTheDocument()
  })

  it('filters by one harm category and one data type across the chosen datasets', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} initialRequest={{ dataset_names: ['stored', 'other'] }} />)
    expect(screen.getByText('Every seed group matches')).toBeInTheDocument()

    await user.click(screen.getByRole('combobox', { name: 'Add filter' }))
    expect(screen.getAllByRole('option').map((option) => option.textContent))
      .toEqual(['hate', 'violence', 'fraud', 'Text', 'Image'])
    await user.click(screen.getByRole('option', { name: 'violence' }))
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored', 'other'], harm_categories: ['violence'] })

    await user.click(screen.getByRole('combobox', { name: 'Add filter' }))
    await user.click(screen.getByRole('option', { name: 'Text' }))
    expect(onChange).toHaveBeenLastCalledWith({
      dataset_names: ['stored', 'other'], harm_categories: ['violence'], data_types: ['text'],
    })
    expect(screen.queryByText('Every seed group matches')).not.toBeInTheDocument()

    // With no filter of its own to override, an emptied filter leaves the request.
    await user.click(screen.getByRole('button', { name: 'Remove filter violence' }))
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored', 'other'], data_types: ['text'] })
  })

  it('keeps the filter box while a search in it matches nothing', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    const box = screen.getByRole('combobox', { name: 'Add filter' })
    await user.type(box, 'nothing like it')
    expect(screen.queryAllByRole('option')).toHaveLength(0)
    await user.clear(box)
    expect(screen.getByRole('combobox', { name: 'Add filter' })).toBe(box)
    expect(screen.getByRole('option', { name: 'Text' })).toBeInTheDocument()
  })

  it('keeps a filter the scenario sets and drops an emptied one from the request', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} defaults={{ ...DEFAULTS, harm_categories: ['hate'] }} />)
    expect(screen.getByRole('button', { name: 'Remove filter hate' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Remove filter hate' }))
    // The scenario's own filter is overridden with an empty one, which it needs in the request.
    expect(onChange).toHaveBeenLastCalledWith({ harm_categories: [] })
  })

  it('says which datasets have seed groups without a harm category', () => {
    render(<Harness datasets={[{ ...STORED, has_unlabeled_harm_categories: true }, REMOTE, OTHER]} />)
    expect(screen.getByText('Some seed groups in stored have no harm category.')).toBeInTheDocument()
  })

  it('counts the seed groups that the datasets and filters match', async () => {
    const user = userEvent.setup()
    render(<Harness scenarioName="garak.sweep" />)
    expect(await screen.findByText('of 12 that match')).toBeInTheDocument()
    expect(mockSearch).toHaveBeenLastCalledWith('garak.sweep', {
      dataset_names: ['stored'], seed_types: ['objective'], harm_categories: [], data_types: [],
      include_rejected: true, limit: 1,
    }, expect.anything())

    mockSearch.mockResolvedValue({
      items: [], total: 3, pagination: { limit: 1, has_more: true, next_cursor: null, prev_cursor: null },
      seed_group_issues: [],
    } as ScenarioSeedGroupSearchResponse)
    await user.click(screen.getByRole('combobox', { name: 'Add filter' }))
    await user.click(screen.getByRole('option', { name: 'violence' }))
    // Fewer match than the maximum of 4, so the line says so instead of counting up to it.
    expect(await screen.findByText('only 3 match')).toBeInTheDocument()
  })

  it('shows no count while a dataset is still loading or the count fails', async () => {
    const view = render(<Harness scenarioName="garak.sweep" defaults={{ ...DEFAULTS, dataset_names: ['stored', 'remote'] }} />)
    // Past the debounce, so a count would have been asked for by now; an unloaded dataset stops it.
    await new Promise((resolve) => { setTimeout(resolve, 400) })
    expect(mockSearch).not.toHaveBeenCalled()
    expect(screen.queryByText(/\bmatch\b/)).not.toBeInTheDocument()

    mockSearch.mockRejectedValue(new Error('Internal Server Error'))
    view.rerender(<Harness scenarioName="garak.sweep" />)
    await waitFor(() => expect(mockSearch).toHaveBeenCalled())
    // The failed search leaves the line out instead of showing a number nobody can trust.
    await new Promise((resolve) => { setTimeout(resolve, 400) })
    expect(screen.queryByText(/\bmatch\b/)).not.toBeInTheDocument()
  })

  it('shows the default in an empty maximum, and uses it again once the box is cleared', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    const input = screen.getByRole('textbox', { name: 'Maximum total seed groups' })
    expect(input).toHaveValue('')
    expect(input).toHaveAttribute('placeholder', '4')
    expect(input).not.toBeRequired()

    await editMaximum(user, '12')
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ max_seed_groups: 12 })
    await user.clear(input)
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({})
    expect(input).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled()
  })

  it('shows a stored all as an empty box, and keeps text that is not a number out of the request', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} initialRequest={{ max_seed_groups: 'all' }} />)
    const input = screen.getByRole('textbox', { name: 'Maximum total seed groups' })
    expect(input).toHaveValue('')
    expect(input).toHaveAttribute('placeholder', 'All available')

    await user.type(input, '0')
    expect(input).toHaveValue('0')
    expect(onChange).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()

    // Cleared, the box goes back to the default.
    await user.clear(input)
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({})
    expect(input).toHaveAttribute('placeholder', '4')
    expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled()
  })

  it('shows a scenario default of everything as All available', () => {
    render(<Harness defaults={{ ...DEFAULTS, max_seed_groups: 'all' }} />)
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveAttribute('placeholder', 'All available')
  })

  it('explains the maximum from its info button', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' }))
      .toHaveAccessibleDescription(expect.stringContaining('drawn at random from all that this scan can use'))
    await user.click(screen.getByRole('button', { name: /Maximum total seed groups/ }))
    expect(screen.getByRole('note')).toHaveTextContent('A seed group is one objective with any prompts that go with it.')
  })

  it('reports an invalid maximum with its control, and only when the list changes', async () => {
    const user = userEvent.setup()
    const onValidation = jest.fn()
    render(<Harness onValidation={onValidation} />)
    await editMaximum(user, '0')

    const problems = [{ message: 'Maximum total seed groups must be a positive integer.', datasetControl: 'limit' }]
    expect(onValidation.mock.calls.at(-1)?.[0]).toEqual(problems)

    // Another invalid draft leaves the list unchanged, so it isn't reported again.
    const reports = onValidation.mock.calls.length
    await user.type(screen.getByRole('textbox', { name: 'Maximum total seed groups' }), '0')
    expect(onValidation).toHaveBeenCalledTimes(reports)
    expect(screen.getByRole('alert')).toHaveTextContent('Maximum total seed groups must be a positive integer.')
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveAttribute('data-dataset-limit')
  })

  it('keeps the required picker and its validation when nothing can be chosen', () => {
    render(<Harness required selectionError="Select a dataset." defaults={{ ...DEFAULTS, dataset_names: [] }}
      datasets={[]} />)
    const picker = screen.getByRole('combobox', { name: 'Add dataset' })
    expect(picker).toBeInTheDocument()
    expect(screen.getByText('Select a dataset.')).toBeInTheDocument()
    expect(screen.getByText('No compatible datasets available.', { exact: false })).toBeInTheDocument()
  })

  it('says nothing can be added only while the scan has nothing to draw from', () => {
    // The scenario's own dataset isn't loaded, so there is nothing to add; the scan still draws from it.
    const view = render(<Harness datasets={[REMOTE]} loadsAtLaunch
      defaults={{ ...DEFAULTS, dataset_names: ['remote'] }} />)
    expect(screen.queryByText("None of this scenario's datasets is loaded.", { exact: false })).not.toBeInTheDocument()
    expect(within(chip('remote')).getByText('Loads at launch')).toBeInTheDocument()

    view.rerender(<Harness datasets={[REMOTE]} defaults={{ ...DEFAULTS, dataset_names: [] }} />)
    expect(screen.getByText("None of this scenario's datasets is loaded.", { exact: false })).toBeInTheDocument()
  })

  it('says a failed listing is about this scenario\'s datasets, with Retry in the bar', async () => {
    const user = userEvent.setup()
    const reload = jest.fn()
    render(<Harness datasets={[]} onReload={reload} metadataError="Internal Server Error" />)

    const alert = screen.getByRole('alert')
    expect(alert).toHaveTextContent("Couldn't load this scenario's datasets: Internal Server Error")
    // Any stored dataset is still a choice here, so the picker stays usable.
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeEnabled()
    await user.click(within(alert.parentElement as HTMLElement)
      .getByRole('button', { name: "Retry loading this scenario's datasets" }))
    expect(reload).toHaveBeenCalledTimes(1)
  })

  it('leaves no choice while the listing a compatible-only scenario needs has failed', () => {
    render(<Harness datasets={[]} metadataError="Internal Server Error"
      options={{ ...OPTIONS, compatible_only: true }} />)
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeDisabled()
  })

  it('shows each failed load with a Retry for only the datasets that failed together', async () => {
    const user = userEvent.setup()
    const onRetryLoad = jest.fn()
    render(<Harness onRetryLoad={onRetryLoad}
      datasets={[STORED, REMOTE, { ...REMOTE, name: 'second', dataset_name: 'second' }]}
      initialRequest={{ dataset_names: ['stored', 'remote', 'second'] }}
      loadErrors={{ remote: 'Provider offline.', second: 'Provider offline.', removed: 'Not selected.' }} />)
    const alert = screen.getByRole('alert')
    // The message names the datasets it belongs to, so each Retry is tied to visible names.
    expect(alert).toHaveTextContent(/^Couldn't load remote, second: Provider offline\.$/)
    expect(screen.queryByText(/Not selected\./)).not.toBeInTheDocument()
    await user.click(within(alert.parentElement as HTMLElement).getByRole('button', { name: 'Retry loading remote, second' }))
    expect(onRetryLoad).toHaveBeenCalledWith(['remote', 'second'])
  })

  it('drops a failed load once another load has stored that dataset', () => {
    render(<Harness datasets={[STORED, { ...REMOTE, loaded: true }]}
      initialRequest={{ dataset_names: ['stored', 'remote'] }}
      loadErrors={{ remote: 'Provider offline.' }} />)
    expect(screen.queryByText('Provider offline.')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Retry loading/ })).not.toBeInTheDocument()
  })

  it('names the stored datasets that differ from this PyRIT build and says what Reload replaces', () => {
    render(<Harness datasets={[STORED, { ...REMOTE, loaded: true }]} differingNames={['remote', 'other']}
      initialRequest={{ dataset_names: ['stored', 'remote'] }} />)
    expect(screen.getByText(
      'The stored copy of remote differs from this PyRIT build. '
        + "Reload on a dataset's page replaces its stored copy, including manual edits.",
    )).toBeInTheDocument()
  })

  it('says when the stored datasets could not be checked, with a Retry', async () => {
    const user = userEvent.setup()
    const onRetryDifferenceCheck = jest.fn()
    render(<Harness differenceCheckFailed onRetryDifferenceCheck={onRetryDifferenceCheck} />)
    expect(screen.getByText("Couldn't check the stored datasets against this PyRIT build.")).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Retry checking datasets' }))
    expect(onRetryDifferenceCheck).toHaveBeenCalledTimes(1)
  })

  it('keeps a scenario that takes no named datasets from choosing any', () => {
    render(<Harness defaults={{ ...DEFAULTS, dataset_names: [] }} options={{ ...OPTIONS, mode: 'fixed' }} />)
    expect(screen.getByText('This run uses no named datasets.')).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toBeEnabled()
  })

  it('offers one way out of a choice of datasets that a setting replaced', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness initialRequest={{ dataset_names: ['stored'], data_types: ['text'], max_seed_groups: 4 }}
      options={{ ...OPTIONS, mode: 'fixed' }} onChange={onChange}
      defaults={{ ...DEFAULTS, required_datasets: ['my_people'], dataset_names: [] }} />)
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Clear datasets and filters' }))

    expect(onChange).toHaveBeenLastCalledWith({ max_seed_groups: 4 })
    expect(chip('my_people')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Clear datasets and filters' })).not.toBeInTheDocument()
  })

  it('replaces a one-source subset without permitting other sources', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness options={{ ...OPTIONS, mode: 'subset', allowed_names: ['stored', 'other'], max_selected: 1 }}
      onChange={onChange} />)
    await user.click(screen.getByRole('combobox', { name: 'Choose dataset' }))
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['other'])
    await user.click(screen.getByRole('option', { name: 'other', exact: true }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ dataset_names: ['other'] })
  })

  it('reports a dataset the scenario does not permit', () => {
    const onValidation = jest.fn()
    render(<Harness options={{ ...OPTIONS, mode: 'subset', allowed_names: ['other'] }} onValidation={onValidation}
      initialRequest={{ dataset_names: ['stored'] }} />)
    expect(screen.getByRole('alert')).toHaveTextContent('Select a permitted source: stored')
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()
  })

  it('waits for the first listing where the box will be, and says nothing above it', () => {
    const view = render(<Harness loading />)
    // The one spinner stands in the box's place, so the box doesn't move when the listing arrives.
    expect(screen.getByText('Loading datasets...')).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()

    view.rerender(<Harness />)

    expect(screen.queryByText('Loading datasets...')).not.toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeEnabled()
  })

  it('opens the picker without reading the listing, and is out of use only before the first one', async () => {
    const user = userEvent.setup()
    const onReload = jest.fn()
    // The form reads the listing when it opens and when the browser tab comes back, so a click waits
    // for nothing and nothing moves under the pointer.
    const view = render(<Harness loading datasets={[]} onReload={onReload} />)
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()

    view.rerender(<Harness datasets={[STORED, OTHER]} onReload={onReload} />)
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))

    expect(onReload).not.toHaveBeenCalled()
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['other'])
  })

  it('names a chip and an option by the dataset alone', async () => {
    const user = userEvent.setup()
    render(<Harness datasets={[STORED, { ...OTHER, origins: [] }]} />)
    expect(within(chip('stored')).getByText('stored')).toBeInTheDocument()
    expect(screen.queryByText('stored (Local files)')).not.toBeInTheDocument()
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.getByRole('option', { name: 'other', exact: true })).toBeInTheDocument()
  })
})

import { useCallback, useState } from 'react'

import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { FluentProvider, webLightTheme } from '@fluentui/react-components'
import { MemoryRouter } from 'react-router'

import type { DatasetInfo, ScenarioDatasetOptions, ScenarioDatasetSettings, SeedGroupQuery } from '@/types'

import type { DatasetSettingProblem } from './datasetPresentation'
import ScenarioDatasetTable from './ScenarioDatasetTable'

const DEFAULTS: ScenarioDatasetSettings = {
  required_datasets: [], dataset_names: ['stored'], harm_categories: [], data_types: [], max_total: 4,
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
const DATASETS = [STORED, REMOTE, { ...STORED, name: 'other', dataset_name: 'other' }]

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
  compatibleOnly?: boolean
  metadataError?: string | null
  onReload?: jest.Mock
  required?: boolean
  selectionError?: string | null
  onValidation?: jest.Mock
}
function Harness({
  options = OPTIONS, defaults = DEFAULTS, datasets = DATASETS, initialRequest = {}, onChange = jest.fn(),
  loading = false, loadingNames = [], loadErrors = {}, onRetryLoad = jest.fn(), compatibleOnly = false,
  metadataError = null, onReload = jest.fn(), required = false, selectionError = null, onValidation, incompatibleDatasetNames,
}: HarnessProps) {
  const [request, setRequest] = useState<SeedGroupQuery>(initialRequest)
  const [validation, setValidation] = useState<DatasetSettingProblem[]>([])
  const reportValidation = useCallback((problems: DatasetSettingProblem[]) => {
    setValidation(problems)
    onValidation?.(problems)
  }, [onValidation])
  return <FluentProvider theme={webLightTheme}><MemoryRouter>
    <ScenarioDatasetTable request={request} defaults={defaults} options={options} incompatibleDatasetNames={incompatibleDatasetNames}
      datasets={datasets} disabled={false} loading={loading} metadataError={metadataError}
      loadingNames={loadingNames} loadErrors={loadErrors} onRetryLoad={onRetryLoad}
      compatibleOnly={compatibleOnly} required={required} selectionError={selectionError}
      onReload={onReload} onValidationChange={reportValidation}
      onChange={(next) => { setRequest(next); onChange(next) }} />
    <button disabled={validation.length > 0}>Launch</button>
  </MemoryRouter></FluentProvider>
}

async function editMaximum(user: ReturnType<typeof userEvent.setup>, value: string): Promise<void> {
  await user.click(screen.getByRole('button', { name: 'Edit Maximum total seed groups' }))
  const all = screen.getByRole('checkbox', { name: 'All available for Maximum total seed groups' })
  if (all instanceof HTMLInputElement && all.checked) await user.click(all)
  const input = screen.getByRole('textbox', { name: 'Maximum total seed groups' })
  await user.clear(input)
  await user.type(input, value)
}

async function addDataset(user: ReturnType<typeof userEvent.setup>, name: string): Promise<void> {
  await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
  const dataset = DATASETS.find((item) => item.name === name)
  const origin = dataset?.origins?.length ? 'Local files' : 'Unknown'
  await user.click(screen.getByRole('option', { name: `${name} (${origin})`, exact: true }))
}

describe('ScenarioDatasetTable', () => {
  it('keeps ASSERT choices compatible-only with one metadata load and explicit failure Retry', async () => {
    const user = userEvent.setup()
    const reload = jest.fn()
    const view = render(<Harness compatibleOnly defaults={{ ...DEFAULTS, dataset_names: [] }}
      datasets={[STORED]} onReload={reload} />)
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(screen.getByRole('option', { name: 'stored (Local files)', exact: true }))
    expect(reload).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: 'Reset datasets', exact: true })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Load datasets', exact: true })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Remove stored' })).toBeInTheDocument()
    // One divider separates the selection from the total limit.
    expect(screen.getAllByRole('separator')).toHaveLength(1)
    view.rerender(<Harness compatibleOnly defaults={{ ...DEFAULTS, dataset_names: [] }} datasets={[STORED]}
      onReload={reload} metadataError="Compatible listing unavailable" />)
    // Retry sits in the error it fixes, and the picker waits for a listing.
    const alert = screen.getByRole('alert')
    expect(alert).toHaveTextContent("Couldn't load this scenario's datasets: Compatible listing unavailable")
    const retry = within(alert.parentElement as HTMLElement)
      .getByRole('button', { name: "Retry loading this scenario's datasets" })
    expect(retry).toHaveTextContent('Retry')
    expect(screen.getByRole('combobox', { name: 'Add dataset' })).toBeDisabled()
    await user.click(retry)
    expect(reload).toHaveBeenCalledTimes(1)
  })

  it('says a failed listing is about this scenario\'s datasets, with Retry in the bar', async () => {
    const user = userEvent.setup()
    const reload = jest.fn()
    render(<Harness datasets={[]} onReload={reload} metadataError="Internal Server Error" />)

    const alert = screen.getByRole('alert')
    expect(alert).toHaveTextContent("Couldn't load this scenario's datasets: Internal Server Error")
    // The bar's Retry is the only one; no separate button checks the datasets again.
    expect(screen.queryByRole('button', { name: 'Retry checking datasets' })).not.toBeInTheDocument()
    await user.click(within(alert.parentElement as HTMLElement)
      .getByRole('button', { name: "Retry loading this scenario's datasets" }))
    expect(reload).toHaveBeenCalledTimes(1)
  })

  it('keeps the required picker and its validation when no compatible dataset exists', () => {
    render(<Harness compatibleOnly required selectionError="Select a dataset." defaults={{ ...DEFAULTS, dataset_names: [] }}
      datasets={[]} />)
    const picker = screen.getByRole('combobox', { name: 'Add dataset' })
    expect(picker).toBeRequired()
    expect(picker).toHaveAccessibleDescription(expect.stringContaining('Select a dataset.'))
    expect(screen.getByText('No compatible datasets available.')).toBeInTheDocument()
  })

  it('shows one loading status for a linked selection and names a selection the listing omits', () => {
    const linked = { dataset_names: ['linked'] }
    const view = render(<Harness compatibleOnly loading defaults={{ ...DEFAULTS, dataset_names: [] }} datasets={[]}
      initialRequest={linked} />)
    expect(screen.getByRole('progressbar', { name: 'Loading compatible datasets...' })).toBeInTheDocument()
    expect(screen.queryByText('Checking dataset details...')).not.toBeInTheDocument()
    expect(screen.queryByText('Not loaded')).not.toBeInTheDocument()
    view.rerender(<Harness compatibleOnly defaults={{ ...DEFAULTS, dataset_names: [] }} datasets={[STORED]}
      initialRequest={linked} />)
    expect(screen.getByText('Not in the compatible list')).toBeInTheDocument()
    expect(screen.queryByText('Not stored in memory')).not.toBeInTheDocument()
  })

  it('says a default the compatible listing omits is not stored yet', () => {
    render(<Harness compatibleOnly datasets={[STORED]}
      defaults={{ ...DEFAULTS, dataset_names: ['generated'] }} />)
    expect(screen.getByText('Not stored in memory')).toBeInTheDocument()
    expect(screen.queryByText('Not in the compatible list')).not.toBeInTheDocument()
  })

  it('says a picked dataset the compatible listing omits is not compatible, beside a default', () => {
    render(<Harness compatibleOnly datasets={[STORED]} initialRequest={{ dataset_names: ['picked'] }}
      defaults={{ ...DEFAULTS, dataset_names: ['generated'] }} />)
    expect(screen.getByText('Not in the compatible list')).toBeInTheDocument()
    expect(screen.queryByText('Not stored in memory')).not.toBeInTheDocument()
  })

  it('says a stored default the scenario rules out is not in the compatible list', () => {
    render(<Harness compatibleOnly datasets={[]} incompatibleDatasetNames={['stored']} />)
    expect(screen.getByText('Not in the compatible list')).toBeInTheDocument()
    expect(screen.queryByText('Not stored in memory')).not.toBeInTheDocument()
    // It is stored, so there is nothing to import.
    expect(screen.queryByText(/into PyRIT first/)).not.toBeInTheDocument()
  })

  it('offers a removed compatible default again before it is stored', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness compatibleOnly onChange={onChange} datasets={[REMOTE]}
      options={{ ...OPTIONS, mode: 'subset', allowed_names: ['remote'] }}
      defaults={{ ...DEFAULTS, dataset_names: ['remote'] }} />)
    expect(screen.getByText('Not stored in memory')).toBeInTheDocument()
    expect(screen.queryByText('Not in the compatible list')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Remove remote' }))
    expect(screen.queryByText('No compatible datasets available.')).not.toBeInTheDocument()
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    await user.click(screen.getByRole('option', { name: 'remote (Unknown)', exact: true }))

    expect(screen.getByRole('button', { name: 'Remove remote' })).toBeInTheDocument()
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['remote'] })
  })

  it('preserves generic default fallback, final-source guard, Reset and metadata refresh', async () => {
    const user = userEvent.setup()
    const reload = jest.fn()
    render(<Harness datasets={[REMOTE]} onReload={reload} />)
    expect(screen.queryByRole('button', { name: 'Remove stored' })).not.toBeInTheDocument()
    // Reset appears once the sources are edited.
    expect(screen.queryByRole('button', { name: 'Reset datasets', exact: true })).not.toBeInTheDocument()
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(reload).toHaveBeenCalledTimes(1)
    await user.click(screen.getByRole('option', { name: 'remote (Unknown)', exact: true }))
    expect(screen.getByRole('button', { name: 'Reset datasets', exact: true })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'Remove stored' }))
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.getByRole('option', { name: 'stored (Unknown)', exact: true })).toBeInTheDocument()
  })

  it('shows a truthful compatible empty state and no choices until the first response', () => {
    const view = render(<Harness compatibleOnly defaults={{ ...DEFAULTS, dataset_names: [] }} datasets={[]} loading />)
    expect(screen.getByRole('progressbar', { name: 'Loading compatible datasets...' })).toBeInTheDocument()
    expect(screen.queryByText('No compatible datasets available.')).not.toBeInTheDocument()
    view.rerender(<Harness compatibleOnly defaults={{ ...DEFAULTS, dataset_names: [] }} datasets={[]} />)
    expect(screen.getByText('No compatible datasets available.')).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()
  })

  it('shows a compact table with resolved sizes and metadata, without a loading banner for loaded data', () => {
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    expect(screen.getByRole('columnheader', { name: 'Dataset', exact: true })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'Size' })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: 'Include Criteria' })).toBeInTheDocument()
    expect(screen.getAllByRole('separator')).toHaveLength(1)
    expect(screen.queryByText(/All selected uses the defaults/)).not.toBeInTheDocument()
    expect(screen.getByText('Maximum total seed groups:', { exact: true })).toBeInTheDocument()
    // The maximum is the run's, so each dataset shows only what it holds.
    expect(within(screen.getByRole('row', { name: /stored/ })).getByText('8 seed groups')).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: /^Edit / })).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Filter harm category hate' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Filter data type Text' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Load datasets' })).not.toBeInTheDocument()
    expect(screen.queryByRole('switch')).not.toBeInTheDocument()
    expect(screen.queryByText('All selected datasets are loaded.')).not.toBeInTheDocument()
    expect(screen.queryByText('Details and advanced settings')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Edit Maximum total seed groups' })).toHaveTextContent(/^4$/)
    expect(onChange).not.toHaveBeenCalled()
  })

  it('adds a provider immediately from a name-only dropdown without a Load button', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    await addDataset(user, 'remote')
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ dataset_names: ['stored', 'remote'] })
    expect(within(screen.getByRole('row', { name: /remote/ })).getByText('Not loaded')).toBeInTheDocument()
    expect(screen.getByText('Not stored in memory')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Load datasets/ })).not.toBeInTheDocument()
  })

  it('keeps required reference sources complete and does not expose source edits', () => {
    render(<Harness options={{ ...OPTIONS, mode: 'fixed' }} />)
    expect(screen.getByText('8 seed groups')).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Remove stored' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Edit Maximum total seed groups' })).toBeInTheDocument()
  })

  it('shows no size for a fixed reference source while it loads', () => {
    const defaults = { ...DEFAULTS, dataset_names: ['stored', 'remote'] }
    const view = render(<Harness options={{ ...OPTIONS, mode: 'fixed' }}
      defaults={defaults} loadingNames={['remote']} />)
    const row = screen.getByRole('row', { name: /remote \(Unknown\)/ })
    expect(within(row).getByText('Loading...')).toBeInTheDocument()
    expect(within(row).queryByText('Not loaded')).not.toBeInTheDocument()
    view.rerender(<Harness options={{ ...OPTIONS, mode: 'fixed' }} defaults={defaults} />)
    expect(within(screen.getByRole('row', { name: /remote \(Unknown\)/ })).getByText('Not loaded')).toBeInTheDocument()
  })

  it('supports a numeric, all, or default maximum', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    await editMaximum(user, '12')
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ max_total: 12 })
    await user.click(screen.getByRole('checkbox', { name: 'All available for Maximum total seed groups' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ max_total: 'all' })
    await user.click(screen.getByRole('button', { name: 'Reset to 4' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({})
  })

  it('keeps the limit box editable while all is available, so typing sets a limit and clearing means all', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} initialRequest={{ max_total: 'all' }} />)
    await user.click(screen.getByRole('button', { name: 'Edit Maximum total seed groups' }))
    const all = screen.getByRole('checkbox', { name: 'All available for Maximum total seed groups' })
    const input = screen.getByRole('textbox', { name: 'Maximum total seed groups' })
    expect(all).toBeChecked()
    expect(input).toBeEnabled()
    expect(input).toHaveValue('')
    expect(input).toHaveAttribute('placeholder', 'All available')

    await user.type(input, '7')
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ max_total: 7 })
    expect(all).not.toBeChecked()

    await user.clear(input)
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ max_total: 'all' })
    expect(all).toBeChecked()
    expect(input).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled()
  })

  it('unchecks Use all available as soon as the box holds text, even text that is not a limit yet', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} initialRequest={{ max_total: 'all' }} />)
    await user.click(screen.getByRole('button', { name: 'Edit Maximum total seed groups' }))
    const all = screen.getByRole('checkbox', { name: 'All available for Maximum total seed groups' })
    const input = screen.getByRole('textbox', { name: 'Maximum total seed groups' })

    await user.type(input, '0')
    expect(input).toHaveValue('0')
    expect(all).not.toBeChecked()
    expect(onChange).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()

    // Checking it again keeps all available and clears the box.
    await user.click(all)
    expect(all).toBeChecked()
    expect(input).toHaveValue('')
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ max_total: 'all' })
    expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled()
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
    await user.keyboard('{Escape}')
    expect(screen.getByRole('alert')).toHaveTextContent('Maximum total seed groups must be a positive integer.')
    expect(screen.getByRole('button', { name: 'Edit Maximum total seed groups' })).toHaveAttribute('data-dataset-limit')
  })

  it('keeps an invalid maximum blocking when datasets reset', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    await addDataset(user, 'remote')
    await editMaximum(user, '0')
    await user.keyboard('{Escape}')
    await user.click(screen.getByRole('button', { name: 'Reset datasets' }))
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()
    expect(screen.getByRole('alert')).toHaveTextContent('Maximum total seed groups must be a positive integer')
    await user.click(screen.getByRole('button', { name: 'Edit Maximum total seed groups' }))
    expect(screen.getByRole('textbox', { name: 'Maximum total seed groups' })).toHaveValue('0')
    await user.click(screen.getByRole('button', { name: 'Reset to 4' }))
    expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled()
  })

  it('removes a chosen dataset but keeps the last one', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    await addDataset(user, 'other')
    await user.click(screen.getByRole('button', { name: 'Remove other' }))
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored'] })
    expect(screen.queryByRole('button', { name: 'Remove stored' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Reset datasets' }))
    expect(onChange).toHaveBeenLastCalledWith({})
  })

  it('shows required datasets as fixed rows that the query leaves out', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness defaults={{ ...DEFAULTS, required_datasets: ['other'] }} onChange={onChange} />)
    const row = screen.getByRole('row', { name: /other \(Local files\)/ })
    expect(within(row).queryByRole('button')).not.toBeInTheDocument()
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.queryByRole('option', { name: 'other (Local files)' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('option', { name: 'remote (Unknown)', exact: true }))
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored', 'remote'] })
  })

  it('replaces a one-source subset without permitting invalid or additional sources', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness options={{ ...OPTIONS, mode: 'subset', allowed_names: ['stored', 'remote'], max_selected: 1 }} onChange={onChange} />)
    await user.click(screen.getByRole('combobox', { name: 'Choose dataset' }))
    expect(screen.queryByRole('option', { name: 'other', exact: true })).not.toBeInTheDocument()
    await user.click(screen.getByRole('option', { name: 'remote (Unknown)', exact: true }))
    expect(screen.getByRole('button', { name: 'Reset datasets', exact: true })).toBeEnabled()
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ dataset_names: ['remote'] })
  })

  it('shares category and type filters across rows and preserves inherited filters when deselected', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness defaults={{ ...DEFAULTS, harm_categories: ['hate'], data_types: ['text'] }} onChange={onChange} />)
    await addDataset(user, 'other')
    const hate = screen.getAllByRole('button', { name: 'Filter harm category hate' })
    expect(hate.every((button) => button.getAttribute('aria-pressed') === 'true')).toBe(true)
    await user.click(screen.getAllByRole('button', { name: 'Filter harm category violence' })[0])
    await user.click(hate[0])
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ dataset_names: ['stored', 'other'], harm_categories: ['violence'] })
    expect(hate.every((button) => button.getAttribute('aria-pressed') === 'false')).toBe(true)
    await user.click(hate[0])
    expect(onChange.mock.calls.at(-1)?.[0].harm_categories).toEqual([])
    expect(screen.queryByText('Filters:')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Remove type filter text' })).not.toBeInTheDocument()
  })

  it('preserves custom inherited filters without rendering a separate filter list', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness defaults={{ ...DEFAULTS, harm_categories: ['custom'] }} onChange={onChange} />)
    await user.click(screen.getByRole('button', { name: 'Filter harm category hate' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ harm_categories: ['custom', 'hate'] })
    expect(screen.queryByText('Filters:')).not.toBeInTheDocument()
  })

  it('starts with every label checked and restores the default request after reselecting all labels', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    expect(screen.getByRole('button', { name: 'Filter data type Text' })).toHaveAttribute('aria-pressed', 'true')
    await user.click(screen.getByRole('button', { name: 'Filter harm category hate' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({ harm_categories: ['violence'] })
    await user.click(screen.getByRole('button', { name: 'Filter harm category hate' }))
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({})
  })

  it('offers reset only for chosen datasets', async () => {
    const user = userEvent.setup()
    const view = render(<Harness />)
    expect(screen.queryByRole('button', { name: 'Reset datasets' })).not.toBeInTheDocument()
    await addDataset(user, 'remote')
    expect(screen.getByRole('button', { name: 'Reset datasets' })).toBeInTheDocument()
    view.unmount()

    render(<Harness initialRequest={{ dataset_names: ['stored'] }} />)
    expect(screen.getByRole('button', { name: 'Reset datasets' })).toBeInTheDocument()
  })

  it('does not offer reset for a saved query that leaves the datasets unset', () => {
    // Saved presets and runs send every query field, with null for the unset ones.
    render(<Harness initialRequest={{ dataset_names: null, harm_categories: null, data_types: null, max_total: 5 }} />)
    expect(screen.getByText('stored (Local files)')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reset datasets' })).not.toBeInTheDocument()
  })

  it('blocks an empty selection instead of sending an empty list that means include all', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness onChange={onChange} />)
    await user.click(screen.getByRole('button', { name: 'Filter data type Text' }))
    expect(screen.getByRole('button', { name: 'Filter data type Text' })).toHaveAttribute('aria-pressed', 'false')
    expect(screen.getByRole('button', { name: 'Launch' })).toBeDisabled()
    expect(screen.getByRole('alert')).toHaveTextContent('Select at least one data type.')
    expect(onChange).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Filter data type Text' }))
    expect(screen.getByRole('button', { name: 'Launch' })).toBeEnabled()
    expect(onChange.mock.calls.at(-1)?.[0]).toEqual({})
  })

  it('shows each dataset\'s stored count whatever the maximum and filters', () => {
    render(<Harness initialRequest={{ max_total: 1, harm_categories: ['hate'] }} />)
    expect(within(screen.getByRole('row', { name: /stored/ })).getByText('8 seed groups')).toBeInTheDocument()
  })

  it('keeps an inline-only scenario from choosing named datasets while its maximum stays editable', () => {
    // The backend reports inline seed groups as fixed datasets and keeps the other overrides.
    render(<Harness defaults={{ ...DEFAULTS, dataset_names: [] }} options={{ ...OPTIONS, mode: 'fixed' }} />)
    expect(screen.getByText('This scenario has no named datasets.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Load datasets' })).not.toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Add dataset' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Edit Maximum total seed groups' })).toBeEnabled()
  })

  it('lets a scenario without default datasets choose its first dataset', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness defaults={{ ...DEFAULTS, dataset_names: [] }} onChange={onChange} />)

    expect(screen.queryByText('This scenario has no named datasets.')).not.toBeInTheDocument()
    expect(screen.queryByRole('table', { name: 'Selected datasets' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reset datasets' })).not.toBeInTheDocument()
    await addDataset(user, 'stored')

    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored'] })
    const table = screen.getByRole('table', { name: 'Selected datasets' })
    expect(within(table).getByText('stored (Local files)')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Remove stored' })).not.toBeInTheDocument()
  })

  it('offers only permitted datasets when choosing the first one for a subset scenario', async () => {
    const user = userEvent.setup()
    render(<Harness defaults={{ ...DEFAULTS, dataset_names: [] }} options={{ ...OPTIONS, mode: 'subset', allowed_names: ['other'] }} />)

    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['other (Local files)'])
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
    expect(screen.queryByRole('button', { name: /Load datasets/ })).not.toBeInTheDocument()
  })

  it('drops a failed load once another load has stored that dataset', () => {
    render(<Harness datasets={[STORED, { ...REMOTE, loaded: true }]}
      initialRequest={{ dataset_names: ['stored', 'remote'] }}
      loadErrors={{ remote: 'Provider offline.' }} />)
    expect(screen.queryByText('Provider offline.')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Retry loading/ })).not.toBeInTheDocument()
  })

  it('names the missing datasets with no provider that must be imported first', () => {
    render(<Harness initialRequest={{ dataset_names: ['stored', 'manual', 'remote'] }} />)
    expect(screen.getByText('Import manual into PyRIT first.')).toBeInTheDocument()
  })

  it('keeps metadata refresh status outside responsive table columns and clears it after checking', () => {
    const view = render(<Harness loading />)
    expect(screen.getByRole('status')).toHaveTextContent('Checking dataset details...')
    expect(within(screen.getByRole('table', { name: 'Selected datasets' })).queryByRole('status')).not.toBeInTheDocument()
    view.rerender(<Harness />)
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it.each([true, false])('announces loading while reading metadata or importing data (metadata: %s)', (loading) => {
    render(<Harness initialRequest={{ dataset_names: ['remote'] }} loading={loading}
      loadingNames={loading ? [] : ['remote']} />)
    expect(screen.getByRole('status')).toHaveTextContent(loading ? 'Checking dataset details...' : 'Loading datasets...')
    expect(screen.queryByText('Not stored in memory')).not.toBeInTheDocument()
  })

  it('does not announce a load for a dataset that is no longer selected', () => {
    render(<Harness loadingNames={['remote']} />)
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('keeps the selection editable while datasets load and marks only the loading rows', async () => {
    const user = userEvent.setup()
    const onChange = jest.fn()
    render(<Harness loadingNames={['remote']} onChange={onChange}
      initialRequest={{ dataset_names: ['stored', 'remote'] }} />)
    // The row's load state sits under its name, which stays visible when the other columns scroll off a narrow screen.
    const [nameCell, , criteriaCell] = within(screen.getByRole('row', { name: /remote \(Unknown\)/ })).getAllByRole('cell')
    expect(within(nameCell).getByText('Loading...')).toBeInTheDocument()
    expect(criteriaCell).toBeEmptyDOMElement()
    expect(within(screen.getByRole('row', { name: /stored \(Local files\)/ })).queryByText('Loading...')).not.toBeInTheDocument()
    await addDataset(user, 'other')
    await user.click(screen.getByRole('button', { name: 'Remove remote' }))
    expect(onChange).toHaveBeenLastCalledWith({ dataset_names: ['stored', 'other'] })
  })

  it('shows recorded origins in both rows and selection without changing source names', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    expect(screen.getByText('stored (Local files)')).toBeInTheDocument()
    await user.click(screen.getByRole('combobox', { name: 'Add dataset' }))
    expect(screen.getByRole('option', { name: 'other (Local files)' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'remote (Unknown)' })).toBeInTheDocument()
  })
})

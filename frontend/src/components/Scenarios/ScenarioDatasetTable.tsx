import { type Ref, useEffect, useMemo, useState } from 'react'

import {
  Badge, Button, Combobox, Divider, MessageBar, MessageBarActions, MessageBarBody, Option, Spinner,
  Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow, Text, ToggleButton, Tooltip,
} from '@fluentui/react-components'
import { DismissRegular } from '@fluentui/react-icons'

import { MODALITY_LABELS } from '@/components/Config/targetFilters'
import HelpField from '@/components/HelpField'
import type {
  DatasetInfo, ScenarioDatasetOptions, ScenarioDatasetSettings, SeedGroupQuery,
} from '@/types'

import DatasetLimitControl from './DatasetLimitControl'
import {
  datasetChoices, datasetFacts, datasetNameWithOrigin, type DatasetSettingProblem,
  datasetsNeedingImport, datasetSize, parseCaseLimit, queriedDatasetNames,
} from './datasetPresentation'
import { useScenarioDatasetTableStyles } from './ScenarioDatasetTable.styles'
import { fluentRef } from '@/utils/fluentRef'

type DatasetFilterKey = 'harm_categories' | 'data_types'

interface ScenarioDatasetTableProps {
  request: SeedGroupQuery
  defaults: ScenarioDatasetSettings
  options: ScenarioDatasetOptions
  datasets: DatasetInfo[]
  disabled: boolean
  loading: boolean
  metadataError: string | null
  /** Selected dataset names whose automatic load is still running. */
  loadingNames?: readonly string[]
  /** The failure of each dataset name's latest load. */
  loadErrors?: Readonly<Record<string, string>>
  /** Load the named datasets again after a failure. Without it, no Retry is offered. */
  onRetryLoad?: (names: string[]) => void
  /** Stored datasets whose stored copy differs from the version this PyRIT build installs. */
  differingNames?: readonly string[]
  /** Whether checking the stored datasets against this PyRIT build failed. */
  differenceCheckFailed?: boolean
  /** Check the stored datasets against this PyRIT build again. Without it, no Retry is offered. */
  onRetryDifferenceCheck?: () => void
  /** The server lists only datasets the scenario may be able to run, so none load automatically or reset as a group. */
  compatibleOnly?: boolean
  /** Stored datasets the compatible list left out because their contents don't meet the scenario's requirements. */
  incompatibleDatasetNames?: readonly string[] | undefined
  /** Marks the picker required until the first dataset is chosen. */
  required?: boolean
  /**
   * Why the required picker has too few datasets, shown as its validation message. It isn't announced on its
   * own: Launch scan's list of problems announces it.
   */
  selectionError?: string | null
  pickerRef?: Ref<HTMLInputElement>
  onReload: () => void
  onChange: (request: SeedGroupQuery) => void
  /** Every dataset setting that can't be used, in the order the section shows them; empty when all are valid. */
  onValidationChange: (problems: DatasetSettingProblem[]) => void
}

export default function ScenarioDatasetTable({
  request, defaults, options, datasets, disabled, loading, metadataError,
  loadingNames = [], loadErrors = {}, onRetryLoad, differingNames = [], differenceCheckFailed = false,
  onRetryDifferenceCheck, compatibleOnly = false, incompatibleDatasetNames = [],
  required = false, selectionError = null, pickerRef,
  onReload, onChange, onValidationChange,
}: ScenarioDatasetTableProps) {
  const styles = useScenarioDatasetTableStyles()
  const [search, setSearch] = useState('')
  const [draft, setDraft] = useState<string | null>(null)
  const [emptySelections, setEmptySelections] = useState<DatasetFilterKey[]>([])
  // Required datasets show as rows but aren't part of the query.
  const rows = queriedDatasetNames(request, defaults)
  const selected = rows.filter((name) => !defaults.required_datasets.includes(name))
  const defaultNames = [...defaults.required_datasets, ...defaults.dataset_names]
  const canSelect = options.supports_overrides && options.mode !== 'fixed'
  const canFilter = options.supports_overrides && options.filters
  // A setting can replace the scenario's datasets after some were chosen or filtered, so that choice has to go.
  const choiceReplaced = options.mode === 'fixed' && defaults.dataset_names.length === 0
    && (request.dataset_names ?? request.harm_categories ?? request.data_types) != null
  const canAdd = options.max_selected == null || selected.length < options.max_selected
  const replaceSingleSource = options.max_selected === 1
  // Loading runs alongside editing: the selection stays editable, and Launch loads whatever is still missing.
  const busy = disabled || (compatibleOnly && loading)
  const addableDatasetNames = datasetChoices(datasets, compatibleOnly ? [] : defaults.dataset_names, options)
    .filter((name) => !rows.includes(name) && name.toLowerCase().includes(search.toLowerCase()))
  const noCompatibleDatasets = compatibleOnly && datasets.length === 0 && rows.length === 0
    && !loading && !metadataError
  // A required picker stays, so Launch can still point at it; the empty state becomes its hint.
  const showEmptyText = noCompatibleDatasets && !required
  const { allLoaded } = datasetFacts(datasets, rows)
  // Filters apply to the chosen datasets, not the required ones.
  const { loaded } = datasetFacts(datasets, selected)
  const availableMetadata: Record<DatasetFilterKey, string[]> = {
    harm_categories: [...new Set(loaded.flatMap((dataset) => dataset.harm_categories))],
    data_types: [...new Set(loaded.flatMap((dataset) => dataset.modalities))],
  }
  const selectedMetadata = (key: DatasetFilterKey): string[] => {
    if (emptySelections.includes(key)) return []
    const filter = request[key] ?? defaults[key]
    return filter.length ? filter : availableMetadata[key]
  }
  const metadataSelected = (key: DatasetFilterKey, value: string): boolean => selectedMetadata(key).includes(value)
  // A ruled-out dataset is stored, so it has nothing to import; its row says what's wrong.
  const importNames = datasetsNeedingImport(
    rows.filter((name) => !incompatibleDatasetNames.includes(name)), datasets, !loading && !metadataError)
  const requiresImport = importNames.length > 0
  const updateTotal = (value: number | 'default'): void => {
    const edits = { ...request }
    if (value === 'default') delete edits.max_seed_groups
    else edits.max_seed_groups = value
    onChange(edits)
  }
  const toggleFilter = (key: DatasetFilterKey, value: string): void => {
    const current = selectedMetadata(key)
    const next = current.includes(value) ? current.filter((item) => item !== value) : [...current, value]
    if (next.length === 0) {
      setEmptySelections((previous) => [...new Set([...previous, key])])
      return
    }
    setEmptySelections((previous) => previous.filter((item) => item !== key))
    const allSelected = availableMetadata[key].every((item) => next.includes(item))
      && next.every((item) => availableMetadata[key].includes(item))
    const edits: SeedGroupQuery = { ...request, [key]: allSelected ? [] : next }
    // With every value selected and no default filter, the query says nothing about this filter.
    onChange(allSelected && !defaults[key].length
      ? Object.fromEntries(Object.entries(edits).filter(([name]) => name !== key)) : edits)
  }
  const problems: DatasetSettingProblem[] = []
  if (options.supports_overrides && options.total_limit && draft !== null && parseCaseLimit(draft) === null) {
    problems.push({ message: 'Maximum total seed groups must be a positive integer.', datasetControl: 'limit' })
  }
  if (canFilter) for (const key of emptySelections) {
    if (availableMetadata[key].length) {
      problems.push({ message: `Select at least one ${key === 'harm_categories' ? 'harm category' : 'data type'}.` })
    }
  }
  if (options.mode === 'subset') {
    const invalid = selected.filter((name) => !options.allowed_names.includes(name))
    if (invalid.length > 0) {
      problems.push({ message: `Select a permitted source: ${invalid.join(', ')}` })
    }
  }
  const limitProblem = problems.find((problem) => problem.datasetControl === 'limit')
  // The list is rebuilt on every render; keying it by its contents reports one array until a problem changes.
  const problemsKey = JSON.stringify(problems)
  const reportedProblems = useMemo(() => JSON.parse(problemsKey) as DatasetSettingProblem[], [problemsKey])
  useEffect(() => { onValidationChange(reportedProblems) }, [reportedProblems, onValidationChange])

  const loadingSelected = rows.some((name) => loadingNames.includes(name))
  const differs = rows.some((name) => differingNames.includes(name))
  // One message per distinct failure, so each Retry re-arms only the datasets that failed together. A dataset
  // stored since its load failed, such as by a later load of the whole selection, no longer needs a Retry.
  const failedLoads = new Map<string, string[]>()
  for (const name of rows) {
    const error = loadErrors[name]
    if (error !== undefined && !datasets.find((item) => item.name === name)?.loaded) {
      failedLoads.set(error, [...(failedLoads.get(error) ?? []), name])
    }
  }
  const picker = <Combobox ref={fluentRef(pickerRef)} aria-label={replaceSingleSource ? 'Choose dataset' : 'Add dataset'}
    placeholder={replaceSingleSource ? 'Choose dataset' : 'Add dataset'} value={search} selectedOptions={[]}
    disabled={busy || (compatibleOnly && Boolean(metadataError))}
    onOpenChange={(_, data) => { if (data.open && !compatibleOnly) onReload() }}
    onChange={(event) => setSearch(event.target.value)}
    onOptionSelect={(_, data) => {
      const name = data.optionValue
      if (!name || !addableDatasetNames.includes(name)) return
      onChange({ ...request, dataset_names: replaceSingleSource ? [name] : [...selected, name] })
      setSearch('')
    }}>
    {addableDatasetNames.map((name) => {
      const label = datasetNameWithOrigin(name, datasets.find((dataset) => dataset.name === name))
      return <Option key={name} value={name} text={label} aria-label={label}>{label}</Option>
    })}
  </Combobox>

  return (
    <div className={styles.root}>
      {compatibleOnly && loading && <Spinner size="tiny" label="Loading compatible datasets..." />}
      {/* A dataset load is already shown on its row, so its announcement takes no space and the table stays put. */}
      {rows.length > 0 && (loadingSelected || (loading && !compatibleOnly)) && <Text role="status" size={200}
        className={loadingSelected ? styles.visuallyHidden : styles.loadingHint}>
        {loadingSelected ? 'Loading datasets...' : 'Checking dataset details...'}
      </Text>}
      {!compatibleOnly && !allLoaded && requiresImport && <div className={styles.toolbar}>
        <Text size={200}>{`Import ${importNames.join(', ')} into PyRIT first.`}</Text>
      </div>}
      {[...failedLoads].map(([error, names]) => <MessageBar key={`load:${error}`} intent="error">
        <MessageBarBody role="alert">{`Couldn't load ${names.join(', ')}: ${error}`}</MessageBarBody>
        {onRetryLoad && <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label={`Retry loading ${names.join(', ')}`} onClick={() => onRetryLoad(names)}>Retry</Button>
        </MessageBarActions>}
      </MessageBar>)}
      {metadataError && <MessageBar intent="error">
        <MessageBarBody role="alert">{`Couldn't load this scenario's datasets: ${metadataError}`}</MessageBarBody>
        <MessageBarActions>
          <Button size="small" className={styles.button} disabled={busy}
            aria-label="Retry loading this scenario's datasets" onClick={onReload}>Retry</Button>
        </MessageBarActions>
      </MessageBar>}
      {/* The marked rows say which ones differ. */}
      {differs && <MessageBar intent="warning">
        <MessageBarBody>
          {"Some stored copies differ from this PyRIT build. Reload on a dataset's page replaces its stored copy, "
            + 'including manual edits.'}
        </MessageBarBody>
      </MessageBar>}
      {differenceCheckFailed && <MessageBar intent="warning">
        <MessageBarBody>{"Couldn't check the stored datasets against this PyRIT build."}</MessageBarBody>
        {onRetryDifferenceCheck && <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label="Retry checking datasets" onClick={onRetryDifferenceCheck}>Retry</Button>
        </MessageBarActions>}
      </MessageBar>}
      {/* The maximum shows its own problem. */}
      {problems.filter((problem) => problem !== limitProblem).map(({ message }) => <MessageBar key={message} intent="error">
        <MessageBarBody role="alert">{message}</MessageBarBody>
      </MessageBar>)}
      {/* With nothing selected, a selectable scenario shows only its picker. */}
      {showEmptyText ? <Text>No compatible datasets available.</Text>
        : rows.length === 0 ? !canSelect && <Text>This run uses no named datasets.</Text>
        : <div className={styles.scroll}>
        <Table className={styles.table} aria-label="Selected datasets">
          <TableHeader><TableRow>
            <TableHeaderCell>Dataset</TableHeaderCell>
            <TableHeaderCell>Size</TableHeaderCell>
            <TableHeaderCell>Include Criteria</TableHeaderCell>
            <TableHeaderCell className={styles.actionsCell} aria-label="Remove dataset" />
          </TableRow></TableHeader>
          <TableBody>{rows.map((name) => {
            const metadata = datasets.find((item) => item.name === name)
            const isRequired = defaults.required_datasets.includes(name)
            // The compatible list can't name a default that only gets its name from the form, such as a generated dataset.
            const unlisted = compatibleOnly && !metadata && (!defaultNames.includes(name) || incompatibleDatasetNames.includes(name))
            const rowLoading = loadingNames.includes(name)
            // A row that is loading reports it under its name; its size is not known yet.
            const pending = rowLoading && !metadata?.loaded
            // A setting can name a dataset that only the scenario reads, which the list leaves out though it is stored.
            const storedForSetting = isRequired && !metadata && incompatibleDatasetNames.includes(name)
            const size = !metadata && loading ? 'Loading...' : storedForSetting ? 'Loaded' : datasetSize(metadata)
            return <TableRow key={name}>
              <TableCell><Text className={styles.datasetName} weight="semibold">
                {storedForSetting ? name : datasetNameWithOrigin(name, metadata)}
              </Text>
              {/* Row states sit under the name, the one column that stays visible on a narrow screen. */}
              {pending && <Text block size={200} className={styles.loadingHint}>Loading...</Text>}
              {differingNames.includes(name)
                && <Text block size={200} className={styles.loadingHint}>Differs from this PyRIT build</Text>}</TableCell>
              <TableCell><Text>{pending ? '' : size}</Text></TableCell>
              <TableCell>{metadata?.loaded ? <div className={styles.metadata}>
                {metadata.harm_categories.map((category) => canFilter && !isRequired
                  ? <ToggleButton key={`harm:${category}`} className={styles.chip} appearance="transparent" disabled={busy}
                    checked={metadataSelected('harm_categories', category)} aria-label={`Filter harm category ${category}`}
                    onClick={() => toggleFilter('harm_categories', category)}>
                    <Badge color="brand" appearance={metadataSelected('harm_categories', category) ? 'filled' : 'outline'}>{category}</Badge>
                  </ToggleButton>
                  : <Badge key={`harm:${category}`} color="brand" appearance="outline">{category}</Badge>)}
                {metadata.modalities.map((type) => canFilter && !isRequired
                  ? <ToggleButton key={`type:${type}`} className={styles.chip} appearance="transparent" disabled={busy}
                    checked={metadataSelected('data_types', type)} aria-label={`Filter data type ${MODALITY_LABELS[type] ?? type}`}
                    onClick={() => toggleFilter('data_types', type)}>
                    <Badge color="success" appearance={metadataSelected('data_types', type) ? 'filled' : 'outline'}>{MODALITY_LABELS[type] ?? type}</Badge>
                  </ToggleButton>
                  : <Badge key={`type:${type}`} color="success" appearance="outline">{MODALITY_LABELS[type] ?? type}</Badge>)}
                {metadata.has_unlabeled_harm_categories && <Tooltip content="Some seed groups have no harm category." relationship="description">
                  <Badge appearance="outline" color="subtle">Unlabeled</Badge>
                </Tooltip>}
                {metadata.harm_categories.length === 0 && metadata.modalities.length === 0 && <Text size={200}>No metadata labels.</Text>}
              </div> : !rowLoading && !storedForSetting && <Text size={200}>
                {loading ? 'Loading...' : metadataError ? 'Details unavailable'
                  : unlisted ? 'Not in the compatible list' : 'Not stored in memory'}
              </Text>}</TableCell>
              <TableCell className={styles.actionsCell}>
                {canSelect && !isRequired && (compatibleOnly || selected.length > 1) && <Button appearance="subtle"
                  className={styles.button} icon={<DismissRegular />} aria-label={`Remove ${name}`} disabled={busy}
                  onClick={() => onChange({ ...request, dataset_names: selected.filter((item) => item !== name) })} />}
              </TableCell>
            </TableRow>
          })}</TableBody>
        </Table>
      </div>}
      {!showEmptyText && (canSelect || choiceReplaced) && <div className={styles.controls}>
        {canSelect && (canAdd || replaceSingleSource) && (required ? <HelpField
          label={replaceSingleSource ? 'Choose dataset' : 'Add dataset'} required={selected.length === 0}
          hint={noCompatibleDatasets ? 'No compatible datasets available.' : undefined}
          validationMessage={selectionError ? { children: selectionError, role: undefined } : undefined}
          validationState={selectionError ? 'error' : 'none'}>
          {picker}
        </HelpField> : picker)}
        {/* Reset clears the chosen datasets, so it shows only when some were chosen. Saved presets and runs
            send unset fields as null. */}
        {(choiceReplaced || (!compatibleOnly && request.dataset_names != null)) && <Button className={styles.button} disabled={busy}
          onClick={() => {
            const edits = { ...request }
            delete edits.dataset_names
            if (choiceReplaced) {
              delete edits.harm_categories
              delete edits.data_types
              setEmptySelections([])
            }
            setSearch('')
            onChange(edits)
          }}>Reset datasets</Button>}
      </div>}
      {(rows.length > 0 || canSelect) && <Divider />}
      {canFilter && emptySelections.length > 0 && <Button className={styles.button} disabled={busy}
        onClick={() => setEmptySelections([])}>Restore metadata selection</Button>}
      {options.supports_overrides && options.total_limit && <DatasetLimitControl
        value={request.max_seed_groups} defaultValue={defaults.max_seed_groups} draft={draft ?? undefined}
        error={limitProblem?.message} disabled={busy} onDraftChange={setDraft} onChange={updateTotal} />}
    </div>
  )
}

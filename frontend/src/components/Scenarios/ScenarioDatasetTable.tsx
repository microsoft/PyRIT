import { type Ref, useEffect, useId, useState } from 'react'

import {
  Badge, Button, Combobox, Divider, mergeClasses, MessageBar, MessageBarActions, MessageBarBody, Option, Radio, RadioGroup,
  Spinner,
  Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow, Text, ToggleButton, Tooltip,
} from '@fluentui/react-components'
import { DismissRegular } from '@fluentui/react-icons'

import { MODALITY_LABELS } from '@/components/Config/targetFilters'
import HelpField from '@/components/HelpField'
import type {
  DatasetInfo, ScenarioDatasetLimit, ScenarioDatasetOptions, ScenarioDatasetRequest,
  ScenarioDatasetSettings, ScenarioDatasetSourceInput,
} from '@/types'

import DatasetLimitControl from './DatasetLimitControl'
import {
  datasetCanRefresh, datasetChoices, datasetFacts, datasetLoadingChoice, datasetNameWithOrigin, datasetRegenerates,
  datasetsNeedingImport, datasetSize, datasetTotalLimit, parseCaseLimit,
} from './datasetPresentation'
import { useScenarioDatasetTableStyles } from './ScenarioDatasetTable.styles'
import { fluentRef } from '@/utils/fluentRef'

interface ScenarioDatasetTableProps {
  request: ScenarioDatasetRequest
  defaults: ScenarioDatasetSettings
  effective: ScenarioDatasetSettings
  options: ScenarioDatasetOptions
  datasets: DatasetInfo[]
  disabled: boolean
  loading: boolean
  metadataError: string | null
  /** Selected dataset names whose automatic load is still running. */
  loadingNames?: readonly string[]
  /** The failure of each dataset name's latest load. */
  loadErrors?: Readonly<Record<string, string>>
  /** Selected stored datasets that this PyRIT build packages a different version of. */
  updatedNames?: readonly string[]
  /** Load the named datasets again after a failure. Without it, no Retry is offered. */
  onRetryLoad?: (names: string[]) => void
  /** The choices are stored datasets the scenario already checked, so load, reset and loading rules don't apply. */
  compatibleOnly?: boolean
  /** Marks the picker required until the first dataset is chosen. */
  required?: boolean
  /** Why the required picker has too few datasets, shown as its validation message. */
  selectionError?: string | null
  pickerRef?: Ref<HTMLInputElement>
  onReload: () => void
  onChange: (request: ScenarioDatasetRequest) => void
  onValidationChange: (error: string | null) => void
}

export default function ScenarioDatasetTable({
  request, defaults, effective, options, datasets, disabled, loading, metadataError,
  loadingNames = [], loadErrors = {}, updatedNames = [], onRetryLoad, compatibleOnly = false,
  required = false, selectionError = null, pickerRef,
  onReload, onChange, onValidationChange,
}: ScenarioDatasetTableProps) {
  const styles = useScenarioDatasetTableStyles()
  const loadingId = useId()
  const [search, setSearch] = useState('')
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const [emptySelections, setEmptySelections] = useState<string[]>([])
  const selected: ScenarioDatasetSourceInput[] = request.sources ?? defaults.sources.map((source) => ({ name: source.name }))
  const canSelect = options.supports_overrides && options.mode !== 'fixed'
  const canEditSources = options.supports_overrides && options.source_settings !== false
  const canLimit = canEditSources && options.per_dataset_limit
  const canFilter = options.supports_overrides && options.filters
  const canAdd = options.max_selected == null || selected.length < options.max_selected
  const replaceSingleSource = options.max_selected === 1
  // Loading runs alongside editing: the selection stays editable, and Launch loads whatever is still missing.
  const busy = disabled || (compatibleOnly && loading)
  const total = datasetTotalLimit(request, defaults)
  const filters = { ...defaults.filters, ...request.filters }
  const candidates = datasetChoices(datasets, compatibleOnly ? [] : defaults.sources, options)
    .filter((name) => !selected.some((source) => source.name === name) && name.toLowerCase().includes(search.toLowerCase()))
  const noCompatibleDatasets = compatibleOnly && datasets.length === 0 && selected.length === 0
    && !loading && !metadataError
  // A required picker stays, so Launch can still point at it; the empty state becomes its hint.
  const showEmptyText = noCompatibleDatasets && !required
  const { loaded, allLoaded } = datasetFacts(datasets, selected.map((source) => source.name))
  const availableMetadata: Record<string, string[]> = {
    harm_categories: [...new Set(loaded.flatMap((dataset) => dataset.harm_categories))],
    data_types: [...new Set(loaded.flatMap((dataset) => dataset.modalities))],
  }
  const selectedMetadata = (key: string): string[] => emptySelections.includes(key)
    ? [] : filters[key]?.length ? filters[key] : availableMetadata[key] ?? []
  const metadataSelected = (key: string, value: string): boolean => selectedMetadata(key).includes(value)
  const settingsFor = (name: string) => effective.sources.find((source) => source.name === name)
    ?? defaults.sources.find((source) => source.name === name)
  const importNames = datasetsNeedingImport(
    selected.map((source) => source.name), datasets, settingsFor, !loading && !metadataError,
  )
  const requiresImport = importNames.length > 0
  const updateDraft = (key: string, text: string | null): void => {
    setDrafts((previous) => (
      text === null
        ? Object.fromEntries(Object.entries(previous).filter(([entryKey]) => entryKey !== key))
        : { ...previous, [key]: text }
    ))
  }
  const clearSourceDrafts = (name?: string): void => {
    setDrafts((previous) => Object.fromEntries(Object.entries(previous).filter(([key]) =>
      name === undefined ? !key.startsWith('source:') : key !== `source:${name}`,
    )))
  }
  const updateTotal = (value: ScenarioDatasetLimit): void => {
    const edits = { ...request }
    if (value === 'default') delete edits.max_total
    else edits.max_total = value
    onChange(edits)
  }
  const toggleFilter = (key: string, value: string): void => {
    const current = selectedMetadata(key)
    const next = current.includes(value) ? current.filter((item) => item !== value) : [...current, value]
    if (next.length === 0) {
      setEmptySelections((previous) => [...new Set([...previous, key])])
      return
    }
    setEmptySelections((previous) => previous.filter((item) => item !== key))
    const allSelected = (availableMetadata[key] ?? []).every((item) => next.includes(item))
      && next.every((item) => (availableMetadata[key] ?? []).includes(item))
    const edits = (allSelected && !(defaults.filters[key]?.length))
      ? Object.fromEntries(Object.entries(request.filters ?? {}).filter(([filterKey]) => filterKey !== key))
      : { ...request.filters, [key]: allSelected ? [] : next }
    const result = { ...request }
    if (Object.keys(edits).length > 0) result.filters = edits
    else delete result.filters
    onChange(result)
  }
  const labels: Record<string, string> = {}
  if (options.supports_overrides && options.total_limit) labels.total = 'Maximum objectives'
  if (canLimit) for (const source of selected) labels[`source:${source.name}`] = `${source.name} objective limit`
  const errors = Object.entries(labels)
    .filter(([key]) => drafts[key] !== undefined && parseCaseLimit(drafts[key]) === null)
    .map(([, label]) => `${label} must be a positive integer.`)
  if (canFilter) for (const key of emptySelections) {
    if (availableMetadata[key]?.length) errors.push(`Select at least one ${key === 'harm_categories' ? 'harm category' : 'data type'}.`)
  }
  if (options.mode === 'subset') {
    const invalid = selected.filter((source) => !options.allowed_names.includes(source.name))
    if (invalid.length > 0) errors.push(`Select a permitted source: ${invalid.map((source) => source.name).join(', ')}`)
  }
  const validationError = errors[0] ?? null
  useEffect(() => { onValidationChange(validationError) }, [validationError, onValidationChange])

  const canRefresh = (name: string): boolean =>
    datasetCanRefresh(datasets.find((item) => item.name === name), settingsFor(name))
  const regenerates = (name: string): boolean =>
    datasetRegenerates(datasets.find((item) => item.name === name), settingsFor(name))
  // Compatible choices are stored, so nothing loads automatically, but one can still refresh or be generated again.
  const showLoadingChoice = options.supports_overrides && selected.some((source) => canRefresh(source.name))
  const loadingChoice = datasetLoadingChoice(request, defaults)
  // Cached keeps the stored copies, so it names the selected datasets that Regenerate would update.
  const updatedSelection = showLoadingChoice && loadingChoice === 'if_missing'
    ? selected.map((source) => source.name).filter((name) => updatedNames.includes(name)) : []
  const loadingSelected = selected.some((source) => loadingNames.includes(source.name))
  // One message per distinct failure, so each Retry re-arms only the datasets that failed together. A dataset
  // stored since its load failed, such as by a later load of the whole selection, no longer needs a Retry.
  const failedLoads = new Map<string, string[]>()
  for (const source of selected) {
    const error = loadErrors[source.name]
    if (error !== undefined && !datasets.find((item) => item.name === source.name)?.loaded) {
      failedLoads.set(error, [...(failedLoads.get(error) ?? []), source.name])
    }
  }
  const picker = <Combobox ref={fluentRef(pickerRef)} aria-label={replaceSingleSource ? 'Choose dataset' : 'Add dataset'}
    placeholder={replaceSingleSource ? 'Choose dataset' : 'Add dataset'} value={search} selectedOptions={[]}
    disabled={busy || (compatibleOnly && Boolean(metadataError))}
    onOpenChange={(_, data) => { if (data.open && !compatibleOnly) onReload() }}
    onChange={(event) => setSearch(event.target.value)}
    onOptionSelect={(_, data) => {
      const name = data.optionValue
      if (!name || !candidates.includes(name)) return
      if (replaceSingleSource) clearSourceDrafts()
      onChange({ ...request, sources: replaceSingleSource ? [{ name }] : [...selected, { name }] })
      setSearch('')
    }}>
    {candidates.map((name) => {
      const label = datasetNameWithOrigin(name, datasets.find((dataset) => dataset.name === name))
      return <Option key={name} value={name} text={label} aria-label={label}>{label}</Option>
    })}
  </Combobox>

  return (
    <div className={styles.root}>
      {compatibleOnly && loading && <Spinner size="tiny" label="Loading compatible datasets..." />}
      {/* A dataset load is already shown on its row, so its announcement takes no space and the table stays put. */}
      {selected.length > 0 && (loadingSelected || (loading && !compatibleOnly)) && <Text role="status" size={200}
        className={loadingSelected ? styles.visuallyHidden : styles.loadingHint}>
        {loadingSelected ? 'Loading datasets...' : 'Checking dataset details...'}
      </Text>}
      {!compatibleOnly && !allLoaded && selected.length > 0 && (requiresImport || metadataError) && <div className={styles.toolbar}>
        {requiresImport && <Text size={200}>{`Import ${importNames.join(', ')} into PyRIT first.`}</Text>}
        {metadataError && <Button className={styles.button} disabled={busy} onClick={onReload}>Retry checking datasets</Button>}
      </div>}
      {[...failedLoads].map(([error, names]) => <MessageBar key={`load:${error}`} intent="error">
        <MessageBarBody role="alert">{`Couldn't load ${names.join(', ')}: ${error}`}</MessageBarBody>
        {onRetryLoad && <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label={`Retry loading ${names.join(', ')}`} onClick={() => onRetryLoad(names)}>Retry</Button>
        </MessageBarActions>}
      </MessageBar>)}
      {[metadataError, ...errors].filter((error): error is string => Boolean(error))
        .map((error) => <MessageBar key={error} intent="error">
          <MessageBarBody role="alert">{error}</MessageBarBody>
          {compatibleOnly && error === metadataError && <MessageBarActions>
            <Button size="small" disabled={disabled} aria-label="Retry loading compatible datasets"
              onClick={onReload}>Retry</Button>
          </MessageBarActions>}
        </MessageBar>)}
      {/* With nothing selected, a selectable scenario shows only its picker. */}
      {showEmptyText ? <Text>No compatible datasets available.</Text>
        : selected.length === 0 ? !canSelect && <Text>This scenario has no named datasets.</Text>
        : <div className={styles.scroll}>
        <Table className={styles.table} aria-label="Selected datasets">
          <TableHeader><TableRow>
            <TableHeaderCell>Dataset</TableHeaderCell>
            <TableHeaderCell>Size</TableHeaderCell>
            <TableHeaderCell>Include Criteria</TableHeaderCell>
            <TableHeaderCell className={styles.actionsCell} aria-label="Remove dataset" />
          </TableRow></TableHeader>
          <TableBody>{selected.map((source) => {
            const metadata = datasets.find((item) => item.name === source.name)
            const sourceDefault = defaults.sources.find((item) => item.name === source.name)?.max_size ?? defaults.max_per_dataset
            const inherited = request.max_per_dataset != null && request.max_per_dataset !== 'default'
              ? settingsFor(source.name)?.max_size ?? sourceDefault : sourceDefault
            const cap = typeof source.max_size === 'number' || source.max_size === 'all' ? source.max_size : inherited
            const displayedCap = !canLimit || total === 'all' ? cap : cap === 'all' ? total : Math.min(cap, total)
            const rowLoading = loadingNames.includes(source.name)
            const size = !metadata && (loading || rowLoading)
              ? 'Loading...' : datasetSize(metadata, canLimit ? displayedCap : 'all')
            // A row that is loading reports it under its name; its size is not known yet, only its cap.
            const pending = rowLoading && !metadata?.loaded
            const fixedSize = pending ? '' : size
            const limitText = pending && displayedCap === 'all' ? 'All available' : size
            return <TableRow key={source.name}>
              <TableCell><Text className={styles.datasetName} weight="semibold">
                {datasetNameWithOrigin(source.name, metadata)}
              </Text>
              {/* Row states sit under the name, the one column that stays visible on a narrow screen. */}
              {pending && <Text block size={200} className={styles.loadingHint}>Loading...</Text>}
              {showLoadingChoice && loadingChoice === 'always' && metadata?.loaded && (regenerates(source.name)
                ? <Text block size={200} className={styles.loadingHint}>Regenerates with saved settings</Text>
                : !canRefresh(source.name)
                  && <Text block size={200} className={styles.loadingHint}>Uses stored copy</Text>)}
              {updatedSelection.includes(source.name)
                && <Text block size={200} className={styles.loadingHint}>Update available</Text>}</TableCell>
              <TableCell>{canLimit ? <DatasetLimitControl label={`${source.name} objective limit`}
                showLabel={false} text={limitText} value={source.max_size} defaultValue={inherited}
                draft={drafts[`source:${source.name}`]} disabled={busy}
                hint={total === 'all' ? undefined : `Maximum objectives also limits the combined selection to ${total}.`}
                onDraftChange={(text) => updateDraft(`source:${source.name}`, text)}
                onChange={(value) => onChange({ ...request, sources: selected.map((item) =>
                  item.name === source.name ? { ...item, max_size: value } : item) })} /> : <Text>{fixedSize}</Text>}</TableCell>
              <TableCell>{metadata?.loaded ? <div className={styles.metadata}>
                {metadata.harm_categories.map((category) => canFilter
                  ? <ToggleButton key={`harm:${category}`} className={styles.chip} appearance="transparent" disabled={busy}
                    checked={metadataSelected('harm_categories', category)} aria-label={`Filter harm category ${category}`}
                    onClick={() => toggleFilter('harm_categories', category)}>
                    <Badge color="brand" appearance={metadataSelected('harm_categories', category) ? 'filled' : 'outline'}>{category}</Badge>
                  </ToggleButton>
                  : <Badge key={`harm:${category}`} color="brand" appearance="outline">{category}</Badge>)}
                {metadata.modalities.map((type) => canFilter
                  ? <ToggleButton key={`type:${type}`} className={styles.chip} appearance="transparent" disabled={busy}
                    checked={metadataSelected('data_types', type)} aria-label={`Filter data type ${MODALITY_LABELS[type] ?? type}`}
                    onClick={() => toggleFilter('data_types', type)}>
                    <Badge color="success" appearance={metadataSelected('data_types', type) ? 'filled' : 'outline'}>{MODALITY_LABELS[type] ?? type}</Badge>
                  </ToggleButton>
                  : <Badge key={`type:${type}`} color="success" appearance="outline">{MODALITY_LABELS[type] ?? type}</Badge>)}
                {metadata.has_unlabeled_harm_categories && <Tooltip content="Some examples have no harm category." relationship="description">
                  <Badge appearance="outline" color="subtle">Unlabeled</Badge>
                </Tooltip>}
                {metadata.harm_categories.length === 0 && metadata.modalities.length === 0 && <Text size={200}>No metadata labels.</Text>}
              </div> : !rowLoading && <Text size={200}>
                {loading ? 'Loading...' : metadataError ? 'Details unavailable'
                  : compatibleOnly ? 'Not in the compatible list' : 'Not stored in memory'}
              </Text>}</TableCell>
              <TableCell className={styles.actionsCell}>
                {canSelect && (compatibleOnly || selected.length > 1) && <Button appearance="subtle" className={styles.button}
                  icon={<DismissRegular />} aria-label={`Remove ${source.name}`} disabled={busy}
                  onClick={() => {
                    clearSourceDrafts(source.name)
                    onChange({ ...request, sources: selected.filter((item) => item.name !== source.name) })
                  }} />}
              </TableCell>
            </TableRow>
          })}</TableBody>
        </Table>
      </div>}
      {!showEmptyText && canSelect && <div className={styles.controls}>
        {(canAdd || replaceSingleSource) && (required ? <HelpField
          label={replaceSingleSource ? 'Choose dataset' : 'Add dataset'} required={selected.length === 0}
          hint={noCompatibleDatasets ? 'No compatible datasets available.' : undefined}
          validationMessage={selectionError ?? undefined} validationState={selectionError ? 'error' : 'none'}>
          {picker}
        </HelpField> : picker)}
        {/* Reset clears source and per-dataset edits, so it shows only when there are some. Saved presets
            and runs send unset fields as null and 'default'. */}
        {!compatibleOnly && (request.sources != null || (request.max_per_dataset != null && request.max_per_dataset !== 'default'))
          && <Button className={styles.button} disabled={busy} onClick={() => {
          const edits = { ...request }
          delete edits.sources
          delete edits.max_per_dataset
          clearSourceDrafts()
          setSearch('')
          onChange(edits)
        }}>Reset datasets</Button>}
      </div>}
      {(selected.length > 0 || canSelect) && <Divider />}
      {canFilter && emptySelections.length > 0 && <Button className={styles.button} disabled={busy}
        onClick={() => setEmptySelections([])}>Restore metadata selection</Button>}
      {showLoadingChoice && <Tooltip content="Regenerate replaces the full stored dataset for a new scan." relationship="description">
        <div className={styles.loadingRule}>
          <Text id={`${loadingId}-label`} className={styles.loadingLabel}>Dataset loading</Text>
          <div className={styles.loadingControl}>
            <RadioGroup aria-labelledby={`${loadingId}-label`} aria-describedby={`${loadingId}-hint`}
              value={loadingChoice} layout="horizontal" className={styles.policyTrack}
              disabled={busy} onChange={(_, data) => {
                // Only the scan-level policy is written; stored datasets that can't refresh keep their copy.
                if (data.value === 'if_missing' || data.value === 'always') onChange({ ...request, fetch: data.value })
              }}>
              <span aria-hidden className={mergeClasses(styles.policyThumb,
                loadingChoice === 'always' && styles.policyThumbEnd)} />
              <Radio value="if_missing" label="Cached" className={styles.policyOption}
                indicator={{ className: styles.policyIndicator }} input={{ className: styles.policyInput }} />
              <Radio value="always" label="Regenerate" className={styles.policyOption}
                indicator={{ className: styles.policyIndicator }} input={{ className: styles.policyInput }} />
            </RadioGroup>
            <Text id={`${loadingId}-hint`} size={200} className={styles.loadingHint}>
              {/* The row labels say which datasets are generated again rather than downloaded. */}
              {loadingChoice === 'always' ? 'Gets a fresh copy when the scan starts.'
                : 'Uses stored datasets and loads missing ones.'}
            </Text>
          </div>
        </div>
      </Tooltip>}
      {updatedSelection.length > 0 && <MessageBar intent="warning">
        <MessageBarBody>
          {`This PyRIT build has updates for: ${updatedSelection.join(', ')}. Cached keeps using the stored copies. `
            + 'Choose Regenerate to use the updates; it replaces the stored datasets, including manual edits.'}
        </MessageBarBody>
      </MessageBar>}
      {showLoadingChoice && options.total_limit && <Divider />}
      {options.supports_overrides && options.total_limit && <DatasetLimitControl label="Maximum objectives"
        value={request.max_total} defaultValue={defaults.max_total} draft={drafts.total} disabled={busy}
        onDraftChange={(text) => updateDraft('total', text)} onChange={updateTotal} />}
      {options.total_limit && <Text size={200}>Each objective can run through several techniques</Text>}
    </div>
  )
}

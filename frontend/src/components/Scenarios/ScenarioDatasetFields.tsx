import { type Ref, useEffect, useId, useMemo, useState } from 'react'

import {
  Button, Combobox, Divider, Link, MessageBar, MessageBarActions, MessageBarBody, Option, OptionGroup,
  type PositioningProps, Spinner, Tag, TagGroup, Text, mergeClasses,
} from '@fluentui/react-components'

import { MODALITY_LABELS } from '@/components/Config/targetFilters'
import { useMatchingSeedGroupCount } from '@/hooks/useMatchingSeedGroupCount'
import type {
  DatasetInfo, ScenarioDatasetOptions, ScenarioDatasetSettings, SeedGroupQuery,
} from '@/types'

import DatasetLimitControl from './DatasetLimitControl'
import {
  datasetChoices, datasetFacts, datasetHasProvider, type DatasetSettingProblem,
  datasetsNeedingImport, parseCaseLimit, queriedDatasetNames,
} from './datasetPresentation'
import { useScenarioDatasetFieldsStyles } from './ScenarioDatasetFields.styles'
import TrayRow from './TrayRow'
import { useTrayFieldStyles } from './TrayRow.styles'
import { fluentRef } from '@/utils/fluentRef'

type DatasetFilterKey = 'harm_categories' | 'data_types'

const DATASETS_PATH = '/datasets'

// The scenario picker's positioning: below the box, shrunk to the room there, and above only when there is
// none. Stable nested values prevent Fluent from rebuilding the popup position manager on rerenders.
const DATASET_PICKER_POSITIONING: PositioningProps = {
  align: 'start',
  autoSize: 'height',
  fallbackPositions: ['above-start'],
  matchTargetSize: 'width',
  offset: { crossAxis: 0, mainAxis: 2 },
  overflowBoundary: 'window',
  position: 'below',
}

interface ScenarioDatasetFieldsProps {
  /** The scenario whose stored seed groups the maximum is counted against. Without one, no count is shown. */
  scenarioName?: string
  request: SeedGroupQuery
  defaults: ScenarioDatasetSettings
  options: ScenarioDatasetOptions
  /** The datasets the scenario can use, by their stored facts. Only the ones in memory can be chosen. */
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
  /** Stored datasets the listing left out because their contents don't meet the scenario's requirements. */
  incompatibleDatasetNames?: readonly string[] | undefined
  /** Whether launching this scan loads the datasets it needs; a saved preset launches nothing. */
  loadsAtLaunch?: boolean
  /** Marks the picker required until the first dataset is chosen. */
  required?: boolean
  /**
   * Why the required picker has too few datasets, shown under it. It isn't announced on its own: Launch
   * scan's list of problems announces it.
   */
  selectionError?: string | null
  pickerRef?: Ref<HTMLInputElement>
  onReload: () => void
  onChange: (request: SeedGroupQuery) => void
  /** Every dataset setting that can't be used, in the order the section shows them; empty when all are valid. */
  onValidationChange: (problems: DatasetSettingProblem[]) => void
}

/** What a scan draws from: the datasets it reads, the filters it draws them through, and how many it keeps. */
export default function ScenarioDatasetFields({
  scenarioName, request, defaults, options, datasets, disabled, loading, metadataError,
  loadingNames = [], loadErrors = {}, onRetryLoad, differingNames = [], differenceCheckFailed = false,
  onRetryDifferenceCheck, incompatibleDatasetNames = [], loadsAtLaunch = false,
  required = false, selectionError = null, pickerRef,
  onReload, onChange, onValidationChange,
}: ScenarioDatasetFieldsProps) {
  const styles = useScenarioDatasetFieldsStyles()
  const fieldStyles = useTrayFieldStyles()
  const errorId = useId()
  const [search, setSearch] = useState('')
  const [filterSearch, setFilterSearch] = useState('')
  const [draft, setDraft] = useState<string | null>(null)
  // Required datasets are read in full, so they are chips without an X and no filter applies to them.
  const rows = queriedDatasetNames(request, defaults)
  const selected = rows.filter((name) => !defaults.required_datasets.includes(name))
  const canSelect = options.supports_overrides && options.mode !== 'fixed'
  const canFilter = options.supports_overrides && options.filters
  // A setting can replace the scenario's datasets after some were chosen or filtered, so that choice has to go.
  const choiceReplaced = options.mode === 'fixed' && defaults.dataset_names.length === 0
    && (request.dataset_names ?? request.harm_categories ?? request.data_types) != null
  const canAdd = options.max_selected == null || selected.length < options.max_selected
  const replaceSingleSource = options.max_selected === 1
  // The listing is read when the form opens and again when the browser tab comes back, never on a click,
  // so the picker is only out of use before the first answer arrives.
  const busy = disabled || loading
  // Only the datasets in memory are offered, and the scenario's own, so a removed one can be put back before
  // it is loaded. More arrive from the Datasets page, which the message below links to.
  const inMemory = datasets.filter((dataset) => dataset.loaded)
  const offerableDatasetNames = datasetChoices(
    inMemory, defaults.dataset_names.filter((name) => !incompatibleDatasetNames.includes(name)), options)
  const addableDatasetNames = offerableDatasetNames
    .filter((name) => !rows.includes(name) && name.toLowerCase().includes(search.toLowerCase()))
  // Datasets already chosen are not offered again, which is no reason to send anyone to the Datasets page.
  // Nothing to add is only worth saying while the scan has nothing to draw from.
  const nothingToAdd = canSelect && offerableDatasetNames.length === 0 && rows.length === 0 && search === ''
    && !loading && !metadataError
  const { allLoaded } = datasetFacts(datasets, rows)
  // Filters apply to the chosen datasets, not the required ones.
  const { loaded } = datasetFacts(datasets, selected)
  const availableMetadata: Record<DatasetFilterKey, string[]> = {
    harm_categories: [...new Set(loaded.flatMap((dataset) => dataset.harm_categories))],
    data_types: [...new Set(loaded.flatMap((dataset) => dataset.modalities))],
  }
  const filterLabel = (key: DatasetFilterKey, value: string): string =>
    (key === 'data_types' ? MODALITY_LABELS[value] ?? value : value)
  // Nothing chosen means every seed group of the chosen datasets matches, as the query means it.
  const chosenFilter = (key: DatasetFilterKey): string[] => request[key] ?? defaults[key]
  const chosenFilters = (['harm_categories', 'data_types'] as const).flatMap(
    (key) => chosenFilter(key).map((value) => ({ key, value, label: filterLabel(key, value) })),
  )
  const unlabeled = loaded.filter((dataset) => dataset.has_unlabeled_harm_categories).map((dataset) => dataset.name)
  // A ruled-out dataset is stored, so it has nothing to import; its chip says what's wrong.
  const importNames = datasetsNeedingImport(
    rows.filter((name) => !incompatibleDatasetNames.includes(name)), datasets, !loading && !metadataError)
  const updateTotal = (value: number | 'default'): void => {
    const edits = { ...request }
    if (value === 'default') delete edits.max_seed_groups
    else edits.max_seed_groups = value
    onChange(edits)
  }
  const changeFilter = (key: DatasetFilterKey, chosen: string[]): void => {
    // The datasets' own order, so removing a filter and choosing it again leaves the same request.
    const values = [...availableMetadata[key].filter((value) => chosen.includes(value)),
      ...chosen.filter((value) => !availableMetadata[key].includes(value))]
    const edits: SeedGroupQuery = { ...request, [key]: values }
    // With no default filter to override, an empty filter is left out of the query.
    onChange(values.length === 0 && !defaults[key].length
      ? Object.fromEntries(Object.entries(edits).filter(([name]) => name !== key)) : edits)
  }
  const problems: DatasetSettingProblem[] = []
  if (options.supports_overrides && options.total_limit && draft !== null && parseCaseLimit(draft) === null) {
    problems.push({ message: 'Maximum total seed groups must be a positive integer.', datasetControl: 'limit' })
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
  const differing = rows.filter((name) => differingNames.includes(name))
  // One message per distinct failure, so each Retry re-arms only the datasets that failed together. A dataset
  // stored since its load failed, such as by a later load of the whole selection, no longer needs a Retry.
  const failedLoads = new Map<string, string[]>()
  for (const name of rows) {
    const error = loadErrors[name]
    if (error !== undefined && !datasets.find((item) => item.name === name)?.loaded) {
      failedLoads.set(error, [...(failedLoads.get(error) ?? []), name])
    }
  }
  // Only datasets in memory can be counted, so a selection that is still loading has no count yet. One search
  // applies the filters to every dataset it names, which a required dataset ignores, so that pair has no count.
  const countable = rows.length > 0 && rows.every((name) => datasets.find((item) => item.name === name)?.loaded)
    && (defaults.required_datasets.length === 0 || chosenFilters.length === 0)
  const matchingCount = useMatchingSeedGroupCount({
    ...(scenarioName !== undefined && countable ? { scenarioName } : {}),
    datasetNames: rows,
    harmCategories: chosenFilter('harm_categories'),
    dataTypes: chosenFilter('data_types'),
  })

  /** What a chip says after the dataset's name: how many seed groups it holds, or why that isn't known. */
  const datasetFact = (name: string): string => {
    const metadata = datasets.find((item) => item.name === name)
    if (metadata?.loaded) {
      return metadata.seed_group_count != null ? `${metadata.seed_group_count}` : 'Loaded'
    }
    if (loadingNames.includes(name)) return 'Loading...'
    if (!metadata && loading) return 'Loading...'
    if (metadataError) return 'Details unavailable'
    // A setting can name a dataset that only the scenario reads, which the listing leaves out though it is stored.
    if (incompatibleDatasetNames.includes(name)) {
      return defaults.required_datasets.includes(name) ? 'Loaded' : "Can't be used by this scenario"
    }
    // Launching reads the scan's datasets, so one with a provider is fetched then even if nothing fetches it now.
    // One dataset that has to be imported stops that load, so then nothing of the selection is fetched.
    const launchLoads = loadsAtLaunch && importNames.length === 0
    if (launchLoads && datasetHasProvider(metadata) && loadErrors[name] === undefined) return 'Loads at launch'
    return 'Not loaded'
  }

  const pickerRequired = required && selected.length === 0
  // The server rejects a selection that is too small, which is about the picker however many are chosen.
  const shownError = required ? selectionError : null
  const picker = <Combobox ref={fluentRef(pickerRef)} className={styles.picker}
    aria-label={replaceSingleSource ? 'Choose dataset' : 'Add dataset'}
    placeholder={replaceSingleSource ? 'Choose dataset' : 'Add dataset'} value={search} selectedOptions={[]}
    required={pickerRequired}
    {...(shownError ? { 'aria-invalid': true, 'aria-describedby': errorId } : {})}
    disabled={busy || (options.compatible_only === true && Boolean(metadataError))}
    listbox={{ className: styles.listbox }}
    positioning={DATASET_PICKER_POSITIONING}
    onChange={(event) => setSearch(event.target.value)}
    onOptionSelect={(_, data) => {
      const name = data.optionValue
      if (!name || !addableDatasetNames.includes(name)) return
      onChange({ ...request, dataset_names: replaceSingleSource ? [name] : [...selected, name] })
      setSearch('')
    }}>
    {addableDatasetNames.map((name) => <Option key={name} value={name} text={name}>{name}</Option>)}
  </Combobox>

  const filterOptions = (['harm_categories', 'data_types'] as const).map((key) => ({
    key,
    label: key === 'harm_categories' ? 'Harm categories' : 'Data types',
    values: availableMetadata[key].filter((value) => !chosenFilter(key).includes(value)),
  })).filter((group) => group.values.length > 0)
  const foundFilters = filterOptions.map((group) => ({
    ...group,
    values: group.values.filter((value) =>
      filterLabel(group.key, value).toLowerCase().includes(filterSearch.toLowerCase())),
  })).filter((group) => group.values.length > 0)

  return (
    <div className={styles.root}>
      {/* A dataset load is already shown on its chip, so its announcement takes no space and nothing moves. */}
      {loadingSelected && <Text role="status" size={200} className={styles.visuallyHidden}>
        Loading datasets...
      </Text>}
      {!allLoaded && importNames.length > 0 && (
        <Text size={200}>{`Import ${importNames.join(', ')} into PyRIT first.`}</Text>
      )}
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
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label="Retry loading this scenario's datasets" onClick={onReload}>Retry</Button>
        </MessageBarActions>
      </MessageBar>}
      {differing.length > 0 && <MessageBar intent="warning">
        <MessageBarBody>
          {`The stored copy of ${differing.join(', ')} differs from this PyRIT build. Reload on a dataset's page `
            + 'replaces its stored copy, including manual edits.'}
        </MessageBarBody>
      </MessageBar>}
      {differenceCheckFailed && <MessageBar intent="warning">
        <MessageBarBody>{"Couldn't check the stored datasets against this PyRIT build."}</MessageBarBody>
        {onRetryDifferenceCheck && <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label="Retry checking datasets" onClick={onRetryDifferenceCheck}>Retry</Button>
        </MessageBarActions>}
      </MessageBar>}
      {/* A setting chooses the datasets now, so the earlier choice can only be cleared. */}
      {choiceReplaced && <MessageBar intent="warning">
        <MessageBarBody>A setting chooses this scan&apos;s datasets, so the earlier selection no longer applies.</MessageBarBody>
        <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled} onClick={() => {
            const edits = { ...request }
            delete edits.dataset_names
            delete edits.harm_categories
            delete edits.data_types
            setSearch('')
            onChange(edits)
          }}>Clear datasets and filters</Button>
        </MessageBarActions>
      </MessageBar>}
      {/* The maximum shows its own problem. */}
      {problems.filter((problem) => problem !== limitProblem).map(({ message }) => <MessageBar key={message} intent="error">
        <MessageBarBody role="alert">{message}</MessageBarBody>
      </MessageBar>)}

      <TrayRow label="Datasets" required={pickerRequired}>
        {rows.length > 0 && <TagGroup aria-label="Selected datasets" className={styles.chips}
          onDismiss={(_, data) => onChange({
            ...request, dataset_names: selected.filter((item) => item !== data.value),
          })}>
          {rows.map((name) => {
            // A scenario with datasets of its own keeps at least one; one that brings none, and one that
            // takes only datasets from its own listing, can end up empty. A dataset the scenario no longer
            // permits always comes off, or a setting that rejects it leaves the scan no way out.
            const permitted = options.mode === 'any' || options.allowed_names.includes(name)
            const removable = canSelect && !defaults.required_datasets.includes(name)
              && (options.compatible_only === true || defaults.dataset_names.length === 0 || selected.length > 1
                || !permitted || incompatibleDatasetNames.includes(name))
            return <Tag key={name} value={name} disabled={disabled} appearance="brand" shape="circular"
              {...(removable ? { dismissible: true, 'aria-label': `Remove ${name}` } : {})}>
              {/* A chip says the dataset's name and how many seed groups it holds, as the picker names it. */}
              <span className={styles.chipName}>{name}</span>
              <span className={styles.chipFact}>{datasetFact(name)}</span>
            </Tag>
          })}
        </TagGroup>}
        {canSelect && (canAdd || replaceSingleSource) && (loading
          ? <div className={styles.pickerSpinner}><Spinner size="tiny" label="Loading datasets..." /></div>
          : picker)}
        {!canSelect && rows.length === 0 && <Text>This run uses no named datasets.</Text>}
        {nothingToAdd && <Text size={200} className={styles.hint}>
          {datasets.length === 0 ? 'No compatible datasets available. ' : "None of this scenario's datasets is loaded. "}
          <Link href={DATASETS_PATH} target="_blank">Datasets</Link>
        </Text>}
        {unlabeled.length > 0 && <Text size={200} className={styles.hint}>
          {`Some seed groups in ${unlabeled.join(', ')} have no harm category.`}
        </Text>}
        {/* Launch scan's list of problems announces this, so it is only shown here. */}
        {shownError && (
          <Text id={errorId} size={200} className={styles.error}>{shownError}</Text>
        )}
      </TrayRow>

      {canFilter && (chosenFilters.length > 0 || filterOptions.length > 0) && <TrayRow label="Filters">
        {chosenFilters.length > 0 && <TagGroup aria-label="Filters" className={styles.chips}
          onDismiss={(_, data) => {
            const [key, value] = splitFilter(data.value)
            changeFilter(key, chosenFilter(key).filter((item) => item !== value))
          }}>
          {chosenFilters.map(({ key, value, label }) => (
            <Tag key={`${key}:${value}`} value={`${key}:${value}`} dismissible disabled={disabled} shape="circular"
              aria-label={`Remove filter ${label}`}
              className={mergeClasses(styles.filterChip, key === 'harm_categories' ? styles.harmChip : styles.typeChip)}>
              {label}
            </Tag>
          ))}
        </TagGroup>}
        {filterOptions.length > 0 && <Combobox className={styles.picker} aria-label="Add filter" placeholder="Add filter"
          value={filterSearch} selectedOptions={[]} disabled={busy}
          onChange={(event) => setFilterSearch(event.target.value)}
          onOptionSelect={(_, data) => {
            const [key, value] = splitFilter(String(data.optionValue))
            if (!availableMetadata[key].includes(value)) return
            changeFilter(key, [...chosenFilter(key), value])
            setFilterSearch('')
          }}>
          {foundFilters.map((group) => (
            <OptionGroup key={group.key} label={group.label}>
              {group.values.map((value) => {
                const label = filterLabel(group.key, value)
                return <Option key={value} value={`${group.key}:${value}`} text={label}>{label}</Option>
              })}
            </OptionGroup>
          ))}
        </Combobox>}
        {chosenFilters.length === 0 && <Text size={200} className={styles.hint}>Every seed group matches</Text>}
      </TrayRow>}

      {options.supports_overrides && options.total_limit && <>
        <Divider />
        <div className={fieldStyles.fields}>
          <DatasetLimitControl
            value={request.max_seed_groups} defaultValue={defaults.max_seed_groups} draft={draft ?? undefined}
            error={limitProblem?.message} disabled={disabled} matchingCount={matchingCount}
            onDraftChange={setDraft} onChange={updateTotal}
          />
        </div>
      </>}
    </div>
  )
}

function splitFilter(value: string): [DatasetFilterKey, string] {
  const separator = value.indexOf(':')
  return [value.slice(0, separator) as DatasetFilterKey, value.slice(separator + 1)]
}

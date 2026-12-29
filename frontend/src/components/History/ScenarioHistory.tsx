import { useEffect, useRef, useState } from 'react'

import {
  Button,
  Combobox,
  Field,
  Input,
  MessageBar,
  MessageBarBody,
  Option,
  Text,
  Tooltip,
} from '@fluentui/react-components'
import {
  DismissRegular,
  FilterDismissRegular,
  ScriptRegular,
  SearchRegular,
} from '@fluentui/react-icons'

import { useRuntime } from '@/hooks/useRuntime'
import { labelsApi, operationsApi, scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { FilterOption, ScenarioRunState, ScorerInstance } from '@/types'
import { fetchAllPages } from '@/utils/fetchAllPages'
import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import { UUID_PATTERN } from '@/utils/routeParams'
import { formatState } from '@/utils/scenarioRunProgress'

import type { ViewName } from '../Sidebar/Navigation'
import { useScenarioHistoryStyles } from './ScenarioHistory.styles'
import ScenarioHistoryList from './ScenarioHistoryList'
import {
  DEFAULT_SCENARIO_HISTORY_FILTERS,
  hasValidReferenceId,
  SCENARIO_RUN_STATES,
  type ScenarioHistoryFilters,
} from './scenarioHistoryFilters'

const INVALID_ID_MESSAGE = 'Enter a complete ID (UUID).'

interface ScenarioHistoryProps {
  filters: ScenarioHistoryFilters
  onFiltersChange: (filters: ScenarioHistoryFilters) => void
  onOpenRun: (scenarioResultId: string) => void
  onNavigate: (view: ViewName) => void
  showTitle?: boolean
  scorers?: ScorerInstance[]
  scorersLoading?: boolean
  scorersError?: string | null
}

interface MultiFilterProps {
  label: string
  placeholder: string
  selected: string[]
  options: readonly string[]
  onSelect: (values: string[]) => void
  testId: string
  className: string
}

function MultiFilter({
  label,
  placeholder,
  selected,
  options,
  onSelect,
  testId,
  className,
}: MultiFilterProps) {
  return (
    <Combobox
      aria-label={label}
      className={className}
      placeholder={placeholder}
      multiselect
      selectedOptions={selected}
      value={selected.length === 0 ? '' : selected.length === 1 ? (selected[0] ?? '') : `${selected[0] ?? ''} (+${selected.length - 1})`}
      onOptionSelect={(_event, data) => onSelect(data.selectedOptions)}
      data-testid={testId}
    >
      {options.map((option) => <Option key={option} value={option}>{formatState(option)}</Option>)}
    </Combobox>
  )
}

export default function ScenarioHistory({
  filters,
  onFiltersChange,
  onOpenRun,
  onNavigate,
  showTitle = true,
  scorers,
  scorersLoading = false,
  scorersError = null,
}: ScenarioHistoryProps) {
  const styles = useScenarioHistoryStyles()
  const [idDraft, setIdDraft] = useState({
    source: filters.referenceId, value: filters.referenceId, error: '',
  })
  if (idDraft.source !== filters.referenceId) {
    setIdDraft({ source: filters.referenceId, value: filters.referenceId, error: '' })
  }
  const idError = idDraft.error || (!hasValidReferenceId(filters) ? INVALID_ID_MESSAGE : '')
  const submitId = (value: string): void => {
    const id = value.trim()
    if (id && !UUID_PATTERN.test(id)) {
      setIdDraft((current) => ({ ...current, error: INVALID_ID_MESSAGE }))
      return
    }
    setIdDraft({ source: filters.referenceId, value: id, error: '' })
    onFiltersChange({ ...filters, referenceId: id.toLowerCase() })
  }
  const runtime = useRuntime()
  const optionsPending = useRef(false)
  const [optionsError, setOptionsError] = useState<string | null>(null)
  const [scenarioOptions, setScenarioOptions] = useState<string[]>([])
  const [optionsRevision, setOptionsRevision] = useState(0)
  const [operatorOptions, setOperatorOptions] = useState<string[]>([])
  const [operationOptions, setOperationOptions] = useState<FilterOption[]>([])
  const [otherLabelOptions, setOtherLabelOptions] = useState<string[]>([])
  const [optionsGeneration, setOptionsGeneration] = useState(runtime.generation)
  // Reset before paint so the new runtime never offers the previous runtime's options.
  if (optionsGeneration !== runtime.generation) {
    setOptionsGeneration(runtime.generation)
    setScenarioOptions([])
    setOperatorOptions([])
    setOperationOptions([])
    setOtherLabelOptions([])
    setOptionsError(null)
  }

  useEffect(() => {
    if (!runtime.ready) return
    let cancelled = false
    optionsPending.current = true
    void Promise.allSettled([
      fetchAllPages((cursor) => scenariosApi.listCatalog(100, cursor)),
      labelsApi.getLabels('scenarios'),
      operationsApi.list(),
    ]).then(([catalogResult, labelsResult, operationsResult]) => {
      if (cancelled) return
      const failures: string[] = []
      if (catalogResult.status === 'fulfilled') {
        setScenarioOptions(catalogResult.value.map((scenario) => scenario.scenario_name).sort())
      } else {
        failures.push(toApiError(catalogResult.reason).detail)
      }
      if (labelsResult.status === 'fulfilled') {
        const operators = labelsResult.value.labels.operator ?? []
        const others = Object.entries(labelsResult.value.labels)
          .filter(([key]) => key !== 'operator' && key !== 'operation' && key !== 'source')
          .flatMap(([key, values]) => values.map((value) => `${key}:${value}`))
        setOperatorOptions([...operators].sort())
        setOtherLabelOptions(others.sort())
      } else {
        failures.push(toApiError(labelsResult.reason).detail)
      }
      if (operationsResult.status === 'fulfilled') {
        setOperationOptions(operationsResult.value.items.map(operation => ({ value: operation.id, label: operation.name })))
      } else {
        failures.push(toApiError(operationsResult.reason).detail)
      }
      setOptionsError(failures.length > 0 ? failures.join(' ') : null)
      optionsPending.current = false
    })
    return () => {
      cancelled = true
      optionsPending.current = false
    }
  }, [optionsRevision, runtime.ready, runtime.generation])

  const setFilter = <K extends keyof ScenarioHistoryFilters>(
    key: K,
    value: ScenarioHistoryFilters[K],
  ): void => {
    onFiltersChange({ ...filters, [key]: value })
  }
  const hasFilters = Boolean(filters.referenceId || idDraft.value)
    || filters.scenarioNames.length > 0
    || filters.statuses.length > 0
    || filters.operator.length > 0
    || filters.operationId.length > 0
    || filters.otherLabels.length > 0

  return (
    <div className={styles.root}>
      <header className={styles.header}>
        {showTitle && <div className={styles.headerRow}>
          <Text as="h1" size={500} weight="semibold">Scanner History</Text>
        </div>}
        <div className={styles.filters} role="group" aria-label="Scanner history filters">
          <Tooltip content="Reset all filters" relationship="label">
            <Button
              className={styles.touchTargetHeight}
              appearance="subtle"
              size="small"
              icon={<FilterDismissRegular />}
              aria-label="Reset all filters"
              disabledFocusable={!hasFilters}
              onClick={() => {
                setIdDraft({ source: '', value: '', error: '' })
                onFiltersChange({ ...DEFAULT_SCENARIO_HISTORY_FILTERS })
              }}
              data-testid="scenario-reset-filters-btn"
            />
          </Tooltip>
          <MultiFilter
            label="Registered scenario"
            placeholder="All scenarios"
            selected={filters.scenarioNames}
            options={scenarioOptions}
            onSelect={(values) => setFilter('scenarioNames', values)}
            testId="scenario-filter"
            className={styles.filterDropdown}
          />
          <MultiFilter
            label="Run status"
            placeholder="All statuses"
            selected={filters.statuses}
            options={SCENARIO_RUN_STATES}
            onSelect={(values) => setFilter('statuses', values as ScenarioRunState[])}
            testId="scenario-status-filter"
            className={styles.filterDropdown}
          />
          <MultiFilter
            label="Operator"
            placeholder="All operators"
            selected={filters.operator}
            options={operatorOptions}
            onSelect={(values) => setFilter('operator', values)}
            testId="scenario-operator-filter"
            className={styles.filterDropdown}
          />
          <SearchableMultiCombobox
            ariaLabel="Operation"
            placeholder="All operations"
            selectedOptions={filters.operationId}
            options={operationOptions}
            onSelect={(values) => setFilter('operationId', values)}
            testId="scenario-operation-filter"
            className={styles.filterDropdown}
          />
          <MultiFilter
            label="Other labels"
            placeholder="Other labels"
            selected={filters.otherLabels}
            options={otherLabelOptions}
            onSelect={(values) => setFilter('otherLabels', values)}
            testId="scenario-label-filter"
            className={styles.filterDropdown}
          />
          <form
            role="search"
            aria-label="Scan history"
            className={styles.lookupForm}
            onSubmit={(event: React.SubmitEvent<HTMLFormElement>) => {
              event.preventDefault()
              submitId(idDraft.value)
            }}
          >
            <Field validationState={idError ? 'error' : 'none'} validationMessage={idError || null}>
              <Tooltip content="Search by conversation, attack, finding, or scenario ID." relationship="description">
                <Input
                  className={styles.lookupInput}
                  aria-label="ID"
                  placeholder="ID"
                  contentBefore={<SearchRegular />}
                  contentAfter={idDraft.value ? (
                    <Button className={styles.touchTarget} appearance="transparent" size="small"
                      icon={<DismissRegular />} aria-label="Clear ID search"
                      onClick={() => { submitId('') }} />
                  ) : null}
                  value={idDraft.value}
                  onChange={(_, data) => {
                    setIdDraft((current) => ({ ...current, value: data.value, error: '' }))
                    if (!data.value.trim() || UUID_PATTERN.test(data.value.trim())) submitId(data.value)
                  }}
                />
              </Tooltip>
            </Field>
          </form>
        </div>
        {optionsError && (
          <MessageBar intent="warning">
            <MessageBarBody>{optionsError}</MessageBarBody>
          </MessageBar>
        )}
      </header>

      <ScenarioHistoryList
        filters={filters}
        onOpenRun={onOpenRun}
        scorers={scorers}
        scorersLoading={scorersLoading}
        scorersError={scorersError}
        onAutoRefresh={() => {
          if (!optionsPending.current) setOptionsRevision((revision: number) => revision + 1)
        }}
        emptyState={<>
          <Text size={400}>No scenario runs found</Text>
          <Text>{hasFilters ? 'Try adjusting your filters.' : 'Launch a scenario to see its progress and results here.'}</Text>
          {!hasFilters && (
            <Button appearance="primary" icon={<ScriptRegular />} onClick={() => onNavigate('scenarios')}>
              Browse scenarios
            </Button>
          )}
        </>}
      />
    </div>
  )
}

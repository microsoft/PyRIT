import { type MouseEvent, useCallback, useEffect, useRef, useState } from 'react'

import {
  Badge,
  Button,
  Combobox,
  Field,
  Input,
  MessageBar,
  MessageBarBody,
  mergeClasses,
  Option,
  Spinner,
  Table,
  TableBody,
  TableCell,
  TableHeader,
  TableHeaderCell,
  TableRow,
  Text,
  Tooltip,
} from '@fluentui/react-components'
import {
  ArrowLeftRegular,
  ArrowRightRegular,
  DismissRegular,
  FilterDismissRegular,
  PlayRegular,
  ScriptRegular,
  SearchRegular,
} from '@fluentui/react-icons'

import { useScenarioQueue } from '@/hooks/useScenarioQueue'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useRuntime } from '@/hooks/useRuntime'
import { useScenarioRunResume } from '@/hooks/useScenarioRunResume'
import { useOperationExecuted } from '@/hooks/useOperationExecuted'
import { labelsApi, operationsApi, scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type {
  AgentCall, FilterOption, ScenarioQueueSnapshot, ScenarioRunListItem, ScenarioRunState, ScenarioRunSummary,
  ScorerInstance,
} from '@/types'
import { SCAN_OPERATION } from '@/utils/agentScanProposal'
import { fetchAllPages } from '@/utils/fetchAllPages'
import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import { scenarioRunRoutePath, UUID_PATTERN } from '@/utils/routeParams'

import type { ViewName } from '../Sidebar/Navigation'
import { useScenarioHistoryStyles } from './ScenarioHistory.styles'
import {
  DEFAULT_SCENARIO_HISTORY_FILTERS,
  SCENARIO_RUN_STATES,
  type ScenarioHistoryFilters,
} from './scenarioHistoryFilters'

const PAGE_SIZE = 25
const INVALID_ID_MESSAGE = 'Enter a complete ID (UUID).'

/**
 * One history page request. The cursor and the displayed page index always
 * change together, and `listKey` records their runtime generation and filters.
 */
interface PageRequest {
  listKey: string
  cursor: string | undefined
  page: number
  requestId: number
  quiet: boolean
}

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
  const validReference = !filters.referenceId || UUID_PATTERN.test(filters.referenceId)
  const idError = idDraft.error || (!validReference ? INVALID_ID_MESSAGE : '')
  const submitId = (value: string): void => {
    const id = value.trim()
    if (id && !UUID_PATTERN.test(id)) {
      setIdDraft((current) => ({ ...current, error: INVALID_ID_MESSAGE }))
      return
    }
    setIdDraft({ source: filters.referenceId, value: id, error: '' })
    onFiltersChange({ ...filters, referenceId: id.toLowerCase() })
  }
  const queue = useScenarioQueue()
  const runtime = useRuntime()
  const lastQueueRevisionRef = useRef<number | null>(null)
  const [runs, setRuns] = useState<ScenarioRunListItem[]>([])
  const [error, setError] = useState<string | null>(null)
  const pending = useRef(false)
  const lastReadFailed = useRef(false)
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
  const [nextCursor, setNextCursor] = useState<string | undefined>()
  const [hasMore, setHasMore] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const filterKey = JSON.stringify([
    filters.scenarioNames,
    filters.statuses,
    filters.operator,
    filters.operationId,
    filters.otherLabels,
    filters.referenceId,
  ])
  const listKey = JSON.stringify([runtime.generation, filterKey])
  const [pageRequest, setPageRequest] = useState<PageRequest>(() => ({
    listKey,
    cursor: undefined,
    page: 0,
    requestId: 0,
    quiet: false,
  }))
  const [settledRequestId, setSettledRequestId] = useState<number | null>(null)
  // Every runtime or filter change (including A -> B -> A) starts a new visit on the
  // first page, so an earlier cursor is never reused.
  // Uses the "adjust state during render" pattern (see React docs:
  // https://react.dev/reference/react/useState#storing-information-from-previous-renders)
  // instead of a useEffect so we don't trigger react-hooks/set-state-in-effect.
  if (pageRequest.listKey !== listKey) {
    setPageRequest({ listKey, cursor: undefined, page: 0, requestId: pageRequest.requestId + 1, quiet: false })
    setError(null)
  } else if (!runtime.ready && pageRequest.requestId === settledRequestId) {
    // The page reloads when the same runtime is ready again. As a new quiet request, it keeps
    // the current rows if that read fails, and auto refresh waits until it settles.
    setPageRequest({ ...pageRequest, requestId: pageRequest.requestId + 1, quiet: true })
  }
  const queueRevision = queue.snapshot?.revision

  const requestPage = useCallback((cursor: string | undefined, page: number) => {
    setError(null)
    setPageRequest((previous) => ({ ...previous, cursor, page, requestId: previous.requestId + 1, quiet: false }))
  }, [])
  const reloadCurrentPage = useCallback(() => {
    setPageRequest((previous) => ({
      ...previous,
      requestId: previous.requestId + 1,
      quiet: previous.quiet || previous.requestId === settledRequestId,
    }))
  }, [settledRequestId])
  const resume = useScenarioRunResume({
    onResumed: (resumedRun: ScenarioRunSummary): void => {
      setRuns((current: ScenarioRunListItem[]) => current.map((run: ScenarioRunListItem) =>
        run.scenario_result_id === resumedRun.scenario_result_id
          ? { ...run, status: resumedRun.status, completed_at: resumedRun.completed_at }
          : run,
      ))
    },
    onRefresh: (): void => {
      reloadCurrentPage()
      queue.retry()
    },
  })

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

  useEffect(() => {
    if (!runs.some((run) => !isTerminal(run.status))) return
    const interval = window.setInterval(() => setNow(Date.now()), 1_000)
    return () => window.clearInterval(interval)
  }, [runs])

  useEffect(() => {
    if (!runtime.ready || !validReference) return
    let cancelled = false
    pending.current = true
    const { cursor, requestId, quiet } = pageRequest
    const label = [
      ...filters.operator.map((value) => `operator:${value}`),
      ...filters.otherLabels,
    ]
    scenariosApi.listRuns({
      limit: PAGE_SIZE,
      cursor,
      scenario_names: filters.scenarioNames.length > 0 ? filters.scenarioNames : undefined,
      run_statuses: filters.statuses.length > 0 ? filters.statuses : undefined,
      label: label.length > 0 ? label : undefined,
      operation_id: filters.operationId.length > 0 ? filters.operationId : undefined,
      reference_id: filters.referenceId || undefined,
    }).then((response) => {
      if (cancelled) return
      pending.current = false
      lastReadFailed.current = false
      setRuns(response.items)
      setNow(Date.now())
      setHasMore(response.pagination.has_more)
      setNextCursor(response.pagination.next_cursor ?? undefined)
      setSettledRequestId(requestId)
      setError(null)
    }).catch((requestError: unknown) => {
      if (cancelled) return
      pending.current = false
      lastReadFailed.current = true
      if (!quiet) {
        setRuns([])
        setHasMore(false)
        setNextCursor(undefined)
      }
      setSettledRequestId(requestId)
      setError(toApiError(requestError).detail)
    })
    return () => {
      cancelled = true
      pending.current = false
    }
  }, [
    pageRequest,
    filters.scenarioNames,
    filters.statuses,
    filters.operator,
    filters.operationId,
    filters.otherLabels,
    filters.referenceId,
    validReference,
    runtime.ready,
  ])

  // History reads can be slow, so a queue change never starts a second read: it waits for the
  // read in flight (this effect runs again once it settles). After a failed read, the
  // auto-refresh backoff decides when to read again.
  useEffect(() => {
    if (queueRevision === undefined) return
    if (lastQueueRevisionRef.current === null) {
      lastQueueRevisionRef.current = queueRevision
      return
    }
    if (lastQueueRevisionRef.current === queueRevision || pending.current) return
    lastQueueRevisionRef.current = queueRevision
    if (!lastReadFailed.current) reloadCurrentPage()
  }, [queueRevision, settledRequestId, reloadCurrentPage])

  // A scan the Agent pane started shows without waiting for the queue to report it.
  useOperationExecuted((call: AgentCall) => {
    if (call.operation === SCAN_OPERATION) reloadCurrentPage()
  })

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
  // A background reload must not reveal stale rows while a new page or filter
  // visit is still loading.
  const requestSettled = settledRequestId === pageRequest.requestId
  const displayLoading = validReference && !pageRequest.quiet && !requestSettled
  const page = pageRequest.page
  const displayedRuns = validReference ? runs : []
  // Pause scheduling while any read, including a quiet background one, is unsettled, so the
  // failure backoff only counts reads that actually ran.
  useAutoRefresh(() => {
    if (!pending.current) {
      if (!optionsPending.current) setOptionsRevision((revision: number) => revision + 1)
      reloadCurrentPage()
    }
  }, validReference && requestSettled, error !== null)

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
        {(resume.error || resume.executionError) && (
          <MessageBar intent="error">
            <MessageBarBody>{resume.error || resume.executionError}</MessageBarBody>
          </MessageBar>
        )}
      </header>

      {error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
      {scorersError && (
        <MessageBar intent="warning">
          <MessageBarBody>Could not load scorer registrations: {scorersError}</MessageBarBody>
        </MessageBar>
      )}
      <div className={styles.content}>
        {displayLoading ? (
          <div className={styles.emptyState}><Spinner label="Loading scanner history..." /></div>
        ) : error && displayedRuns.length === 0 ? null
        : displayedRuns.length === 0 ? (
          <div className={styles.emptyState} data-testid="scenario-history-empty">
            <Text size={400}>No scenario runs found</Text>
            <Text>{hasFilters ? 'Try adjusting your filters.' : 'Launch a scenario to see its progress and results here.'}</Text>
            {!hasFilters && (
              <Button appearance="primary" icon={<ScriptRegular />} onClick={() => onNavigate('scenarios')}>
                Browse scenarios
              </Button>
            )}
          </div>
        ) : (
          <ScenarioHistoryTable
            runs={displayedRuns}
            queueSnapshot={queue.snapshot}
            onOpenRun={onOpenRun}
            onResume={resume.requestResume}
            resumingRunId={resume.pendingRunId}
            now={now}
            scorers={scorers}
            scorersLoading={scorersLoading}
            scorersError={scorersError}
          />
        )}
      </div>

      {!displayLoading && displayedRuns.length > 0 && (
        <div className={styles.pagination}>
          <Button
            className={styles.touchTarget}
            icon={<ArrowLeftRegular />}
            disabled={page === 0}
            onClick={() => requestPage(undefined, 0)}
          >
            First
          </Button>
          <Text>Page {page + 1}</Text>
          <Button
            className={styles.touchTarget}
            icon={<ArrowRightRegular />}
            iconPosition="after"
            disabled={!hasMore || !nextCursor}
            onClick={() => {
              if (!nextCursor) return
              requestPage(nextCursor, page + 1)
            }}
          >
            Next
          </Button>
        </div>
      )}
    </div>
  )
}

interface ScenarioHistoryTableProps {
  runs: ScenarioRunListItem[]
  queueSnapshot: ScenarioQueueSnapshot | null
  onOpenRun: (scenarioResultId: string) => void
  onResume: (scenarioResultId: string) => void
  resumingRunId: string | null
  now: number
  scorers: ScorerInstance[] | undefined
  scorersLoading: boolean
  scorersError: string | null
}

function ScenarioHistoryTable({
  runs, queueSnapshot, onOpenRun, onResume, resumingRunId, now, scorers, scorersLoading, scorersError,
}: ScenarioHistoryTableProps) {
  const styles = useScenarioHistoryStyles()
  return (
    <Table className={styles.table} aria-label="Scanner history" data-testid="scenario-history-table">
      <TableHeader>
        <TableRow>
          <TableHeaderCell>Scenario</TableHeaderCell>
          <TableHeaderCell>State</TableHeaderCell>
          <TableHeaderCell>Operator</TableHeaderCell>
          <TableHeaderCell>Operation</TableHeaderCell>
          <TableHeaderCell>Target</TableHeaderCell>
          <TableHeaderCell>Scorer</TableHeaderCell>
          <TableHeaderCell>Timing</TableHeaderCell>
          <TableHeaderCell>Attack Success</TableHeaderCell>
          <TableHeaderCell>Errors / retries</TableHeaderCell>
          <TableHeaderCell>Labels</TableHeaderCell>
          <TableHeaderCell>Actions</TableHeaderCell>
        </TableRow>
      </TableHeader>
      <TableBody>
        {runs.map((run) => {
          const attackProgress = formatAttackProgress(run, queueSnapshot)
          return (
            <TableRow
              key={run.scenario_result_id}
              className={styles.clickableRow}
              data-testid={`scenario-history-row-${run.scenario_result_id}`}
              onClick={() => onOpenRun(run.scenario_result_id)}
            >
            <TableCell>
              <a
                href={scenarioRunRoutePath(run.scenario_result_id)}
                className={styles.rowLink}
                aria-label={`Open ${run.scenario_registry_name ?? run.scenario_name} scenario run`}
                onClick={(event) => {
                  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
                    event.stopPropagation()
                    return
                  }
                  event.preventDefault()
                  event.stopPropagation()
                  onOpenRun(run.scenario_result_id)
                }}
              >
                <span className={styles.identity}>
                  <Text weight="semibold">{run.scenario_registry_name ?? run.scenario_name}</Text>
                  <Text size={200} className={styles.secondary}>
                    {run.scenario_registry_name && run.scenario_registry_name !== run.scenario_name
                      ? `${run.scenario_name} · v${run.scenario_version}`
                      : `v${run.scenario_version}`}
                  </Text>
                </span>
              </a>
            </TableCell>
            <TableCell>
              <div className={styles.stackedCell}>
                <Badge appearance="outline">{formatHistoryState(run, queueSnapshot)}</Badge>
                {attackProgress && (
                  <Text size={200} className={styles.secondary}>{attackProgress}</Text>
                )}
              </div>
            </TableCell>
            <TableCell>{run.labels.operator ?? 'Unavailable'}</TableCell>
            <TableCell>{run.operation_name ?? 'Unavailable'}</TableCell>
            <TableCell>
              {run.target ? (
                <Tooltip content={run.target.endpoint ?? run.target.target_type} relationship="label">
                  <div className={styles.target}>
                    <Text>{run.target.model_name ?? run.target.target_type}</Text>
                    <Text size={200} className={mergeClasses(styles.secondary, styles.truncate)}>
                      {run.target.target_type}
                    </Text>
                  </div>
                </Tooltip>
              ) : 'Unavailable'}
            </TableCell>
            <TableCell data-testid={`scenario-history-scorer-${run.scenario_result_id}`}>
              <ScorerCell run={run} scorers={scorers} scorersLoading={scorersLoading} scorersError={scorersError} />
            </TableCell>
            <TableCell>
              <div className={mergeClasses(styles.stackedCell, styles.nowrap)}>
                <Text>{formatTimestamp(run.created_at)}</Text>
                <Text size={200} className={styles.secondary}>{formatRuntime(run, now)}</Text>
              </div>
            </TableCell>
            <TableCell className={styles.nowrap}>
              {formatSuccess(run)}
            </TableCell>
            <TableCell className={styles.nowrap}>{run.error_attacks} / {run.total_retries}</TableCell>
            <TableCell>
              <div className={styles.badges}>
                {Object.entries(run.labels)
                  .filter(([key]) => key !== 'operator' && key !== 'operation')
                  .map(([key, value]) => (
                    <Badge key={key} appearance="tint" size="small">{key}: {value}</Badge>
                  ))}
              </div>
            </TableCell>
            <TableCell>
              {/* A run that stopped before its datasets were ready has no plan to resume from. */}
              {run.status === 'FAILED' && !run.dataset_preparation_pending && (
                <Button
                  className={styles.touchTarget}
                  icon={<PlayRegular />}
                  disabled={resumingRunId !== null}
                  aria-label={`Resume ${run.scenario_registry_name ?? run.scenario_name} run ${run.scenario_result_id}`}
                  onClick={(event: MouseEvent<HTMLButtonElement>) => {
                    event.stopPropagation()
                    onResume(run.scenario_result_id)
                  }}
                  data-testid={`scenario-history-resume-${run.scenario_result_id}`}
                >
                  {resumingRunId === run.scenario_result_id ? 'Resuming...' : 'Resume'}
                </Button>
              )}
            </TableCell>
            </TableRow>
          )
        })}
      </TableBody>
    </Table>
  )
}

interface ScorerCellProps {
  run: ScenarioRunListItem
  scorers: ScorerInstance[] | undefined
  scorersLoading: boolean
  scorersError: string | null
}

/**
 * Name a run's scorer by the registration whose identity hash matches the
 * recorded one. Registrations sharing a class are told apart by hash, never by
 * class name, and a vanished registration falls back to the recorded identity.
 * Only a completed lookup can say a registration is gone; a loading or failed
 * one keeps the recorded identity without that claim.
 */
function ScorerCell({ run, scorers, scorersLoading, scorersError }: ScorerCellProps) {
  const styles = useScenarioHistoryStyles()
  if (run.scorer_error) {
    return (
      <Tooltip content={run.scorer_error} relationship="description">
        <Text>Invalid scorer record</Text>
      </Tooltip>
    )
  }
  const scorer = run.scorer
  if (!scorer) return <>Unavailable</>
  const names = [...new Set((scorers ?? [])
    .filter((candidate) => candidate.identifier.hash === scorer.identifier_hash)
    .map((candidate) => candidate.scorer_registry_name))]
  const registrationKnown = scorers !== undefined && !scorersLoading && !scorersError
  const shortHash = scorer.identifier_hash.slice(0, 12)
  const primary = names.length > 0 ? names.join(', ') : scorer.display_type
  const secondary = names.length > 0
    ? scorer.display_type
    : registrationKnown ? `Not registered · ${shortHash}` : shortHash
  return (
    <Tooltip content={`${scorer.display_type} · ${scorer.identifier_hash}`} relationship="description">
      <div className={styles.scorer}>
        <Text className={styles.truncate}>{primary}</Text>
        <Text size={200} className={mergeClasses(styles.secondary, styles.truncate)}>{secondary}</Text>
      </div>
    </Tooltip>
  )
}

function formatState(value: string): string {
  return value.toLowerCase().replace(/_/g, ' ').replace(/^\w/, (letter: string) => letter.toUpperCase())
}

function formatHistoryState(run: ScenarioRunListItem, queueSnapshot: ScenarioQueueSnapshot | null): string {
  if (isTerminal(run.status)) {
    return formatState(run.status)
  }
  if (isRunInProgress(run, queueSnapshot)) {
    return run.dataset_preparation_pending ? 'Preparing datasets' : 'In progress'
  }
  const position = queueSnapshot?.queued.find(
    (entry) => entry.scenario_result_id === run.scenario_result_id,
  )?.position
  if (typeof position === 'number' && Number.isInteger(position) && position > 0) {
    return `Queued ${formatOrdinal(position)}`
  }
  return formatState(run.status)
}

function formatOrdinal(value: number): string {
  const lastTwoDigits = value % 100
  if (lastTwoDigits >= 11 && lastTwoDigits <= 13) {
    return `${value}th`
  }
  const suffix = value % 10 === 1 ? 'st' : value % 10 === 2 ? 'nd' : value % 10 === 3 ? 'rd' : 'th'
  return `${value}${suffix}`
}

function formatTimestamp(value: string): string {
  return new Date(value).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function formatRuntime(run: ScenarioRunListItem, now: number): string {
  if (!run.started_at) {
    return run.status === 'CREATED' || run.status === 'QUEUED'
      ? 'Not started'
      : 'Execution time unavailable'
  }
  const start = Date.parse(run.started_at)
  const terminal = isTerminal(run.status)
  const end = terminal
    ? Date.parse(run.completed_at ?? run.updated_at)
    : now
  if (!Number.isFinite(start) || !Number.isFinite(end)) {
    return 'Execution time unavailable'
  }
  const seconds = Math.max(0, Math.floor((end - start) / 1000))
  const duration = seconds < 60
    ? `${seconds}s`
    : seconds < 3600
      ? `${Math.floor(seconds / 60)}m`
      : `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
  return duration
}

function isTerminal(status: ScenarioRunState): boolean {
  return status === 'COMPLETED' || status === 'FAILED' || status === 'CANCELLED'
}

function isRunInProgress(run: ScenarioRunListItem, queueSnapshot: ScenarioQueueSnapshot | null): boolean {
  return run.status === 'IN_PROGRESS'
    || queueSnapshot?.active?.scenario_result_id === run.scenario_result_id
}

function formatAttackProgress(
  run: ScenarioRunListItem,
  queueSnapshot: ScenarioQueueSnapshot | null,
): string | null {
  if (run.dataset_preparation_pending) {
    // The attack plan exists only after dataset preparation finishes.
    return isTerminal(run.status) ? 'Stopped before execution' : null
  }
  if (isTerminal(run.status)) {
    return run.planned_total_available
      && run.total_attacks !== null
      && run.completed_attacks !== run.total_attacks
      ? `${run.completed_attacks}/${run.total_attacks} attacks complete`
      : null
  }
  const inProgress = isRunInProgress(run, queueSnapshot)
  if (!run.planned_total_available || run.total_attacks === null) {
    return inProgress
      ? `${run.completed_attacks} complete / total unknown`
      : 'Attack total unknown'
  }
  if (inProgress) {
    return `${run.completed_attacks}/${run.total_attacks} attacks complete`
  }
  const attackLabel = run.total_attacks === 1 ? 'attack' : 'attacks'
  return `${run.total_attacks} ${attackLabel} planned`
}

function formatSuccess(run: ScenarioRunListItem): string {
  const successful = run.successful_attacks
  if (!run.planned_total_available) {
    return `${successful}/${run.completed_attacks} known results`
  }
  if (run.completed_attacks === 0) {
    return '0/0'
  }
  return `${successful}/${run.completed_attacks} (${run.objective_achieved_rate}%)`
}

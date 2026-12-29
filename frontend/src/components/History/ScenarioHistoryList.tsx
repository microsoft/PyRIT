import { useCallback, useEffect, useRef, type ReactNode } from 'react'

import { MessageBar, MessageBarBody, Spinner } from '@fluentui/react-components'

import { useHistoryPages } from '@/hooks/useHistoryPages'
import { useScenarioQueue } from '@/hooks/useScenarioQueue'
import { useScenarioRunResume } from '@/hooks/useScenarioRunResume'
import { scenariosApi } from '@/services/api'
import type { ScenarioRunListItem, ScenarioRunSummary, ScorerInstance } from '@/types'
import type { CursorPage } from '@/utils/fetchAllPages'

import HistoryPagination from './HistoryPagination'
import { useScenarioHistoryStyles } from './ScenarioHistory.styles'
import { hasValidReferenceId, type ScenarioHistoryFilters } from './scenarioHistoryFilters'
import ScenarioHistoryTable from './ScenarioHistoryTable'

interface ScenarioHistoryListProps {
  readonly filters: ScenarioHistoryFilters
  readonly onOpenRun: (scenarioResultId: string) => void
  readonly scorers?: ScorerInstance[] | undefined
  readonly scorersLoading?: boolean | undefined
  readonly scorersError?: string | null | undefined
  /** Shown when no run matches the filters. */
  readonly emptyState: ReactNode
  /** Turn off where every run belongs to the same operation. */
  readonly showOperation?: boolean
  /** Show every run at once instead of pages. */
  readonly showAll?: boolean
  /** Called when the list refreshes itself, so its owner can refresh what surrounds it. */
  readonly onAutoRefresh?: () => void
}

function readRuns(
  filters: ScenarioHistoryFilters, limit: number, cursor: string | undefined,
): Promise<CursorPage<ScenarioRunListItem>> {
  const label = [
    ...filters.operator.map((value: string) => `operator:${value}`),
    ...filters.otherLabels,
  ]
  return scenariosApi.listRuns({
    limit,
    cursor,
    scenario_names: filters.scenarioNames.length > 0 ? filters.scenarioNames : undefined,
    run_statuses: filters.statuses.length > 0 ? filters.statuses : undefined,
    label: label.length > 0 ? label : undefined,
    operation_id: filters.operationId.length > 0 ? filters.operationId : undefined,
    reference_id: filters.referenceId || undefined,
  })
}

/**
 * The scenario runs that match `filters`, one page at a time or all at once, kept up to date while visible.
 *
 * With `showAll`, pass stable props, so the table only draws its rows again when they change.
 */
export default function ScenarioHistoryList({
  filters, onOpenRun, scorers, scorersLoading = false, scorersError = null, emptyState, showOperation = true,
  showAll = false, onAutoRefresh,
}: ScenarioHistoryListProps) {
  const styles = useScenarioHistoryStyles()
  const queue = useScenarioQueue()
  const lastQueueRevisionRef = useRef<number | null>(null)
  const { rows: runs, setRows: setRuns, reload, settled, ...history } = useHistoryPages<ScenarioRunListItem>({
    filterKey: JSON.stringify([
      filters.scenarioNames, filters.statuses, filters.operator, filters.operationId, filters.otherLabels,
      filters.referenceId,
    ]),
    readPage: (limit: number, cursor: string | undefined) => readRuns(filters, limit, cursor),
    getKey: (run: ScenarioRunListItem) => run.scenario_result_id,
    showAll,
    enabled: hasValidReferenceId(filters),
    onAutoRefresh,
  })
  const readFailed = history.error !== null

  const { retry: retryQueue } = queue
  const resume = useScenarioRunResume({
    onResumed: useCallback((resumedRun: ScenarioRunSummary): void => {
      setRuns((current: ScenarioRunListItem[]) => current.map((run: ScenarioRunListItem) =>
        run.scenario_result_id === resumedRun.scenario_result_id
          ? { ...run, status: resumedRun.status, completed_at: resumedRun.completed_at }
          : run,
      ))
    }, [setRuns]),
    onRefresh: useCallback((): void => {
      reload()
      retryQueue()
    }, [reload, retryQueue]),
  })

  // History reads can be slow, so a queue change never starts a second read: it waits for the
  // read in flight (this effect runs again once it settles). After a failed read, the
  // auto-refresh backoff decides when to read again.
  const queueRevision = queue.snapshot?.revision
  useEffect(() => {
    if (queueRevision === undefined) return
    if (lastQueueRevisionRef.current === null) {
      lastQueueRevisionRef.current = queueRevision
      return
    }
    if (lastQueueRevisionRef.current === queueRevision || !settled) return
    lastQueueRevisionRef.current = queueRevision
    if (!readFailed) reload()
  }, [queueRevision, settled, readFailed, reload])

  return (
    <>
      {(resume.error || resume.executionError) && (
        <MessageBar intent="error">
          <MessageBarBody>{resume.error || resume.executionError}</MessageBarBody>
        </MessageBar>
      )}
      {history.error && (
        <MessageBar intent="error"><MessageBarBody>
          {history.incomplete && `Could not load every run. Showing the newest ${runs.length}: `}{history.error}
        </MessageBarBody></MessageBar>
      )}
      {scorersError && (
        <MessageBar intent="warning">
          <MessageBarBody>Could not load scorer registrations: {scorersError}</MessageBarBody>
        </MessageBar>
      )}
      <div className={styles.content}>
        {history.loading ? (
          <div className={styles.emptyState}><Spinner label="Loading scanner history..." /></div>
        ) : history.error && runs.length === 0 ? null
        : runs.length === 0 ? (
          <div className={styles.emptyState} data-testid="scenario-history-empty">{emptyState}</div>
        ) : (
          <ScenarioHistoryTable
            runs={runs}
            queueSnapshot={queue.snapshot}
            onOpenRun={onOpenRun}
            onResume={resume.requestResume}
            resumingRunId={resume.pendingRunId}
            scorers={scorers}
            scorersLoading={scorersLoading}
            scorersError={scorersError}
            showOperation={showOperation}
          />
        )}
      </div>

      {history.incomplete && !history.error && (
        <Spinner size="tiny" label={`Loading more than ${runs.length} runs…`} />
      )}
      {!showAll && !history.loading && runs.length > 0 && (
        <HistoryPagination page={history.page} isLastPage={history.isLastPage}
          onPrevPage={history.showFirstPage} onNextPage={history.showNextPage} />
      )}
    </>
  )
}

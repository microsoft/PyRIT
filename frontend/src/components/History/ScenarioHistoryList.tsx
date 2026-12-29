import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'

import { MessageBar, MessageBarBody, Spinner } from '@fluentui/react-components'

import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useRuntime } from '@/hooks/useRuntime'
import { useScenarioQueue } from '@/hooks/useScenarioQueue'
import { useScenarioRunResume } from '@/hooks/useScenarioRunResume'
import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { ScenarioRunListItem, ScenarioRunSummary, ScorerInstance } from '@/types'
import { fetchAllPages, type CursorPage } from '@/utils/fetchAllPages'

import HistoryPagination from './HistoryPagination'
import { useScenarioHistoryStyles } from './ScenarioHistory.styles'
import { hasValidReferenceId, type ScenarioHistoryFilters } from './scenarioHistoryFilters'
import ScenarioHistoryTable from './ScenarioHistoryTable'

const PAGE_SIZE = 25
/** The most runs the server returns at once. */
const MAX_PAGE_SIZE = 100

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

/** The scenario runs that match `filters`, one page at a time or all at once, kept up to date while visible. */
export default function ScenarioHistoryList({
  filters, onOpenRun, scorers, scorersLoading = false, scorersError = null, emptyState, showOperation = true,
  showAll = false, onAutoRefresh,
}: ScenarioHistoryListProps) {
  const styles = useScenarioHistoryStyles()
  const validReference = hasValidReferenceId(filters)
  const queue = useScenarioQueue()
  const runtime = useRuntime()
  const lastQueueRevisionRef = useRef<number | null>(null)
  const [runs, setRuns] = useState<ScenarioRunListItem[]>([])
  const [error, setError] = useState<string | null>(null)
  const pending = useRef(false)
  const lastReadFailed = useRef(false)
  const [nextCursor, setNextCursor] = useState<string | undefined>()
  const [hasMore, setHasMore] = useState(false)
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
    if (!runtime.ready || !validReference) return
    let cancelled = false
    pending.current = true
    const { cursor, requestId, quiet } = pageRequest
    const label = [
      ...filters.operator.map((value) => `operator:${value}`),
      ...filters.otherLabels,
    ]
    const readPage = (pageCursor: string | undefined): Promise<CursorPage<ScenarioRunListItem>> => scenariosApi.listRuns({
      limit: showAll ? MAX_PAGE_SIZE : PAGE_SIZE,
      cursor: pageCursor,
      scenario_names: filters.scenarioNames.length > 0 ? filters.scenarioNames : undefined,
      run_statuses: filters.statuses.length > 0 ? filters.statuses : undefined,
      label: label.length > 0 ? label : undefined,
      operation_id: filters.operationId.length > 0 ? filters.operationId : undefined,
      reference_id: filters.referenceId || undefined,
    })
    const readAll = async (): Promise<CursorPage<ScenarioRunListItem>> => ({
      items: await fetchAllPages(
        async (pageCursor: string | undefined) => {
          if (cancelled) throw new DOMException('The list changed.', 'AbortError')
          return readPage(pageCursor)
        },
        Number.POSITIVE_INFINITY, (run: ScenarioRunListItem) => run.scenario_result_id, true,
      ),
      pagination: { has_more: false },
    })
    void (showAll ? readAll() : readPage(cursor)).then((response) => {
      if (cancelled) return
      pending.current = false
      lastReadFailed.current = false
      setRuns(response.items)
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
    showAll,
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
      onAutoRefresh?.()
      reloadCurrentPage()
    }
  }, validReference && requestSettled, error !== null)

  return (
    <>
      {(resume.error || resume.executionError) && (
        <MessageBar intent="error">
          <MessageBarBody>{resume.error || resume.executionError}</MessageBarBody>
        </MessageBar>
      )}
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
          <div className={styles.emptyState} data-testid="scenario-history-empty">{emptyState}</div>
        ) : (
          <ScenarioHistoryTable
            runs={displayedRuns}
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

      {!showAll && !displayLoading && displayedRuns.length > 0 && (
        <HistoryPagination
          page={page}
          isLastPage={!hasMore || !nextCursor}
          onPrevPage={() => { requestPage(undefined, 0) }}
          onNextPage={() => { if (nextCursor) requestPage(nextCursor, page + 1) }}
        />
      )}
    </>
  )
}

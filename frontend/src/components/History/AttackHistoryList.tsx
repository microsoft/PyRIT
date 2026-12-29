import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'

import { MessageBar, MessageBarBody, Spinner } from '@fluentui/react-components'

import type { ScenarioRunNavigationState } from '@/components/Scenarios/scenarioRunNavigation'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useRuntime } from '@/hooks/useRuntime'
import { attacksApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { AttackSummary, TargetInstance } from '@/types'
import { fetchAllPages } from '@/utils/fetchAllPages'

import { useAttackHistoryStyles } from './AttackHistory.styles'
import AttackTable from './AttackTable'
import type { HistoryFilters } from './historyFilters'
import HistoryPagination from './HistoryPagination'

const PAGE_SIZE = 25
/** The most attacks the server returns at once. */
const MAX_PAGE_SIZE = 100

type ListParams = Parameters<typeof attacksApi.listAttacks>[0]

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

function buildListParams(filters: HistoryFilters, limit: number, pageCursor: string | undefined): ListParams {
  const labelParams = [...filters.otherLabels]

  const params: ListParams = { limit }
  if (pageCursor) params.cursor = pageCursor
  if (filters.outcome) params.outcome = filters.outcome
  if (filters.operator.length > 0) params.operator = filters.operator
  if (filters.operationId.length > 0) params.operation_id = filters.operationId
  params.include_scenario_attacks = filters.includeScenarioAttacks
  if (labelParams.length > 0) params.label = labelParams
  return params
}

function formatDate(dateStr: string): string {
  const date = new Date(dateStr)
  return date.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

interface AttackHistoryListProps {
  readonly filters: HistoryFilters
  readonly targets?: TargetInstance[] | undefined
  readonly targetsError?: string | null | undefined
  readonly onOpenAttack: (attackResultId: string) => void
  /** Shown when no attack matches the filters. */
  readonly emptyState: ReactNode
  /** Turn off where every attack belongs to the same operation. */
  readonly showOperation?: boolean
  /** Router state for the scan links, so a scan's page can link back here. */
  readonly scanLinkState?: ScenarioRunNavigationState | undefined
  /** Show every attack at once instead of pages. */
  readonly showAll?: boolean
  /** Called when the list refreshes itself, so its owner can refresh what surrounds it. */
  readonly onAutoRefresh?: () => void
}

/**
 * The attacks that match `filters`, one page at a time or all at once, kept up to date while visible.
 *
 * With `showAll`, pass stable props, so the table only draws its rows again when they change.
 */
export default function AttackHistoryList({
  filters, targets = [], targetsError, onOpenAttack, emptyState, showOperation = true, scanLinkState, showAll = false,
  onAutoRefresh,
}: AttackHistoryListProps) {
  const styles = useAttackHistoryStyles()
  const runtime = useRuntime()
  const [attacks, setAttacks] = useState<AttackSummary[]>([])
  const [error, setError] = useState<string | null>(null)
  const pending = useRef(false)
  // The newest attacks as last read with every other attack, to tell whether any have changed since.
  const newestRead = useRef<string | null>(null)

  const [nextCursor, setNextCursor] = useState<string | undefined>(undefined)
  const [isLastPage, setIsLastPage] = useState(true)
  const filterKey = JSON.stringify([
    filters.outcome,
    filters.includeScenarioAttacks,
    filters.operator,
    filters.operationId,
    filters.otherLabels,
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
  // Every runtime or filter change (including A -> B -> A while B is loading)
  // starts a new visit on the first page, so an earlier cursor is never reused.
  // Uses the "adjust state during render" pattern (see React docs:
  // https://react.dev/reference/react/useState#storing-information-from-previous-renders)
  // instead of a useEffect so we don't trigger react-hooks/set-state-in-effect.
  if (pageRequest.listKey !== listKey) {
    setPageRequest({ listKey, cursor: undefined, page: 0, requestId: pageRequest.requestId + 1, quiet: false })
    setError(null)
  } else if (!runtime.ready && pageRequest.requestId === settledRequestId) {
    // The page reloads when the same runtime is ready again. As a new quiet request, it keeps
    // the current rows until that read finishes, and if it fails.
    setPageRequest({ ...pageRequest, requestId: pageRequest.requestId + 1, quiet: true })
  }

  const fetchAttacks = useCallback((pageCursor: string | undefined, page: number, quiet: boolean = false) => {
    if (!quiet) setError(null)
    setPageRequest(prev => ({ ...prev, cursor: pageCursor, page, requestId: prev.requestId + 1, quiet }))
  }, [])

  // Fetch attacks whenever filters change or an event handler issues a new
  // page request. All setState calls live in .then/.catch so we don't trigger
  // react-hooks/set-state-in-effect.
  useEffect(() => {
    if (!runtime.ready) return
    let cancelled = false
    pending.current = true
    const { cursor, requestId, quiet } = pageRequest
    if (!quiet) newestRead.current = null
    const readPage = (pageCursor: string | undefined): ReturnType<typeof attacksApi.listAttacks> =>
      attacksApi.listAttacks(buildListParams(filters, showAll ? MAX_PAGE_SIZE : PAGE_SIZE, pageCursor))
    const isCancelled = (): boolean => cancelled
    let keepRows = quiet
    const settle = (): void => {
      setSettledRequestId(requestId)
      setError(null)
    }
    const read = async (): Promise<void> => {
      const first = await readPage(cursor)
      if (isCancelled()) return
      const readRest = showAll && first.pagination.has_more
      const newest = JSON.stringify(first.items)
      // The list starts with the latest update, so a new or changed attack always shows at its start.
      if (readRest && newest === newestRead.current) { settle(); return }
      // A quiet refresh keeps the rows on screen until it has them all.
      if (!readRest || !quiet) {
        setAttacks(first.items)
        setIsLastPage(!first.pagination.has_more)
        setNextCursor(first.pagination.next_cursor ?? undefined)
        keepRows = true
        settle()
      }
      if (!readRest) return
      const all = await fetchAllPages(
        async (pageCursor: string | undefined) => {
          if (isCancelled()) throw new DOMException('The list changed.', 'AbortError')
          return pageCursor === undefined ? first : readPage(pageCursor)
        },
        Number.POSITIVE_INFINITY, (attack: AttackSummary) => attack.attack_result_id, true,
      )
      if (isCancelled()) return
      newestRead.current = newest
      setAttacks(all)
      setIsLastPage(true)
      settle()
    }
    read()
      .catch((err: unknown) => {
        if (cancelled) return
        if (!keepRows) setAttacks([])
        setSettledRequestId(requestId)
        setError(toApiError(err).detail)
      })
      .finally(() => {
        if (!cancelled) pending.current = false
      })
    return () => {
      cancelled = true
      pending.current = false
    }
    // The filter fields are listed individually rather than as `filters` so the
    // effect only re-runs when a meaningful sub-field changes (the parent
    // creates a new `filters` object on every render).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    filters.outcome,
    filters.includeScenarioAttacks,
    filters.operator,
    filters.operationId,
    filters.otherLabels,
    pageRequest,
    runtime.ready,
    showAll,
  ])

  // Quiet refreshes retain the current rows and page; navigation waits for its
  // own request so the page label always describes the rows on screen.
  const displayLoading = !pageRequest.quiet && settledRequestId !== pageRequest.requestId
  useAutoRefresh(() => {
    if (!pending.current) {
      onAutoRefresh?.()
      fetchAttacks(pageRequest.cursor, pageRequest.page, true)
    }
  }, runtime.ready && !displayLoading)

  return (
    <>
      {targetsError && <MessageBar intent="error"><MessageBarBody>Target registry: {targetsError}</MessageBarBody></MessageBar>}
      {error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
      <div className={styles.content} data-testid="attack-history-scroll-region">
        {displayLoading ? (
          <div className={styles.emptyState}>
            <Spinner size="medium" label="Loading attacks..." />
          </div>
        ) : error && attacks.length === 0 ? null
        : attacks.length === 0 ? (
          <div className={styles.emptyState} data-testid="empty-state">{emptyState}</div>
        ) : (
          <AttackTable attacks={attacks} targets={targets} onOpenAttack={onOpenAttack} formatDate={formatDate}
            showOperation={showOperation} scanLinkState={scanLinkState} />
        )}
      </div>

      {showAll && !displayLoading && !isLastPage && !error && (
        <Spinner size="tiny" label={`Loading more than ${attacks.length} attacks…`} />
      )}
      {!showAll && !displayLoading && attacks.length > 0 && (
        <HistoryPagination
          page={pageRequest.page}
          isLastPage={isLastPage}
          onPrevPage={() => { fetchAttacks(undefined, 0) }}
          onNextPage={() => { if (nextCursor) fetchAttacks(nextCursor, pageRequest.page + 1) }}
        />
      )}
    </>
  )
}

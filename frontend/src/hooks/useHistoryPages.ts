import { useCallback, useEffect, useEffectEvent, useRef, useState, type Dispatch, type SetStateAction } from 'react'

import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useRuntime } from '@/hooks/useRuntime'
import { toApiError } from '@/services/errors'
import { fetchAllPages, type CursorPage } from '@/utils/fetchAllPages'

const PAGE_SIZE = 25
/** The most rows the server returns at once. */
const MAX_PAGE_SIZE = 100

/** One read. The cursor and the displayed page index always change together. */
interface PageRequest {
  /** The runtime generation and filters the read is for. */
  readonly visitKey: string
  readonly cursor: string | undefined
  readonly page: number
  readonly id: number
  /** Keeps the rows on screen until the read finishes, and if it fails. */
  readonly quiet: boolean
}

interface HistoryPagesOptions<T> {
  /** Identifies the filters. A change starts again on the first page. */
  readonly filterKey: string
  readonly readPage: (limit: number, cursor: string | undefined) => Promise<CursorPage<T>>
  readonly getKey: (row: T) => string
  /** Read every page instead of one at a time. */
  readonly showAll: boolean
  /**
   * Whether new and changed rows come first, so a refresh can stop at the first page that holds neither.
   * A row edited without moving to the front shows its edit after the page is reopened.
   */
  readonly changesFirst?: boolean
  /** Turn off while there is nothing valid to read. */
  readonly enabled?: boolean
  /** Called when the list refreshes itself, so its owner can refresh what surrounds it. */
  readonly onAutoRefresh?: (() => void) | undefined
}

interface HistoryPages<T> {
  readonly rows: T[]
  readonly setRows: Dispatch<SetStateAction<T[]>>
  readonly error: string | null
  /** No row of the current request is on screen yet. */
  readonly loading: boolean
  /** The last read has finished or failed. */
  readonly settled: boolean
  /** With `showAll`, some rows are on screen but the rest aren't: they are still loading, or `error` says why not. */
  readonly incomplete: boolean
  readonly page: number
  readonly isLastPage: boolean
  readonly showFirstPage: () => void
  readonly showNextPage: () => void
  /** Reads the same page, or every page, again. */
  readonly reload: () => void
}

/**
 * A history list's rows, one page at a time or all at once, kept up to date while visible.
 *
 * With `showAll`, the first page shows while the rest loads.
 */
export function useHistoryPages<T>({
  filterKey, readPage, getKey, showAll, changesFirst = false, enabled = true, onAutoRefresh,
}: HistoryPagesOptions<T>): HistoryPages<T> {
  const runtime = useRuntime()
  const [rows, setRows] = useState<T[]>([])
  const [error, setError] = useState<string | null>(null)
  const [nextCursor, setNextCursor] = useState<string | undefined>()
  const [isLastPage, setIsLastPage] = useState(true)
  // The rows of the last read of every page, which tell a refresh where nothing has changed.
  const lastFullRead = useRef<ReadonlyMap<string, T> | null>(null)
  const onReadPage = useEffectEvent(readPage)
  const onGetKey = useEffectEvent(getKey)

  const visitKey = JSON.stringify([runtime.generation, filterKey])
  const [request, setRequest] = useState<PageRequest>(() => ({
    visitKey, cursor: undefined, page: 0, id: 0, quiet: false,
  }))
  const [shownId, setShownId] = useState<number | null>(null)
  const [settledId, setSettledId] = useState<number | null>(null)
  const settled = settledId === request.id
  // Every runtime or filter change (including A -> B -> A) starts a new visit on the first page, so an
  // earlier cursor is never reused. Uses the "adjust state during render" pattern (see React docs:
  // https://react.dev/reference/react/useState#storing-information-from-previous-renders)
  // instead of a useEffect so we don't trigger react-hooks/set-state-in-effect.
  if (request.visitKey !== visitKey) {
    setRequest({ visitKey, cursor: undefined, page: 0, id: request.id + 1, quiet: false })
    setError(null)
  } else if (!runtime.ready && settled) {
    // The page reloads when the same runtime is ready again. As a new quiet request, it keeps
    // the current rows if that read fails, and auto refresh waits until it settles.
    setRequest({ ...request, id: request.id + 1, quiet: true })
  }

  const showPage = useCallback((cursor: string | undefined, page: number): void => {
    setError(null)
    setRequest((previous: PageRequest) => ({ ...previous, cursor, page, id: previous.id + 1, quiet: false }))
  }, [])
  const reload = useCallback((): void => {
    setRequest((previous: PageRequest) => ({
      ...previous, id: previous.id + 1, quiet: previous.quiet || previous.id === shownId || previous.id === settledId,
    }))
  }, [shownId, settledId])

  useEffect(() => {
    if (!runtime.ready || !enabled) return
    let cancelled = false
    const isCancelled = (): boolean => cancelled
    const { cursor, id, quiet } = request
    const limit = showAll ? MAX_PAGE_SIZE : PAGE_SIZE
    let keepRows = quiet
    if (!quiet) lastFullRead.current = null

    const readRest = async (first: CursorPage<T>): Promise<void> => {
      const known = changesFirst ? lastFullRead.current : null
      let reachedKnown = false as boolean
      const latest = await fetchAllPages(async (pageCursor: string | undefined): Promise<CursorPage<T>> => {
        if (isCancelled()) throw new DOMException('The list changed.', 'AbortError')
        const next = pageCursor === undefined ? first : await onReadPage(limit, pageCursor)
        reachedKnown = known !== null && next.items.every((row: T) => {
          const before = known.get(onGetKey(row))
          return before !== undefined && JSON.stringify(before) === JSON.stringify(row)
        })
        return reachedKnown ? { items: next.items, pagination: { has_more: false } } : next
      }, Number.POSITIVE_INFINITY, (row: T) => onGetKey(row), true)
      if (isCancelled()) return
      // Nothing changed at all, so the rows on screen stay as they are.
      if (reachedKnown && latest.length === first.items.length) return
      const all = new Map(latest.map((row: T): [string, T] => [onGetKey(row), row]))
      if (reachedKnown && known !== null) {
        for (const [key, row] of known) if (!all.has(key)) all.set(key, row)
      }
      lastFullRead.current = all
      setRows([...all.values()])
      setIsLastPage(true)
    }

    const read = async (): Promise<void> => {
      const first = await onReadPage(limit, cursor)
      if (isCancelled()) return
      const hasRest = showAll && first.pagination.has_more
      if (!hasRest) lastFullRead.current = null
      // A quiet reload keeps the rows on screen until it has them all.
      if (!hasRest || !quiet) {
        setRows(first.items)
        setIsLastPage(!first.pagination.has_more)
        setNextCursor(first.pagination.next_cursor ?? undefined)
        setShownId(id)
        setError(null)
        keepRows = true
      }
      if (hasRest) await readRest(first)
      if (isCancelled()) return
      setSettledId(id)
      setError(null)
    }

    read().catch((cause: unknown) => {
      if (isCancelled()) return
      if (!keepRows) {
        setRows([])
        setIsLastPage(true)
        setNextCursor(undefined)
      }
      setSettledId(id)
      setError(toApiError(cause).detail)
    })
    return () => { cancelled = true }
  }, [request, runtime.ready, enabled, showAll, changesFirst])

  // Pause scheduling while any read, including a quiet one, is unsettled, so the failure backoff
  // only counts reads that actually ran.
  useAutoRefresh(() => {
    onAutoRefresh?.()
    reload()
  }, runtime.ready && enabled && settled, error !== null)

  // A reload must not reveal old rows while a new page or filter visit is still loading.
  const loading = enabled && !request.quiet && shownId !== request.id && !settled
  return {
    rows: enabled ? rows : [],
    setRows,
    error,
    loading,
    settled,
    incomplete: showAll && !loading && !isLastPage,
    page: request.page,
    isLastPage,
    showFirstPage: () => { showPage(undefined, 0) },
    showNextPage: () => { if (nextCursor) showPage(nextCursor, request.page + 1) },
    reload,
  }
}

import { useCallback, useMemo } from 'react'

import { useSearchParams } from 'react-router'

const OPEN_MODULE_PARAM = 'open'
const SEARCH_PARAM = 'q'
const CLOSED_MATCH_PARAM = 'closed'

interface LaunchModuleState {
  /** Module cards the user opened, kept in the URL so Back and links restore them. */
  readonly openModules: readonly string[]
  readonly setOpenModules: (modules: readonly string[]) => void
  /** The search text. */
  readonly query: string
  /** Changes the search, which opens every matching card again. The open modules stay for after the search. */
  readonly setQuery: (query: string) => void
  /** Matching cards the user closed during the current search. */
  readonly closedMatches: readonly string[]
  readonly setClosedMatches: (modules: readonly string[]) => void
}

function withValues(current: URLSearchParams, param: string, values: readonly string[]): URLSearchParams {
  const next = new URLSearchParams(current)
  next.delete(param)
  for (const value of new Set(values)) next.append(param, value)
  return next
}

/**
 * The Launch tab's view, kept in the URL so Back and links restore it: the open module cards
 * (`?open=airt&open=garak`), the search (`?q=inject`), and the matching cards closed during it (`?closed=airt`).
 */
export function useLaunchModuleState(): LaunchModuleState {
  const [searchParams, setSearchParams] = useSearchParams()
  const openModules = useMemo(() => searchParams.getAll(OPEN_MODULE_PARAM), [searchParams])
  const closedMatches = useMemo(() => searchParams.getAll(CLOSED_MATCH_PARAM), [searchParams])
  const query = searchParams.get(SEARCH_PARAM) ?? ''

  const setOpenModules = useCallback((modules: readonly string[]) => {
    setSearchParams((current) => withValues(current, OPEN_MODULE_PARAM, modules), { replace: true })
  }, [setSearchParams])

  const setQuery = useCallback((value: string) => {
    // The search box is controlled by this URL state and must not lag behind typing.
    setSearchParams((current) => {
      const next = withValues(current, CLOSED_MATCH_PARAM, [])
      if (value) next.set(SEARCH_PARAM, value)
      else next.delete(SEARCH_PARAM)
      return next
    }, { replace: true, flushSync: true })
  }, [setSearchParams])

  const setClosedMatches = useCallback((modules: readonly string[]) => {
    setSearchParams((current) => withValues(current, CLOSED_MATCH_PARAM, modules), { replace: true })
  }, [setSearchParams])

  return { openModules, setOpenModules, query, setQuery, closedMatches, setClosedMatches }
}

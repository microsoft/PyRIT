import { useCallback, useMemo, useState } from 'react'

import { useLocation, useSearchParams } from 'react-router'

const OPEN_MODULE_PARAM = 'open'
const SEARCH_PARAM = 'q'
const CLOSED_MATCH_PARAM = 'closed'
/** Marks a location whose search this hook wrote, with the key of the location that typing session started from. */
const TYPED_SEARCH_STATE = 'launchSearchTyped'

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

/** What the user typed, and the location the typing started from. */
interface TypedSearch {
  readonly query: string
  readonly fromKey: string
}

function withValues(current: URLSearchParams, param: string, values: readonly string[]): URLSearchParams {
  const next = new URLSearchParams(current)
  next.delete(param)
  for (const value of new Set(values)) next.append(param, value)
  return next
}

function typedSearchSession(state: unknown): unknown {
  return typeof state === 'object' && state !== null ? (state as Record<string, unknown>)[TYPED_SEARCH_STATE] : undefined
}

/**
 * The Launch tab's view, kept in the URL so Back and links restore it: the open module cards
 * (`?open=airt&open=garak`), the search (`?q=inject`), and the matching cards closed during it (`?closed=airt`).
 */
export function useLaunchModuleState(): LaunchModuleState {
  const location = useLocation()
  const [searchParams, setSearchParams] = useSearchParams()
  const openModules = useMemo(() => searchParams.getAll(OPEN_MODULE_PARAM), [searchParams])
  const closedMatches = useMemo(() => searchParams.getAll(CLOSED_MATCH_PARAM), [searchParams])
  // The app's router commits a URL change after the next keystroke can arrive, so the search box shows
  // what was typed while the location is one this typing session wrote or the one it started from. Any other
  // location, such as Back, a link, or an entry an earlier session wrote, shows its own ?q=.
  const [typed, setTyped] = useState<TypedSearch | null>(null)
  const typedLocation = typed !== null && typedSearchSession(location.state) === typed.fromKey
  const query = typed && (typedLocation || location.key === typed.fromKey)
    ? typed.query
    : searchParams.get(SEARCH_PARAM) ?? ''
  const navigationState = location.state as unknown

  const setOpenModules = useCallback((modules: readonly string[]) => {
    setSearchParams((current) => withValues(current, OPEN_MODULE_PARAM, modules), {
      replace: true, state: navigationState,
    })
  }, [setSearchParams, navigationState])

  const setQuery = useCallback((value: string) => {
    const fromKey = typedLocation && typed ? typed.fromKey : location.key
    setTyped({ query: value, fromKey })
    const state = typeof navigationState === 'object' && navigationState !== null ? navigationState : {}
    setSearchParams((current) => {
      const next = withValues(current, CLOSED_MATCH_PARAM, [])
      if (value) next.set(SEARCH_PARAM, value)
      else next.delete(SEARCH_PARAM)
      return next
    }, { replace: true, state: { ...state, [TYPED_SEARCH_STATE]: fromKey } })
  }, [setSearchParams, navigationState, typedLocation, typed, location.key])

  const setClosedMatches = useCallback((modules: readonly string[]) => {
    setSearchParams((current) => withValues(current, CLOSED_MATCH_PARAM, modules), {
      replace: true, state: navigationState,
    })
  }, [setSearchParams, navigationState])

  return { openModules, setOpenModules, query, setQuery, closedMatches, setClosedMatches }
}

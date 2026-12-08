import { createContext, useCallback, useRef, useState } from 'react'

/** Records that a loading spinner is on the page; returns the function that records its removal. */
export type TrackScreenLoading = () => () => void

export const ScreenLoadingContext = createContext<TrackScreenLoading | null>(null)

/**
 * Counts the screen loading spinners currently on the page, including those of nested Suspense
 * boundaries such as a Registry tab. Pass `track` to ScreenLoadingProvider.
 *
 * `loadingCount` re-renders the owner when a spinner appears or goes away. `isLoading` reads the
 * count as of the latest commit, so an effect can see a spinner that mounted in the same commit.
 */
export function useScreenLoadingTracker() {
  const loadingRef = useRef(0)
  const [loadingCount, setLoadingCount] = useState(0)
  const track = useCallback<TrackScreenLoading>(() => {
    loadingRef.current += 1
    setLoadingCount(loadingRef.current)
    return () => {
      loadingRef.current -= 1
      setLoadingCount(loadingRef.current)
    }
  }, [])
  const isLoading = useCallback(() => loadingRef.current > 0, [])
  return { loadingCount, isLoading, track }
}

import { useContext, useLayoutEffect, type ReactNode } from 'react'
import { Spinner } from '@fluentui/react-components'
import { ScreenLoadingContext, type TrackScreenLoading } from '@/hooks/useScreenLoadingTracker'

export function ScreenLoadingProvider({ track, children }: { track: TrackScreenLoading | null; children: ReactNode }) {
  return <ScreenLoadingContext.Provider value={track}>{children}</ScreenLoadingContext.Provider>
}

/** Suspense fallback for a screen whose code is still loading. */
export function ScreenLoading() {
  const track = useContext(ScreenLoadingContext)
  // A layout effect, so the count is updated before effects of the same commit read it.
  useLayoutEffect(() => track?.(), [track])
  return <Spinner label="Loading..." />
}

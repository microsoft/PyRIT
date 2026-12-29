import { useCallback, useMemo } from 'react'

import { scenarioSuitesApi } from '@/services/api'
import type { ScenarioReadiness, ScenarioSuiteReadinessRequest, TargetInstance } from '@/types'

import { type Readiness, requestedTargetCapabilities, useReadinessCheck } from './useReadinessCheck'

/** The library's readiness preview for one suite launch request. */
export type SuiteReadiness = Exclude<Readiness, { state: 'idle' }>

export interface SuiteReadinessCheck {
  readiness: SuiteReadiness
  /** The current answer, or while readiness checks the current request, the last answer it gave. */
  shown: ScenarioReadiness | null
  /** Check the current request again, such as after a server or network failure. */
  retry: () => void
}

const LOADING: SuiteReadiness = { state: 'loading' }

/**
 * Ask the server whether `request` can launch suite `suiteName`, without launching it.
 * An answer for an earlier request or attempt is stale, so it reads as loading until the
 * current one arrives. A change in what its `targets` support asks again. Nothing is requested while `enabled` is false.
 */
export function useSuiteReadiness(
  suiteName: string,
  request: ScenarioSuiteReadinessRequest,
  targets: TargetInstance[],
  enabled: boolean,
): SuiteReadinessCheck {
  const check = useCallback(
    (current: ScenarioSuiteReadinessRequest, signal: AbortSignal): Promise<ScenarioReadiness> =>
      scenarioSuitesApi.getReadiness(suiteName, current, signal),
    [suiteName],
  )
  const requestKey = useMemo(
    () => JSON.stringify([suiteName, request, requestedTargetCapabilities(request, targets)]),
    [suiteName, request, targets],
  )
  const { readiness, shown, retry } = useReadinessCheck({ request, requestKey, check, enabled })
  return { readiness: readiness.state === 'idle' ? LOADING : readiness, shown, retry }
}

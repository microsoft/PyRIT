import { useEffect, useState } from 'react'

import { scenarioSuitesApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { ScenarioReadiness, ScenarioSuiteReadinessRequest } from '@/types'

/** The library's readiness preview for one suite launch request. */
export type SuiteReadiness =
  | { state: 'loading' }
  | { state: 'error'; detail: string; status: number | null }
  | { state: 'ready'; readiness: ScenarioReadiness }

const LOADING: SuiteReadiness = { state: 'loading' }

/**
 * Ask the server whether `request` can launch suite `suiteName`, without launching it.
 * An answer for an earlier request is stale, so it reads as loading until the current one arrives.
 * Nothing is requested while `enabled` is false.
 */
export function useSuiteReadiness(
  suiteName: string,
  request: ScenarioSuiteReadinessRequest,
  enabled: boolean,
): SuiteReadiness {
  const [answer, setAnswer] = useState<{ request: ScenarioSuiteReadinessRequest; readiness: SuiteReadiness } | null>(null)

  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    scenarioSuitesApi.getReadiness(suiteName, request, controller.signal)
      .then((readiness: ScenarioReadiness) => {
        setAnswer({ request, readiness: { state: 'ready', readiness } })
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        const error = toApiError(err)
        setAnswer({ request, readiness: { state: 'error', detail: error.detail, status: error.status } })
      })
    return () => controller.abort()
  }, [enabled, suiteName, request])

  return answer?.request === request ? answer.readiness : LOADING
}

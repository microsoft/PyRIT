import { useCallback, useEffect, useRef, useState } from 'react'

import { scenariosApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type { ScenarioReadiness, ScenarioRunSizeEstimateRequest } from '@/types'

import { ESTIMATE_DEBOUNCE_MS } from './useScenarioRunEstimate'

/** The library's answer to whether the launch form's current configuration can launch. */
export type ScenarioLaunchReadiness =
  | { state: 'idle' }
  | { state: 'loading' }
  | { state: 'error', detail: string, status: number | null }
  | { state: 'ready', readiness: ScenarioReadiness }

export interface ScenarioReadinessCheck {
  readiness: ScenarioLaunchReadiness
  /** Check the current request again, such as after a server or network failure. */
  retry: () => void
}

interface UseScenarioReadinessInput {
  scenarioName: string
  /** The request to check, or null when the form can't build one yet. */
  request: ScenarioRunSizeEstimateRequest | null
  /** Identifies the request; answers for any other key are stale. */
  requestKey: string | null
  /** Nothing is checked while false, such as before the runtime is ready. */
  enabled: boolean
}

const IDLE: ScenarioLaunchReadiness = { state: 'idle' }
const LOADING: ScenarioLaunchReadiness = { state: 'loading' }

/** Whether checking again could succeed: a server or network failure may pass, a rejected request (4xx) would not. */
export function readinessRetryable(readiness: ScenarioLaunchReadiness): boolean {
  return readiness.state === 'error' && (readiness.status === null || readiness.status >= 500)
}

/**
 * Debounce readiness checks of the launch form's request, as the run estimate does. An answer for an earlier
 * request or attempt is stale, so it reads as loading until the current one arrives.
 */
export function useScenarioReadiness({
  scenarioName,
  request,
  requestKey,
  enabled,
}: UseScenarioReadinessInput): ScenarioReadinessCheck {
  const [attempt, setAttempt] = useState(0)
  const [answer, setAnswer] = useState<{
    requestKey: string
    attempt: number
    readiness: ScenarioLaunchReadiness
  } | null>(null)
  // Check by request key, not object, so edits that rebuild an identical request don't check it again.
  const requestRef = useRef(request)
  useEffect(() => { requestRef.current = request }, [request])

  useEffect(() => {
    const current = requestRef.current
    if (!enabled || current === null || requestKey === null) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      scenariosApi.getReadiness(scenarioName, current, controller.signal)
        .then((readiness: ScenarioReadiness) => {
          if (controller.signal.aborted) return
          setAnswer({ requestKey, attempt, readiness: { state: 'ready', readiness } })
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return
          const error = toApiError(err)
          setAnswer({ requestKey, attempt, readiness: { state: 'error', detail: apiErrorMessage(error), status: error.status } })
        })
    }, ESTIMATE_DEBOUNCE_MS)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [enabled, scenarioName, requestKey, attempt])

  const retry = useCallback(() => {
    setAttempt((value) => value + 1)
  }, [])
  if (!enabled || request === null || requestKey === null) return { readiness: IDLE, retry }
  const current = answer?.requestKey === requestKey && answer.attempt === attempt
  return { readiness: current ? answer.readiness : LOADING, retry }
}

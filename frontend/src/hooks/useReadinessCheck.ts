import { useCallback, useEffect, useRef, useState } from 'react'

import { apiErrorMessage, seedGroupSelectionProblems, toApiError } from '@/services/errors'
import type {
  ScenarioReadiness, ScenarioRunSizeEstimateRequest, SeedGroupSelectionProblem, TargetCapabilities, TargetInstance,
} from '@/types'

/** The library's answer to whether a launch request can launch, without launching it. */
export type Readiness =
  | { state: 'idle' }
  | { state: 'loading' }
  | {
    state: 'error'
    detail: string
    status: number | null
    /** Set only when the server refused the request's exact seed-group selection; names the entries at fault. */
    selectionProblems?: SeedGroupSelectionProblem[]
  }
  | { state: 'ready', readiness: ScenarioReadiness }

export interface ReadinessCheck {
  readiness: Readiness
  /**
   * The answer to show: the current one, or while readiness checks the current request, the last answer it gave, so a
   * form keeps what that answer found instead of clearing it. Null after a failed check.
   */
  shown: ScenarioReadiness | null
  /** Check the current request again, such as after a server or network failure. */
  retry: () => void
  /** Take a refused launch as the answer to the current request, since a launch checks more than readiness does. */
  refuse: (err: unknown) => void
}

/** A failed check. */
export type ReadinessFailure = Extract<Readiness, { state: 'error' }>

interface UseReadinessCheckInput<Request> {
  /** The request to check, or null when the form can't build one yet. */
  request: Request | null
  /** Identifies the request; answers for any other key are stale. */
  requestKey: string | null
  /** Asks the server about `request`; it must stop when `signal` aborts. */
  check: (request: Request, signal: AbortSignal) => Promise<ScenarioReadiness>
  /** Nothing is checked while false, such as before the runtime is ready. */
  enabled: boolean
  /** Waits this long after the last change before checking, so typing doesn't send a check per key. */
  delayMs?: number
}

interface Answer {
  requestKey: string
  attempt: number
  readiness: Readiness
}

const IDLE: Readiness = { state: 'idle' }
const LOADING: Readiness = { state: 'loading' }

/** Whether checking again could succeed: a server or network failure may pass, a rejected request (4xx) would not. */
export function readinessRetryable(readiness: Readiness): boolean {
  return readiness.state === 'error' && (readiness.status === null || readiness.status >= 500)
}

/** A readiness request that failed, as the check's answer. */
export function readinessFailure(err: unknown): ReadinessFailure {
  const error = toApiError(err)
  const selectionProblems = seedGroupSelectionProblems(error)
  return {
    state: 'error', detail: apiErrorMessage(error), status: error.status, ...(selectionProblems ? { selectionProblems } : {}),
  }
}

/** What the request's targets support, for its key: readiness reads it, and detection can change it at any time. */
export function requestedTargetCapabilities(
  request: Pick<ScenarioRunSizeEstimateRequest, 'target_name' | 'adversarial_target_name' | 'scoring_target_name'>,
  targets: TargetInstance[],
): (TargetCapabilities | null | undefined)[] {
  // The server uses these registered targets for the roles that the request leaves out.
  const names = [
    request.target_name,
    request.adversarial_target_name ?? 'adversarial_chat',
    request.scoring_target_name ?? 'objective_scorer_chat',
  ]
  return targets
    .filter(({ target_registry_name: name }) => names.includes(name))
    .map(({ capabilities }) => capabilities)
}

/**
 * How a failed check reads on every surface. A request the server rejects is why it can't launch; a server or network
 * failure only means the check didn't run, since another try may pass.
 */
export function readinessErrorMessage(failure: ReadinessFailure, subject: string): string {
  return readinessRetryable(failure) ? `Could not check whether ${subject} can launch: ${failure.detail}` : failure.detail
}

/**
 * Ask the server whether the current request can launch. An answer for an earlier request or attempt is stale, so
 * it reads as loading until the current one arrives.
 *
 * One check runs at a time. The server finishes a check even when the form moves on, so a change while one runs
 * waits for it, then checks the latest request.
 */
export function useReadinessCheck<Request>({
  request,
  requestKey,
  check,
  enabled,
  delayMs = 0,
}: UseReadinessCheckInput<Request>): ReadinessCheck {
  const [attempt, setAttempt] = useState(0)
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [lastAnswer, setLastAnswer] = useState<ScenarioReadiness | null>(null)
  // Check by request key, not object, so edits that rebuild an identical request don't check it again.
  const requestRef = useRef(request)
  const checkRef = useRef(check)
  const inFlightRef = useRef<AbortController | null>(null)
  useEffect(() => {
    requestRef.current = request
    checkRef.current = check
  }, [request, check])

  useEffect(() => {
    const current = requestRef.current
    if (!enabled || current === null || requestKey === null) return
    // A settled check sets its answer, which runs this again for the latest request.
    if (inFlightRef.current !== null) return
    if (answer?.requestKey === requestKey && answer.attempt === attempt) return
    const run = () => {
      const controller = new AbortController()
      inFlightRef.current = controller
      const settle = (readiness: Readiness) => {
        if (controller.signal.aborted) return
        inFlightRef.current = null
        setAnswer({ requestKey, attempt, readiness })
        if (readiness.state === 'ready') setLastAnswer(readiness.readiness)
      }
      checkRef.current(current, controller.signal).then(
        (readiness: ScenarioReadiness) => settle({ state: 'ready', readiness }),
        (err: unknown) => settle(readinessFailure(err)),
      )
    }
    if (delayMs <= 0) {
      run()
      return
    }
    const timer = window.setTimeout(run, delayMs)
    return () => window.clearTimeout(timer)
  }, [enabled, requestKey, attempt, delayMs, answer])

  // Leaving the form stops the check it no longer needs.
  useEffect(() => () => {
    inFlightRef.current?.abort()
    inFlightRef.current = null
  }, [])

  const retry = useCallback(() => {
    setAttempt((value) => value + 1)
  }, [])
  const refuse = useCallback((err: unknown) => {
    if (requestKey !== null) setAnswer({ requestKey, attempt, readiness: readinessFailure(err) })
  }, [requestKey, attempt])
  if (!enabled || request === null || requestKey === null) return { readiness: IDLE, shown: null, retry, refuse }
  const readiness = answer?.requestKey === requestKey && answer.attempt === attempt ? answer.readiness : LOADING
  const shown = readiness.state === 'ready' ? readiness.readiness : readiness.state === 'loading' ? lastAnswer : null
  return { readiness, shown, retry, refuse }
}

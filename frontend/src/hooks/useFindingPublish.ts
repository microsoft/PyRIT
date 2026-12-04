import { useCallback, useEffect, useRef, useState } from 'react'

import { operationsApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type { FindingPublishPreview, FindingPublishPreviewRequest, FindingPublishResult } from '@/types'

/** Statuses after which a Publish needs a new Check: the plan changed, or it has problems to fix. */
const CHECK_AGAIN_STATUSES: ReadonlySet<number> = new Set([409, 422])

/** A Check and the request it answered. */
export interface FindingPublishCheck {
  readonly request: FindingPublishPreviewRequest
  readonly preview: FindingPublishPreview
}

interface FindingPublishFailureMessage {
  readonly action: 'check' | 'publish'
  readonly message: string
}

interface FindingPublishSession {
  /** The last Check that succeeded, until a Publish needs a new one. */
  readonly check: FindingPublishCheck | null
  readonly result: FindingPublishResult | null
  readonly error: FindingPublishFailureMessage | null
  readonly busy: 'checking' | 'publishing' | null
  readonly runCheck: (request: FindingPublishPreviewRequest) => Promise<void>
  /** Publishes exactly what `check` showed, sending its plan digest. */
  readonly publish: (check: FindingPublishCheck) => Promise<void>
}

/** Runs one dialog's Checks and its Publish against an operation, keeping what the server returned. */
export function useFindingPublish(operationId: string): FindingPublishSession {
  const [check, setCheck] = useState<FindingPublishCheck | null>(null)
  const [result, setResult] = useState<FindingPublishResult | null>(null)
  const [error, setError] = useState<FindingPublishFailureMessage | null>(null)
  const [busy, setBusy] = useState<'checking' | 'publishing' | null>(null)
  // Only the latest Check may show; an earlier one that answers late is dropped.
  const latestCheck = useRef(0)
  const publishing = useRef(false)
  const session = useRef<AbortController | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    session.current = controller
    return () => { controller.abort() }
  }, [])

  const runCheck = useCallback(async (request: FindingPublishPreviewRequest): Promise<void> => {
    const signal = session.current?.signal
    if (publishing.current || signal === undefined || signal.aborted) return
    const attempt = latestCheck.current + 1
    latestCheck.current = attempt
    setBusy('checking')
    setError(null)
    try {
      const preview = await operationsApi.previewFindingPublish(operationId, request, signal)
      if (latestCheck.current === attempt) setCheck({ request, preview })
    } catch (cause: unknown) {
      if (signal.aborted || latestCheck.current !== attempt) return
      setCheck(null)
      setError({ action: 'check', message: apiErrorMessage(toApiError(cause)) })
    } finally {
      if (!signal.aborted && latestCheck.current === attempt) setBusy(null)
    }
  }, [operationId])

  const publish = useCallback(async (checked: FindingPublishCheck): Promise<void> => {
    if (publishing.current) return
    publishing.current = true
    // A Check still running would answer for a request that is no longer the one being published.
    latestCheck.current += 1
    setBusy('publishing')
    setError(null)
    try {
      setResult(await operationsApi.publishFindings(operationId, {
        ...checked.request, plan_digest: checked.preview.plan_digest,
      }))
    } catch (cause: unknown) {
      const apiError = toApiError(cause)
      if (apiError.status !== null && CHECK_AGAIN_STATUSES.has(apiError.status)) setCheck(null)
      setError({ action: 'publish', message: apiErrorMessage(apiError) })
    } finally {
      publishing.current = false
      setBusy(null)
    }
  }, [operationId])

  return { check, result, error, busy, runCheck, publish }
}

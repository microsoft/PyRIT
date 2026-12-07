import { useCallback, useEffect, useRef, useState } from 'react'

import contract from '@/components/Operations/findingPublish.contract.json'
import { operationsApi } from '@/services/api'
import { apiErrorMessage, toApiError } from '@/services/errors'
import type { FindingPublishPreview, FindingPublishPreviewRequest, FindingPublishResult } from '@/types'

// The backend returns these problems only before a Publish creates anything; once it creates, every outcome is in
// its 200 result. Its tests check the shared list against the problems its routes return.
/** Problems after which the same Check can be published again once the cause is fixed. */
const NOTHING_CREATED_TYPES: ReadonlySet<string> = new Set(contract.problem_types.nothing_created)
/** Problems after which a Publish needs a different selection or a new Check. */
const CHECK_AGAIN_TYPES: ReadonlySet<string> = new Set(contract.problem_types.check_again)
// Any other failure, such as no response or a gateway's error, may follow a create, so it clears the Check and warns.
const OUTCOME_UNKNOWN = 'Items might have been created anyway. Look in the destination before publishing again.'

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
  /** Drops the Check, and any Check still running, after the selection or the destination changed. */
  readonly clearCheck: () => void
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
      const nothingCreated = apiError.type !== undefined && NOTHING_CREATED_TYPES.has(apiError.type)
      if (!nothingCreated) setCheck(null)
      const known = nothingCreated || (apiError.type !== undefined && CHECK_AGAIN_TYPES.has(apiError.type))
      const message = apiErrorMessage(apiError)
      setError({ action: 'publish', message: known ? message : `${message} ${OUTCOME_UNKNOWN}` })
    } finally {
      publishing.current = false
      setBusy(null)
    }
  }, [operationId])

  const clearCheck = useCallback((): void => {
    // A Check still running answers for the request before the change, so it is dropped too.
    latestCheck.current += 1
    setCheck(null)
    if (!publishing.current) setBusy(null)
  }, [])

  return { check, result, error, busy, runCheck, publish, clearCheck }
}

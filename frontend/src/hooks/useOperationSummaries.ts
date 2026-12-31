import { useCallback, useEffect, useState } from 'react'

import { operationsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { OperationSummary, OperationSummaryListResponse } from '@/types'

interface OperationSummariesState {
  /** Null until the first load succeeds. */
  readonly operations: OperationSummary[] | null
  /** The last load failure, or an empty string. */
  readonly error: string
  readonly retry: () => void
}

/** Loads every operation with what was run for it. */
export function useOperationSummaries(): OperationSummariesState {
  const [operations, setOperations] = useState<OperationSummary[] | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let ignore = false
    operationsApi.listSummaries()
      .then((result: OperationSummaryListResponse) => { if (!ignore) setOperations(result.items) })
      .catch((cause: unknown) => { if (!ignore) setError(toApiError(cause).detail) })
    return () => { ignore = true }
  }, [attempt])

  const retry = useCallback((): void => {
    setError('')
    setAttempt((count: number) => count + 1)
  }, [])

  return { operations, error, retry }
}

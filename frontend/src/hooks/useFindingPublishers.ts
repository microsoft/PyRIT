import { useCallback, useEffect, useState } from 'react'

import { findingPublishersApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { WorkItemPublisherListItem } from '@/types'

import { useRuntime } from './useRuntime'

interface FindingPublishersState {
  /** Null until the list first loads. A reload keeps the last list until the new one arrives. */
  readonly publishers: readonly WorkItemPublisherListItem[] | null
  /** The last load failure, or an empty string. */
  readonly error: string
  readonly retry: () => void
}

/**
 * Loads the finding publishers the deployment registers, and again when the runtime generation changes, because
 * reinitializing can add or remove them. Publishing is offered only once the list has loaded with a publisher in it.
 */
export function useFindingPublishers(): FindingPublishersState {
  const { generation } = useRuntime()
  const [publishers, setPublishers] = useState<readonly WorkItemPublisherListItem[] | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let ignore = false
    findingPublishersApi.list()
      .then(response => {
        if (ignore) return
        setPublishers(response.items)
        setError('')
      })
      .catch((cause: unknown) => { if (!ignore) setError(toApiError(cause).detail) })
    return () => { ignore = true }
  }, [attempt, generation])

  const retry = useCallback(() => {
    setError('')
    setAttempt(value => value + 1)
  }, [])

  return { publishers, error, retry }
}

import { useEffect, useState } from 'react'

import { findingPublishersApi } from '@/services/api'
import type { FindingPublisherListItem } from '@/types'

import { useRuntime } from './useRuntime'

const NO_PUBLISHERS: readonly FindingPublisherListItem[] = []

/**
 * Loads the finding publishers the deployment registers, and again when the runtime generation changes, because
 * reinitializing can add or remove them. Until they load, or if they can't be read, there are none, so publishing
 * stays hidden.
 */
export function useFindingPublishers(): readonly FindingPublisherListItem[] {
  const { generation } = useRuntime()
  const [publishers, setPublishers] = useState<readonly FindingPublisherListItem[]>(NO_PUBLISHERS)

  useEffect(() => {
    let ignore = false
    findingPublishersApi.list()
      .then(response => { if (!ignore) setPublishers(response.items) })
      // The API client logs the failure; the operation page works without publishing.
      .catch(() => { if (!ignore) setPublishers(NO_PUBLISHERS) })
    return () => { ignore = true }
  }, [generation])

  return publishers
}

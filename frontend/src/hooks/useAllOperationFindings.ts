import { useCallback, useEffect, useState } from 'react'

import { operationsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { FindingListItem } from '@/types'

const PAGE_SIZE = 100

/**
 * Reads every finding of an operation, page by page. A finding created while pages load shifts later pages, so a
 * row a later page repeats keeps its first place.
 * @param isCancelled - Checked after each page; once true, loading stops.
 * @returns The findings in listing order, or null when loading was cancelled.
 */
export async function loadAllOperationFindingsAsync(
  operationId: string, isCancelled: () => boolean,
): Promise<FindingListItem[] | null> {
  const loaded = new Map<string, FindingListItem>()
  const seenOffsets = new Set<number>()
  let offset: number | null = 0
  while (offset !== null) {
    // A repeated offset means the server is not advancing the page, and
    // fetching it again would loop forever, so stop with an error the
    // same way the shared pagination helper treats a cyclic cursor.
    if (seenOffsets.has(offset)) {
      throw new Error('The findings page offset did not advance.')
    }
    seenOffsets.add(offset)
    const page = await operationsApi.listFindings(operationId, { limit: PAGE_SIZE, offset })
    if (isCancelled()) return null
    for (const finding of page.items) {
      if (!loaded.has(finding.id)) loaded.set(finding.id, finding)
    }
    offset = page.has_more ? page.next_offset : null
  }
  return [...loaded.values()]
}

type OperationFindingsLoad =
  | { status: 'loading' }
  | { status: 'error'; error: string }
  | { status: 'loaded'; findings: FindingListItem[] }

interface AllOperationFindings {
  readonly load: OperationFindingsLoad
  readonly retry: () => void
}

/**
 * Loads every finding of an operation when the caller mounts, and again when `fieldsRevision` changes, because
 * changed finding fields relabel them.
 */
export function useAllOperationFindings(operationId: string, fieldsRevision: number): AllOperationFindings {
  const [attempt, setAttempt] = useState(0)
  // Each result carries the request it answers, so an earlier one shows as still loading.
  const key = JSON.stringify([operationId, fieldsRevision, attempt])
  const [result, setResult] = useState<{ key: string; load: OperationFindingsLoad } | null>(null)

  useEffect(() => {
    let ignore = false
    loadAllOperationFindingsAsync(operationId, () => ignore)
      .then(findings => {
        if (findings !== null) setResult({ key, load: { status: 'loaded', findings } })
      })
      .catch((cause: unknown) => {
        if (!ignore) setResult({ key, load: { status: 'error', error: toApiError(cause).detail } })
      })
    return () => { ignore = true }
  }, [key, operationId])

  const retry = useCallback(() => { setAttempt(value => value + 1) }, [])
  return { load: result?.key === key ? result.load : { status: 'loading' }, retry }
}

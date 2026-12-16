import { useCallback, useEffect, useRef, useState } from 'react'

import { useRuntime } from '@/hooks/useRuntime'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { datasetsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { DatasetInfo } from '@/types'

interface LoadedDatasetsState {
  readonly datasets: DatasetInfo[]
  readonly loading: boolean
  readonly error: string | null
  /** Reloads catalog metadata without hiding a page that already has data. */
  readonly refresh: () => void
  /**
   * Shows a dataset as the caller just received it, such as after loading it, then reads the list again.
   * A read begun before is dropped, so its older answer can't undo the change; later reads replace it.
   */
  readonly replace: (dataset: DatasetInfo) => void
}

/**
 * Loads the memory-backed dataset catalog, or with a selection key only that dataset,
 * whose attached prompts only such a request counts. Callers look up keys in the response.
 */
export function useLoadedDatasets(includeAvailable = false, selectionKey?: string): LoadedDatasetsState {
  const { generation } = useRuntime()
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [refetchCount, setRefetchCount] = useState(0)
  const [activeGeneration, setActiveGeneration] = useState(generation)
  const [activeSelectionKey, setActiveSelectionKey] = useState(selectionKey)
  const pending = useRef(false)

  // Reset before paint so a selection key is not matched against the previous runtime's
  // catalog or another dataset's response.
  if (activeGeneration !== generation || activeSelectionKey !== selectionKey) {
    setActiveGeneration(generation)
    setActiveSelectionKey(selectionKey)
    setLoading(true)
    setDatasets([])
    setError(null)
  }

  useEffect(() => {
    const controller = new AbortController()
    pending.current = true

    const load = async (): Promise<void> => {
      try {
        const response = await datasetsApi.listDatasets(
          { loaded_only: !includeAvailable, selection_key: selectionKey },
          controller.signal,
        )
        if (controller.signal.aborted) return
        setDatasets(response.items)
        setError(null)
      } catch (err: unknown) {
        if (controller.signal.aborted) return
        setError(toApiError(err).detail)
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
          pending.current = false
        }
      }
    }

    void load()
    return () => {
      controller.abort()
      pending.current = false
    }
  }, [generation, refetchCount, includeAvailable, selectionKey])

  const refresh = useCallback(() => {
    if (pending.current) return
    setRefetchCount((count) => count + 1)
  }, [])
  useAutoRefresh(refresh, !loading)

  const replace = useCallback((dataset: DatasetInfo) => {
    setDatasets((items) => items.some((item) => item.selection_key === dataset.selection_key)
      ? items.map((item) => (item.selection_key === dataset.selection_key ? dataset : item))
      : [...items, dataset])
    // A new read aborts the pending one, whose answer may predate the change.
    setRefetchCount((count) => count + 1)
  }, [])

  return { datasets, loading, error, refresh, replace }
}

import { useCallback, useEffect, useRef, useState } from 'react'

import { datasetsApi } from '@/services/api'
import { toApiError, type ApiError } from '@/services/errors'
import type { DatasetInfo } from '@/types'

interface DatasetLoadState {
  readonly loading: boolean
  readonly error: ApiError | null
  readonly load: () => void
}

/**
 * Loads one dataset from its provider on request, or with `reload` replaces its stored
 * copy. A result for a dataset the page has left, or after it unmounts, is ignored.
 */
export function useDatasetLoad(
  datasetName: string, onLoaded: (dataset: DatasetInfo) => void, reload = false,
): DatasetLoadState {
  const [loadingKey, setLoadingKey] = useState<string | null>(null)
  const [failure, setFailure] = useState<{ readonly key: string; readonly error: ApiError } | null>(null)
  // Null once the page unmounts, so no dataset's result applies.
  const currentKey = useRef<string | null>(datasetName)
  const onLoadedRef = useRef(onLoaded)

  useEffect(() => {
    currentKey.current = datasetName
    onLoadedRef.current = onLoaded
  })
  useEffect(() => () => { currentKey.current = null }, [])

  const load = useCallback(() => {
    const requested = datasetName
    setLoadingKey(requested)
    setFailure(null)
    // Cleared even after the page moves on, so returning to this dataset doesn't show it loading forever.
    const finish = (): void => { setLoadingKey((key) => key === requested ? null : key) }
    datasetsApi.loadDataset(requested, reload).then((dataset) => {
      finish()
      if (currentKey.current !== requested) return
      onLoadedRef.current(dataset)
    }).catch((err: unknown) => {
      finish()
      if (currentKey.current !== requested) return
      setFailure({ key: requested, error: toApiError(err) })
    })
  }, [datasetName, reload])

  return {
    loading: loadingKey === datasetName,
    error: failure?.key === datasetName ? failure.error : null,
    load,
  }
}

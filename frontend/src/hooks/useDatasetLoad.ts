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
 * Loads one dataset from its provider on request. A result for a dataset the
 * page has left, or after it unmounts, is ignored.
 */
export function useDatasetLoad(selectionKey: string, onLoaded: (dataset: DatasetInfo) => void): DatasetLoadState {
  const [loadingKey, setLoadingKey] = useState<string | null>(null)
  const [failure, setFailure] = useState<{ readonly key: string; readonly error: ApiError } | null>(null)
  const currentKey = useRef(selectionKey)
  const onLoadedRef = useRef(onLoaded)

  useEffect(() => {
    currentKey.current = selectionKey
    onLoadedRef.current = onLoaded
  })
  useEffect(() => () => { currentKey.current = '' }, [])

  const load = useCallback(() => {
    const requested = selectionKey
    setLoadingKey(requested)
    setFailure(null)
    datasetsApi.loadDataset(requested).then((dataset) => {
      if (currentKey.current !== requested) return
      setLoadingKey(null)
      onLoadedRef.current(dataset)
    }).catch((err: unknown) => {
      if (currentKey.current !== requested) return
      setLoadingKey(null)
      setFailure({ key: requested, error: toApiError(err) })
    })
  }, [selectionKey])

  return {
    loading: loadingKey === selectionKey,
    error: failure?.key === selectionKey ? failure.error : null,
    load,
  }
}

import { useEffect, useState } from 'react'

import { datasetsApi } from '@/services/api'
import type { DatasetUpdatesResponse } from '@/types'

import { useRuntime } from './useRuntime'

const NO_UPDATES: readonly string[] = []

/**
 * The named stored datasets that this PyRIT build packages a different version of, checked once per
 * selection and runtime generation. None are named until the check answers.
 */
export function useDatasetUpdates(names: readonly string[]): readonly string[] {
  const runtime = useRuntime()
  const namesKey = JSON.stringify(names)
  const key = JSON.stringify([runtime.generation, namesKey])
  const ready = runtime.ready && names.length > 0
  const [answer, setAnswer] = useState<{ key: string, names: readonly string[] } | null>(null)

  useEffect(() => {
    if (!ready) return
    const controller = new AbortController()
    datasetsApi.listUpdates(JSON.parse(namesKey) as string[], controller.signal)
      .then((response: DatasetUpdatesResponse) => { setAnswer({ key, names: response.names }) })
      .catch(() => {
        // The check only advises: the scan still runs, and preparation logs the same warning.
      })
    return () => { controller.abort() }
  }, [key, namesKey, ready])

  return ready && answer?.key === key ? answer.names : NO_UPDATES
}

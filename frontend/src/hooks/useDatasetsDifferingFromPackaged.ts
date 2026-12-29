import { useCallback, useEffect, useState } from 'react'

import { datasetsApi } from '@/services/api'
import type { DatasetsDifferingFromPackagedResponse } from '@/types'

import { useRuntime } from './useRuntime'

const NO_NAMES: readonly string[] = []

interface DatasetDifferences {
  /** The checked stored datasets whose stored copy differs from this PyRIT build's version. */
  readonly names: readonly string[]
  /** Whether the latest check failed, so a stored copy may differ without a mark. */
  readonly failed: boolean
  /** Checks the same datasets again, such as after a failed check. */
  readonly retry: () => void
}

/**
 * Checks which of the named stored datasets differ from the version this PyRIT build installs, once per
 * selection, runtime generation and retry. None are named until the check answers.
 */
export function useDatasetsDifferingFromPackaged(names: readonly string[]): DatasetDifferences {
  const runtime = useRuntime()
  const [attempt, setAttempt] = useState(0)
  const retry = useCallback((): void => { setAttempt((value) => value + 1) }, [])
  const namesKey = JSON.stringify(names)
  const key = JSON.stringify([runtime.generation, namesKey, attempt])
  const ready = runtime.ready && names.length > 0
  // Null names record a failed check.
  const [answer, setAnswer] = useState<{ key: string, names: readonly string[] | null } | null>(null)

  useEffect(() => {
    if (!ready) return
    const controller = new AbortController()
    datasetsApi.listDifferingFromPackaged(JSON.parse(namesKey) as string[], controller.signal)
      .then((response: DatasetsDifferingFromPackagedResponse) => { setAnswer({ key, names: response.names }) })
      .catch(() => {
        // An aborted check was replaced by a newer one or the page left; any other failure is shown.
        if (!controller.signal.aborted) setAnswer({ key, names: null })
      })
    return () => { controller.abort() }
  }, [key, namesKey, ready])

  const current = ready && answer?.key === key ? answer : null
  return { names: current?.names ?? NO_NAMES, failed: current !== null && current.names === null, retry }
}

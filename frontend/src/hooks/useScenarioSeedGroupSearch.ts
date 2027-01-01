import { useCallback, useEffect, useState } from 'react'

import type { SeedBrowserQuery } from '@/components/Datasets/seedGroupQuery'
import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { ScenarioSeedGroupSearchRequest, ScenarioSeedGroupSearchResponse } from '@/types'

/** A page over many datasets can take seconds, so typing sends one search when it stops. */
const SEARCH_DEBOUNCE_MS = 300

interface ScenarioSeedGroupSearch {
  /** The latest page, which stays while another one loads. */
  readonly page: ScenarioSeedGroupSearchResponse | null
  readonly loading: boolean
  readonly error: string | null
  readonly retry: () => void
}

/**
 * Searches the datasets for seed groups an exact list can hold. Each comes with what the scan would do with it.
 *
 * @param scan - The scan settings and the datasets to search; keep the object the same while they are.
 * @param includeRejected - Also find the rows the scan can't run, which the server otherwise leaves out.
 */
export function useScenarioSeedGroupSearch(
  scenarioName: string, scan: ScenarioSeedGroupSearchRequest, query: SeedBrowserQuery, includeRejected = false,
): ScenarioSeedGroupSearch {
  const [page, setPage] = useState<ScenarioSeedGroupSearchResponse | null>(null)
  const [answer, setAnswer] = useState<{ asked: unknown; error: string | null } | null>(null)
  const [attempt, setAttempt] = useState(0)
  const { search, datasetNames, harmCategories, modalities, limit, cursor } = query
  const asked = JSON.stringify(
    [search, datasetNames, harmCategories, modalities, limit, cursor, includeRejected, attempt],
  )

  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(() => {
      scenariosApi.searchSeedGroups(scenarioName, {
        ...scan,
        // Chosen datasets narrow the search to those; with none chosen it covers the scan's datasets.
        ...(datasetNames.length > 0 ? { dataset_names: [...datasetNames] } : {}),
        seed_types: ['objective'],
        harm_categories: [...harmCategories],
        data_types: [...modalities],
        limit,
        include_rejected: includeRejected,
        ...(search ? { search } : {}),
        ...(cursor ? { cursor } : {}),
      }, controller.signal).then(
        (response) => {
          if (controller.signal.aborted) return
          setPage(response)
          setAnswer({ asked, error: null })
        },
        (error: unknown) => {
          if (controller.signal.aborted) return
          setPage(null)
          setAnswer({ asked, error: toApiError(error).detail })
        },
      )
    }, SEARCH_DEBOUNCE_MS)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `asked` names the query's values
  }, [scenarioName, scan, asked])

  const retry = useCallback(() => { setAttempt((value) => value + 1) }, [])
  const loading = answer?.asked !== asked
  return { page, loading, error: loading ? null : answer.error, retry }
}

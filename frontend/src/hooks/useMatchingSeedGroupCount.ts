import { useEffect, useState } from 'react'

import { scenariosApi } from '@/services/api'

/** Counting across datasets takes a query, so an edit sends one count when it stops. */
const COUNT_DEBOUNCE_MS = 300

interface MatchingSeedGroupCountInput {
  /** The scenario whose stored seed groups are counted. Without one, nothing is counted. */
  readonly scenarioName?: string
  readonly datasetNames: readonly string[]
  readonly harmCategories: readonly string[]
  readonly dataTypes: readonly string[]
}

/**
 * Counts the stored seed groups a scan would draw from, through the search an exact list picks with.
 *
 * A count the server can't give, such as for a scenario that takes no exact list or a dataset that isn't in
 * memory, is reported as none rather than as an error: the number is extra information beside the maximum.
 *
 * @returns How many stored seed groups the datasets and filters match, or null while that isn't known.
 */
export function useMatchingSeedGroupCount(
  { scenarioName, datasetNames, harmCategories, dataTypes }: MatchingSeedGroupCountInput,
): number | null {
  const [answer, setAnswer] = useState<{ asked: string, count: number | null } | null>(null)
  const asked = JSON.stringify([scenarioName, datasetNames, harmCategories, dataTypes])

  useEffect(() => {
    // Nothing to count: the answer below stays none, since no later response carries this question.
    if (scenarioName === undefined || datasetNames.length === 0) return
    const controller = new AbortController()
    const timer = setTimeout(() => {
      scenariosApi.searchSeedGroups(scenarioName, {
        dataset_names: [...datasetNames],
        seed_types: ['objective'],
        harm_categories: [...harmCategories],
        data_types: [...dataTypes],
        include_rejected: true,
        limit: 1,
      }, controller.signal).then(
        (response) => { if (!controller.signal.aborted) setAnswer({ asked, count: response.total }) },
        () => { if (!controller.signal.aborted) setAnswer({ asked, count: null }) },
      )
    }, COUNT_DEBOUNCE_MS)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
    // The whole input is one request, compared as text; `asked` carries every part of it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asked])

  return answer?.asked === asked ? answer.count : null
}

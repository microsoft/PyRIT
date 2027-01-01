import { useEffect, useState } from 'react'

import { scenariosApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { ScenarioHierarchyNode } from '@/types'

/** Load step evidence only while the corresponding saved result is open. */
export function useScenarioDecomposition(scenarioResultId: string, attackResultId: string) {
  const [result, setResult] = useState<ScenarioHierarchyNode | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    scenariosApi.getRunHierarchyNode(scenarioResultId, attackResultId, undefined, controller.signal)
      .then((node: ScenarioHierarchyNode) => {
        if (controller.signal.aborted) return
        if (node.attack_result_id !== attackResultId || !node.decomposition) {
          setError('Saved decomposition details are unavailable.')
          return
        }
        setResult(node)
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(`Could not load decomposition: ${toApiError(cause).detail}`)
      })
    return () => controller.abort()
  }, [scenarioResultId, attackResultId, revision])

  const retry = (): void => {
    setError(null)
    setRevision((current: number) => current + 1)
  }
  return { result, error, retry }
}

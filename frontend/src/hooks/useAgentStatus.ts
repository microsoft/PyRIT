import { useCallback, useEffect, useState } from 'react'

import { agentApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { AgentStatus, TargetInstance } from '@/types'

import { useRuntime } from './useRuntime'

export interface AgentStatusRead {
  readonly status: AgentStatus | null
  readonly error: string | null
  readonly loading: boolean
  readonly retry: () => void
}

/**
 * Reads whether the agent can run and which targets can act as it. Reads again on Retry,
 * when the runtime is replaced, and when the registered targets change.
 */
export function useAgentStatus(targets: TargetInstance[]): AgentStatusRead {
  const { generation, ready } = useRuntime()
  const [status, setStatus] = useState<AgentStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    if (!ready) return
    let cancelled = false
    agentApi.getStatus().then((next: AgentStatus) => {
      if (cancelled) return
      setStatus(next)
      setError(null)
      setLoading(false)
    }).catch((cause: unknown) => {
      if (cancelled) return
      setStatus(null)
      setError(toApiError(cause).detail)
      setLoading(false)
    })
    return () => { cancelled = true }
  }, [generation, ready, revision, targets])

  const retry = useCallback((): void => {
    setLoading(true)
    setRevision((current: number) => current + 1)
  }, [])

  return { status, error, loading, retry }
}

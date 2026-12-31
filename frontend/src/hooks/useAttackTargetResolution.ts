import { useCallback, useEffect, useState } from 'react'

import { useRuntime } from '@/hooks/useRuntime'
import { targetsApi } from '@/services/api'
import { listRegisteredTargets } from '@/services/targetRegistry'
import { toApiError } from '@/services/errors'
import type {
  AttackTargetResolutionStatus,
  TargetInfo,
  TargetInstance,
} from '@/types'
import {
  resolveTargetByIdentifierHash,
  targetIdentifierHash,
} from '@/utils/targetIdentity'
import type { TargetHashResolution } from '@/utils/targetIdentity'
import { isGuiTarget, isGuiTargetType } from '@/utils/targetVisibility'

interface RegistryResolution {
  attackId: string | null
  attackLoadSequence: number
  generation: string
  status: 'idle' | 'resolved' | 'unavailable' | 'ambiguous' | 'error'
  target?: TargetInstance
}

interface UseAttackTargetResolutionOptions {
  attackId: string | null
  attackLoadSequence: number
  attackTarget: TargetInfo | null
  attackTargetSource: 'persisted' | 'created'
  createdTarget?: TargetInstance | null | undefined
  targetUnbound?: boolean | undefined
  createdTargetGeneration?: string | undefined
}

interface UseAttackTargetResolutionResult {
  activeTarget: TargetInstance | null
  resolutionStatus: AttackTargetResolutionStatus
  retryResolution: () => void
}

function hasCompleteIdentifier(target: TargetInfo | null): target is TargetInfo {
  return Boolean(
    target
    && typeof target.identifier_hash === 'string'
    && target.identifier_hash.length > 0,
  )
}

async function resolvePersistedTarget(target: TargetInfo): Promise<TargetHashResolution> {
  if (target.binding) {
    const source = await targetsApi.buildTarget(target.target_type, {
      source_name: target.binding.source_name,
      source_hash: target.binding.source_hash,
      params: { temperature: target.binding.temperature },
      effective_hash: target.binding.effective_hash,
    })
    if (!isGuiTarget(source)) return { status: 'unavailable' }
    return {
      status: 'resolved',
      target: {
        ...source, target_registry_name: target.binding.source_name,
        capabilities: target.binding.capabilities ?? source.capabilities,
        binding: target.binding,
      },
    }
  }
  if (target.target_registry_name) {
    try {
      const namedTarget = await targetsApi.getTarget(target.target_registry_name)
      if (
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the registry response is runtime-validated before its declared shape is trusted
        typeof namedTarget?.identifier?.hash === 'string'
        && targetIdentifierHash(namedTarget) === target.identifier_hash
      ) {
        return isGuiTarget(namedTarget)
          ? {
            status: 'resolved' as const,
            target: target.capabilities
              ? {
                ...namedTarget, capabilities: target.capabilities,
                supports_history_replay: target.supports_history_replay ?? namedTarget.supports_history_replay,
              }
              : namedTarget,
          }
          : { status: 'unavailable' }
      }
    } catch (error) {
      if (toApiError(error).status !== 404) throw error
    }
  }

  const resolution = resolveTargetByIdentifierHash(target.identifier_hash, await listRegisteredTargets())
  return resolution.status === 'resolved' && target.capabilities
    ? {
      ...resolution,
      target: {
        ...resolution.target, capabilities: target.capabilities,
        supports_history_replay: target.supports_history_replay ?? resolution.target.supports_history_replay,
      },
    }
    : resolution
}

export function useAttackTargetResolution({
  attackId,
  attackLoadSequence,
  attackTarget,
  attackTargetSource,
  createdTarget,
  targetUnbound = false,
  createdTargetGeneration,
}: UseAttackTargetResolutionOptions): UseAttackTargetResolutionResult {
  const { generation, ready } = useRuntime()
  const useCreatedTarget = attackTargetSource === 'created'
    && createdTargetGeneration === generation
    && Boolean(createdTarget)
  const [registryResolution, setRegistryResolution] = useState<RegistryResolution>({
    attackId: null,
    attackLoadSequence: 0,
    generation,
    status: 'idle',
  })
  const [resolutionAttempt, setResolutionAttempt] = useState(0)

  useEffect(() => {
    if (!ready || !attackId || !hasCompleteIdentifier(attackTarget) || !isGuiTargetType(attackTarget.target_type)) return
    if (useCreatedTarget) return

    let cancelled = false
    const resolveTarget = async (): Promise<void> => {
      try {
        const resolution = await resolvePersistedTarget(attackTarget)
        if (cancelled) return

        if (resolution.status === 'resolved') {
          setRegistryResolution({
            attackId,
            attackLoadSequence,
            generation,
            status: 'resolved',
            target: resolution.target,
          })
          return
        }
        setRegistryResolution({ attackId, attackLoadSequence, generation, status: resolution.status })
      } catch {
        if (cancelled) return
        setRegistryResolution({ attackId, attackLoadSequence, generation, status: 'error' })
      }
    }

    void resolveTarget()
    return () => {
      cancelled = true
    }
  }, [attackId, attackLoadSequence, attackTarget, resolutionAttempt, generation, ready, useCreatedTarget])

  const getResolutionStatus = (): AttackTargetResolutionStatus => {
    if (!attackId) return 'idle'
    if (targetUnbound && !attackTarget) return 'unbound'
    if (attackTarget && !isGuiTargetType(attackTarget.target_type)) return 'unavailable'
    if (!hasCompleteIdentifier(attackTarget)) return 'legacy'
    if (useCreatedTarget) {
      return createdTarget && isGuiTarget(createdTarget) && targetIdentifierHash(createdTarget) === attackTarget.identifier_hash
        ? 'resolved'
        : 'unavailable'
    }
    if (
      registryResolution.attackId !== attackId
      || registryResolution.attackLoadSequence !== attackLoadSequence
      || registryResolution.generation !== generation
    ) return 'loading'
    return registryResolution.status
  }
  const resolutionStatus = getResolutionStatus()
  const activeTarget = resolutionStatus === 'resolved'
    ? (useCreatedTarget ? createdTarget : registryResolution.target) ?? null
    : null

  const retryResolution = useCallback((): void => {
    setRegistryResolution({ attackId: null, attackLoadSequence: 0, generation, status: 'idle' })
    setResolutionAttempt((attempt) => attempt + 1)
  }, [generation])

  return {
    activeTarget,
    resolutionStatus,
    retryResolution,
  }
}

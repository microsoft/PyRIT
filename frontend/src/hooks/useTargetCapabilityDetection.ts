import { useCallback, useEffect, useRef, useState } from 'react'
import { targetsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import { listRegisteredTargets } from '@/services/targetRegistry'
import type { TargetInstance } from '@/types'
import { sameTarget } from '@/utils/targetIdentity'

export const TARGET_DETECTION_POLL_INTERVAL_MS = 2_000

const STATE_LABELS = { waiting: 'Waiting', checking: 'Checking...' } as const

interface DetectionResult {
  state: 'Waiting' | 'Checking...' | 'Saved' | 'Failed'
  /** True when it was started on this page, false when it was already running, for example since PyRIT started. */
  requested: boolean
  error?: string
}

interface DetectionState {
  generation: string
  results: Record<string, DetectionResult>
  detectedTargets: Record<string, TargetInstance>
}

interface PendingDetection {
  target: TargetInstance
  requested: boolean
}

interface Lifetime {
  generation: string
  valid: boolean
  polling: boolean
  pending: Map<string, PendingDetection>
  /** Loaded targets already followed. A list can keep one, with its old state, after its detection has finished. */
  followed: WeakSet<TargetInstance>
}

export interface TargetCapabilityDetection {
  /** True while a detection started on this page is unfinished. */
  running: boolean
  results: Record<string, DetectionResult>
  detectedTargets: Record<string, TargetInstance>
  start: (targets: TargetInstance[]) => Promise<void>
  /** Shows the detections that loaded targets say are waiting or running, until they finish. */
  follow: (targets: TargetInstance[]) => void
}

function isUnfinished(result: DetectionResult): boolean {
  return result.state === 'Waiting' || result.state === 'Checking...'
}

function emptyState(generation: string): DetectionState {
  return { generation, results: {}, detectedTargets: {} }
}

function newLifetime(generation: string): Lifetime {
  return { generation, valid: true, polling: false, pending: new Map(), followed: new WeakSet() }
}

/** Starts capability detections, which run on the server, and follows them until they finish. */
export function useTargetCapabilityDetection({
  generation,
  onTargetDetected,
}: {
  generation: string
  /** Called after each success. `requested` is false for a detection that wasn't started on this page. */
  onTargetDetected?: (updated: TargetInstance, previous: TargetInstance, requested: boolean) => void
}): TargetCapabilityDetection {
  const [state, setState] = useState<DetectionState>(() => emptyState(generation))
  const active = useRef<Lifetime>(newLifetime(generation))
  const callback = useRef(onTargetDetected)
  useEffect(() => { callback.current = onTargetDetected }, [onTargetDetected])
  useEffect(() => {
    const lifetime = newLifetime(generation)
    active.current = lifetime
    return () => { lifetime.valid = false }
  }, [generation])

  const setResult = useCallback((
    lifetime: Lifetime, name: string, result: DetectionResult, detected?: TargetInstance,
  ): void => {
    setState((previous) => {
      const current = previous.generation === lifetime.generation ? previous : emptyState(lifetime.generation)
      // Only the page that started a detection says how it ended. Elsewhere, the target already shows that.
      const shown = result.requested || isUnfinished(result)
      return {
        ...current,
        results: shown
          ? { ...current.results, [name]: result }
          : Object.fromEntries(Object.entries(current.results).filter(([other]) => other !== name)),
        detectedTargets: detected ? { ...current.detectedTargets, [name]: detected } : current.detectedTargets,
      }
    })
  }, [])

  /** Shows what the server now says about a detection, and stops following it once it has finished. */
  const report = useCallback((
    lifetime: Lifetime, detection: PendingDetection, current: TargetInstance | undefined,
  ): void => {
    const { target, requested } = detection
    const name = target.target_registry_name
    if (current?.capability_detection_state) {
      lifetime.pending.set(name, detection)
      setResult(lifetime, name, { state: STATE_LABELS[current.capability_detection_state], requested })
      return
    }
    lifetime.pending.delete(name)
    if (current?.capability_detection_error && sameTarget(current, target)) {
      setResult(lifetime, name, { state: 'Failed', requested, error: current.capability_detection_error }, current)
    } else if (!current?.capabilities_detected || !sameTarget(current, target)) {
      // A replacement can have the same identity, so only the server can tell that it wasn't detected.
      setResult(lifetime, name, { state: 'Failed', requested, error: 'The target was deleted or replaced.' })
    } else {
      callback.current?.(current, target, requested)
      setResult(lifetime, name, { state: 'Saved', requested }, current)
    }
  }, [setResult])

  const poll = useCallback(async (lifetime: Lifetime): Promise<void> => {
    if (lifetime.polling) return
    lifetime.polling = true
    while (lifetime.pending.size > 0) {
      const asked = [...lifetime.pending]
      try {
        const registered = new Map(
          (await listRegisteredTargets()).map((target) => [target.target_registry_name, target]),
        )
        if (!lifetime.valid) return
        for (const [name, detection] of asked) {
          // One that started after this request was sent isn't in its response yet.
          if (lifetime.pending.get(name) === detection) report(lifetime, detection, registered.get(name))
        }
      } catch {
        // The detections continue on the server, and the connection banner reports an outage, so ask again.
      }
      if (lifetime.pending.size > 0) {
        await new Promise((resolve) => setTimeout(resolve, TARGET_DETECTION_POLL_INTERVAL_MS))
      }
      if (!lifetime.valid) return
    }
    lifetime.polling = false
  }, [report])

  const start = useCallback(async (targets: TargetInstance[]): Promise<void> => {
    const lifetime = active.current
    // Round robins go last, so they use the results of their inner targets instead of checking those again.
    const batch = [...targets].sort(
      (first, second) => Number(Boolean(first.inner_targets?.length)) - Number(Boolean(second.inner_targets?.length)),
    )
    setState((previous) => {
      const current = previous.generation === lifetime.generation ? previous : emptyState(lifetime.generation)
      return {
        ...current,
        results: Object.fromEntries([
          ...Object.entries(current.results).filter(([, result]) => isUnfinished(result)),
          ...batch.map((target): [string, DetectionResult] => [
            target.target_registry_name, { state: 'Waiting', requested: true },
          ]),
        ]),
      }
    })
    for (const target of batch) {
      try {
        const started = await targetsApi.detectCapabilities(target)
        if (!lifetime.valid) return
        report(lifetime, { target, requested: true }, started)
      } catch (error: unknown) {
        if (!lifetime.valid) return
        lifetime.pending.delete(target.target_registry_name)
        setResult(lifetime, target.target_registry_name, {
          state: 'Failed', requested: true, error: toApiError(error).detail,
        })
      }
    }
    await poll(lifetime)
  }, [poll, report, setResult])

  const follow = useCallback((targets: TargetInstance[]): void => {
    const lifetime = active.current
    for (const target of targets) {
      if (!target.capability_detection_state || lifetime.followed.has(target)) continue
      lifetime.followed.add(target)
      if (!lifetime.pending.has(target.target_registry_name)) report(lifetime, { target, requested: false }, target)
    }
    void poll(lifetime)
  }, [poll, report])

  const { results, detectedTargets } = state.generation === generation ? state : emptyState(generation)
  const running = Object.values(results).some((result) => result.requested && isUnfinished(result))
  return { running, results, detectedTargets, start, follow }
}

import { useState, useEffect, useCallback, useRef } from 'react'
import {
  tokens,
  Text,
  Button,
  Link,
  MessageBar,
  MessageBarBody,
  Spinner,
  useRestoreFocusTarget,
} from '@fluentui/react-components'
import { AddRegular } from '@fluentui/react-icons'
import ContextualHelpLabel from '@/components/ContextualHelpLabel'
import { useRuntime } from '@/hooks/useRuntime'
import type { TargetCapabilityDetection } from '@/hooks/useTargetCapabilityDetection'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useFocusFallback } from '@/hooks/useFocusFallback'
import { toApiError } from '@/services/errors'
import { listRegisteredTargets } from '@/services/targetRegistry'
import type { TargetInstance } from '@/types'
import { fluentRef } from '@/utils/fluentRef'
import { sameTarget } from '@/utils/targetIdentity'
import CreateTargetDialog from './CreateTargetDialog'
import TargetTable from './TargetTable'
import { useTargetConfigStyles } from './TargetConfig.styles'

interface TargetConfigProps {
  detection: TargetCapabilityDetection
  defaultAdversarialTarget: TargetInstance | null
  onSetDefaultAdversarialTarget: (target: TargetInstance | null) => void
  onTargetsLoaded?: (targets: TargetInstance[]) => void
}

function mergeDetectedTargets(
  targets: TargetInstance[],
  detectedTargets: TargetCapabilityDetection['detectedTargets'],
  loadedDetectedTargets: TargetCapabilityDetection['detectedTargets'],
): TargetInstance[] {
  return targets.map((target) => {
    const updated = detectedTargets[target.target_registry_name]
    return updated && updated !== loadedDetectedTargets[target.target_registry_name] && sameTarget(updated, target)
      ? updated : target
  })
}

export default function TargetConfig({
  detection,
  defaultAdversarialTarget,
  onSetDefaultAdversarialTarget,
  onTargetsLoaded,
}: TargetConfigProps) {
  const { generation, ready } = useRuntime()
  const styles = useTargetConfigStyles()
  const [loaded, setLoaded] = useState<{
    targets: TargetInstance[]
    detectedTargets: TargetCapabilityDetection['detectedTargets']
  }>({ targets: [], detectedTargets: detection.detectedTargets })
  const targets = mergeDetectedTargets(loaded.targets, detection.detectedTargets, loaded.detectedTargets)
  const [hasShownTargets, setHasShownTargets] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [dialogOpen, setDialogOpen] = useState(false)
  const [edited, setEdited] = useState<{ name: string; button: HTMLButtonElement } | null>(null)
  const detecting = detection.running
  const detectionRef = useRef(detection)
  useEffect(() => { detectionRef.current = detection }, [detection])
  const pending = useRef(false)
  const [refetchCount, setRefetchCount] = useState(0)
  const restoreFocusTarget = useRestoreFocusTarget()
  const newTargetButton = useRef<HTMLButtonElement>(null)
  // Which button gets the keyboard once a dialog has closed: New Target unless one is given that's still on the page.
  const [focusRestore, setFocusRestore] = useState<{ button: HTMLButtonElement | null } | null>(null)
  const watchFocus = useFocusFallback(loaded, newTargetButton)

  // Retry fetching targets a few times with backoff. The Vite dev proxy
  // returns 502 while the backend is still starting, so a single failed
  // request on initial page load would show a confusing error to the user.
  useEffect(() => {
    if (!ready) return
    const maxRetries = 3
    let cancelled = false
    pending.current = true

    const attempt = async (n: number): Promise<void> => {
      try {
        const detectedBeforeFetch = detectionRef.current.detectedTargets
        const registered = await listRegisteredTargets()
        if (cancelled) return
        const currentDetection = detectionRef.current
        const items = mergeDetectedTargets(registered, currentDetection.detectedTargets, detectedBeforeFetch)
        setLoaded({ targets: items, detectedTargets: currentDetection.detectedTargets })
        if (items.length > 0) setHasShownTargets(true)
        setError(null)
        setLoading(false)
        pending.current = false
        onTargetsLoaded?.(items)
      } catch (err) {
        if (cancelled) return
        if (n < maxRetries) {
          await new Promise(r => setTimeout(r, (n + 1) * 1000))
          // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the effect cleanup sets cancelled during the await; TS narrowing cannot see assignments from other closures
          if (cancelled) return
          return attempt(n + 1)
        }
        setError(toApiError(err).detail)
        setLoading(false)
        pending.current = false
      }
    }

    void attempt(0)
    return () => {
      cancelled = true
      pending.current = false
    }
  }, [refetchCount, generation, ready, onTargetsLoaded])

  const fetchTargets = useCallback(() => {
    setRefetchCount(c => c + 1)
  }, [])
  useAutoRefresh(() => { if (!pending.current) fetchTargets() }, ready && !loading && !detecting)

  useEffect(() => {
    if (!focusRestore) return
    const button = focusRestore.button?.isConnected ? focusRestore.button : newTargetButton.current
    button?.focus()
  }, [focusRestore])

  const closeEdit = () => {
    setFocusRestore({ button: edited?.button ?? null })
    setEdited(null)
  }

  const handleTargetDeleted = useCallback(() => {
    // The deleted target's row is about to unmount, so focus goes to New Target.
    setFocusRestore({ button: null })
    fetchTargets()
  }, [fetchTargets])

  const handleTargetCreated = useCallback(() => {
    setDialogOpen(false)
    fetchTargets()
  }, [fetchTargets])

  return (
    <div className={styles.root} data-testid="target-config">
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          <Text as="h1" aria-label="Target Registry" size={600} weight="semibold">
            <ContextualHelpLabel term="Target Registry" labelProps={{ weight: 'semibold' }}>
              Named model or endpoint connections that send prompts and return responses. Targets can be used by attacks, scorers, and converters.
            </ContextualHelpLabel>
          </Text>
          <Text size={300} style={{ color: tokens.colorNeutralForeground3 }}>
            Manage targets and choose an adversarial default. A new default doesn&apos;t change existing chats and runs.
          </Text>
        </div>
        <div className={styles.headerActions}>
          <Button
            {...restoreFocusTarget}
            ref={fluentRef(newTargetButton)}
            className={styles.headerAction}
            appearance="primary"
            icon={<AddRegular />}
            onClick={() => setDialogOpen(true)}
            disabled={detecting}
          >
            New Target
          </Button>
        </div>
      </div>

      {loading && (
        <div className={styles.loadingState}>
          <Spinner label="Loading targets..." />
        </div>
      )}

      {error && (
        <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>
      )}

      {!loading && !error && targets.length === 0 && (
        <div className={styles.emptyState}>
          <Text size={500} weight="semibold">No Targets Configured</Text>
          <Text size={300} style={{ color: tokens.colorNeutralForeground3 }}>
            Add a target manually, or configure an initializer in your <code>~/.pyrit/.pyrit_conf</code> file
            to auto-populate targets from your <code>.env</code> and <code>.env.local</code> files.
            For example, add <code>target</code> to the <code>initializers</code> list to register
            available prompt targets automatically. See the{' '}
            <Link
              href="https://github.com/microsoft/PyRIT/blob/main/.pyrit_conf_example"
              target="_blank"
              rel="noopener noreferrer"
              inline
            >
              .pyrit_conf_example
            </Link>{' '}
            for details.
          </Text>
          <Button
            className={styles.touchTarget}
            appearance="primary"
            icon={<AddRegular />}
            onClick={() => setDialogOpen(true)}
          >
            Create First Target
          </Button>
        </div>
      )}

      {!loading && (hasShownTargets || targets.length > 0) && (
        <TargetTable
          generation={generation}
          targets={targets}
          defaultAdversarialTarget={defaultAdversarialTarget}
          onSetDefaultAdversarialTarget={onSetDefaultAdversarialTarget}
          onTargetDeleted={handleTargetDeleted}
          onEditTarget={(name, button) => { setEdited({ name, button }) }}
          detection={detection}
        />
      )}

      <CreateTargetDialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        job={{ kind: 'create', onCreated: handleTargetCreated }}
        existingTargets={targets}
      />
      {edited && (
        <CreateTargetDialog
          open
          onClose={closeEdit}
          job={{
            kind: 'saved',
            name: edited.name,
            onSaved: () => {
              closeEdit()
              watchFocus()
              fetchTargets()
            },
          }}
          existingTargets={targets}
        />
      )}
    </div>
  )
}

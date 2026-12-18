import { useCallback, useEffect, useRef, useState } from 'react'

import {
  Button,
  MessageBar,
  MessageBarBody,
  Text,
} from '@fluentui/react-components'

import ConfirmDialog from '@/components/ConfirmDialog'
import { configurationApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import { fluentRef } from '@/utils/fluentRef'
import type { RuntimeStatus } from '@/types'

import { useReinitializeStyles } from './Reinitialize.styles'
import RestoreFailures from './RestoreFailures'

interface ReinitializeProps {
  version: string
  hasUnsavedChanges: boolean
  liveReinitializationEnabled: boolean
}

const POLL_INTERVAL_MS = 1_000

export default function Reinitialize({
  version,
  hasUnsavedChanges,
  liveReinitializationEnabled,
}: ReinitializeProps) {
  const styles = useReinitializeStyles()
  const sectionRef = useRef<HTMLElement>(null)
  const reinitializeRef = useRef<HTMLButtonElement>(null)
  // Once no listed entry is left to delete, Reinitialize PyRIT finishes recovering, so the keyboard goes there, or to
  // this section while Reinitialize can't be used yet.
  const focusAfterLastDelete = useCallback(() => {
    const reinitialize = reinitializeRef.current
    if (reinitialize && !reinitialize.disabled) reinitialize.focus()
    else sectionRef.current?.focus()
  }, [])
  const [status, setStatus] = useState<RuntimeStatus | null>(null)
  const [pollError, setPollError] = useState<string | null>(null)
  const [applyError, setApplyError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [showConfirmation, setShowConfirmation] = useState(false)
  const [showRuntimeStatus, setShowRuntimeStatus] = useState(false)

  useEffect(() => {
    let cancelled = false
    let polling = false
    const refresh = async (): Promise<void> => {
      if (polling) return
      polling = true
      try {
        const response = await configurationApi.getRuntimeStatus()
        if (!cancelled) {
          setStatus(response)
          setPollError(null)
        }
      } catch (reason) {
        if (!cancelled) setPollError(toApiError(reason).detail)
      } finally {
        polling = false
      }
    }
    void refresh()
    const timer = setInterval(() => { void refresh() }, POLL_INTERVAL_MS)
    return () => { cancelled = true; clearInterval(timer) }
  }, [])

  const apply = async (): Promise<void> => {
    if (hasUnsavedChanges || !liveReinitializationEnabled) return
    setSubmitting(true)
    setApplyError(null)
    setShowConfirmation(false)
    setShowRuntimeStatus(true)
    try {
      setStatus(await configurationApi.reinitialize(version))
    } catch (reason) {
      setApplyError(toApiError(reason).detail)
    } finally {
      setSubmitting(false)
    }
  }

  const statusIsError = status?.state === 'failed'
    || status?.state === 'restart-required'
    || status?.outcome === 'busy'
    || status?.outcome === 'invalid-configuration'

  return (
    <section ref={sectionRef} tabIndex={-1} aria-label="Reinitialize PyRIT" className={styles.root}>
      {status && (showRuntimeStatus || statusIsError || !status.enabled) && (
        // Multiline, since a status message such as a restore failure can be long and change after the bar lays out.
        <MessageBar intent={statusIsError ? 'error' : 'info'} layout="multiline">
          <MessageBarBody>
            Runtime: {status.state}. {status.message}
            {!status.enabled && ' Reinitialization requires one backend worker and one replica.'}
          </MessageBarBody>
        </MessageBar>
      )}
      {status?.restore_failures && status.restore_failures.length > 0 && (
        <RestoreFailures failures={status.restore_failures} onLastDeleted={focusAfterLastDelete} />
      )}
      {pollError && <MessageBar intent="error"><MessageBarBody>{pollError}</MessageBarBody></MessageBar>}
      {applyError && <MessageBar intent="error"><MessageBarBody>{applyError}</MessageBarBody></MessageBar>}
      {hasUnsavedChanges && <Text>Save or explicitly discard unsaved edits before reinitializing.</Text>}
      {!liveReinitializationEnabled && (
        <Text>Set <code>enable_live_reinitialization: true</code> in the saved configuration to enable this action.</Text>
      )}
      <Button
        ref={fluentRef(reinitializeRef)}
        disabled={
          !status?.enabled
          || status.applying
          || status.state === 'restart-required'
          || submitting
          || hasUnsavedChanges
          || !liveReinitializationEnabled
          || !version
        }
        onClick={() => setShowConfirmation(true)}
      >
        Reinitialize PyRIT
      </Button>
      <ConfirmDialog
        open={showConfirmation}
        title="Reinitialize PyRIT for all users?"
        confirmLabel="Reinitialize PyRIT"
        cancelLabel="Cancel"
        onConfirm={() => { void apply() }}
        onCancel={() => setShowConfirmation(false)}
      >
        <p>PyRIT will apply the saved configuration, environment sources, scripts, and initializers.
          Unsaved editor changes are not included.</p>
        <p>The runtime must be idle. If work is active, wait for it to finish or cancel it with its existing controls,
          then retry. Runtime-only components will be reset, but memory and completed history are preserved.</p>
        <p>If initialization fails after replacement starts, restart the backend. Initializer side effects cannot be
          rolled back.</p>
      </ConfirmDialog>
    </section>
  )
}

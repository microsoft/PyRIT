import { useCallback, useEffect, useRef, useState } from 'react'

import {
  Button,
  Field,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  Spinner,
  Tab,
  TabList,
  Text,
} from '@fluentui/react-components'
import type { SelectTabData, SelectTabEvent } from '@fluentui/react-components'
import { DismissRegular, SaveRegular } from '@fluentui/react-icons'
import { useBeforeUnload, useBlocker, useSearchParams, type BlockerFunction } from 'react-router'

import { configurationApi } from '@/services/api'
import { useRuntime } from '@/hooks/useRuntime'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { toApiError } from '@/services/errors'
import ConfirmDialog from '@/components/ConfirmDialog'
import EditorWorkspace from '@/components/EditorWorkspace'
import Initializers from '@/components/Initializers/Initializers'

import { useConfigurationStyles } from './Configuration.styles'
import CustomInitializerFiles from './CustomInitializerFiles'
import EnvironmentFiles from './EnvironmentFiles'
import YamlEditor from './YamlEditor'
import Reinitialize from './Reinitialize'

interface StatusMessage {
  intent: 'success' | 'error' | 'warning'
  text: string
  saveConflict?: boolean
}

type ConfigurationTab = 'configuration' | 'environment' | 'initializers' | 'custom-initializers'

function isConfigurationTab(value: unknown): value is ConfigurationTab {
  return value === 'configuration'
    || value === 'environment'
    || value === 'initializers'
    || value === 'custom-initializers'
}

function configurationTabFromSearchParams(searchParams: URLSearchParams): ConfigurationTab {
  const tab = searchParams.get('tab')
  return isConfigurationTab(tab) ? tab : 'configuration'
}

export default function Configuration() {
  const { generation } = useRuntime()
  const styles = useConfigurationStyles()
  const [searchParams, setSearchParams] = useSearchParams()
  const [content, setContent] = useState('')
  const [savedContent, setSavedContent] = useState('')
  const [source, setSource] = useState('')
  const [version, setVersion] = useState('')
  const [liveReinitializationEnabled, setLiveReinitializationEnabled] = useState(false)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [recovering, setRecovering] = useState(false)
  const [confirmRecovery, setConfirmRecovery] = useState(false)
  const recoveryPending = useRef(false)
  const recoveryEpoch = useRef(0)
  const [reloadCount, setReloadCount] = useState(0)
  const loadedSnapshot = useRef<{ generation: string; reloadCount: number } | null>(null)
  const [statusMessage, setStatusMessage] = useState<StatusMessage | null>(null)
  const [readError, setReadError] = useState<string | null>(null)
  const [environmentHasUnsavedChanges, setEnvironmentHasUnsavedChanges] = useState(false)
  const [environmentSaving, setEnvironmentSaving] = useState(false)
  const pending = useRef(false)
  const editRevision = useRef(0)
  const selectedTab = configurationTabFromSearchParams(searchParams)
  const configurationHasUnsavedChanges = content !== savedContent
  const environmentIsDirty = selectedTab === 'environment' && environmentHasUnsavedChanges
  const hasUnsavedChanges = configurationHasUnsavedChanges || environmentIsDirty
  const saveInFlight = environmentIsDirty ? environmentSaving : saving
  const shouldBlockNavigation = useCallback<BlockerFunction>(({ currentLocation, nextLocation }) =>
    environmentIsDirty || (configurationHasUnsavedChanges
      && (selectedTab === 'configuration' || currentLocation.pathname !== nextLocation.pathname)),
  [configurationHasUnsavedChanges, environmentIsDirty, selectedTab])
  const blocker = useBlocker(shouldBlockNavigation)

  useEffect(() => {
    if (blocker.state === 'blocked' && !hasUnsavedChanges) {
      blocker.reset()
    }
  }, [blocker, hasUnsavedChanges])

  useBeforeUnload(useCallback((event: BeforeUnloadEvent): void => {
    if (hasUnsavedChanges) {
      event.preventDefault()
      event.returnValue = ''
    }
  }, [hasUnsavedChanges]))

  useEffect(() => () => { recoveryEpoch.current++ }, [generation])

  useEffect(() => {
    if (configurationHasUnsavedChanges || environmentHasUnsavedChanges || saving || recovering) return
    if (loadedSnapshot.current?.generation === generation && loadedSnapshot.current.reloadCount === reloadCount) return
    let cancelled = false
    pending.current = true
    const revision = editRevision.current

    const loadContentAsync = async (): Promise<void> => {
      try {
        const response = await configurationApi.getContent()
        if (!cancelled && editRevision.current === revision) {
          loadedSnapshot.current = { generation, reloadCount }
          setReadError(null)
          setContent(response.content)
          setSavedContent(response.content)
          setSource(response.source)
          setVersion(response.version)
          setLiveReinitializationEnabled(response.live_reinitialization_enabled)
        }
      } catch (error) {
        if (!cancelled) {
          setReadError(toApiError(error).detail)
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
          pending.current = false
        }
      }
    }

    void loadContentAsync()
    return () => {
      cancelled = true
      pending.current = false
    }
  }, [reloadCount, generation, configurationHasUnsavedChanges, environmentHasUnsavedChanges, saving, recovering])

  useAutoRefresh(() => {
    if (!pending.current) setReloadCount((count: number) => count + 1)
  }, selectedTab === 'configuration' && !loading && !saving && !recovering
    && !configurationHasUnsavedChanges && !environmentHasUnsavedChanges)

  const handleSave = async (): Promise<void> => {
    editRevision.current++
    setSaving(true)
    setStatusMessage(null)
    try {
      const response = await configurationApi.updateContent({ content, version })
      setContent(response.content)
      setSavedContent(response.content)
      setSource(response.source)
      setVersion(response.version)
      setLiveReinitializationEnabled(response.live_reinitialization_enabled)
      setStatusMessage({
        intent: 'success',
        text: 'Configuration saved. Reinitialize PyRIT to apply these changes.',
      })
    } catch (error) {
      const failure = toApiError(error)
      setStatusMessage({ intent: 'error', text: failure.detail, saveConflict: failure.status === 409 })
    } finally {
      setSaving(false)
    }
  }

  const handleRecovery = async (): Promise<void> => {
    if (!statusMessage?.saveConflict || recoveryPending.current) return
    recoveryPending.current = true
    setConfirmRecovery(false)
    setRecovering(true)
    const revision = ++editRevision.current
    const epoch = recoveryEpoch.current
    try {
      const response = await configurationApi.getContent()
      if (epoch !== recoveryEpoch.current || revision !== editRevision.current) return
      loadedSnapshot.current = { generation, reloadCount }
      setContent(response.content)
      setSavedContent(response.content)
      setSource(response.source)
      setVersion(response.version)
      setLiveReinitializationEnabled(response.live_reinitialization_enabled)
      setStatusMessage(null)
      setReadError(null)
    } catch (error) {
      if (epoch === recoveryEpoch.current && revision === editRevision.current) {
        setStatusMessage({ intent: 'error', text: toApiError(error).detail, saveConflict: true })
      }
    } finally {
      recoveryPending.current = false
      setRecovering(false)
    }
  }

  const handleTabSelect = (_: SelectTabEvent, data: SelectTabData): void => {
    if (!isConfigurationTab(data.value) || data.value === selectedTab) {
      return
    }

    const nextSearchParams = new URLSearchParams(searchParams)
    if (data.value === 'configuration') {
      nextSearchParams.delete('tab')
    } else {
      nextSearchParams.set('tab', data.value)
    }
    setSearchParams(nextSearchParams)
  }

  const handleConfirmLeave = (): void => {
    // A save in flight is already sending the draft, so the draft stays: if that save fails,
    // the operator finds their edits on this tab instead of a reverted editor.
    if (selectedTab === 'configuration' && !saving) {
      setContent(savedContent)
    }
    if (blocker.state === 'blocked') {
      blocker.proceed()
    }
  }

  const handleKeepEditing = (): void => {
    if (blocker.state === 'blocked') {
      blocker.reset()
    }
  }

  return (
    <div className={styles.root}>
      <div className={styles.header}>
        <Text as="h1" size={600} weight="semibold">Configuration</Text>
      </div>
      <Reinitialize
        version={version}
        hasUnsavedChanges={configurationHasUnsavedChanges || environmentHasUnsavedChanges || saving || recovering}
        liveReinitializationEnabled={liveReinitializationEnabled}
      />

      <TabList className={styles.tabs} selectedValue={selectedTab} onTabSelect={handleTabSelect}>
        <Tab value="configuration">PyRIT Configuration</Tab>
        <Tab value="environment">Environment &amp; Secrets</Tab>
        <Tab value="initializers">Initializers</Tab>
        <Tab value="custom-initializers">Custom Initializers</Tab>
      </TabList>

      {selectedTab === 'configuration' && statusMessage && (
        <MessageBar intent={statusMessage.intent} className={styles.message}>
          <MessageBarBody>{statusMessage.text}</MessageBarBody>
          <MessageBarActions>
            {statusMessage.saveConflict && (
              <Button className={styles.action} disabled={saving || recovering}
                onClick={() => setConfirmRecovery(true)}>Reload from disk</Button>
            )}
            <Button appearance="subtle" className={styles.noticeDismiss} icon={<DismissRegular />}
              aria-label="Dismiss notification" disabled={recovering} onClick={() => setStatusMessage(null)} />
          </MessageBarActions>
        </MessageBar>
      )}
      {selectedTab === 'configuration' && readError && (
        <MessageBar intent="error" className={styles.message}>
          <MessageBarBody>{readError}</MessageBarBody>
        </MessageBar>
      )}

      {selectedTab === 'custom-initializers' ? (
        <CustomInitializerFiles />
      ) : selectedTab === 'initializers' ? (
        <Initializers />
      ) : selectedTab === 'environment' ? (
        <EnvironmentFiles
          onUnsavedChangesChange={setEnvironmentHasUnsavedChanges}
          onSavingChange={setEnvironmentSaving}
        />
      ) : loading ? (
        <div className={styles.loadingState}>
          <Spinner label="Loading PyRIT configuration..." />
        </div>
      ) : (
        <EditorWorkspace
          items={[{ id: 'configuration', label: '.pyrit_conf', secondaryText: source }]}
          selectedId="configuration"
          navigationLabel="Configuration files"
          emptyMessage="Configuration file is unavailable."
          description="Edit YAML configuration loaded when PyRIT starts."
          actions={(
            <div className={styles.actions}>
              <Button
                appearance="primary"
                className={styles.action}
                icon={<SaveRegular />}
                disabled={loading || saving || recovering || !configurationHasUnsavedChanges}
                onClick={() => void handleSave()}
              >
                {saving ? 'Saving...' : 'Save'}
              </Button>
            </div>
          )}
        >
          <Field
            className={styles.editorField}
            label={source}
            hint={hasUnsavedChanges ? 'Unsaved changes' : 'Changes take effect after Reinitialize PyRIT.'}
          >
            <YamlEditor
              value={content}
              disabled={saving || recovering}
              onChange={(next: string) => { editRevision.current++; setContent(next) }}
            />
          </Field>
        </EditorWorkspace>
      )}
      <ConfirmDialog
        open={blocker.state === 'blocked'}
        title={saveInFlight ? 'Leave while saving?' : 'Discard unsaved changes?'}
        confirmLabel={saveInFlight ? 'Leave' : 'Discard changes'}
        cancelLabel={saveInFlight ? 'Stay' : 'Keep editing'}
        onConfirm={handleConfirmLeave}
        onCancel={handleKeepEditing}
      >
        {environmentIsDirty && environmentSaving
          ? 'The save is still running and continues after you leave. If it fails, you will not see it here, and the draft does not stay on this tab.'
          : saveInFlight
            ? 'The save is still running and continues after you leave. You will only be told about a failure on the PyRIT Configuration tab.'
            : 'Your unsaved configuration changes will be lost if you continue.'}
      </ConfirmDialog>
      <ConfirmDialog
        open={confirmRecovery}
        title="Reload from disk?"
        confirmLabel="Discard and reload"
        cancelLabel="Keep editing"
        onConfirm={() => { void handleRecovery() }}
        onCancel={() => setConfirmRecovery(false)}
      >
        Discard unsaved changes in this file and load its current content from disk.
      </ConfirmDialog>
    </div>
  )
}

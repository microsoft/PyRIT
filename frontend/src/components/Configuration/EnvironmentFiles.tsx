import { useEffect, useRef, useState } from 'react'

import { Button, Field, MessageBar, MessageBarActions, MessageBarBody, Spinner } from '@fluentui/react-components'
import { DismissRegular, SaveRegular } from '@fluentui/react-icons'

import { configurationApi } from '@/services/api'
import { useRuntime } from '@/hooks/useRuntime'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { toApiError } from '@/services/errors'
import type { EnvironmentFileContent } from '@/types'
import ConfirmDialog from '@/components/ConfirmDialog'
import EditorWorkspace from '@/components/EditorWorkspace'

import { useConfigurationStyles } from './Configuration.styles'
import DotenvEditor from './DotenvEditor'

interface StatusMessage {
  intent: 'success' | 'error'
  text: string
  conflictFileId?: string | undefined
}

interface EnvironmentFilesProps {
  onUnsavedChangesChange: (hasUnsavedChanges: boolean) => void
  /** Reports whether a file save is running, so the page can describe leaving during one. */
  onSavingChange: (saving: boolean) => void
}

export default function EnvironmentFiles({
  onUnsavedChangesChange,
  onSavingChange,
}: EnvironmentFilesProps) {
  const styles = useConfigurationStyles()
  const { generation } = useRuntime()
  const [files, setFiles] = useState<EnvironmentFileContent[]>([])
  const [savedContents, setSavedContents] = useState<Record<string, string>>({})
  const [loadedIds, setLoadedIds] = useState<Set<string>>(() => new Set())
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [hasLoadedFiles, setHasLoadedFiles] = useState(false)
  const [loadingContent, setLoadingContent] = useState(false)
  const [saving, setSaving] = useState(false)
  const [recovering, setRecovering] = useState(false)
  const [recoveryFileId, setRecoveryFileId] = useState<string | null>(null)
  const recoveryPending = useRef(false)
  const recoveryEpoch = useRef(0)
  const [reloadCount, setReloadCount] = useState(0)
  const [statusMessage, setStatusMessage] = useState<StatusMessage | null>(null)
  const [readError, setReadError] = useState<string | null>(null)
  const loadedSnapshot = useRef<{ generation: string; reloadCount: number } | null>(null)
  const pending = useRef(false)
  const editRevision = useRef(0)
  const hasUnsavedChanges = files.some((file) =>
    loadedIds.has(file.id) && file.content !== savedContents[file.id],
  )

  useEffect(() => () => { recoveryEpoch.current++ }, [generation, selectedId])

  // The drafts leave with this editor, so the page must not go on guarding them once it closes.
  useEffect(() => () => onUnsavedChangesChange(false), [onUnsavedChangesChange])

  useEffect(() => {
    if (hasUnsavedChanges || saving || recovering) return
    if (loadedSnapshot.current?.generation === generation && loadedSnapshot.current.reloadCount === reloadCount) return
    let cancelled = false
    pending.current = true
    const revision = editRevision.current
    const refreshing = loadedSnapshot.current?.generation === generation

    const loadFilesAsync = async (): Promise<void> => {
      try {
        const response = await configurationApi.listEnvironmentFiles()
        if (cancelled || editRevision.current !== revision) return
        const selected = refreshing && selectedId
          ? await configurationApi.getEnvironmentFile(selectedId) : null
        // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- the effect cleanup sets cancelled during the await; TS narrowing cannot see assignments from other closures
        if (!cancelled && editRevision.current === revision) {
          loadedSnapshot.current = { generation, reloadCount }
          setHasLoadedFiles(true)
          setReadError(null)
          if (refreshing) {
            setFiles((current) => response.items.map((file) => {
              if (file.id === selected?.id) return selected
              const previous = current.find((item) => item.id === file.id)
              return previous && loadedIds.has(file.id)
                ? { ...file, content: previous.content, version: previous.version } : file
            }))
            if (selected) {
              setSavedContents((current) => ({ ...current, [selected.id]: selected.content }))
              setLoadedIds((current) => new Set(current).add(selected.id))
            }
          } else {
            setFiles(response.items)
            setSavedContents({})
            setLoadedIds(new Set())
          }
          setSelectedId((currentId) =>
            response.items.some((file) => file.id === currentId)
              ? currentId
              : response.items[0]?.id ?? null,
          )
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

    void loadFilesAsync()
    return () => {
      cancelled = true
      pending.current = false
    }
  }, [reloadCount, generation, hasUnsavedChanges, saving, recovering, selectedId, loadedIds])

  useEffect(() => {
    if (!selectedId || loadedIds.has(selectedId)) return
    let cancelled = false

    const loadContentAsync = async (): Promise<void> => {
      setLoadingContent(true)
      try {
        const loadedFile = await configurationApi.getEnvironmentFile(selectedId)
        if (!cancelled) {
          setReadError(null)
          setFiles((currentFiles) =>
            currentFiles.map((file) => file.id === loadedFile.id ? loadedFile : file),
          )
          setSavedContents((currentContents) => ({ ...currentContents, [loadedFile.id]: loadedFile.content }))
          setLoadedIds((currentIds) => new Set(currentIds).add(loadedFile.id))
        }
      } catch (error) {
        if (!cancelled) {
          setReadError(toApiError(error).detail)
        }
      } finally {
        if (!cancelled) setLoadingContent(false)
      }
    }

    void loadContentAsync()
    return () => {
      cancelled = true
    }
  }, [loadedIds, selectedId])

  const selectedFile = files.find((file) => file.id === selectedId) ?? null
  const selectedFileIsLoaded = selectedFile ? loadedIds.has(selectedFile.id) : false
  const selectedFileHasUnsavedChanges = selectedFile && selectedFileIsLoaded
    ? selectedFile.content !== savedContents[selectedFile.id]
    : false

  useEffect(() => {
    onUnsavedChangesChange(hasUnsavedChanges)
  }, [hasUnsavedChanges, onUnsavedChangesChange])

  useEffect(() => {
    onSavingChange(saving)
    // The report leaves with this editor. A save that outlives it has no editor left to speak for.
    return () => onSavingChange(false)
  }, [saving, onSavingChange])

  useAutoRefresh(() => {
    if (!pending.current) setReloadCount((count: number) => count + 1)
  }, !loading && !loadingContent && !saving && !recovering && !hasUnsavedChanges)

  const handleContentChange = (content: string): void => {
    if (!selectedId) return
    editRevision.current++
    setFiles((currentFiles) =>
      currentFiles.map((file) => file.id === selectedId ? { ...file, content } : file),
    )
  }

  const handleSave = async (): Promise<void> => {
    if (!selectedFile?.version) return
    editRevision.current++
    setSaving(true)
    setStatusMessage(null)
    try {
      const updated = await configurationApi.updateEnvironmentFile(selectedFile.id, {
        content: selectedFile.content,
        version: selectedFile.version,
      })
      setFiles((currentFiles) =>
        currentFiles.map((file) => file.id === updated.id ? updated : file),
      )
      setSavedContents((currentContents) => ({ ...currentContents, [updated.id]: updated.content }))
      setStatusMessage({
        intent: 'success',
        text: `${updated.name} saved. Reinitialize PyRIT to apply these changes.`,
      })
    } catch (error) {
      const failure = toApiError(error)
      setStatusMessage({
        intent: 'error',
        text: failure.detail,
        conflictFileId: failure.status === 409 ? selectedFile.id : undefined,
      })
    } finally {
      setSaving(false)
    }
  }

  const handleRecovery = async (): Promise<void> => {
    if (!recoveryFileId || statusMessage?.conflictFileId !== recoveryFileId || recoveryPending.current) return
    const fileId = recoveryFileId
    recoveryPending.current = true
    setRecoveryFileId(null)
    setRecovering(true)
    const revision = ++editRevision.current
    const epoch = recoveryEpoch.current
    try {
      const updated = await configurationApi.getEnvironmentFile(fileId)
      if (epoch !== recoveryEpoch.current || revision !== editRevision.current) return
      setFiles((current) => current.map((file) => file.id === fileId ? updated : file))
      setSavedContents((current) => ({ ...current, [fileId]: updated.content }))
      setStatusMessage(null)
      setReadError(null)
    } catch (error) {
      if (epoch === recoveryEpoch.current && revision === editRevision.current) {
        setStatusMessage({ intent: 'error', text: toApiError(error).detail, conflictFileId: fileId })
      }
    } finally {
      recoveryPending.current = false
      setRecovering(false)
    }
  }

  if (loading) {
    return (
      <div className={styles.loadingState}>
        <Spinner label="Loading environment files..." />
      </div>
    )
  }

  return (
    <div className={styles.environmentSection}>
      {statusMessage && (
        <MessageBar intent={statusMessage.intent} className={styles.message}>
          <MessageBarBody>{statusMessage.text}</MessageBarBody>
          <MessageBarActions>
            {statusMessage.conflictFileId && statusMessage.conflictFileId === selectedId && (
              <Button className={styles.action} disabled={saving || recovering}
                onClick={() => setRecoveryFileId(statusMessage.conflictFileId ?? null)}>Reload from disk</Button>
            )}
            <Button appearance="subtle" className={styles.noticeDismiss} icon={<DismissRegular />}
              aria-label="Dismiss notification" disabled={recovering} onClick={() => setStatusMessage(null)} />
          </MessageBarActions>
        </MessageBar>
      )}
      {readError && (
        <MessageBar intent="error" className={styles.message}>
          <MessageBarBody>{readError}</MessageBarBody>
        </MessageBar>
      )}
      {selectedFile?.read_only_reason && (
        <MessageBar intent="warning" className={styles.message}>
          <MessageBarBody>{selectedFile.read_only_reason}</MessageBarBody>
        </MessageBar>
      )}

      {hasLoadedFiles && <EditorWorkspace
        items={files.map((file) => ({
          id: file.id,
          label: file.name,
          secondaryText: file.exists ? file.path : `${file.path} (new)`,
        }))}
        selectedId={selectedId}
        navigationLabel="Environment files"
        emptyMessage="No environment sources are enabled by the configuration."
        description="Edit dotenv sources loaded when PyRIT starts."
        actions={(
          <div className={styles.actions}>
            <Button
              appearance="primary"
              className={styles.action}
              icon={<SaveRegular />}
              disabled={saving || recovering || loadingContent || selectedFile?.read_only || !selectedFileHasUnsavedChanges}
              onClick={() => void handleSave()}
            >
              {saving ? 'Saving...' : 'Save'}
            </Button>
          </div>
        )}
        onSelect={setSelectedId}
      >
          {selectedFile && !selectedFileIsLoaded && loadingContent && (
            <div className={styles.loadingState}>
              <Spinner label={`Loading ${selectedFile.name}...`} />
            </div>
          )}
          {selectedFile && selectedFileIsLoaded && (
            <Field
              className={styles.editorField}
              label={selectedFile.path}
              hint={selectedFileHasUnsavedChanges ? 'Unsaved changes' : 'No unsaved changes'}
            >
              <DotenvEditor
                value={selectedFile.content}
                disabled={saving || recovering || selectedFile.read_only === true}
                onChange={handleContentChange}
              />
            </Field>
          )}
      </EditorWorkspace>}
      <ConfirmDialog
        open={recoveryFileId !== null}
        title="Reload from disk?"
        confirmLabel="Discard and reload"
        cancelLabel="Keep editing"
        onConfirm={() => { void handleRecovery() }}
        onCancel={() => setRecoveryFileId(null)}
      >
        Discard unsaved changes in this file and load its current content from disk.
      </ConfirmDialog>
    </div>
  )
}

import { useEffect, useRef, useState } from 'react'

import {
  Button, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface, DialogTitle, DialogTrigger,
  Field, MessageBar, MessageBarBody, Select, Spinner, Text,
} from '@fluentui/react-components'
import { ArrowDownloadRegular } from '@fluentui/react-icons'

import { loadAllOperationFindingsAsync } from '@/hooks/useAllOperationFindings'
import { operationsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { FindingExportFormat, FindingFields, FindingListItem, Operation } from '@/types'
import { downloadFile } from '@/utils/downloadFile'
import { findingExportFilename } from '@/utils/findingExportFilename'
import { findingChildren, findingDescendantIds, findingTreeSelection } from '@/utils/findingTree'

import { useFindingExportDialogStyles } from './FindingExportDialog.styles'
import { MAX_EXPORT_FINDINGS } from './findingExportLimits'
import FindingSelectionTree from './FindingSelectionTree'
import { fluentRef } from '@/utils/fluentRef'

const FORMATS: Record<FindingExportFormat, { option: string; name: string; extension: string }> = {
  docx: { option: 'Word (.docx)', name: 'Word', extension: 'docx' },
  markdown: { option: 'Markdown (.md)', name: 'Markdown', extension: 'md' },
}
const NO_SELECTION: ReadonlySet<string> = new Set()
const NOT_FOUND = 404

// A list or error carries the field revision it was loaded for; one from earlier fields counts as still loading.
type FindingsLoad =
  | { status: 'loading' }
  | { status: 'error'; error: string; fieldsRevision: number }
  | { status: 'loaded'; findings: FindingListItem[]; fieldsRevision: number }

/** The selection to restore after reloading for a deleted finding, and why the export failed. */
interface SelectionRecovery {
  selected: readonly FindingListItem[]
  detail: string
}

function removedNotice(titles: readonly string[]): string {
  const names = titles.map(title => `"${title}"`).join(', ')
  const verb = titles.length === 1 ? 'no longer exists and was' : 'no longer exist and were'
  return `${names} ${verb} removed from your selection. Review the list and download again.`
}

interface FindingExportDialogProps {
  operation: Operation
  /** The active finding fields, which decide the severity badges. */
  fields: FindingFields
  /** Changes when the active fields change, which loads every page again with the new labels. */
  fieldsRevision: number
}

export default function FindingExportDialog({ operation, fields, fieldsRevision }: FindingExportDialogProps) {
  const styles = useFindingExportDialogStyles()
  const [open, setOpen] = useState(false)
  const [loadRevision, setLoadRevision] = useState(0)
  const [loadState, setLoad] = useState<FindingsLoad>({ status: 'loading' })
  const [selected, setSelected] = useState<ReadonlySet<string>>(NO_SELECTION)
  const [format, setFormat] = useState<FindingExportFormat>('docx')
  const [exportError, setExportError] = useState('')
  const [removedTitles, setRemovedTitles] = useState<readonly string[]>([])
  const [recovering, setRecovering] = useState(false)
  const [exporting, setExporting] = useState(false)
  const submitting = useRef(false)
  const recovery = useRef<SelectionRecovery | null>(null)
  // The IDs of the last list loaded since the dialog opened. A reload ticks every row only if all of these were ticked.
  const shown = useRef<ReadonlySet<string> | null>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  // Aborted when the dialog closes or unmounts, so a late export never downloads into a later view.
  const session = useRef<AbortController | null>(null)

  // Until the reload for changed fields settles, the earlier list can miss a finding that Select all should include.
  const reloadingForFields = loadState.status !== 'loading' && loadState.fieldsRevision !== fieldsRevision
  const load: FindingsLoad = reloadingForFields ? { status: 'loading' } : loadState
  const findings = load.status === 'loaded' ? load.findings : []
  const { included, selectedIds } = findingTreeSelection(findings, selected)
  const tooMany = included.length > MAX_EXPORT_FINDINGS
  // A natively disabled button drops keyboard focus out of the dialog, so while an export runs, while the list reloads,
  // and while it shows nothing selected after a deleted finding, Download stays focusable but unavailable.
  const downloadKeepsFocus = exporting || reloadingForFields
    || (selectedIds.length === 0 && (recovering || removedTitles.length > 0))

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    session.current = controller
    const trigger = triggerRef.current
    return () => {
      controller.abort()
      // Tabster's restore depends on the browser reporting focus loss from the removed dialog; don't rely on it.
      trigger?.focus()
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    let ignore = false
    const loadAllPages = async (): Promise<void> => {
      const findings = await loadAllOperationFindingsAsync(operation.id, () => ignore)
      if (findings === null) return
      const loaded = new Map(findings.map(finding => [finding.id, finding]))
      setLoad({ status: 'loaded', findings: [...loaded.values()], fieldsRevision })
      setRecovering(false)
      const kept = recovery.current
      recovery.current = null
      const previous = shown.current
      shown.current = new Set(loaded.keys())
      if (kept === null) {
        const loadedChildren = findingChildren([...loaded.values()])
        const loadedRoots = (loadedChildren.get(null) ?? []).map(finding => finding.id)
        // A reload for changed fields keeps the selection; it includes every finding only if everything was included.
        setSelected(current => {
          const included = new Set([...current].flatMap(findingId => [
            findingId, ...findingDescendantIds(loadedChildren, findingId),
          ]))
          return previous === null || [...previous].every(findingId => included.has(findingId))
            ? new Set(loadedRoots)
            : new Set([...current].filter(findingId => loaded.has(findingId)))
        })
        return
      }
      setSelected(new Set(kept.selected.filter(finding => loaded.has(finding.id)).map(finding => finding.id)))
      const removed = kept.selected.filter(finding => !loaded.has(finding.id)).map(finding => finding.title)
      if (removed.length > 0) setRemovedTitles(removed)
      else setExportError(kept.detail)
    }
    loadAllPages().catch((cause: unknown) => {
      if (ignore) return
      setLoad({ status: 'error', error: toApiError(cause).detail, fieldsRevision })
      setRecovering(false)
    })
    return () => { ignore = true }
  }, [open, loadRevision, operation.id, fieldsRevision])

  const start = (): void => {
    submitting.current = false
    recovery.current = null
    shown.current = null
    setRecovering(false)
    setExporting(false)
    setExportError('')
    setRemovedTitles([])
    setFormat('docx')
    setSelected(NO_SELECTION)
    setLoad({ status: 'loading' })
    setOpen(true)
  }

  const download = async (): Promise<void> => {
    const controller = session.current
    if (controller === null || controller.signal.aborted || submitting.current || selectedIds.length === 0 || tooMany) {
      return
    }
    submitting.current = true
    setExporting(true)
    setExportError('')
    setRemovedTitles([])
    try {
      const file = await operationsApi.exportFindings(operation.id, {
        finding_ids: selectedIds,
        format,
        dashboard_origin: window.location.origin,
      }, controller.signal)
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- abort() can flip this during the await; TS keeps the narrowing from the earlier check
      if (controller.signal.aborted) return
      // The user's local time; a cross-origin deployment may not expose the server's attachment name.
      downloadFile(file, findingExportFilename(operation, FORMATS[format].extension, new Date()))
      setOpen(false)
    } catch (cause: unknown) {
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- abort() can flip this during the await; TS keeps the narrowing from the earlier check
      if (controller.signal.aborted) return
      const error = toApiError(cause)
      if (error.status === NOT_FOUND) {
        // A selected finding (or the Operation) was deleted; reload, then keep whatever is still there.
        recovery.current = {
          selected: findings.filter(finding => selected.has(finding.id)),
          detail: error.detail,
        }
        setRecovering(true)
        setLoad({ status: 'loading' })
        setLoadRevision(value => value + 1)
      } else {
        setExportError(error.detail)
      }
    } finally {
      // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- abort() can flip this during the await; TS keeps the narrowing from the earlier check
      if (!controller.signal.aborted) {
        submitting.current = false
        setExporting(false)
      }
    }
  }

  const renderFindings = (): React.ReactNode => {
    if (load.status === 'loading') return <Spinner label="Loading findings…" />
    if (load.status === 'error') {
      return (
        <MessageBar className={styles.messageBar} intent="error" aria-live="polite"><MessageBarBody>
          Could not load findings: {load.error}{' '}
          <Button className={styles.button} onClick={() => {
            setLoad({ status: 'loading' })
            setLoadRevision(value => value + 1)
          }}>Retry</Button>
        </MessageBarBody></MessageBar>
      )
    }
    if (findings.length === 0) return <Text>This operation has no findings to export.</Text>
    return (
      <FindingSelectionTree findings={findings} fields={fields} selected={selected} onSelectedChange={setSelected}
        disabled={exporting} />
    )
  }

  return (
    <Dialog open={open} onOpenChange={(_, data) => {
      if (data.open) start()
      else setOpen(false)
    }}>
      <DialogTrigger disableButtonEnhancement>
        <Button ref={fluentRef(triggerRef)} className={styles.button} icon={<ArrowDownloadRegular />}>Export findings</Button>
      </DialogTrigger>
      <DialogSurface>
        <DialogBody>
          <DialogTitle>Export findings</DialogTitle>
          <DialogContent className={styles.content}>
            <MessageBar className={styles.messageBar} intent="warning"><MessageBarBody>
              Findings, attack objectives and score rationales can contain sensitive content. Nothing is redacted
              automatically.
            </MessageBarBody></MessageBar>
            {exportError && <MessageBar className={styles.messageBar} intent="error" aria-live="polite"><MessageBarBody>
              Could not export findings: {exportError}
            </MessageBarBody></MessageBar>}
            {removedTitles.length > 0 && (
              <MessageBar className={styles.messageBar} intent="warning" aria-live="polite"><MessageBarBody>
                {removedNotice(removedTitles)}
              </MessageBarBody></MessageBar>
            )}
            {tooMany && (
              <MessageBar className={styles.messageBar} intent="warning" aria-live="polite"><MessageBarBody>
                Select at most {MAX_EXPORT_FINDINGS.toLocaleString()} findings to download at once.
              </MessageBarBody></MessageBar>
            )}
            <Field label="Format">
              <Select value={format} disabled={exporting} onChange={event => {
                const value = event.target.value
                if (value in FORMATS) setFormat(value as FindingExportFormat)
              }}>
                {Object.entries(FORMATS).map(([value, { option }]) => <option key={value} value={value}>{option}</option>)}
              </Select>
            </Field>
            {renderFindings()}
          </DialogContent>
          <DialogActions>
            <DialogTrigger disableButtonEnhancement>
              <Button className={styles.button}>Cancel</Button>
            </DialogTrigger>
            <Button appearance="primary" className={styles.button} disabled={selectedIds.length === 0 || tooMany}
              disabledFocusable={downloadKeepsFocus} onClick={() => { void download() }}>
              {exporting ? 'Preparing download…' : `Download ${FORMATS[format].name}`}
            </Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}

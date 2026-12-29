import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createSearchParams, Link, useNavigate, useParams, useSearchParams } from 'react-router'
import {
  Button, Dialog, DialogBody, DialogContent, DialogSurface, DialogTitle,
  MessageBar, MessageBarBody, Spinner, Text,
} from '@fluentui/react-components'
import { AddRegular, ArrowLeftRegular } from '@fluentui/react-icons'

import AttackHistoryList from '@/components/History/AttackHistoryList'
import { DEFAULT_HISTORY_FILTERS, filtersToSearchParams } from '@/components/History/historyFilters'
import { DEFAULT_SCENARIO_HISTORY_FILTERS } from '@/components/History/scenarioHistoryFilters'
import ScenarioHistoryList from '@/components/History/ScenarioHistoryList'
import MarkdownContent from '@/components/Markdown/MarkdownContent'
import type { ScenarioRunNavigationState } from '@/components/Scenarios/scenarioRunNavigation'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useFindingFields } from '@/hooks/useFindingFields'
import { operationsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { FindingListItem, FindingListResponse, OperationDetail, ScorerInstance, TargetInstance } from '@/types'
import FindingDialog, { type FindingDraft, type FindingSaveAttempt } from './FindingDialog'
import FindingExportDialog from './FindingExportDialog'
import FindingPathsDialog from './FindingPathsDialog'
import FindingTreeItem, { type FindingTreeActions } from './FindingTreeItem'
import OperationDeleteDialog from './OperationDeleteDialog'
import OperationEditDialog from './OperationEditDialog'
import OperationOverview from './OperationOverview'
import { useOperationsStyles } from './Operations.styles'
import OperationSection from './OperationSection'
import { fluentRef } from '@/utils/fluentRef'
import { attackRoutePath, scenarioRunRoutePath } from '@/utils/routeParams'

const PAGE_SIZE = 20
const NO_ATTACKS = <Text>No attacks in this operation yet.</Text>

type OperationState =
  | { key: string; status: 'loaded'; operation: OperationDetail; refreshError?: string }
  | { key: string; status: 'missing' }
  | { key: string; status: 'error'; error: string }

/** The finding dialog's subject: a new finding, a new sub-finding of a parent, or an existing finding. */
interface FindingDialogTarget {
  editing: FindingListItem | null
  parent: { id: string; title: string } | null
}

/** A finding whose paths are being edited, with the sub-findings its steps choose from. */
interface PathsTarget {
  finding: FindingListItem
  number: string
  subFindings: FindingListItem[]
}

interface OperationDetailPageProps {
  /** Called after the Operation is renamed or deleted, so views holding it can refresh. */
  onOperationChanged?: (() => void) | undefined
  /** The registered targets and scorers, which name those in the history tables. */
  targets?: TargetInstance[]
  targetsError?: string | null
  scorers?: ScorerInstance[]
  scorersLoading?: boolean
  scorersError?: string | null
}

export default function OperationDetailPage(props: OperationDetailPageProps) {
  const { operationId = '' } = useParams()
  return <OperationDetailContent key={operationId} operationId={operationId} {...props} />
}

function OperationDetailContent({
  operationId, onOperationChanged, targets, targetsError, scorers, scorersLoading, scorersError,
}: { operationId: string } & OperationDetailPageProps) {
  const styles = useOperationsStyles()
  const navigate = useNavigate()
  const { fields, error: fieldsError, retry: retryFields, fieldsRevision } = useFindingFields(operationId)
  const [params, setParams] = useSearchParams()
  const rawOffset = Number(params.get('offset') ?? 0)
  const offset = Number.isSafeInteger(rawOffset) && rawOffset >= 0 ? rawOffset : 0
  const attackFilters = { ...DEFAULT_HISTORY_FILTERS, operationId: [operationId] }
  const scenarioFilters = { ...DEFAULT_SCENARIO_HISTORY_FILTERS, operationId: [operationId] }
  const historySearch = filtersToSearchParams(attackFilters)
  const openAttack = useCallback((attackResultId: string): void => {
    void navigate(attackRoutePath(attackResultId))
  }, [navigate])
  const [operationRevision, setOperationRevision] = useState(0)
  // Raised to read the operation and its findings again while they stay on screen.
  const [refreshRevision, setRefreshRevision] = useState(0)
  const [operationState, setOperationState] = useState<OperationState | null>(null)
  const operationKey = JSON.stringify([operationId, operationRevision])
  const [page, setPage] = useState<FindingListResponse>({ items: [], has_more: false, next_offset: null })
  const [revision, setRevision] = useState(0)
  const [settledKey, setSettledKey] = useState('')
  // The request whose findings are on screen, which a failed refresh keeps.
  const [loadedKey, setLoadedKey] = useState('')
  const [error, setError] = useState('')
  const requestKey = JSON.stringify([operationId, offset, revision, fieldsRevision])
  const [notice, setNotice] = useState('')
  const [dialog, setDialog] = useState<FindingDialogTarget | null>(null)
  const [deleting, setDeleting] = useState<FindingListItem | null>(null)
  const [deleteError, setDeleteError] = useState('')
  const [removing, setRemoving] = useState(false)
  const [pathsTarget, setPathsTarget] = useState<PathsTarget | null>(null)
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set())
  const deleteSubmitting = useRef(false)
  const returnFocusRef = useRef<HTMLElement | null>(null)
  const newFindingRef = useRef<HTMLButtonElement>(null)
  const wasModalOpen = useRef(false)
  const modalOpen = dialog !== null || deleting !== null || pathsTarget !== null

  useEffect(() => {
    if (wasModalOpen.current && !modalOpen) {
      const target = returnFocusRef.current
      if (target?.isConnected) target.focus()
      else newFindingRef.current?.focus()
    }
    wasModalOpen.current = modalOpen
  }, [modalOpen])

  useEffect(() => {
    let ignore = false
    operationsApi.get(operationId)
      .then(operation => { if (!ignore) setOperationState({ key: operationKey, status: 'loaded', operation }) })
      .catch((cause: unknown) => {
        if (ignore) return
        const apiError = toApiError(cause)
        // A failed refresh keeps the page; the server still checks before deleting.
        setOperationState(state => state?.key === operationKey && state.status === 'loaded'
          ? { ...state, refreshError: apiError.detail }
          : apiError.status === 404 ? { key: operationKey, status: 'missing' }
            : { key: operationKey, status: 'error', error: apiError.detail })
      })
    return () => { ignore = true }
  }, [operationId, operationKey, revision, refreshRevision])

  useEffect(() => {
    let ignore = false
    operationsApi.listFindings(operationId, { limit: PAGE_SIZE, offset, top_level: true })
      .then(result => {
        if (ignore) return
        setPage(result)
        setError('')
        setSettledKey(requestKey)
        setLoadedKey(requestKey)
      })
      .catch((cause: unknown) => { if (!ignore) { setError(toApiError(cause).detail); setSettledKey(requestKey) } })
    return () => { ignore = true }
  }, [operationId, offset, requestKey, refreshRevision])

  const current = operationState?.key === operationKey ? operationState : null
  const findingsLoaded = loadedKey === requestKey
  const refreshError = (current?.status === 'loaded' && current.refreshError) || (findingsLoaded && error) || ''
  // The page keeps up with the history tables, which refresh themselves the same way.
  useAutoRefresh(() => { setRefreshRevision(value => value + 1) }, true, refreshError !== '' || current?.status === 'error')

  const navigatePage = (nextOffset: number): void => {
    // Writing the same query again would push a duplicate history entry for an
    // identical URL, so a save or delete on the first page must not navigate.
    const next = createSearchParams(nextOffset > 0 ? { offset: String(nextOffset) } : {})
    if (next.toString() === params.toString()) return
    setParams(next)
  }

  /** Reload after a change. Top-level changes can reorder the list, so they return to its first page. */
  const refresh = (topLevel: boolean): void => {
    if (topLevel) navigatePage(0)
    setRevision(value => value + 1)
  }

  const save = async (draft: FindingDraft, attempt: FindingSaveAttempt): Promise<void> => {
    if (dialog === null) return
    const { editing, parent } = dialog
    const saved = editing
      ? await operationsApi.updateFinding(operationId, editing.id, {
        ...draft, expected_version: editing.version, parent_finding_id: editing.parent_finding_id,
        keep_retired_keys: draft.keep_retired_keys ?? [], remove_retired_keys: draft.remove_retired_keys ?? [],
      })
      : await operationsApi.createFinding(operationId, {
        ...draft, id: attempt.id, ...(parent ? { parent_finding_id: parent.id } : {}),
        ...(attempt.attackResultId ? { attack_result_id: attempt.attackResultId } : {}),
      })
    setNotice(`Finding ${editing ? 'updated' : 'saved'}: ${saved.title}`)
    setDialog(null)
    if (parent) setExpanded(current => new Set(current).add(parent.id))
    refresh(parent === null && !editing?.parent_finding_id)
  }

  const remove = async (): Promise<void> => {
    if (!deleting || deleteSubmitting.current) return
    deleteSubmitting.current = true
    setRemoving(true)
    setDeleteError('')
    try {
      await operationsApi.deleteFinding(operationId, deleting.id)
      setNotice(`Finding deleted: ${deleting.title}`)
      setDeleting(null)
      refresh(!deleting.parent_finding_id)
    } catch (cause: unknown) {
      setDeleteError(toApiError(cause).detail)
    } finally {
      deleteSubmitting.current = false
      setRemoving(false)
    }
  }

  const treeActions: FindingTreeActions = {
    onToggle: findingId => {
      setExpanded(current => {
        const next = new Set(current)
        if (!next.delete(findingId)) next.add(findingId)
        return next
      })
    },
    onEdit: (finding, parentTitle, trigger) => {
      returnFocusRef.current = trigger
      setDialog({
        editing: finding,
        parent: finding.parent_finding_id && parentTitle !== undefined
          ? { id: finding.parent_finding_id, title: parentTitle } : null,
      })
    },
    onAddSubFinding: (parent, trigger) => {
      returnFocusRef.current = trigger
      setDialog({ editing: null, parent: { id: parent.id, title: parent.title } })
    },
    onDelete: (finding, trigger) => {
      returnFocusRef.current = trigger
      setDeleteError('')
      setDeleting(finding)
    },
    onEditPaths: (finding, number, subFindings, trigger) => {
      returnFocusRef.current = trigger
      setPathsTarget({ finding, number, subFindings })
    },
    onEvidenceDetached: () => { setRefreshRevision(value => value + 1) },
  }

  const backLink = (
    <Link to="/operations" className={styles.link}><ArrowLeftRegular /> Operations</Link>
  )
  const operationName = current?.status === 'loaded' ? current.operation.name : ''
  const scanLinkState = useMemo((): ScenarioRunNavigationState => ({ operationId, operationName }), [operationId, operationName])
  const openRun = useCallback((scenarioResultId: string): void => {
    void navigate(scenarioRunRoutePath(scenarioResultId), { state: scanLinkState })
  }, [navigate, scanLinkState])

  if (current === null) {
    return <section className={styles.root} aria-label="Operation">{backLink}<Spinner label="Loading operation…" /></section>
  }
  if (current.status === 'missing') {
    return (
      <section className={styles.root} aria-label="Operation">
        {backLink}
        <Text as="h1" size={600} weight="semibold" className={styles.heading}>Operation not found</Text>
        <Text>It may have been removed, or the link may be incorrect.</Text>
      </section>
    )
  }
  if (current.status === 'error') {
    return (
      <section className={styles.root} aria-label="Operation">
        {backLink}
        <MessageBar intent="error"><MessageBarBody>
          Could not load operation: {current.error}{' '}
          <Button className={styles.button} onClick={() => { setOperationRevision(value => value + 1) }}>Retry</Button>
        </MessageBarBody></MessageBar>
      </section>
    )
  }

  const editing = dialog?.editing ?? null

  return (
    <section className={styles.root} aria-label="Operation">
      {backLink}
      <header className={styles.header}>
        <Text as="h1" size={800} weight="semibold" className={styles.heading} translate="no">
          {current.operation.name}
        </Text>
        <div className={styles.headerActions}>
          <OperationEditDialog operation={current.operation} onSaved={operation => {
            setOperationState({ key: operationKey, status: 'loaded', operation: { ...current.operation, ...operation } })
            // A read that started before the save would bring the old text back, so a new one replaces it.
            setRefreshRevision(value => value + 1)
            setNotice('Operation updated.')
            onOperationChanged?.()
          }} />
          <OperationDeleteDialog operation={current.operation}
            onInUse={() => { setRevision(value => value + 1) }}
            onDeleted={() => {
              onOperationChanged?.()
              void navigate('/operations')
            }} />
          {fields !== null && <FindingExportDialog key={current.operation.id} operation={current.operation}
            fields={fields} fieldsRevision={fieldsRevision} />}
          <Button ref={fluentRef(newFindingRef)} appearance="primary" className={styles.button} icon={<AddRegular />}
            disabled={fields === null} onClick={event => {
              returnFocusRef.current = event.currentTarget
              setDialog({ editing: null, parent: null })
            }}>New finding</Button>
        </div>
        {dialog && fields !== null && <FindingDialog fields={fields} editing={editing !== null}
          evidenceField={editing === null} parentTitle={dialog.parent?.title}
          initialValues={editing ? {
            title: editing.title, severity: editing.severity, field_values: editing.field_values,
            retired: editing.retired, demonstrated: editing.demonstrated,
          } : undefined}
          onSave={save} onClose={() => { setDialog(null) }} />}
        {pathsTarget && <FindingPathsDialog operationId={operationId} finding={pathsTarget.finding}
          parentNumber={pathsTarget.number} subFindings={pathsTarget.subFindings} onClose={() => { setPathsTarget(null) }}
          onSaved={saved => {
            setNotice(`Paths saved: ${saved.title}`)
            setPathsTarget(null)
            refresh(false)
          }} />}
      </header>
      <Dialog open={deleting !== null} onOpenChange={(_, data) => {
        if (!removing && !data.open) { setDeleting(null); setDeleteError('') }
      }}>
        <DialogSurface>
          <DialogBody>
            <DialogTitle>Delete finding?</DialogTitle>
            <DialogContent className={styles.form}>
              <Text>
                Permanently delete “{deleting?.title}”{deleting?.child_count ? ' and all of its sub-findings' : ''}?
                This cannot be undone.
              </Text>
              {deleteError && <MessageBar intent="error" aria-live="polite"><MessageBarBody>{deleteError}</MessageBarBody></MessageBar>}
              <div className={styles.actions}>
                <Button className={styles.button} disabled={removing} onClick={() => {
                  setDeleting(null)
                  setDeleteError('')
                }}>Cancel</Button>
                <Button appearance="primary" className={styles.button} disabledFocusable={removing}
                  onClick={() => { void remove() }}>{removing ? 'Deleting…' : 'Delete finding'}</Button>
              </div>
            </DialogContent>
          </DialogBody>
        </DialogSurface>
      </Dialog>
      {notice && <MessageBar className={styles.notice} intent="success" aria-live="polite">
        <MessageBarBody>{notice}</MessageBarBody>
      </MessageBar>}
      {refreshError && <MessageBar className={styles.notice} intent="error" aria-live="polite">
        <MessageBarBody>Could not refresh this operation, so parts of it may be out of date: {refreshError}</MessageBarBody>
      </MessageBar>}
      <OperationSection title="Description">
        {current.operation.description
          ? <MarkdownContent content={current.operation.description} className={styles.markdown} plainHeadings />
          : <Text className={styles.muted}>No description yet. Use Edit to add one.</Text>}
      </OperationSection>
      <OperationSection title="Summary">
        {current.operation.summary
          ? <MarkdownContent content={current.operation.summary} className={styles.markdown} plainHeadings />
          : <Text className={styles.muted}>No written summary yet. Use Edit to add one.</Text>}
        <OperationOverview operation={current.operation} fields={fields} fieldsFailed={Boolean(fieldsError)} />
      </OperationSection>
      <OperationSection title="Findings">
        {fieldsError ? (
          <MessageBar intent="error"><MessageBarBody>
            Could not load finding fields: {fieldsError}{' '}
            <Button className={styles.button} aria-label="Retry finding fields" onClick={retryFields}>Retry</Button>
          </MessageBarBody></MessageBar>
        ) : fields === null || settledKey !== requestKey ? <Spinner label="Loading findings…" /> : !findingsLoaded ? (
          <MessageBar intent="error"><MessageBarBody>
            Could not load findings: {error}{' '}
            <Button className={styles.button} onClick={() => { setRevision(value => value + 1) }}>Retry</Button>
          </MessageBarBody></MessageBar>
        ) : (
          <>
            {page.items.length === 0 ? <Text>No findings in this operation yet. Create one to record an assessment.</Text>
              : <ul className={styles.list}>{page.items.map((finding, index) => (
                // Numbered across pages, in the order the report lists top-level findings.
                <FindingTreeItem key={finding.id} operationId={operationId} finding={finding} fields={fields}
                  number={String(offset + index + 1)} depth={0}
                  revision={revision + fieldsRevision} refreshRevision={refreshRevision} expanded={expanded} actions={treeActions} />
              ))}</ul>}
            {(offset > 0 || page.has_more) && <div className={styles.header}>
              <Button className={styles.button} disabled={offset === 0} onClick={() => { navigatePage(0) }}>First</Button>
              <Text>Page {Math.floor(offset / PAGE_SIZE) + 1}</Text>
              <Button className={styles.button} disabled={!page.has_more}
                onClick={() => { if (page.next_offset !== null) navigatePage(page.next_offset) }}>Next</Button>
            </div>}
          </>
        )}
      </OperationSection>
      <OperationSection title="Scanner history" action={
        <Link className={styles.link} to={`/scanner/history?${historySearch}`}>Filter in Scanner History</Link>
      }>
        <ScenarioHistoryList filters={scenarioFilters} showOperation={false} showAll
          scorers={scorers} scorersLoading={scorersLoading} scorersError={scorersError}
          onOpenRun={openRun} emptyState={<Text>No scenario runs in this operation yet.</Text>} />
      </OperationSection>
      <OperationSection title="Attack history" action={
        <Link className={styles.link} to={`/attack/history?${historySearch}`}>Filter in Attack History</Link>
      }>
        <AttackHistoryList filters={attackFilters} showOperation={false} showAll scanLinkState={scanLinkState}
          targets={targets} targetsError={targetsError}
          onOpenAttack={openAttack} emptyState={NO_ATTACKS} />
      </OperationSection>
    </section>
  )
}

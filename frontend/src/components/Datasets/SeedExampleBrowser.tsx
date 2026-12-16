import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'

import {
  Button,
  Input,
  Label,
  MessageBar,
  MessageBarActions,
  MessageBarBody,
  ProgressBar,
  Select,
  Spinner,
} from '@fluentui/react-components'
import { ArrowSyncRegular, ChevronLeftRegular, ChevronRightRegular, DismissRegular, SearchRegular } from '@fluentui/react-icons'
import { useNavigate } from 'react-router'

import ConfirmDialog from '@/components/ConfirmDialog'
import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import { useAppToast } from '@/hooks/useAppToast'
import { useChatDraftHandoff } from '@/hooks/useChatDraftHandoff'
import type { RowChanges } from '@/hooks/useDatasetEditor'
import { useRuntime } from '@/hooks/useRuntime'
import { useSeedExampleDetail, useSeedExamples } from '@/hooks/useSeedExamples'
import { attacksApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { DatasetInfo, FilterOption, ImportDestinationType, SeedRecord } from '@/types'
import { attackConversationRoutePath } from '@/utils/routeParams'
import { buildSeedImport } from '@/utils/seedImport'

import SeedExampleDetail from './SeedExampleDetail'
import { useSeedExampleBrowserStyles } from './SeedExampleBrowser.styles'
import {
  clearedSeedFilters,
  DEFAULT_SEED_PAGE_SIZE,
  popSeedCursor,
  pushSeedCursor,
  SEED_PAGE_SIZE_OPTIONS,
  SEED_TYPE_DESCRIPTIONS,
  SEED_TYPE_LABELS,
  SEED_TYPES,
  seedFiltersActive,
  seedPageNumber,
  seedQueryWithoutPaging,
  type SeedBrowserQuery,
} from './seedExampleQuery'
import { singleSeedExampleChoice } from './seedExampleSelection'
import SeedTable from './SeedTable'
import SeedUseMenu from './SeedUseMenu'
import { useSeedExampleBrowserState, type SeedExampleBrowserState } from './useSeedExampleBrowserState'
import { fluentRef } from '@/utils/fluentRef'

interface SeedExampleBrowserProps {
  dataset: DatasetInfo
  onCatalogStale: () => void
  activeAttackId?: string | null | undefined
  activeConversationId?: string | null | undefined
  editing?: RowEditing | undefined
}

/** Row editing on a dataset that can change; the unnamed seeds have none. */
export interface RowEditing {
  readonly changes: RowChanges
  readonly onEdit: (exampleId: string, label: string) => void
  readonly onDelete: (exampleId: string, label: string) => void
}

interface PendingImport {
  readonly members: readonly SeedRecord[]
  readonly destination: ImportDestinationType
}

function toOptions(values: readonly string[]): FilterOption[] {
  const seen = new Set<string>()
  const options: FilterOption[] = []
  for (const value of values) {
    if (!value || seen.has(value)) continue
    seen.add(value)
    options.push({ value, label: value })
  }
  options.sort((left, right) => left.label.localeCompare(right.label, 'en', { sensitivity: 'base' }))
  return options
}

function exampleStatus(loading: boolean, failed: boolean, total: number | null, filtered: boolean, page: number | null): string {
  let label = 'Loading seed groups...'
  if (!loading && failed) label = 'Could not load seed groups.'
  else if (!loading && total === 0) label = filtered ? 'No matching seed groups' : 'No seed groups in this dataset'
  else if (!loading && total === 1) label = '1 matching seed group'
  else if (!loading && total != null) label = `${total.toLocaleString('en-US')} matching seed groups`
  if (page == null || loading || failed || total == null || total === 0) return label
  return `${label}, page ${page}`
}

function pageSizeChoices(limit: number): number[] {
  const choices: number[] = [...SEED_PAGE_SIZE_OPTIONS]
  if (!choices.some((choice) => choice === limit)) choices.push(limit)
  choices.sort((left, right) => left - right)
  return choices
}

function pageRange(page: number | null, limit: number, shown: number, total: number): string {
  const totalText = total.toLocaleString('en-US')
  if (page == null || shown === 0) return `${shown.toLocaleString('en-US')} of ${totalText}`
  const first = (page - 1) * limit + 1
  return `${first.toLocaleString('en-US')}–${(first + shown - 1).toLocaleString('en-US')} of ${totalText}`
}

/** Read-only example table for one loaded dataset. */
export default function SeedExampleBrowser({
  dataset,
  onCatalogStale,
  activeAttackId,
  activeConversationId,
}: SeedExampleBrowserProps) {
  const browserState = useSeedExampleBrowserState(dataset.selection_key)
  return (
    <SeedExampleBrowserView
      dataset={dataset}
      onCatalogStale={onCatalogStale}
      browserState={browserState}
      activeAttackId={activeAttackId}
      activeConversationId={activeConversationId}
    />
  )
}

export function SeedExampleBrowserView({
  dataset,
  onCatalogStale,
  browserState,
  activeAttackId,
  activeConversationId,
  editing,
}: SeedExampleBrowserProps & { browserState: SeedExampleBrowserState }) {
  const styles = useSeedExampleBrowserStyles()
  const toast = useAppToast()
  const pageSizeId = useId()
  const navigate = useNavigate()
  const draftHandoff = useChatDraftHandoff()
  const runtime = useRuntime()
  const importRequestRef = useRef(0)
  const [importError, setImportError] = useState<string | null>(null)
  const [pendingDirtyImport, setPendingDirtyImport] = useState<PendingImport | null>(null)

  const effectiveAttackId = activeAttackId === undefined ? draftHandoff.preservedDraft?.originatingAttackId ?? null : activeAttackId
  const effectiveConversationId = activeConversationId === undefined ? draftHandoff.preservedDraft?.originatingConversationId ?? null : activeConversationId
  const { query, visitedCursors, generation, commit } = browserState
  useLayoutEffect(() => {
    importRequestRef.current += 1
    return () => { importRequestRef.current += 1 }
  }, [dataset.selection_key, query.exampleId, generation, effectiveAttackId, effectiveConversationId,
    draftHandoff.activeSequence, runtime.generation, runtime.ready])
  // A saved change reads the page again, and a saved row's details too.
  const changes = editing?.changes
  const pageState = useSeedExamples(dataset.selection_key, query, generation, changes?.revision ?? 0)
  const openRowRevision = query.exampleId ? changes?.rows[query.exampleId] : undefined
  const detailState = useSeedExampleDetail(
    dataset.selection_key,
    query.exampleId,
    query.exampleRepeated,
    openRowRevision ? `${generation}#${openRowRevision}` : generation,
  )
  const choice = query.exampleId
    ? singleSeedExampleChoice(dataset.selection_key, query.exampleId)
    : null
  const listRetryRef = useRef<HTMLButtonElement>(null)
  const cursorButtonRef = useRef<HTMLButtonElement>(null)
  const detailHeadingRef = useRef<HTMLHeadingElement>(null)
  const missingExampleRef = useRef<HTMLParagraphElement>(null)
  const detailRetryRef = useRef<HTMLButtonElement>(null)
  const moveFocusToDetail = useRef(false)
  const menuButtons = useRef(new Map<string, HTMLButtonElement>())
  const searchInputRef = useRef<HTMLInputElement>(null)
  const staleRefreshKey = useRef<string | null>(null)

  const exampleMissing = query.exampleId != null
    && !query.exampleRepeated
    && !detailState.loading
    && detailState.error == null
    && (
      detailState.notFound
      || (detailState.detail != null && detailState.detail.example_id !== query.exampleId)
    )

  useEffect(() => {
    if (pageState.error && !pageState.page) listRetryRef.current?.focus()
  }, [pageState.error, pageState.page])

  useEffect(() => {
    if (query.cursorRepeated) cursorButtonRef.current?.focus()
  }, [query.cursorRepeated])

  useEffect(() => {
    if (!moveFocusToDetail.current || detailState.loading) return
    if (detailState.detail && detailState.detail.example_id === query.exampleId) detailHeadingRef.current?.focus()
    else if (exampleMissing) missingExampleRef.current?.focus()
    else if (detailState.error) detailRetryRef.current?.focus()
    else return
    moveFocusToDetail.current = false
  }, [detailState.detail, detailState.error, detailState.loading, exampleMissing, query.exampleId])

  useEffect(() => {
    // Rows from the previous search stay on screen while the next page loads, so judge only a settled page.
    if (pageState.loading) return
    const key = `${generation}:${dataset.selection_key}`
    const emptyDisagrees = pageState.page != null
      && pageState.page.total === 0
      && !seedFiltersActive(query)
      && query.cursor == null
      && !query.cursorRepeated
      && dataset.logical_examples != null
      && dataset.logical_examples > 0
    const selectionRejected = pageState.error?.status === 400 && query.cursor == null && !query.cursorRepeated
    if ((emptyDisagrees || selectionRejected) && staleRefreshKey.current !== key) {
      staleRefreshKey.current = key
      onCatalogStale()
    }
  }, [
    dataset.logical_examples,
    dataset.selection_key,
    generation,
    onCatalogStale,
    pageState.error,
    pageState.loading,
    pageState.page,
    query,
  ])

  const items = pageState.page?.items ?? []
  const filtered = seedFiltersActive(query)
  const cursorRejected = query.cursorRepeated || (pageState.error?.status === 400 && query.cursor != null)
  const pageNumber = seedPageNumber(query, visitedCursors)
  // The range counts the rows on screen, which stay while another page loads, so it follows them.
  const [shownRange, setShownRange] = useState({ page: pageState.page, number: pageNumber, limit: query.limit })
  if (shownRange.page !== pageState.page) {
    setShownRange({ page: pageState.page, number: pageNumber, limit: query.limit })
  }
  const status = query.cursorRepeated
    ? 'This page link has more than one cursor.'
    : exampleStatus(pageState.loading, pageState.error != null && pageState.page == null, pageState.page?.total ?? null, filtered, pageNumber)
  const hasObjectives = (dataset.objective_rows ?? 0) > 0
  const hasActiveAttack = Boolean(effectiveAttackId)
  const hasActiveConversation = Boolean(effectiveAttackId && effectiveConversationId)
  // The open row's menu is on the page only when the row is; otherwise its details offer Use.
  const detailOffPage = detailState.detail != null
    && !items.some((item) => item.example_id === detailState.detail?.example_id)
  const modalityOptions = useMemo(() => toOptions(dataset.modalities), [dataset.modalities])
  const harmOptions = useMemo(() => toOptions(dataset.harm_categories), [dataset.harm_categories])
  const seedTypeOptions = SEED_TYPES
    .filter((seedType) => dataset.seed_types.includes(seedType))
    .map((seedType) => ({ value: seedType, label: SEED_TYPE_LABELS[seedType], description: SEED_TYPE_DESCRIPTIONS[seedType] }))
  const showSeedTypes = seedTypeOptions.length > 1 || query.seedTypes.length > 0
  const showModalities = modalityOptions.length > 1 || query.modalities.length > 0

  const updateFilters = (next: SeedBrowserQuery): void => {
    commit({ ...next, cursor: null, cursorRepeated: false }, [], true)
  }

  const selectExample = (exampleId: string | null, focusDetail: boolean): void => {
    moveFocusToDetail.current = focusDetail && exampleId != null
    commit({ ...query, exampleId, exampleRepeated: false }, visitedCursors, true)
  }

  const showDetails = (exampleId: string): void => {
    if (query.exampleId === exampleId && !query.exampleRepeated) {
      // Already open: the selection doesn't change, so move focus now.
      detailHeadingRef.current?.focus()
      return
    }
    selectExample(exampleId, true)
  }

  const closeDetails = (): void => {
    const exampleId = query.exampleId
    selectExample(null, false)
    // The open example may not be on this page; focus then goes to the search box instead of the page body.
    const rowMenu = exampleId ? menuButtons.current.get(exampleId) : undefined
    const target = rowMenu ?? searchInputRef.current
    target?.focus()
  }

  const showNext = (): void => {
    const nextCursor = pageState.page?.pagination.next_cursor
    if (!pageState.page?.pagination.has_more || !nextCursor) return
    commit(
      { ...query, cursor: nextCursor, cursorRepeated: false },
      pushSeedCursor(visitedCursors, query.cursor),
      false,
    )
  }

  const showPrevious = (): void => {
    const previous = popSeedCursor(visitedCursors)
    if (!previous) return
    commit(
      { ...query, cursor: previous.cursor, cursorRepeated: false },
      previous.seedCursors,
      false,
    )
  }

  const restartFromFirstPage = (): void => {
    commit(seedQueryWithoutPaging(query), [], true)
  }

  const registerMenuButton = useCallback((exampleId: string, node: HTMLButtonElement | null): void => {
    if (node) menuButtons.current.set(exampleId, node)
    else menuButtons.current.delete(exampleId)
  }, [])

  // Once the page is read again after an add, say so when the filters hide the new row.
  const addChecked = useRef(0)
  const pageItems = pageState.page?.items
  useEffect(() => {
    const added = changes?.added
    if (!added || pageState.loading || addChecked.current === changes.revision) return
    addChecked.current = changes.revision
    if (pageItems && !pageItems.some((item) => item.example_id === added)) toast('Your filters hide the new row.', 'info')
  }, [changes, pageItems, pageState.loading, toast])

  // A deleted row takes its focused buttons with it, so focus moves to the row now in its place.
  const deletedAt = useRef<{ revision: number; index: number } | null>(null)
  useEffect(() => {
    const deleted = changes?.deleted
    if (!deleted || !pageItems) return
    const index = pageItems.findIndex((item) => item.example_id === deleted)
    if (deletedAt.current?.revision !== changes.revision) deletedAt.current = { revision: changes.revision, index }
    if (pageState.loading || index >= 0 || deletedAt.current.index < 0) return
    const place = deletedAt.current.index
    deletedAt.current = { revision: changes.revision, index: -1 }
    if (document.activeElement != null && document.activeElement !== document.body) return
    const next = pageItems[Math.min(place, pageItems.length - 1)]
    const target = (next ? menuButtons.current.get(next.example_id) : undefined) ?? searchInputRef.current
    target?.focus()
  }, [changes, pageItems, pageState.loading])

  const isDestinationDirty = useCallback(
    (destination: ImportDestinationType): boolean => {
      const targetAttackId = destination === 'new_attack' ? null : effectiveAttackId ?? null
      const targetConvId = destination === 'new_attack' ? null : effectiveConversationId ?? null
      const preserved = draftHandoff.getPreservedDraft(targetAttackId, targetConvId)
      return Boolean(preserved && draftHandoff.isDraftDirty(preserved.draft))
    },
    [draftHandoff, effectiveAttackId, effectiveConversationId],
  )

  const executeImport = useCallback(
    async ({ members, destination }: PendingImport, replaceDirty: boolean) => {
      setImportError(null)
      if (!runtime.ready) return
      const requestId = ++importRequestRef.current
      const expectedSequence = draftHandoff.activeSequence

      const outcome = buildSeedImport(members)
      if (outcome.type === 'unsupported') {
        setImportError(outcome.reason)
        return
      }

      let targetConversationId: string | null =
        destination === 'current_conversation' ? effectiveConversationId : null

      if (destination === 'new_conversation' && effectiveAttackId) {
        try {
          const newConv = await attacksApi.createConversation(effectiveAttackId, {})
          targetConversationId = newConv.conversation_id
        } catch (e) {
          if (importRequestRef.current === requestId) setImportError(toApiError(e).detail)
          return
        }
      }
      if (importRequestRef.current !== requestId) return
      const targetAttackId = destination === 'new_attack' ? null : effectiveAttackId
      const preserved = draftHandoff.getPreservedDraft(
        targetAttackId,
        destination === 'new_conversation' ? effectiveConversationId : targetConversationId,
      )
      const setup = preserved
        ? {
            ...preserved.draft, text: '', attachments: [], textMetadata: undefined,
            conversation: undefined,
          }
        : undefined

      const staged = draftHandoff.stagePendingImport({
        destinationType: destination,
        objective: outcome.objective,
        setup,
        targetAttackId: destination === 'new_attack' ? null : effectiveAttackId,
        targetConversationId,
        content: {
          text: outcome.type === 'single_prompt' ? outcome.text : (outcome.composerDraft?.text ?? ''),
          attachments: outcome.type === 'single_prompt' ? outcome.attachments : (outcome.composerDraft?.attachments ?? []),
          ...((outcome.type === 'single_prompt' ? outcome.textMetadata : outcome.composerDraft?.textMetadata) !== undefined
            ? { textMetadata: outcome.type === 'single_prompt' ? outcome.textMetadata : outcome.composerDraft?.textMetadata }
            : {}),
        },
        ...(outcome.type === 'conversation'
          ? {
              conversation: {
                messages: outcome.messages,
                objective: outcome.objective,
                systemPrompt: outcome.systemPrompt,
                composerDraft: outcome.composerDraft,
              },
            }
          : {}),
        focus: true,
        replaceDirty,
      }, expectedSequence)

      if (!staged) {
        setImportError('Import staging was superseded by another action.')
        return
      }

      if (destination === 'new_attack') {
        void navigate('/attack/chat')
      } else if (
        destination === 'current_conversation' &&
        effectiveAttackId &&
        effectiveConversationId
      ) {
        void navigate(attackConversationRoutePath(effectiveAttackId, effectiveConversationId))
      } else if (destination === 'new_conversation' && effectiveAttackId && targetConversationId) {
        void navigate(attackConversationRoutePath(effectiveAttackId, targetConversationId))
      }
    },
    [draftHandoff, effectiveAttackId, effectiveConversationId, navigate, runtime.ready],
  )

  const handleUse = useCallback(
    (members: readonly SeedRecord[], destination: ImportDestinationType) => {
      setImportError(null)
      if (isDestinationDirty(destination)) {
        setPendingDirtyImport({ members, destination })
        return
      }
      void executeImport({ members, destination }, false)
    },
    [executeImport, isDestinationDirty],
  )

  const errorActions = (
    <MessageBarActions>
      <Button
        ref={fluentRef(listRetryRef)}
        className={styles.touchTarget}
        icon={<ArrowSyncRegular />}
        onClick={pageState.retry}
      >
        Try again
      </Button>
      {cursorRejected || query.cursor != null ? (
        <Button className={styles.touchTarget} onClick={restartFromFirstPage}>Start from the first page</Button>
      ) : null}
    </MessageBarActions>
  )

  let tableArea
  if (query.cursorRepeated) {
    tableArea = (
      <div>
        <p className={styles.message}>Choose one page link, or start again from the first page.</p>
        <Button
          ref={fluentRef(cursorButtonRef)}
          className={styles.touchTarget}
          appearance="primary"
          onClick={restartFromFirstPage}
        >
          Start from the first page
        </Button>
      </div>
    )
  } else if (pageState.page == null) {
    tableArea = pageState.loading ? <Spinner label="Loading rows..." /> : null
  } else if (pageState.page.total === 0 && !pageState.loading) {
    tableArea = filtered ? (
      <div className={styles.empty}>
        <h2 className={styles.emptyTitle}>Nothing matches</h2>
        <p className={styles.message}>No row matches this search and these filters.</p>
        <Button className={styles.touchTarget} onClick={() => { updateFilters(clearedSeedFilters(query)) }}>
          Clear search and filters
        </Button>
      </div>
    ) : (
      <p className={styles.message}>This dataset has no stored rows.</p>
    )
  } else {
    tableArea = (
      <div className={styles.tableArea}>
        {pageState.loading ? <ProgressBar className={styles.progress} aria-label="Loading rows" /> : null}
        <SeedTable
          selectionKey={dataset.selection_key}
          generation={generation}
          items={items}
          search={query.search}
          selectedExampleId={choice?.exampleId ?? null}
          busy={pageState.loading}
          hasActiveAttack={hasActiveAttack}
          hasActiveConversation={hasActiveConversation}
          onUse={handleUse}
          onDetails={showDetails}
          onRefreshPreviewMedia={pageState.refreshPreviewMedia}
          registerMenuButton={registerMenuButton}
          {...(editing && changes
            ? { onEdit: editing.onEdit, onDelete: editing.onDelete, highlightedExampleId: changes.added, rowRevisions: changes.rows }
            : {})}
        />
      </div>
    )
  }

  return (
    <div className={styles.root} data-selected-example={choice ? `${choice.selectionKey} ${choice.exampleId}` : ''}>
      <div className={styles.toolbar} role="search" aria-label="Search and filter rows">
        <Input
          ref={fluentRef(searchInputRef)}
          className={styles.search}
          contentBefore={<SearchRegular />}
          placeholder={hasObjectives ? 'Search objectives and prompts' : 'Search prompts'}
          value={query.search}
          maxLength={1000}
          aria-label={hasObjectives ? 'Search objectives and prompts' : 'Search prompts'}
          onChange={(_event, data) => { updateFilters({ ...query, search: data.value }) }}
        />
        {showSeedTypes ? (
          <SearchableMultiCombobox
            className={styles.filterControl}
            ariaLabel="Seed types"
            placeholder="All seed types"
            summaryPrefix="Seed types"
            options={seedTypeOptions}
            selectedOptions={[...query.seedTypes]}
            onSelect={(selected) => {
              updateFilters({
                ...query,
                seedTypes: selected.filter((value): value is SeedBrowserQuery['seedTypes'][number] => (
                  SEED_TYPES.some((seedType) => seedType === value)
                )),
              })
            }}
            testId="example-seed-type-filter"
          />
        ) : null}
        <SearchableMultiCombobox
          className={styles.filterControl}
          ariaLabel="Harm categories"
          placeholder="All harm categories"
          summaryPrefix="Harm categories"
          options={harmOptions}
          selectedOptions={[...query.harmCategories]}
          onSelect={(selected) => { updateFilters({ ...query, harmCategories: selected }) }}
          testId="example-harm-filter"
        />
        {showModalities ? (
          <SearchableMultiCombobox
            className={styles.filterControl}
            ariaLabel="Modalities"
            placeholder="All modalities"
            summaryPrefix="Modalities"
            options={modalityOptions}
            selectedOptions={[...query.modalities]}
            onSelect={(selected) => { updateFilters({ ...query, modalities: selected }) }}
            testId="example-modality-filter"
          />
        ) : null}
        {filtered && (
          <Button
            className={styles.touchTarget}
            appearance="subtle"
            icon={<DismissRegular />}
            onClick={() => { updateFilters(clearedSeedFilters(query)) }}
          >
            Clear filters
          </Button>
        )}
      </div>
      <p className={styles.visuallyHidden} role="status" aria-live="polite" data-testid="example-status">{status}</p>

      {!query.cursorRepeated && !pageState.loading && pageState.error && (
        <MessageBar intent="error" layout="multiline">
          <MessageBarBody>
            {cursorRejected
              ? 'This page link is not valid for these filters.'
              : pageState.error.detail}
            {pageState.page && ' Showing previously loaded rows until the next successful check.'}
          </MessageBarBody>
          {errorActions}
        </MessageBar>
      )}
      {importError ? (
        <MessageBar intent="error" data-testid="import-error-bar">
          <MessageBarBody>{importError}</MessageBarBody>
        </MessageBar>
      ) : null}
      {tableArea}

      {!query.cursorRepeated && pageState.page && pageState.page.total > 0 && (
        <nav className={styles.pagination} aria-label="Pages">
          <div className={styles.pageSize}>
            <Label htmlFor={pageSizeId} size="small">Rows per page</Label>
            <Select
              id={pageSizeId}
              className={styles.pageSizeSelect}
              size="small"
              value={String(query.limit)}
              onChange={(_event, data) => {
                const limit = Number(data.value)
                updateFilters({
                  ...query,
                  limit: Number.isInteger(limit) ? limit : DEFAULT_SEED_PAGE_SIZE,
                })
              }}
            >
              {pageSizeChoices(query.limit).map((limit) => (
                <option key={limit} value={limit}>{limit}</option>
              ))}
            </Select>
          </div>
          <div className={styles.pageNav}>
            <span>{pageRange(shownRange.number, shownRange.limit, items.length, pageState.page.total)}</span>
            <Button
              className={styles.touchTarget}
              appearance="subtle"
              icon={<ChevronLeftRegular />}
              aria-label="Previous page"
              disabled={visitedCursors.length === 0 || pageState.loading}
              onClick={showPrevious}
            />
            <Button
              className={styles.touchTarget}
              appearance="subtle"
              icon={<ChevronRightRegular />}
              aria-label="Next page"
              disabled={pageState.loading || !pageState.page.pagination.has_more || !pageState.page.pagination.next_cursor}
              onClick={showNext}
            />
          </div>
        </nav>
      )}

      {query.exampleRepeated && (
        <p className={styles.message}>This link names more than one seed group. Choose Details in a row's menu.</p>
      )}
      {query.exampleId && detailState.loading && <Spinner label="Loading row..." />}
      {query.exampleId && detailState.error && (
        <div>
          <MessageBar intent="error"><MessageBarBody>{detailState.error.detail}</MessageBarBody></MessageBar>
          <Button ref={fluentRef(detailRetryRef)} className={styles.touchTarget} appearance="primary" onClick={detailState.retry}>
            Retry row
          </Button>
        </div>
      )}
      {exampleMissing && (
        <div>
          <p ref={missingExampleRef} tabIndex={-1} className={styles.message}>
            This row is not in the dataset.
          </p>
          <Button
            className={styles.touchTarget}
            appearance="primary"
            onClick={() => { selectExample(null, false) }}
          >
            Back to the rows
          </Button>
        </div>
      )}
      {detailState.detail && query.exampleId === detailState.detail.example_id && (
        <>
          <div className={styles.detailHeader}>
            {detailOffPage ? (
              <SeedUseMenu
                members={detailState.detail.members}
                hasActiveAttack={hasActiveAttack}
                hasActiveConversation={hasActiveConversation}
                onUse={handleUse}
              />
            ) : null}
            <Button className={styles.touchTarget} appearance="subtle" icon={<DismissRegular />} onClick={closeDetails}>
              Close details
            </Button>
          </div>
          <SeedExampleDetail
            detail={detailState.detail}
            headingRef={detailHeadingRef}
            onRefreshUrls={detailState.refreshDisplayUrls}
          />
        </>
      )}
      <ConfirmDialog
        open={pendingDirtyImport !== null}
        title="Replace Existing Draft?"
        confirmLabel="Replace"
        cancelLabel="Cancel"
        onConfirm={() => {
          const pending = pendingDirtyImport
          setPendingDirtyImport(null)
          if (pending) {
            void executeImport(pending, true)
          }
        }}
        onCancel={() => {
          setPendingDirtyImport(null)
        }}
      >
        You have unsent changes at this destination. Importing this row will replace your unsent draft.
      </ConfirmDialog>
    </div>
  )
}

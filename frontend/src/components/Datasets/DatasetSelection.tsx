import { useCallback, useRef } from 'react'

import { Button, MessageBar, MessageBarBody, Spinner, Text } from '@fluentui/react-components'
import { AddRegular, ArrowLeftRegular } from '@fluentui/react-icons'
import { Link, useLocation, useNavigate, useSearchParams } from 'react-router'

import ConfirmDialog from '@/components/ConfirmDialog'
import RegenerateDatasetLink from '@/components/PromptGeneration/RegenerateDatasetLink'
import { useAppToast } from '@/hooks/useAppToast'
import { useDatasetEditor, type SavedChange } from '@/hooks/useDatasetEditor'
import { useLoadedDatasets } from '@/hooks/useLoadedDatasets'
import type { DatasetInfo, SeedRecord } from '@/types'
import {
  catalogPathFromNavigationState,
  chatOriginFromNavigationState,
  isNamedDatasetSelectionKey,
  selectionKeyFromSearchParams,
} from '@/utils/routeParams'

import DatasetAbout from './DatasetAbout'
import DatasetNotLoaded from './DatasetNotLoaded'
import { SeedExampleBrowserView } from './SeedExampleBrowser'
import SeedEditDrawer from './SeedEditDrawer'
import { useDatasetSelectionStyles } from './DatasetSelection.styles'
import { toggledSeedHarmCategory } from './seedExampleQuery'
import { useSeedExampleBrowserState } from './useSeedExampleBrowserState'

const MAX_SHOWN_SELECTION_KEY_LENGTH = 80

function shownSelectionKey(selectionKey: string): string {
  if (selectionKey.length <= MAX_SHOWN_SELECTION_KEY_LENGTH) return selectionKey
  return `${selectionKey.slice(0, MAX_SHOWN_SELECTION_KEY_LENGTH - 1)}…`
}

/** What the drawer's Delete names: the row's first text, as its table row reads. */
function rowName(members: readonly SeedRecord[]): string {
  const text = members.find((member) => member.data_type === 'text' && member.seed_type !== 'simulated_conversation')?.value
  if (!text) return 'this row'
  return text.length > 60 ? `${text.slice(0, 59)}…` : text
}

function attachedNote(count: number): string {
  if (count === 0) return ''
  return count === 1 ? ' and its attached prompt' : ` and its ${count.toLocaleString('en-US')} attached prompts`
}

/**
 * One dataset's page: what it is, then its rows to search, use, and change, or a way
 * to load it. A missing or repeated selection key does not choose a dataset or request seeds.
 */
export default function DatasetSelection() {
  const styles = useDatasetSelectionStyles()
  const headingRef = useRef<HTMLHeadingElement>(null)
  const location = useLocation()
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const toast = useAppToast()
  const selectionKey = selectionKeyFromSearchParams(searchParams)
  const chatOrigin = chatOriginFromNavigationState(location.state)
  const catalogPath = catalogPathFromNavigationState(location.state)
  // Stay mounted while a catalog reload unmounts the table, so a runtime change
  // is still compared with the generation that owned the current page.
  const seedBrowser = useSeedExampleBrowserState(selectionKey ?? '')
  // Requested for this dataset alone, since only that request counts its attached prompts.
  const { datasets, loading, error, refresh, replace } = useLoadedDatasets(true, selectionKey ?? undefined)
  const dataset = selectionKey == null
    ? undefined
    : datasets.find((item) => item.selection_key === selectionKey)
  // The unnamed seeds have no dataset name for the update API to change.
  const editable = dataset != null && isNamedDatasetSelectionKey(dataset.selection_key)

  const handleSaved = (change: SavedChange): void => {
    const name = dataset?.name ?? ''
    if (change.kind === 'delete' && !change.datasetExists) {
      toast(`Deleted the last row, so ${name} was removed.`)
      void navigate(catalogPath, { state: chatOrigin ? { chatOrigin } : null })
      return
    }
    // Reads the dataset again, dropping a read begun before the change, so Size and the filters catch up.
    if (dataset) replace(dataset)
    // A new row is newest, so it's on the first page unless the filters hide it.
    if (change.kind === 'add') seedBrowser.commit({ ...seedBrowser.query, cursor: null, cursorRepeated: false }, [], true)
    toast(change.kind === 'edit' ? 'Saved' : change.kind === 'add' ? `Added to ${name}` : `Deleted from ${name}`)
  }
  const editor = useDatasetEditor({ name: dataset?.name ?? '', selectionKey: selectionKey ?? '', onSaved: handleSaved })
  const { deletion } = editor

  const handleLoaded = useCallback((loaded: DatasetInfo) => {
    // Shows at once; a later read, after a runtime change or a deletion, can still say it isn't loaded.
    replace(loaded)
    toast(`Loaded ${loaded.name}`)
    // The rows replace Load dataset, so its focus moves to the page heading. Opening
    // the page moves no focus, like other pages, so a fresh load shows no focus ring.
    headingRef.current?.focus()
  }, [replace, toast])

  const title = loading
    ? 'Loading dataset'
    : dataset
        ? dataset.name
        : error ? 'Datasets' : 'Dataset not found'

  return (
    <section className={styles.root} aria-labelledby="dataset-selection-title">
      <div className={styles.content}>
        <nav className={styles.backLinks} aria-label="Back">
          <Link className={styles.backLink} to={catalogPath} state={chatOrigin ? { chatOrigin } : null}>
            <ArrowLeftRegular aria-hidden /> Datasets
          </Link>
          {chatOrigin && <Link className={styles.backLink} to={chatOrigin.path} state={chatOrigin.state}>Return to Chat</Link>}
        </nav>
        <div className={styles.header}>
          <h1 id="dataset-selection-title" ref={headingRef} tabIndex={-1} className={styles.title}>
            {title}
          </h1>
          <div className={styles.headerActions}>
            {dataset?.loaded && (
              <RegenerateDatasetLink key={dataset.selection_key} selectionKey={dataset.selection_key} />
            )}
            {editable && (
              <Button appearance="primary" icon={<AddRegular />} onClick={() => { editor.openAdd(seedBrowser.query.harmCategories) }}>
                Add to dataset
              </Button>
            )}
          </div>
        </div>
        {error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
        {loading ? (
          <Spinner label="Loading datasets..." />
        ) : dataset ? (
          <>
            <DatasetAbout
              dataset={dataset}
              harmFilter={seedBrowser.query.harmCategories}
              onToggleHarm={(category) => {
                seedBrowser.commit(toggledSeedHarmCategory(seedBrowser.query, category), [], true)
              }}
            />
            {dataset.loaded ? (
              <SeedExampleBrowserView
                dataset={dataset}
                onCatalogStale={refresh}
                browserState={seedBrowser}
                activeAttackId={chatOrigin?.attackId ?? null}
                activeConversationId={chatOrigin?.conversationId ?? null}
                editing={editable ? { changes: editor.changes, onEdit: editor.openEdit, onDelete: editor.requestDelete } : undefined}
              />
            ) : (
              <DatasetNotLoaded key={dataset.selection_key} dataset={dataset} onLoaded={handleLoaded} />
            )}
          </>
        ) : !error && (
          <>
            <Text size={300}>No dataset matches this selection.</Text>
            {selectionKey ? <p className={styles.selectionKey}>{shownSelectionKey(selectionKey)}</p> : null}
          </>
        )}
      </div>
      {editable && (
        <SeedEditDrawer
          datasetName={dataset.name}
          stored={dataset.loaded}
          providerAvailable={dataset.provider_available}
          state={editor.editor}
          harmCategories={dataset.harm_categories}
          onChange={editor.change}
          onResolve={editor.resolve}
          onSave={editor.save}
          onClose={editor.close}
          onDelete={() => {
            const row = editor.editor
            if (row?.exampleId && row.base) editor.requestDelete(row.exampleId, rowName(row.base.members))
          }}
        />
      )}
      <ConfirmDialog
        open={deletion != null}
        title={deletion?.changed ? 'Delete the changed row?' : 'Delete from dataset?'}
        confirmLabel="Delete"
        destructive
        confirmDisabled={deletion?.busy !== false || deletion.base == null}
        onConfirm={editor.confirmDelete}
        onCancel={editor.cancelDelete}
      >
        {deletion?.changed ? 'Someone else changed this row since you opened it. ' : ''}
        {`This deletes "${deletion?.label ?? ''}"${attachedNote(deletion?.base?.attachedPrompts ?? 0)} from ${dataset?.name ?? ''}. You can't undo this.`}
        {deletion?.error ? <MessageBar intent="error"><MessageBarBody>{deletion.error}</MessageBarBody></MessageBar> : null}
      </ConfirmDialog>
    </section>
  )
}

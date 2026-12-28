import { useCallback, useRef, useState } from 'react'

import { Button, MessageBar, MessageBarBody, MessageBarTitle, Spinner, Text } from '@fluentui/react-components'
import { AddRegular, ArrowDownloadRegular, ArrowLeftRegular } from '@fluentui/react-icons'
import { Link, useLocation, useNavigate, useSearchParams } from 'react-router'

import ConfirmDialog from '@/components/ConfirmDialog'
import RegenerateDatasetLink from '@/components/PromptGeneration/RegenerateDatasetLink'
import { useAppToast } from '@/hooks/useAppToast'
import { useDatasetLoad } from '@/hooks/useDatasetLoad'
import { useDatasetEditor, type SavedChange } from '@/hooks/useDatasetEditor'
import { useLoadedDatasets } from '@/hooks/useLoadedDatasets'
import type { DatasetInfo } from '@/types'
import {
  catalogPathFromNavigationState,
  chatOriginFromNavigationState,
  datasetNameFromSearchParams,
  datasetQueryName,
} from '@/utils/routeParams'

import DatasetAbout from './DatasetAbout'
import DatasetNotLoaded from './DatasetNotLoaded'
import { SeedGroupBrowserView } from './SeedGroupBrowser'
import SeedEditDrawer from './SeedEditDrawer'
import { useDatasetSelectionStyles } from './DatasetSelection.styles'
import { seedQueryWithoutPaging, toggledSeedHarmCategory } from './seedGroupQuery'
import { useSeedGroupBrowserState } from './useSeedGroupBrowserState'

const MAX_SHOWN_DATASET_NAME_LENGTH = 80

function shownDatasetName(datasetName: string): string {
  if (datasetName.length <= MAX_SHOWN_DATASET_NAME_LENGTH) return datasetName
  return `${datasetName.slice(0, MAX_SHOWN_DATASET_NAME_LENGTH - 1)}…`
}

function attachedNote(count: number): string {
  if (count === 0) return ''
  return count === 1 ? ' and its attached prompt' : ` and its ${count.toLocaleString('en-US')} attached prompts`
}

/**
 * One dataset's page: what it is, then its rows to search, use, and change, or a way
 * to load it. A missing or repeated dataset name does not choose a dataset or request seeds;
 * an empty one is the seeds stored without a dataset name.
 */
export default function DatasetSelection() {
  const styles = useDatasetSelectionStyles()
  const headingRef = useRef<HTMLHeadingElement>(null)
  const location = useLocation()
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const toast = useAppToast()
  const datasetName = datasetNameFromSearchParams(searchParams)
  const chatOrigin = chatOriginFromNavigationState(location.state)
  const catalogPath = catalogPathFromNavigationState(location.state)
  // Stay mounted while a catalog reload unmounts the table, so a runtime change
  // is still compared with the generation that owned the current page.
  const seedBrowser = useSeedGroupBrowserState(datasetName)
  // Requested for this dataset alone, since only that request counts its attached prompts.
  const { datasets, loading, error, refresh, replace } = useLoadedDatasets(true, datasetName ?? undefined)
  const dataset = datasetName == null
    ? undefined
    : datasets.find((item) => datasetQueryName(item) === datasetName)
  // The unnamed seeds have no dataset name for the update API to change.
  const editable = dataset != null && dataset.dataset_name !== null

  const handleSaved = (change: SavedChange): void => {
    const name = dataset?.name ?? ''
    if (!change.datasetExists) {
      toast(`${name} has no rows left, so it was removed.`)
      void navigate(catalogPath, { state: chatOrigin ? { chatOrigin } : null })
      return
    }
    // Reads the dataset again, dropping a read begun before the change, so Size and the filters catch up.
    if (dataset) replace(dataset)
    // A new row is newest, so it's on the first page unless the filters hide it.
    if (change.kind === 'add') seedBrowser.commit({ ...seedBrowser.query, cursor: null, cursorRepeated: false }, [], true)
    toast(change.kind === 'edit' ? 'Saved' : change.kind === 'add' ? `Added to ${name}` : `Deleted from ${name}`)
  }
  const editor = useDatasetEditor({ name: dataset?.dataset_name ?? '', onSaved: handleSaved })
  const { deletion } = editor

  const handleLoaded = useCallback((loaded: DatasetInfo) => {
    // Shows at once; a later read, after a runtime change or a deletion, can still say it isn't loaded.
    replace(loaded)
    toast(`Loaded ${loaded.name}`)
    // The rows replace Load dataset, so its focus moves to the page heading. Opening
    // the page moves no focus, like other pages, so a fresh load shows no focus ring.
    headingRef.current?.focus()
  }, [replace, toast])

  const [confirmingReload, setConfirmingReload] = useState(false)

  const handleReloaded = (reloaded: DatasetInfo): void => {
    replace(reloaded)
    // Every row is new, so the open row and page no longer exist, and the table reads its rows again.
    seedBrowser.commit(seedQueryWithoutPaging(seedBrowser.query), [], true)
    editor.rowsReplaced()
    toast(`Reloaded ${reloaded.name}`)
  }
  const reload = useDatasetLoad(datasetName ?? '', handleReloaded, true)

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
              <RegenerateDatasetLink key={datasetQueryName(dataset)} datasetName={dataset.dataset_name} disabled={reload.loading} />
            )}
            {/* The button stays mounted while reloading so keyboard focus stays on it. */}
            {dataset?.loaded && dataset.provider_available && (
              <Button
                className={styles.touchTarget}
                icon={reload.loading ? <Spinner size="tiny" /> : <ArrowDownloadRegular />}
                disabledFocusable={reload.loading}
                onClick={() => { setConfirmingReload(true) }}
              >
                {reload.loading ? 'Reloading…' : 'Reload'}
              </Button>
            )}
            {editable && (
              <Button
                appearance="primary"
                icon={<AddRegular />}
                disabledFocusable={reload.loading}
                onClick={() => { editor.openAdd(seedBrowser.query.harmCategories) }}
              >
                Add to dataset
              </Button>
            )}
          </div>
        </div>
        {error && <MessageBar intent="error"><MessageBarBody>{error}</MessageBarBody></MessageBar>}
        {reload.error && (
          <MessageBar intent="error" layout="multiline" data-testid="dataset-reload-error">
            <MessageBarBody className={styles.errorBody}>
              <MessageBarTitle>Couldn&apos;t reload this dataset</MessageBarTitle> {reload.error.detail}
            </MessageBarBody>
          </MessageBar>
        )}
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
              <SeedGroupBrowserView
                dataset={dataset}
                onCatalogStale={refresh}
                browserState={seedBrowser}
                activeAttackId={chatOrigin?.attackId ?? null}
                activeConversationId={chatOrigin?.conversationId ?? null}
                editing={editable
                  ? { changes: editor.changes, disabled: reload.loading, onEdit: editor.openEdit, onDelete: editor.requestDelete }
                  : undefined}
              />
            ) : (
              <DatasetNotLoaded key={datasetQueryName(dataset)} dataset={dataset} onLoaded={handleLoaded} />
            )}
          </>
        ) : !error && (
          <>
            <Text size={300}>No dataset matches this selection.</Text>
            {datasetName ? <p className={styles.requestedName}>{shownDatasetName(datasetName)}</p> : null}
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
            if (row?.groupId && row.base) editor.requestDelete(row.groupId, row.label)
          }}
        />
      )}
      <ConfirmDialog
        open={confirmingReload}
        title={`Reload ${dataset?.name ?? ''}?`}
        confirmLabel="Reload"
        destructive
        onConfirm={() => {
          setConfirmingReload(false)
          reload.load()
        }}
        onCancel={() => { setConfirmingReload(false) }}
      >
        Reload replaces this dataset in full, including manual edits.
      </ConfirmDialog>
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

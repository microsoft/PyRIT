import { useCallback, useRef, useState } from 'react'

import { MessageBar, MessageBarBody, Spinner, Text } from '@fluentui/react-components'
import { ArrowLeftRegular } from '@fluentui/react-icons'
import { Link, useLocation, useSearchParams } from 'react-router'

import RegenerateDatasetLink from '@/components/PromptGeneration/RegenerateDatasetLink'
import { useAppToast } from '@/hooks/useAppToast'
import { useLoadedDatasets } from '@/hooks/useLoadedDatasets'
import type { DatasetInfo } from '@/types'
import {
  catalogPathFromNavigationState,
  chatOriginFromNavigationState,
  selectionKeyFromSearchParams,
} from '@/utils/routeParams'

import DatasetAbout from './DatasetAbout'
import DatasetNotLoaded from './DatasetNotLoaded'
import { SeedExampleBrowserView } from './SeedExampleBrowser'
import { useDatasetSelectionStyles } from './DatasetSelection.styles'
import { toggledSeedHarmCategory } from './seedExampleQuery'
import { useSeedExampleBrowserState } from './useSeedExampleBrowserState'

const MAX_SHOWN_SELECTION_KEY_LENGTH = 80

function shownSelectionKey(selectionKey: string): string {
  if (selectionKey.length <= MAX_SHOWN_SELECTION_KEY_LENGTH) return selectionKey
  return `${selectionKey.slice(0, MAX_SHOWN_SELECTION_KEY_LENGTH - 1)}…`
}

/**
 * One dataset's page: what it is, then its rows to search and use, or a way
 * to load it. A missing or repeated selection key does not choose a dataset or request seeds.
 */
export default function DatasetSelection() {
  const styles = useDatasetSelectionStyles()
  const headingRef = useRef<HTMLHeadingElement>(null)
  const location = useLocation()
  const [searchParams] = useSearchParams()
  const toast = useAppToast()
  const selectionKey = selectionKeyFromSearchParams(searchParams)
  const chatOrigin = chatOriginFromNavigationState(location.state)
  const catalogPath = catalogPathFromNavigationState(location.state)
  // Stay mounted while a catalog reload unmounts the table, so a runtime change
  // is still compared with the generation that owned the current page.
  const seedBrowser = useSeedExampleBrowserState(selectionKey ?? '')
  // Requested for this dataset alone, since only that request counts its attached prompts.
  const { datasets, loading, error, refresh } = useLoadedDatasets(true, selectionKey ?? undefined)
  // A dataset loaded here shows at once, before the catalog reload lists it.
  const [justLoaded, setJustLoaded] = useState<DatasetInfo | null>(null)
  const listed = selectionKey == null
    ? undefined
    : datasets.find((item) => item.selection_key === selectionKey)
  const dataset = !listed?.loaded && justLoaded != null && justLoaded.selection_key === selectionKey
    ? justLoaded
    : listed

  const handleLoaded = useCallback((loaded: DatasetInfo) => {
    setJustLoaded(loaded)
    refresh()
    toast(`Loaded ${loaded.name}`)
    // The rows replace Load dataset, so its focus moves to the page heading. Opening
    // the page moves no focus, like other pages, so a fresh load shows no focus ring.
    headingRef.current?.focus()
  }, [refresh, toast])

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
          {dataset?.loaded && (
            <RegenerateDatasetLink key={dataset.selection_key} selectionKey={dataset.selection_key} />
          )}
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
    </section>
  )
}

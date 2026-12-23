import { Button, Link, MessageBar, MessageBarBody, MessageBarTitle, Spinner } from '@fluentui/react-components'
import { ArrowDownloadRegular } from '@fluentui/react-icons'

import { useDatasetLoad } from '@/hooks/useDatasetLoad'
import type { DatasetInfo } from '@/types'
import { datasetQueryName } from '@/utils/routeParams'

import { useDatasetNotLoadedStyles } from './DatasetNotLoaded.styles'
import { httpsUrl } from './datasetFacts'

interface DatasetNotLoadedProps {
  readonly dataset: DatasetInfo
  readonly onLoaded: (dataset: DatasetInfo) => void
}

/** A provider's dataset that memory doesn't hold yet, with what loading it needs and a way to load it here. */
export default function DatasetNotLoaded({ dataset, onLoaded }: DatasetNotLoadedProps) {
  const styles = useDatasetNotLoadedStyles()
  const { loading, error, load } = useDatasetLoad(datasetQueryName(dataset), onLoaded)
  const provider = dataset.provider
  const access = httpsUrl(provider?.access_url)
  const environment = provider?.required_environment_variables ?? []
  const loadTime = provider?.load_time ?? []

  return (
    <section className={styles.notLoaded} aria-labelledby="dataset-not-loaded-title">
      <h2 id="dataset-not-loaded-title" className={styles.notLoadedTitle}>Not loaded yet</h2>
      <p className={styles.paragraph}>
        Load it to browse its objectives and prompts here. Scans that use it also load it automatically.
        {loadTime.length > 0 ? ` Estimated load time: ${loadTime.join(', ')}.` : null}
      </p>
      {provider?.unavailable_reason ? <p className={styles.paragraph}>{provider.unavailable_reason}</p> : null}
      {access ? (
        <p className={styles.paragraph}>
          Access:{' '}
          <Link href={access} aria-label={`Access: ${access}`} target="_blank" rel="noopener noreferrer">{access}</Link>
        </p>
      ) : null}
      {environment.length > 0 ? (
        <p className={styles.paragraph}>
          Access may require {environment.join(', ')}. Configuring credentials does not establish permission to
          access the source.
        </p>
      ) : null}
      {error ? (
        <MessageBar intent="error" layout="multiline" data-testid="dataset-load-error">
          <MessageBarBody className={styles.errorBody}>
            <MessageBarTitle>Couldn&apos;t load this dataset</MessageBarTitle> {error.detail}
          </MessageBarBody>
        </MessageBar>
      ) : null}
      {/* The button stays mounted while loading so keyboard focus stays on it. */}
      <Button
        className={styles.touchTarget}
        appearance="primary"
        icon={loading ? <Spinner size="tiny" /> : <ArrowDownloadRegular />}
        disabledFocusable={loading}
        onClick={load}
      >
        {loading ? `Loading ${dataset.name}…` : 'Load dataset'}
      </Button>
    </section>
  )
}

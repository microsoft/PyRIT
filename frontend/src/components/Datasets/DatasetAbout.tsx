import { useId } from 'react'
import type { ReactNode } from 'react'

import { Badge, ToggleButton } from '@fluentui/react-components'
import { GlobeRegular } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import ModalityIcons from '@/components/Modality/ModalityIcons'
import { normalizeScenarioMarkdown } from '@/components/Scenarios/scenarioMarkdown'
import type { DatasetInfo } from '@/types'

import { useDatasetAboutStyles } from './DatasetAbout.styles'
import { counted, httpsUrl, shortUrl, storedModalities } from './datasetFacts'

interface DatasetAboutProps {
  readonly dataset: DatasetInfo
  /** The harm categories the table is filtered by; their chips show pressed. */
  readonly harmFilter: readonly string[]
  readonly onToggleHarm: (category: string) => void
}

function Fact({ term, children }: { term: string; children: ReactNode }) {
  const styles = useDatasetAboutStyles()
  return (
    <div className={styles.fact}>
      <dt className={styles.term}>{term}</dt>
      <dd className={styles.value}>{children}</dd>
    </div>
  )
}

function SizeFact({ dataset }: { dataset: DatasetInfo }) {
  const styles = useDatasetAboutStyles()
  if (!dataset.loaded) {
    const size = dataset.provider?.size ?? []
    if (size.length === 0) return null
    return <Fact term="Size">{`${size.join(', ')} (not loaded)`}</Fact>
  }
  const objectives = dataset.objective_rows ?? 0
  const prompts = dataset.prompt_rows ?? 0
  const rows = [
    ...(objectives > 0 ? [counted(objectives, 'objective')] : []),
    ...(prompts > 0 || objectives === 0 ? [counted(prompts, 'prompt')] : []),
  ]
  const attached = dataset.attached_prompts ?? 0
  return (
    <Fact term="Size">
      <span>{rows.join(', ')}</span>
      {attached > 0 ? <span className={styles.secondary}>{counted(attached, 'attached prompt')}</span> : null}
    </Fact>
  )
}

/** What a dataset is: its description and facts. Harm category chips filter the table below. */
export default function DatasetAbout({ dataset, harmFilter, onToggleHarm }: DatasetAboutProps) {
  const styles = useDatasetAboutStyles()
  const harmLabelId = useId()
  const description = dataset.provider?.description
  const source = httpsUrl(dataset.provider?.source_url)
  const modalities = storedModalities(dataset)
  const harmCategories = dataset.loaded ? dataset.harm_categories : (dataset.provider?.harm_categories ?? [])
  const harmLabel = (category: string): string => dataset.harm_category_labels[category] ?? category

  return (
    <section className={styles.card} aria-label={`About ${dataset.name}`}>
      {description ? (
        <MarkdownContent
          className={styles.description}
          content={normalizeScenarioMarkdown(description)}
          testId="dataset-description"
        />
      ) : null}
      <dl className={styles.facts}>
        {source ? (
          <Fact term="Source">
            <span className={styles.iconValue}>
              <GlobeRegular aria-hidden />
              <a href={source} title={source} aria-label={`Source: ${source}`} target="_blank" rel="noopener noreferrer">
                {shortUrl(source)}
              </a>
            </span>
          </Fact>
        ) : null}
        {modalities.length > 0 ? (
          <Fact term="Modalities"><ModalityIcons modalities={modalities} showLabels /></Fact>
        ) : null}
        <SizeFact dataset={dataset} />
      </dl>
      {harmCategories.length > 0 ? (
        <div className={styles.fact}>
          <span className={styles.term} id={harmLabelId}>Harm categories</span>
          {dataset.loaded ? (
            <div className={styles.chips} role="group" aria-labelledby={harmLabelId}>
              {harmCategories.map((category) => (
                <ToggleButton
                  key={category}
                  className={styles.chip}
                  size="small"
                  shape="circular"
                  // A filled chip reads as selected; the default checked shade is too faint to tell apart.
                  appearance={harmFilter.includes(category) ? 'primary' : 'secondary'}
                  checked={harmFilter.includes(category)}
                  onClick={() => { onToggleHarm(category) }}
                >
                  {harmLabel(category)}
                </ToggleButton>
              ))}
            </div>
          ) : (
            <div className={styles.chips}>
              {harmCategories.map((category) => <Badge key={category} appearance="outline">{harmLabel(category)}</Badge>)}
            </div>
          )}
        </div>
      ) : null}
    </section>
  )
}

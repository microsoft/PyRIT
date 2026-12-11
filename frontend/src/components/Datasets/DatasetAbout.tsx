import { useId, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'

import { Badge, Link, mergeClasses, ToggleButton } from '@fluentui/react-components'
import { GlobeRegular } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import ModalityIcons from '@/components/Modality/ModalityIcons'
import { normalizeScenarioMarkdown } from '@/components/Scenarios/scenarioMarkdown'
import { useOverflowing } from '@/hooks/useOverflowing'
import type { DatasetInfo } from '@/types'

import { useDatasetAboutStyles } from './DatasetAbout.styles'
import { httpsUrl, shortUrl, storedModalities, storedSize } from './datasetFacts'

interface DatasetAboutProps {
  readonly dataset: DatasetInfo
  /** The harm categories the table is filtered by; their chips show pressed. */
  readonly harmFilter: readonly string[]
  readonly onToggleHarm: (category: string) => void
}

const COLLAPSED_HARM_CATEGORY_LIMIT = 6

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
  const { rows, attached } = storedSize(dataset)
  return (
    <Fact term="Size">
      <span>{rows}</span>
      {attached ? <span className={styles.secondary}>{attached}</span> : null}
    </Fact>
  )
}

/** A description clamped to a few lines, so the dataset's rows or Load dataset stay near the top. */
function Description({ description }: { description: string }) {
  const styles = useDatasetAboutStyles()
  const descriptionId = useId()
  const [expanded, setExpanded] = useState(false)
  const descriptionRef = useRef<HTMLDivElement>(null)
  const clampRefs = useMemo(() => [descriptionRef], [])
  // A description that fits gets no toggle.
  const overflowing = useOverflowing(clampRefs, !expanded, description)
  return (
    <div className={styles.descriptionBlock}>
      <div id={descriptionId} ref={descriptionRef} className={mergeClasses(styles.description, !expanded && styles.clamped)}>
        <MarkdownContent content={normalizeScenarioMarkdown(description)} testId="dataset-description" />
      </div>
      {overflowing || expanded ? (
        <Link
          as="button"
          className={styles.toggle}
          aria-expanded={expanded}
          aria-controls={descriptionId}
          onClick={() => { setExpanded(!expanded) }}
        >
          {expanded ? 'Show less' : 'Show more'}
        </Link>
      ) : null}
    </div>
  )
}

function HarmCategories({
  categories,
  loaded,
  harmFilter,
  onToggleHarm,
}: Pick<DatasetAboutProps, 'harmFilter' | 'onToggleHarm'> & {
  readonly categories: readonly string[]
  readonly loaded: boolean
}) {
  const styles = useDatasetAboutStyles()
  const labelId = useId()
  const groupId = useId()
  const [expanded, setExpanded] = useState(false)
  const visible = categories.filter((category, index) =>
    expanded || index < COLLAPSED_HARM_CATEGORY_LIMIT || harmFilter.includes(category),
  )

  return (
    <div className={styles.fact}>
      <span className={styles.term} id={labelId}>Harm categories</span>
      <div id={groupId} className={styles.chips} role="group" aria-labelledby={labelId}>
        {visible.map((category) => loaded ? (
          <ToggleButton
            key={category}
            className={styles.chip}
            size="small"
            shape="circular"
            appearance={harmFilter.includes(category) ? 'primary' : 'secondary'}
            checked={harmFilter.includes(category)}
            onClick={() => { onToggleHarm(category) }}
          >
            {category}
          </ToggleButton>
        ) : <Badge key={category} appearance="outline">{category}</Badge>)}
      </div>
      {expanded || visible.length < categories.length ? (
        <Link
          as="button"
          className={styles.toggle}
          aria-expanded={expanded}
          aria-controls={groupId}
          onClick={() => { setExpanded(!expanded) }}
        >
          {expanded ? 'Show fewer categories' : `Show all categories (${categories.length})`}
        </Link>
      ) : null}
    </div>
  )
}

/** What a dataset is: its description and facts. Harm category chips filter the table below. */
export default function DatasetAbout({ dataset, harmFilter, onToggleHarm }: DatasetAboutProps) {
  const styles = useDatasetAboutStyles()
  const description = dataset.provider?.description
  const source = httpsUrl(dataset.provider?.source_url)
  const modalities = storedModalities(dataset)
  const harmCategories = dataset.loaded ? dataset.harm_categories : (dataset.provider?.harm_categories ?? [])

  return (
    <section className={styles.card} aria-label={`About ${dataset.name}`}>
      {description ? <Description key={dataset.selection_key} description={description} /> : null}
      <dl className={styles.facts}>
        {source ? (
          <Fact term="Source">
            <span className={styles.iconValue}>
              <GlobeRegular aria-hidden />
              <Link href={source} title={source} aria-label={`Source: ${source}`} target="_blank" rel="noopener noreferrer">
                {shortUrl(source)}
              </Link>
            </span>
          </Fact>
        ) : null}
        {modalities.length > 0 ? (
          <Fact term="Modalities"><ModalityIcons modalities={modalities} showLabels /></Fact>
        ) : null}
        <SizeFact dataset={dataset} />
      </dl>
      {harmCategories.length > 0 ? (
        <HarmCategories
          key={dataset.selection_key}
          categories={harmCategories}
          loaded={dataset.loaded}
          harmFilter={harmFilter}
          onToggleHarm={onToggleHarm}
        />
      ) : null}
    </section>
  )
}

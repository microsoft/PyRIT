import { useId, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'

import {
  Badge, Link, mergeClasses, Popover, PopoverSurface, PopoverTrigger, ToggleButton,
} from '@fluentui/react-components'
import {
  ArrowRepeatAllRegular,
  CalendarRegular,
  CheckmarkCircleRegular,
  DocumentQuestionMarkRegular,
  DocumentRegular,
  GlobeRegular,
  LockClosedRegular,
  MoneyOffRegular,
  PersonRegular,
  QuestionCircleRegular,
} from '@fluentui/react-icons'
import type { FluentIcon } from '@fluentui/react-icons'

import MarkdownContent from '@/components/Markdown/MarkdownContent'
import ModalityIcons from '@/components/Modality/ModalityIcons'
import { normalizeScenarioMarkdown } from '@/components/Scenarios/scenarioMarkdown'
import { useOverflowing } from '@/hooks/useOverflowing'
import type { DatasetInfo, DatasetLicense, DatasetLicenseKind, DatasetPaper } from '@/types'
import { formatDay } from '@/utils/formatDay'
import { datasetQueryName } from '@/utils/routeParams'

import { useDatasetAboutStyles } from './DatasetAbout.styles'
import {
  authorsLabel, groupsLabel, httpsUrl, LICENSE_KIND_LABELS, shortUrl, storedModalities, storedSize,
} from './datasetFacts'

const LICENSE_ICONS: Readonly<Record<DatasetLicenseKind, FluentIcon>> = {
  permissive: CheckmarkCircleRegular,
  attribution: PersonRegular,
  share_alike: ArrowRepeatAllRegular,
  non_commercial: MoneyOffRegular,
  restricted: LockClosedRegular,
  unknown: DocumentQuestionMarkRegular,
}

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
      <dd className={styles.value} data-testid={`dataset-fact-${term.toLowerCase().replace(/\s+/g, '-')}`}>{children}</dd>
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

/** The license the source states: an icon for its kind, its name, and what the kind allows, linked to its terms. */
function LicenseFact({ license }: { license: DatasetLicense | null | undefined }) {
  const styles = useDatasetAboutStyles()
  if (!license) {
    return (
      <Fact term="License">
        <span className={mergeClasses(styles.iconValue, styles.undeclared)}>
          <QuestionCircleRegular aria-hidden />
          Not declared
        </span>
      </Fact>
    )
  }
  const Icon = LICENSE_ICONS[license.kind]
  const url = httpsUrl(license.url)
  const kindLabel = LICENSE_KIND_LABELS[license.kind]
  const value = (
    <span className={styles.stack}>
      <span>{license.name}</span>
      {kindLabel ? <span className={styles.secondary}>{kindLabel}</span> : null}
    </span>
  )
  return (
    <Fact term="License">
      <span className={styles.iconValue} data-license-kind={license.kind}>
        <Icon aria-hidden className={styles[license.kind]} />
        {/* The kind is part of the link: for use restrictions, the link is the page that states them. */}
        {url ? (
          <Link
            href={url}
            title={url}
            aria-label={kindLabel ? `License: ${license.name}, ${kindLabel}` : `License: ${license.name}`}
            target="_blank"
            rel="noopener noreferrer"
          >
            {value}
          </Link>
        ) : value}
      </span>
    </Fact>
  )
}

/** The first author and group, with every name a click away. */
function AuthorsFact({ authors, groups }: { authors: readonly string[]; groups: readonly string[] }) {
  const styles = useDatasetAboutStyles()
  if (authors.length === 0 && groups.length === 0) return null
  const lead = authors.length > 0 ? authorsLabel(authors) : groupsLabel(groups)
  const detail = authors.length > 0 && groups.length > 0 ? groupsLabel(groups) : null
  const listed = authors.length > 1 || groups.length > 1
  const summary = (
    <>
      <span>{lead}</span>
      {detail ? <span className={styles.secondary}>{detail}</span> : null}
    </>
  )
  return (
    <Fact term="Authors">
      {listed ? (
        <Popover inline positioning="below-start" withArrow trapFocus>
          {/* The whole summary, "and N more" included, opens the list. */}
          <PopoverTrigger disableButtonEnhancement>
            <Link as="button" className={styles.authorsButton} aria-label={detail ? `${lead}, ${detail}` : lead}>
              {summary}
            </Link>
          </PopoverTrigger>
          {/* The open list covers the row toolbar, so focus stays in it until Escape returns it to the trigger. */}
          <PopoverSurface role="dialog" aria-label="Authors and groups" tabIndex={-1} className={styles.authorsSurface}>
            <div className={styles.authorsLists}>
              {authors.length > 0 ? (
                <div className={styles.fact}>
                  <span className={styles.term}>Authors</span>
                  <ul className={styles.names}>{authors.map((author) => <li key={author}>{author}</li>)}</ul>
                </div>
              ) : null}
              {groups.length > 0 ? (
                <div className={styles.fact}>
                  <span className={styles.term}>Groups</span>
                  <ul className={styles.names}>{groups.map((group) => <li key={group}>{group}</li>)}</ul>
                </div>
              ) : null}
            </div>
          </PopoverSurface>
        </Popover>
      ) : summary}
    </Fact>
  )
}

/** The paper that introduces the dataset, by its title. */
function PaperLink({ paper }: { paper: DatasetPaper | null | undefined }) {
  const styles = useDatasetAboutStyles()
  const url = httpsUrl(paper?.url)
  if (!paper || !url) return null
  return (
    <span className={styles.iconValue}>
      <DocumentRegular aria-hidden />
      <Link href={url} title={url} aria-label={`Paper: ${paper.title ?? url}`} target="_blank" rel="noopener noreferrer">
        {paper.title ?? shortUrl(url)}
      </Link>
    </span>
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
  const added = formatDay(dataset.first_added_at)
  const modalities = storedModalities(dataset)
  const harmCategories = dataset.loaded ? dataset.harm_categories : (dataset.provider?.harm_categories ?? [])

  return (
    <section className={styles.card} aria-label={`About ${dataset.name}`}>
      {description ? <Description key={datasetQueryName(dataset)} description={description} /> : null}
      <PaperLink paper={dataset.provider?.paper} />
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
        {added ? (
          <Fact term="Added">
            <span className={styles.iconValue}>
              <CalendarRegular aria-hidden />
              {added}
            </span>
          </Fact>
        ) : null}
        <LicenseFact license={dataset.provider?.license} />
        {modalities.length > 0 ? (
          <Fact term="Modalities"><ModalityIcons modalities={modalities} showLabels /></Fact>
        ) : null}
        <SizeFact dataset={dataset} />
        {/* Authors come from stored seeds, so a dataset shows them once loaded. */}
        {dataset.loaded ? <AuthorsFact authors={dataset.authors ?? []} groups={dataset.groups ?? []} /> : null}
      </dl>
      {harmCategories.length > 0 ? (
        <HarmCategories
          key={datasetQueryName(dataset)}
          categories={harmCategories}
          loaded={dataset.loaded}
          harmFilter={harmFilter}
          onToggleHarm={onToggleHarm}
        />
      ) : null}
    </section>
  )
}

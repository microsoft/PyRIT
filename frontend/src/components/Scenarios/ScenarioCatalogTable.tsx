import { type ReactNode, useCallback, useEffect, useId, useRef, useState } from 'react'

import {
  Button,
  mergeClasses,
  Table,
  TableBody,
  TableCell,
  TableHeader,
  TableHeaderCell,
  TableRow,
  Text,
} from '@fluentui/react-components'
import { ChevronDownRegular, ChevronUpRegular } from '@fluentui/react-icons'
import { Link } from 'react-router'

import type { PresetTechnique, ScenarioDatasetSizeEstimate, ScenarioDatasetSummary } from '@/types'

import { SCANNER_CELL_PADDING_CLASS, useScenarioCatalogTableStyles } from './ScenarioCatalogTable.styles'

const DESCRIPTION_OVERFLOW_TOLERANCE_PX = 2
/** A collapsed row lists this many techniques; with more, it lists one fewer and counts the rest. */
const COLLAPSED_TECHNIQUE_LIMIT = 5

/** Column headings, repeated as labels when rows stack on narrow screens. */
export interface ScannerColumnLabels {
  readonly scenario: string
  /** Adds a requirements column with this heading; each row then passes its `requirements`. */
  readonly requirements?: string
  readonly datasets: string
  readonly techniques: string
  /** Adds a run size column with this heading; each row then passes its `runSize`. */
  readonly runSize?: string
  /** Adds an actions column with this heading; each row then passes its `actions`. */
  readonly actions?: string
}


function formatObjectiveCount(value: number): string {
  return `${value.toLocaleString()} objective${value === 1 ? '' : 's'}`
}

function formatSizeBound(size: ScenarioDatasetSizeEstimate): string {
  switch (size.kind) {
    case 'bounded':
      return `Up to ${formatObjectiveCount(size.value)}`
    case 'all_available':
      return 'All available data (configured child limits still apply)'
    case 'indeterminate':
      return size.detail
  }
}

interface CellSummaryProps {
  heading: string
  detail: string
  detailId?: string | undefined
}

/** A bold heading over its details, which wrap together as small secondary text. */
export function CellSummary({ heading, detail, detailId }: CellSummaryProps) {
  const styles = useScenarioCatalogTableStyles()

  return (
    <div className={styles.compactStack}>
      <Text weight="semibold">{heading}</Text>
      <Text id={detailId} size={200} className={styles.secondaryText}>{breakableName(detail)}</Text>
    </div>
  )
}

interface DatasetSummaryProps {
  datasets: ScenarioDatasetSummary[]
  declaredDatasets: string[]
  /** Null while the size is unknown, which omits the size line. */
  datasetSize: ScenarioDatasetSizeEstimate | null
}

export function DatasetSummary({ datasets, declaredDatasets, datasetSize }: DatasetSummaryProps) {
  const styles = useScenarioCatalogTableStyles()

  if (datasets.length === 0 && declaredDatasets.length === 0) {
    return <Text weight="semibold">No default datasets</Text>
  }

  const datasetNames = declaredDatasets.length > 0
    ? declaredDatasets
    : datasets.map((dataset) => dataset.name)

  return (
    <div className={styles.compactStack}>
      {datasetSize && <Text weight="semibold">{formatSizeBound(datasetSize)}</Text>}
      <Text size={200} className={styles.secondaryText}>{breakableName(datasetNames.join(' · '))}</Text>
    </div>
  )
}

/** Lets a long name such as `all:converter.translation_spanish` wrap after ':', '.', or '_' rather than mid-word. */
function breakableName(text: string): ReactNode[] {
  let offset = 0
  return text.split(/(?<=[.:_])/).flatMap((part, index) => {
    const start = offset
    offset += part.length
    return index === 0 ? [part] : [<wbr key={start} />, part]
  })
}

interface TechniqueSummaryProps {
  techniques: PresetTechnique[]
  /** Lists every technique; otherwise a long list shows its first few and counts the rest. */
  expanded: boolean
  listId?: string
}

/** How many techniques run, then their names, each with the converters the run applies to it. */
export function TechniqueSummary({ techniques, expanded, listId }: TechniqueSummaryProps) {
  const shown = expanded || techniques.length <= COLLAPSED_TECHNIQUE_LIMIT
    ? techniques
    : techniques.slice(0, COLLAPSED_TECHNIQUE_LIMIT - 1)
  const hiddenCount = techniques.length - shown.length
  const names = shown.map(({ name, converters }) => (
    converters.length > 0 ? `${name} with ${converters.join(', ')}` : name
  ))

  return (
    <CellSummary
      heading={`${techniques.length} technique${techniques.length === 1 ? '' : 's'}`}
      detail={[...names, ...(hiddenCount > 0 ? [`+${hiddenCount} more`] : [])].join(' · ')}
      detailId={listId}
    />
  )
}

interface CollapsibleContentProps {
  children: ReactNode
  collapsedClassName: string
  contentId: string
  contentKey: string
  expanded: boolean
  onClippedChange: (clipped: boolean) => void
}

function CollapsibleContent({
  children,
  collapsedClassName,
  contentId,
  contentKey,
  expanded,
  onClippedChange,
}: CollapsibleContentProps) {
  const contentRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const content = contentRef.current
    if (!content || expanded) {
      return
    }

    const updateClippedState = () => {
      onClippedChange(content.scrollHeight - content.clientHeight > DESCRIPTION_OVERFLOW_TOLERANCE_PX)
    }
    updateClippedState()

    const resizeObserver = new ResizeObserver(updateClippedState)
    resizeObserver.observe(content)
    return () => resizeObserver.disconnect()
  }, [contentKey, expanded, onClippedChange])

  return (
    <div
      id={contentId}
      ref={contentRef}
      className={expanded ? undefined : collapsedClassName}
    >
      {children}
    </div>
  )
}

interface ScannerRowProps {
  columns: ScannerColumnLabels
  testId: string
  name: string
  /** Shown on hover over the name, such as the full scenario id behind a short name. */
  nameTitle?: string
  /** Where the name, and the whole row, link. Null renders the name as plain text. */
  path: string | null
  /** Router location state the link carries. */
  linkState?: unknown
  /** Always-visible details between the name and the collapsible description. */
  summary?: ReactNode
  description: ReactNode | null
  /** Changes with the description content so its overflow is measured again. */
  descriptionKey: string
  /** What the scenario needs, shown when `columns` has a requirements heading. */
  requirements?: ReactNode
  datasets: ReactNode
  techniques: PresetTechnique[]
  /** Shown when `columns` has a run size heading. */
  runSize?: ReactNode
  /** Row actions, shown when `columns` has an actions heading. */
  actions?: ReactNode
  /** Marks a row with problems the operator should fix. */
  attention?: boolean
}

/** One scenario: its purpose and a cell for each heading in `columns`, with long text collapsed. */
export function ScannerRow({
  columns,
  testId,
  name,
  nameTitle,
  path,
  linkState,
  summary,
  description,
  descriptionKey,
  requirements,
  datasets,
  techniques,
  runSize,
  actions,
  attention = false,
}: ScannerRowProps) {
  const styles = useScenarioCatalogTableStyles()
  const descriptionId = useId()
  const techniquesId = useId()
  const [expanded, setExpanded] = useState(false)
  const [descriptionClipped, setDescriptionClipped] = useState(false)
  const handleDescriptionClippedChange = useCallback((clipped: boolean) => {
    setDescriptionClipped(clipped)
  }, [])
  const hasDescription = description !== null
  const hasTechniques = techniques.length > 0
  const techniquesClipped = techniques.length > COLLAPSED_TECHNIQUE_LIMIT
  const rowCanExpand = (hasDescription && descriptionClipped) || (hasTechniques && techniquesClipped)
  const controlledIds = [
    ...(hasDescription ? [descriptionId] : []),
    ...(hasTechniques ? [techniquesId] : []),
  ].join(' ')
  const cellClassName = mergeClasses(
    styles.tableCell,
    styles.tableCellPadding,
    SCANNER_CELL_PADDING_CLASS,
  )

  return (
    <TableRow
      className={mergeClasses(
        styles.summaryRow,
        path !== null && styles.linkedRow,
        attention && styles.attentionRow,
      )}
      data-testid={testId}
    >
      <TableCell className={cellClassName}>
        <Text className={styles.mobileLabel} size={200} weight="semibold">
          {columns.scenario}
        </Text>
        <div className={styles.scenarioSummary}>
          {path === null ? (
            <Text weight="semibold" title={nameTitle}>{breakableName(name)}</Text>
          ) : (
            // The link stretches over the row, so the whole row opens it while the name stays a real link.
            // Its label keeps the name whole, since some accessible-name algorithms read <wbr> as a space.
            <Link
              to={path}
              state={linkState}
              title={nameTitle}
              aria-label={name}
              className={mergeClasses(styles.scenarioLink, styles.stretchedLink)}
            >
              {breakableName(name)}
            </Link>
          )}
          {summary}
          {hasDescription && (
            <CollapsibleContent
              contentId={descriptionId}
              contentKey={descriptionKey}
              expanded={expanded}
              collapsedClassName={styles.purposePreviewCollapsed}
              onClippedChange={handleDescriptionClippedChange}
            >
              {description}
            </CollapsibleContent>
          )}
          {rowCanExpand && (
            <Button
              appearance="transparent"
              size="small"
              className={styles.descriptionToggle}
              icon={expanded ? <ChevronUpRegular /> : <ChevronDownRegular />}
              aria-controls={controlledIds}
              aria-expanded={expanded}
              aria-label={`${expanded ? 'Collapse' : 'Expand'} row details for ${name}`}
              onClick={() => setExpanded((current) => !current)}
            />
          )}
        </div>
      </TableCell>
      {columns.requirements !== undefined && (
        <TableCell className={cellClassName}>
          <Text className={styles.mobileLabel} size={200} weight="semibold">
            {columns.requirements}
          </Text>
          {requirements}
        </TableCell>
      )}
      <TableCell className={cellClassName}>
        <Text className={styles.mobileLabel} size={200} weight="semibold">
          {columns.datasets}
        </Text>
        {datasets}
      </TableCell>
      <TableCell className={cellClassName}>
        <Text className={styles.mobileLabel} size={200} weight="semibold">
          {columns.techniques}
        </Text>
        {hasTechniques ? (
          <TechniqueSummary techniques={techniques} expanded={expanded} listId={techniquesId} />
        ) : (
          <Text weight="semibold">No default techniques</Text>
        )}
      </TableCell>
      {columns.runSize !== undefined && (
        <TableCell className={cellClassName}>
          <Text className={styles.mobileLabel} size={200} weight="semibold">
            {columns.runSize}
          </Text>
          {runSize}
        </TableCell>
      )}
      {columns.actions !== undefined && (
        <TableCell className={cellClassName}>
          <Text className={styles.mobileLabel} size={200} weight="semibold">
            {columns.actions}
          </Text>
          <div className={styles.actions}>{actions}</div>
        </TableCell>
      )}
    </TableRow>
  )
}

interface ScenarioCatalogTableProps {
  label: string
  columns: ScannerColumnLabels
  /** `ScannerRow` elements built with the same `columns`. */
  children: ReactNode
}

/** The Scanner's scenario table; it stacks each row into a labelled card on narrow screens. */
export default function ScenarioCatalogTable({ label, columns, children }: ScenarioCatalogTableProps) {
  const styles = useScenarioCatalogTableStyles()
  const withActions = columns.actions !== undefined
  const headerCellClassName = (columnClassName: string): string => mergeClasses(
    columnClassName,
    styles.tableHeaderCell,
    SCANNER_CELL_PADDING_CLASS,
  )

  return (
    <div className={styles.tableContainer}>
      <Table
        className={mergeClasses(styles.table, withActions && styles.tableWithActions)}
        size="small"
        aria-label={label}
      >
        <TableHeader className={styles.tableHeader}>
          <TableRow>
            <TableHeaderCell className={headerCellClassName(styles.scenarioColumn)}>
              {columns.scenario}
            </TableHeaderCell>
            {columns.requirements !== undefined && (
              <TableHeaderCell className={headerCellClassName(styles.requirementsColumn)}>
                {columns.requirements}
              </TableHeaderCell>
            )}
            <TableHeaderCell
              className={headerCellClassName(withActions ? styles.datasetColumnWithActions : styles.datasetColumn)}
            >
              {columns.datasets}
            </TableHeaderCell>
            <TableHeaderCell
              className={headerCellClassName(withActions ? styles.techniqueColumnWithActions : styles.techniqueColumn)}
            >
              {columns.techniques}
            </TableHeaderCell>
            {columns.runSize !== undefined && (
              <TableHeaderCell
                className={headerCellClassName(withActions ? styles.sizeColumnWithActions : styles.sizeColumn)}
              >
                {columns.runSize}
              </TableHeaderCell>
            )}
            {withActions && (
              <TableHeaderCell className={headerCellClassName(styles.actionsColumn)}>
                {columns.actions}
              </TableHeaderCell>
            )}
          </TableRow>
        </TableHeader>
        <TableBody className={styles.tableBody}>
          {children}
        </TableBody>
      </Table>
    </div>
  )
}

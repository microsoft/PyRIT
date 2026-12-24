import { Fragment, useState, type MouseEvent, type ReactElement } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router'
import {
  Badge, Button, Input, MessageBar, MessageBarBody, Spinner, Table, TableBody, TableCell, TableHeader,
  TableHeaderCell, TableRow, Text, Tooltip, mergeClasses,
} from '@fluentui/react-components'
import { DismissRegular, FilterDismissRegular, SearchRegular } from '@fluentui/react-icons'

import { useScenarioHistoryStyles } from '@/components/History/ScenarioHistory.styles'
import SearchableMultiCombobox from '@/components/SearchableMultiCombobox'
import { useFindingFields } from '@/hooks/useFindingFields'
import { useOperationExecuted } from '@/hooks/useOperationExecuted'
import { useOperationSummaries } from '@/hooks/useOperationSummaries'
import type { AgentCall, FilterOption, FindingFields, Operation, OperationActivity, OperationSummary } from '@/types'
import { severityCountBadges, type SeverityCountBadge } from '@/utils/findingFields'
import { formatDay } from '@/utils/formatDay'
import { useOperationsStyles } from './Operations.styles'
import OperationCreateDialog from './OperationCreateDialog'
import {
  DEFAULT_OPERATION_FILTERS, DEFAULT_OPERATION_SORT, filterOperations, operationDate, operationFiltersFromSearchParams,
  operationFiltersToSearchParams, sortOperations, type OperationFilters, type OperationSort,
  type OperationSortColumn,
} from './operationList'

const SHOWN_NAMES = 3

/** Keeps clicks on a badge and its tooltip from opening the row's operation, so a tap can show the tooltip. */
function TooltipBadge({ content, children }: { content: string; children: ReactElement }) {
  return (
    <span role="presentation" onClick={(event: MouseEvent) => { event.stopPropagation() }}>
      <Tooltip relationship="description" content={content}>{children}</Tooltip>
    </span>
  )
}

interface FindingCountsProps {
  fields: FindingFields
  counts: Record<string, number>
}

function FindingCounts({ fields, counts }: FindingCountsProps) {
  const styles = useOperationsStyles()
  const badges = severityCountBadges(fields, counts)
  if (badges.length === 0) return <Text size={200} className={styles.muted}>No findings</Text>
  return (
    <div className={styles.badgeGroup}>
      {badges.map((badge: SeverityCountBadge) => {
        const text = `${badge.count} ${badge.label}`
        // The Other badge's key can match an option key, so option badges and it use separate key spaces.
        if (badge.tooltip === null) {
          return <Badge key={`option-${badge.key}`} appearance="tint" color={badge.color}>{text}</Badge>
        }
        return (
          <TooltipBadge key="unmatched" content={badge.tooltip}>
            <Badge appearance="tint" color={badge.color} tabIndex={0}>{text}</Badge>
          </TooltipBadge>
        )
      })}
    </div>
  )
}

/** Lists the first names and keeps the rest in a tooltip, so one busy operation doesn't stretch its row. */
function NameList({ names }: { names: string[] }) {
  const styles = useOperationsStyles()
  if (names.length === 0) return <Text size={200} className={styles.muted}>None</Text>
  const shown = names.slice(0, SHOWN_NAMES)
  const hidden = names.slice(SHOWN_NAMES)
  return (
    <div className={styles.names} translate="no">
      {shown.map((name: string, index: number) => (
        <Fragment key={name}>
          <span className={styles.name}>{index < shown.length - 1 ? `${name},` : name}</span>{' '}
        </Fragment>
      ))}
      {hidden.length > 0 && (
        <TooltipBadge content={hidden.join(', ')}>
          <Badge appearance="tint" color="informative" tabIndex={0}>{`+${hidden.length} more`}</Badge>
        </TooltipBadge>
      )}
    </div>
  )
}

function pluralize(count: number, noun: string): string {
  return `${count.toLocaleString()} ${noun}${count === 1 ? '' : 's'}`
}

function ActivityCounts({ activity }: { activity: OperationActivity }) {
  const styles = useScenarioHistoryStyles()
  return (
    <div className={styles.stackedCell}>
      <Text className={styles.nowrap}>{pluralize(activity.attacks, 'attack')}</Text>
      <Text size={200} className={mergeClasses(styles.secondary, styles.nowrap)}>
        {pluralize(activity.scenario_runs, 'scenario run')}
      </Text>
    </div>
  )
}

/** Offers each name once, in alphabetical order. */
function toOptions(names: string[]): FilterOption[] {
  return [...new Set(names)]
    .sort((left: string, right: string) => left.localeCompare(right))
    .map((name: string) => ({ value: name, label: name }))
}

interface OperationFilterBarProps {
  operations: OperationSummary[]
  filters: OperationFilters
  onChange: (filters: OperationFilters) => void
}

function OperationFilterBar({ operations, filters, onChange }: OperationFilterBarProps) {
  const styles = useScenarioHistoryStyles()
  const hasFilters = operationFiltersToSearchParams(filters).size > 0
  return (
    <div className={styles.filters} role="group" aria-label="Operation filters">
      <Tooltip content="Reset all filters" relationship="label">
        <Button className={styles.touchTargetHeight} appearance="subtle" size="small" icon={<FilterDismissRegular />}
          disabledFocusable={!hasFilters} onClick={() => { onChange(DEFAULT_OPERATION_FILTERS) }} />
      </Tooltip>
      <SearchableMultiCombobox
        ariaLabel="Target"
        placeholder="All targets"
        selectedOptions={filters.targets}
        options={toOptions(operations.flatMap((operation: OperationSummary) => operation.activity.targets))}
        onSelect={(targets: string[]) => { onChange({ ...filters, targets }) }}
        testId="operation-target-filter"
        className={styles.filterDropdown}
      />
      <SearchableMultiCombobox
        ariaLabel="Operator"
        placeholder="All operators"
        selectedOptions={filters.operators}
        options={toOptions(operations.flatMap((operation: OperationSummary) => operation.activity.operators))}
        onSelect={(operators: string[]) => { onChange({ ...filters, operators }) }}
        testId="operation-operator-filter"
        className={styles.filterDropdown}
      />
      <div role="search" aria-label="Operations" className={styles.lookupForm}>
        <Tooltip content="Search by name, target, or operator." relationship="description">
          <Input
            className={styles.lookupInput}
            aria-label="Search operations"
            placeholder="Search operations"
            contentBefore={<SearchRegular />}
            contentAfter={filters.search ? (
              <Button className={styles.touchTarget} appearance="transparent" size="small" icon={<DismissRegular />}
                aria-label="Clear search" onClick={() => { onChange({ ...filters, search: '' }) }} />
            ) : null}
            value={filters.search}
            onChange={(_event, data) => { onChange({ ...filters, search: data.value }) }}
          />
        </Tooltip>
      </div>
    </div>
  )
}

interface OperationTableProps {
  operations: OperationSummary[]
  fields: FindingFields | null
  fieldsFailed: boolean
  sort: OperationSort
  onSortChange: (sort: OperationSort) => void
}

function OperationTable({ operations, fields, fieldsFailed, sort, onSortChange }: OperationTableProps) {
  const styles = useOperationsStyles()
  const tableStyles = useScenarioHistoryStyles()
  const navigate = useNavigate()

  const toggleSort = (column: OperationSortColumn): void => {
    const initial = column === 'name' ? 'ascending' : 'descending'
    const reversed = sort.direction === 'ascending' ? 'descending' : 'ascending'
    onSortChange({ column, direction: sort.column === column ? reversed : initial })
  }
  const sortableHeader = (column: OperationSortColumn, label: string) => (
    <TableHeaderCell sortable {...(sort.column === column ? { sortDirection: sort.direction } : {})}
      button={{ className: styles.sortButton, onClick: () => { toggleSort(column) } }}>{label}</TableHeaderCell>
  )

  return (
    <Table className={mergeClasses(tableStyles.table, styles.table)} aria-label="Operations list">
      <TableHeader>
        <TableRow>
          {sortableHeader('name', 'Name')}
          <TableHeaderCell>Targets</TableHeaderCell>
          <TableHeaderCell>Operators</TableHeaderCell>
          <TableHeaderCell>Findings</TableHeaderCell>
          <TableHeaderCell>Activity</TableHeaderCell>
          {sortableHeader('date', 'Date')}
        </TableRow>
      </TableHeader>
      <TableBody>
        {sortOperations(operations, sort).map((operation: OperationSummary) => {
          const path = `/operations/${encodeURIComponent(operation.id)}`
          return (
            <TableRow key={operation.id} className={tableStyles.clickableRow} onClick={() => { void navigate(path) }}>
              <TableCell>
                <Link to={path} className={styles.link} translate="no"
                  onClick={(event: MouseEvent) => { event.stopPropagation() }}>{operation.name}</Link>
              </TableCell>
              <TableCell><NameList names={operation.activity.targets} /></TableCell>
              <TableCell><NameList names={operation.activity.operators} /></TableCell>
              <TableCell>
                {fields !== null ? <FindingCounts fields={fields} counts={operation.finding_counts} />
                  : fieldsFailed ? <Text size={200} className={styles.muted}>Counts unavailable</Text>
                    : <Spinner size="extra-tiny" aria-label="Loading finding counts" />}
              </TableCell>
              <TableCell><ActivityCounts activity={operation.activity} /></TableCell>
              <TableCell className={tableStyles.nowrap}>{formatDay(operationDate(operation))}</TableCell>
            </TableRow>
          )
        })}
      </TableBody>
    </Table>
  )
}

export default function OperationsPage() {
  const styles = useOperationsStyles()
  const pageStyles = useScenarioHistoryStyles()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const { fields, error: fieldsError, retry: retryFields } = useFindingFields()
  const { operations, error, retry } = useOperationSummaries()
  useOperationExecuted((call: AgentCall) => {
    if (call.review.finding) retry()
  })
  // Kept here because the table unmounts while no operation matches the filters.
  const [sort, setSort] = useState<OperationSort>(DEFAULT_OPERATION_SORT)
  const filters = operationFiltersFromSearchParams(searchParams)
  const shown = filterOperations(operations ?? [], filters)

  return (
    <section className={pageStyles.root} aria-label="Operations">
      <header className={pageStyles.header}>
        <div className={pageStyles.headerRow}>
          <Text as="h1" size={500} weight="semibold">Operations</Text>
          <OperationCreateDialog
            trigger={<Button appearance="primary" className={styles.button}>New operation</Button>}
            onCreated={(operation: Operation) => { void navigate(`/operations/${encodeURIComponent(operation.id)}`) }}
          />
        </div>
        <OperationFilterBar
          operations={operations ?? []}
          filters={filters}
          onChange={(next: OperationFilters) => {
            // Typing in the search box updates the URL, which must render before the next keystroke.
            setSearchParams(operationFiltersToSearchParams(next), { replace: true, flushSync: true })
          }}
        />
      </header>
      {fieldsError && <MessageBar intent="error"><MessageBarBody>
        Could not load finding fields: {fieldsError}{' '}
        <Button className={styles.button} aria-label="Retry finding fields" onClick={retryFields}>Retry</Button>
      </MessageBarBody></MessageBar>}
      {error && <MessageBar intent="error"><MessageBarBody>
        Could not load operations: {error}{' '}
        <Button className={styles.button} onClick={retry}>Retry</Button>
      </MessageBarBody></MessageBar>}
      <div className={pageStyles.content}>
        {operations === null ? (
          !error && <div className={pageStyles.emptyState}><Spinner label="Loading operations…" /></div>
        ) : operations.length === 0 ? (
          <div className={pageStyles.emptyState}>
            <Text>No operations yet. Create one to start recording findings.</Text>
          </div>
        ) : shown.length === 0 ? (
          <div className={pageStyles.emptyState}>
            <Text size={400}>No operations found</Text>
            <Text>Try adjusting your filters.</Text>
          </div>
        ) : (
          <OperationTable operations={shown} fields={fields} fieldsFailed={fieldsError !== ''}
            sort={sort} onSortChange={setSort} />
        )}
      </div>
    </section>
  )
}

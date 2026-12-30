import { useState } from 'react'

import {
  Button, Checkbox, Dialog, DialogActions, DialogBody, DialogContent, DialogSurface, DialogTitle, MessageBar,
  MessageBarActions, MessageBarBody, ProgressBar, Spinner, Table, TableBody, TableCell, TableHeader, TableHeaderCell,
  TableRow, Text, mergeClasses,
} from '@fluentui/react-components'

import { useScenarioSeedGroupSearch } from '@/hooks/useScenarioSeedGroupSearch'
import type {
  DatasetInfo, ScenarioRunSizeEstimateRequest, ScenarioSeedGroupSearchResponse, SeedGroupSummary,
} from '@/types'

import { Highlighted } from './AttachedPrompts'
import { rowIssueProblems, storedSeedGroup, storedSeedGroupKey, type ExactSeedGroup } from './exactSeedGroups'
import SeedGroupFilters from './SeedGroupFilters'
import SeedGroupPages from './SeedGroupPages'
import { useSeedGroupPickerDialogStyles } from './SeedGroupPickerDialog.styles'
import {
  clearedSeedFilters, DEFAULT_SEED_PAGE_SIZE, popSeedCursor, pushSeedCursor, seedFiltersActive, seedPageNumber,
  type SeedBrowserQuery,
} from './seedGroupQuery'
import { attachedLabel } from './seedRows'
import { RowBadges, SeedGroupProblems } from './SelectedSeedGroupsList'

/** How many rows the server reads for one page before it answers with what it has (`_MAX_SEARCH_ROWS`). */
const ROWS_READ_PER_PAGE = 200

/**
 * What a page holding no row this scan can run says.
 *
 * A search stops after a fixed number of rows, so with matches left it can only say what it read. A later page
 * can't speak for the rows before it.
 */
function nothingRunnableMessage(
  query: SeedBrowserQuery, page: ScenarioSeedGroupSearchResponse, firstPage: boolean,
): string {
  if (page.pagination.has_more) {
    return `None of the ${firstPage ? 'first' : 'next'} ${ROWS_READ_PER_PAGE} matches can run in this scan.`
  }
  if (!firstPage) return 'No more rows this scan can run.'
  if (seedFiltersActive(query)) return "No row this scan can run matches this search and these filters."
  return "No row in these datasets is one this scan can run."
}

/** Whether a row's badges already say what it holds beyond its objective. */
function badgedAttachments(item: SeedGroupSummary): boolean {
  return item.turn_count > 1 || item.modalities.some((modality) => modality !== 'text')
}

const FIRST_PAGE: SeedBrowserQuery = {
  search: '', datasetNames: [], modalities: [], seedTypes: [], harmCategories: [], limit: DEFAULT_SEED_PAGE_SIZE,
  cursor: null, groupId: null, cursorRepeated: false, groupRepeated: false,
}

interface SeedGroupPickerDialogProps {
  scenarioName: string
  /**
   * The form's other settings, which decide what a row's techniques do with it, read once when the dialog
   * opens. Null while the form doesn't make a request: rows are found, but none is marked.
   */
  scan: Omit<ScenarioRunSizeEstimateRequest, 'seed_groups'> | null
  /** The stored datasets with objectives that the scenario can use. Read once, since a page belongs to its search. */
  datasets: readonly DatasetInfo[]
  selectedKeys: ReadonlySet<string>
  /** Why nothing more can be added, or null. */
  fullMessage: string | null
  onAdd: (seedGroup: ExactSeedGroup) => void
  onRemove: (key: string) => void
  onClose: () => void
}

/** Finds stored seed groups across datasets. Checking a row adds it to the exact list at once. */
export default function SeedGroupPickerDialog({
  scenarioName, scan, datasets, selectedKeys, fullMessage, onAdd, onRemove, onClose,
}: SeedGroupPickerDialogProps) {
  const styles = useSeedGroupPickerDialogStyles()
  const [searched] = useState(() => ({
    scan: { ...(scan ?? {}), dataset_names: datasets.map(({ name }) => name) }, marked: scan !== null, datasets,
  }))
  const [query, setQuery] = useState(FIRST_PAGE)
  const [cursors, setCursors] = useState<readonly (string | null)[]>([])
  // The rows this scan can't run are left out until someone asks for them, which is how they see why.
  const [includeRejected, setIncludeRejected] = useState(false)
  // While rows aren't marked, nothing would say that some are missing, so none is left out.
  const { page, loading, error, retry } = useScenarioSeedGroupSearch(
    scenarioName, searched.scan, query, includeRejected || !searched.marked,
  )
  // The other filters offer what the datasets being searched hold.
  const searchedDatasets = query.datasetNames.length === 0
    ? searched.datasets
    : searched.datasets.filter((dataset) => query.datasetNames.includes(dataset.name))

  const filter = (next: SeedBrowserQuery): void => {
    setQuery({ ...next, cursor: null })
    setCursors([])
  }
  const showNext = (): void => {
    setCursors(pushSeedCursor(cursors, query.cursor))
    setQuery({ ...query, cursor: page?.pagination.next_cursor ?? null })
  }
  const showPrevious = (): void => {
    const previous = popSeedCursor(cursors)
    if (!previous) return
    setCursors(previous.seedCursors)
    setQuery({ ...query, cursor: previous.cursor })
  }

  let rows
  if (page === null) {
    rows = loading ? <Spinner label="Loading rows..." /> : null
  } else if (page.items.length === 0 && page.total > 0 && !loading) {
    // Every row read is one this scan can't run. A search that stopped before the last match says only that.
    rows = (
      <>
        <Text>{nothingRunnableMessage(query, page, cursors.length === 0)}</Text>
        {!includeRejected && (
          <Button className={styles.button} onClick={() => { setIncludeRejected(true); filter(query) }}>
            {"Show rows this scan can't run"}
          </Button>
        )}
      </>
    )
  } else if (page.total === 0 && !loading) {
    rows = seedFiltersActive(query) ? (
      <>
        <Text>No row matches this search and these filters.</Text>
        <Button className={styles.button} onClick={() => { filter(clearedSeedFilters(query)) }}>Clear search and filters</Button>
      </>
    ) : <Text>These datasets have no stored objectives.</Text>
  } else {
    rows = (
      <Table aria-label="Seed groups">
        <TableHeader><TableRow>
          <TableHeaderCell className={styles.selectCell} aria-label="In the exact list" />
          <TableHeaderCell>Objective</TableHeaderCell>
          <TableHeaderCell className={styles.datasetCell}>Dataset</TableHeaderCell>
        </TableRow></TableHeader>
        <TableBody>{page.items.map((item, index) => {
          const key = storedSeedGroupKey(item)
          const selected = selectedKeys.has(key)
          return (
            <TableRow key={key}>
              <TableCell className={mergeClasses(styles.cell, styles.selectCell)}>
                <Checkbox aria-label={item.preview} checked={selected} disabled={fullMessage !== null && !selected}
                  onChange={(_event, data) => {
                    if (data.checked === true) onAdd(storedSeedGroup(item))
                    else onRemove(key)
                  }} />
              </TableCell>
              <TableCell className={styles.cell}>
                <Text block className={styles.text}><Highlighted text={item.preview} search={query.search} /></Text>
                <RowBadges seedGroup={storedSeedGroup(item)} showDataset={false} />
                {/* The badges say a row sends several turns or media; only other attached seeds need the line. */}
                {item.attached_prompts > 0 && !badgedAttachments(item)
                  && <Text block size={200} className={styles.note}>{attachedLabel(item.attached_prompts)}</Text>}
                {searched.marked && <SeedGroupProblems problems={rowIssueProblems(page.seed_group_issues, index)} />}
              </TableCell>
              <TableCell className={mergeClasses(styles.cell, styles.datasetCell)}><Text>{item.dataset_name}</Text></TableCell>
            </TableRow>
          )
        })}</TableBody>
      </Table>
    )
  }

  return (
    <Dialog open onOpenChange={(_event, data) => { if (!data.open) onClose() }}>
      <DialogSurface className={styles.surface}>
        <DialogBody className={styles.body}>
          <DialogTitle>Add from datasets</DialogTitle>
          <DialogContent className={styles.content}>
            <SeedGroupFilters
              query={query}
              searchLabel="Search objectives and prompts"
              datasets={searched.datasets.map((dataset) => dataset.name)}
              seedTypes={['objective']}
              harmCategories={searchedDatasets.flatMap((dataset) => dataset.harm_categories)}
              modalities={searchedDatasets.flatMap((dataset) => dataset.modalities)}
              onChange={filter}
              {...(searched.marked ? {
                includeRejected,
                onIncludeRejectedChange: (next: boolean) => {
                  setIncludeRejected(next)
                  filter(query)
                },
              } : {})}
            />
            {fullMessage !== null && <Text role="status">{fullMessage}</Text>}
            {error !== null && (
              <MessageBar intent="error" layout="multiline">
                <MessageBarBody>{error}</MessageBarBody>
                <MessageBarActions><Button className={styles.button} onClick={retry}>Try again</Button></MessageBarActions>
              </MessageBar>
            )}
            <div className={styles.rows}>
              {page !== null && loading && <ProgressBar className={styles.progress} aria-label="Loading rows" />}
              {rows}
            </div>
            {page !== null && page.total > 0 && (
              <SeedGroupPages
                page={page}
                limit={query.limit}
                pageNumber={seedPageNumber(query, cursors)}
                loading={loading}
                rowsLeftOut={searched.marked && !includeRejected}
                onLimitChange={(limit) => { filter({ ...query, limit }) }}
                onPrevious={showPrevious}
                onNext={showNext}
              />
            )}
          </DialogContent>
          <DialogActions>
            <Button className={styles.button} appearance="primary" onClick={onClose}>Done</Button>
          </DialogActions>
        </DialogBody>
      </DialogSurface>
    </Dialog>
  )
}

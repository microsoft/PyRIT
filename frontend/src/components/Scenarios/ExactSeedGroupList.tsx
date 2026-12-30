import { type ReactNode, useEffect, useRef, useState } from 'react'

import { Button, Link, MessageBar, MessageBarActions, MessageBarBody, Text } from '@fluentui/react-components'
import { AddRegular, ChevronDownRegular, ChevronRightRegular } from '@fluentui/react-icons'

import {
  exactSeedGroup, releaseSeedGroupPreviews, storedSeedGroup, type ExactSeedGroup, type ExactSeedGroupProblem,
} from '@/components/Datasets/exactSeedGroups'
import SeedEditDrawer from '@/components/Datasets/SeedEditDrawer'
import SeedGroupPickerDialog from '@/components/Datasets/SeedGroupPickerDialog'
import SelectedSeedGroupsList from '@/components/Datasets/SelectedSeedGroupsList'
import { useAppToast } from '@/hooks/useAppToast'
import { useAutoRefresh } from '@/hooks/useAutoRefresh'
import { useReturnFocus } from '@/hooks/useReturnFocus'
import { useTypedSeedGroupEditor } from '@/hooks/useTypedSeedGroupEditor'
import { datasetsApi } from '@/services/api'
import { toApiError, type ApiError } from '@/services/errors'
import type { DatasetInfo, ScenarioRunSizeEstimateRequest } from '@/types'
import { fluentRef } from '@/utils/fluentRef'

import { useScenarioDatasetFieldsStyles } from './ScenarioDatasetFields.styles'

/** A longer list says how many seed groups it holds, and can be collapsed. */
const SHORT_LIST_LENGTH = 10

interface ExactSeedGroupListProps {
  scenarioName: string
  seedGroups: readonly ExactSeedGroup[]
  /** What the server says about the rows, by row key. */
  problems: ReadonlyMap<string, readonly ExactSeedGroupProblem[]>
  maxSeedGroups: number
  /** The form's other settings, or null while they don't make a request and no row can be marked. */
  scan: Omit<ScenarioRunSizeEstimateRequest, 'seed_groups'> | null
  /** The scenario's compatible datasets. */
  datasets: readonly DatasetInfo[]
  /** The ones the picker searches. */
  searchableDatasetNames: readonly string[]
  datasetsLoading: boolean
  datasetsError: string | null
  onReloadDatasets: () => void
  disabled: boolean
  /** Changes the latest list, since a read or upload can end after another change. */
  onChange: (change: (seedGroups: readonly ExactSeedGroup[]) => readonly ExactSeedGroup[]) => void
  /** Problems with the whole list, shown under its buttons. */
  children?: ReactNode
}

async function readLatest({ entry }: ExactSeedGroup, signal?: AbortSignal): Promise<ExactSeedGroup | null> {
  if ('objective' in entry) return null
  return storedSeedGroup(await datasetsApi.getSeedGroupDetail(entry.group_id, entry.dataset_name ?? '', signal))
}

/** The exact list of seed groups a scan runs: picked from datasets, or typed here. */
export default function ExactSeedGroupList({
  scenarioName, seedGroups, problems, maxSeedGroups, scan, datasets, searchableDatasetNames, datasetsLoading, datasetsError,
  onReloadDatasets, disabled, onChange, children,
}: ExactSeedGroupListProps) {
  const styles = useScenarioDatasetFieldsStyles()
  const toast = useAppToast()
  const [picking, setPicking] = useState(false)
  const [opening, setOpening] = useState(false)
  const [expanded, setExpanded] = useState(true)
  useReturnFocus(picking)
  const pickButton = useRef<HTMLButtonElement>(null)
  const newButton = useRef<HTMLButtonElement>(null)
  /** Keeps focus in the list's section when the focused control leaves the page. */
  const focusAddButton = (): void => { (pickButton.current?.disabled ? newButton : pickButton).current?.focus() }
  // Datasets are loaded in the catalog, which can be open in another tab, so the picker asks for
  // the scenario's datasets again each time it opens. It searches the datasets it is given when it opens, so
  // it waits for that answer. The list below asks on its own while it has none to search, because then this
  // button is disabled and no click would ask.
  const pick = (): void => {
    onReloadDatasets()
    setOpening(true)
  }
  if (opening && !datasetsLoading) {
    setOpening(false)
    // A failed read shows its own message and Retry, which an empty picker would hide.
    if (datasetsError === null) setPicking(true)
  }
  const add = (seedGroup: ExactSeedGroup): void => {
    onChange((current) => (current.some(({ key }) => key === seedGroup.key) ? current : [...current, seedGroup]))
  }
  const remove = (removed: string): void => {
    if (seedGroups.length === 1 && !picking) focusAddButton()
    onChange((current) => {
      for (const row of current) if (row.key === removed) releaseSeedGroupPreviews(row)
      return current.filter(({ key }) => key !== removed)
    })
  }
  const editor = useTypedSeedGroupEditor((seedGroup, previews) => { add(exactSeedGroup(seedGroup, previews)) })
  const searchable = datasets.filter((dataset) => searchableDatasetNames.includes(dataset.name))
  const emptyDatasets = datasets.length === 0
    ? 'No compatible datasets available.'
    : !datasets.some((dataset) => dataset.loaded)
      ? "None of this scenario's datasets is loaded."
      : searchable.length === 0 ? "None of this scenario's loaded datasets has an objective to add." : null
  // Datasets are loaded in the catalog, which the link below opens in another tab, so a list with nothing to
  // search looks again while it is the visible tab. Without it, a scenario whose datasets load at launch has
  // nothing to pick from until the page is loaded again, which loses the form.
  useAutoRefresh(onReloadDatasets, emptyDatasets !== null && datasetsError === null && !datasetsLoading)
  const collapsible = seedGroups.length > SHORT_LIST_LENGTH
  if (!collapsible && !expanded) setExpanded(true)
  // A row says why it keeps the scan from launching, so a collapsed list opens when another row does.
  const blockingKeys = seedGroups.map(({ key }) => key)
    .filter((key) => problems.get(key)?.some((problem) => problem.blocksLaunch))
  const [knownBlockingKeys, setKnownBlockingKeys] = useState(blockingKeys)
  const hasNewBlockingRow = blockingKeys.some((key) => !knownBlockingKeys.includes(key))
  if (hasNewBlockingRow || blockingKeys.length !== knownBlockingKeys.length) {
    setKnownBlockingKeys(blockingKeys)
    if (hasNewBlockingRow) setExpanded(true)
  }
  const fullMessage = seedGroups.length >= maxSeedGroups ? `An exact list holds at most ${maxSeedGroups} seed groups.` : null

  // A rerun's list names its stored seed groups by ID, so their text is read once; the browser limits how many
  // of those reads run at a time. The text read is the stored seed group's latest, which is what a row whose
  // version changed offers.
  const [readErrors, setReadErrors] = useState<ReadonlyMap<string, ApiError>>(new Map())
  const findUnread = (): ExactSeedGroup[] => seedGroups.filter(({ entry, stored }) => stored === null && !('objective' in entry))
  const [unread, setUnread] = useState(findUnread)
  useEffect(() => {
    const controller = new AbortController()
    for (const row of unread) {
      readLatest(row, controller.signal).then((latest) => {
        if (controller.signal.aborted || !latest) return
        onChange((current) => current.map((item) => (item.key === row.key ? { ...item, stored: latest.stored } : item)))
      }, (error: unknown) => {
        if (!controller.signal.aborted) setReadErrors((current) => new Map(current).set(row.key, toApiError(error)))
      })
    }
    return () => { controller.abort() }
  }, [unread, onChange])

  const missingKeys = new Set([...readErrors].filter(([, error]) => error.status === 404).map(([key]) => key))
  const failedRows = seedGroups.filter(({ key, stored }) => stored === null && readErrors.has(key) && !missingKeys.has(key))
  const readAgain = (): void => {
    // Setting the rows stops the reads still running, so those rows are read again too.
    setUnread(findUnread().filter(({ key }) => !missingKeys.has(key)))
    setReadErrors((current) => new Map([...current].filter(([key]) => missingKeys.has(key))))
    focusAddButton()
  }

  const applyLatest = async (row: ExactSeedGroup): Promise<boolean> => {
    try {
      const latest = await readLatest(row)
      if (latest) onChange((current) => current.map((item) => (item.key === row.key ? latest : item)))
      return true
    } catch (error: unknown) {
      toast(toApiError(error).detail, 'error')
      return false
    }
  }

  return (
    <div className={styles.root}>
      <div className={styles.controls}>
        {/* The buttons keep focus while the read runs or the list is full, so Done comes back to one. */}
        <Button ref={fluentRef(pickButton)} className={styles.button} disabled={disabled || searchable.length === 0}
          disabledFocusable={opening || fullMessage !== null} onClick={pick}>Add from datasets</Button>
        <Button ref={fluentRef(newButton)} className={styles.button} icon={<AddRegular />} disabled={disabled}
          disabledFocusable={fullMessage !== null} onClick={editor.open}>New seed group</Button>
      </div>
      {datasetsError !== null && <MessageBar intent="error">
        <MessageBarBody role="alert">{`Couldn't load this scenario's datasets: ${datasetsError}`}</MessageBarBody>
        <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label="Retry loading this scenario's datasets" onClick={onReloadDatasets}>Retry</Button>
        </MessageBarActions>
      </MessageBar>}
      {!datasetsLoading && datasetsError === null && emptyDatasets !== null && <Text>
        {emptyDatasets}{' '}
        <Link className={styles.button} href="/datasets" target="_blank" rel="noopener noreferrer">Datasets</Link>
      </Text>}
      {children}
      {fullMessage !== null && !picking && <Text role="status">{fullMessage}</Text>}
      {failedRows.length > 0 && <MessageBar intent="error">
        <MessageBarBody role="alert">
          {`Couldn't load the text of ${failedRows.length === 1 ? '1 seed group' : `${failedRows.length} seed groups`}: `
            + readErrors.get(failedRows[0]?.key ?? '')?.detail}
        </MessageBarBody>
        <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label="Retry loading the text of seed groups" onClick={readAgain}>Retry</Button>
        </MessageBarActions>
      </MessageBar>}
      {collapsible && <Button appearance="subtle" className={styles.listToggle} aria-expanded={expanded}
        icon={expanded ? <ChevronDownRegular /> : <ChevronRightRegular />}
        onClick={() => { setExpanded((current) => !current) }}>{`Seed groups (${seedGroups.length})`}</Button>}
      {seedGroups.length > 0 && expanded && <SelectedSeedGroupsList seedGroups={seedGroups} problems={problems}
        missingKeys={missingKeys} disabled={disabled} onRemove={({ key }) => { remove(key) }} onUseLatest={applyLatest} />}
      {picking && <SeedGroupPickerDialog
        scenarioName={scenarioName}
        scan={scan}
        datasets={searchable}
        selectedKeys={new Set(seedGroups.map(({ key }) => key))}
        fullMessage={fullMessage}
        onAdd={add}
        onRemove={remove}
        onClose={() => { setPicking(false) }}
      />}
      <SeedEditDrawer
        state={editor.editor}
        harmCategories={searchable.flatMap((dataset) => dataset.harm_categories)}
        onChange={editor.change}
        onSave={editor.save}
        onClose={editor.close}
      />
    </div>
  )
}

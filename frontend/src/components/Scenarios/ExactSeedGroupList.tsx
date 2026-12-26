import { useEffect, useState } from 'react'

import { Button, MessageBar, MessageBarActions, MessageBarBody, Text } from '@fluentui/react-components'
import { AddRegular } from '@fluentui/react-icons'

import {
  exactSeedGroup, storedSeedGroup, type ExactSeedGroup, type ExactSeedGroupProblem,
} from '@/components/Datasets/exactSeedGroups'
import SeedEditDrawer from '@/components/Datasets/SeedEditDrawer'
import SeedGroupPickerDialog from '@/components/Datasets/SeedGroupPickerDialog'
import SelectedSeedGroupsList from '@/components/Datasets/SelectedSeedGroupsList'
import { useAppToast } from '@/hooks/useAppToast'
import { useTypedSeedGroupEditor } from '@/hooks/useTypedSeedGroupEditor'
import { datasetsApi } from '@/services/api'
import { toApiError } from '@/services/errors'
import type { DatasetInfo, ScenarioRunSizeEstimateRequest } from '@/types'

import { useScenarioDatasetTableStyles } from './ScenarioDatasetTable.styles'

interface ExactSeedGroupListProps {
  scenarioName: string
  seedGroups: readonly ExactSeedGroup[]
  /** What the server says about the rows, by row key. */
  problems: ReadonlyMap<string, readonly ExactSeedGroupProblem[]>
  maxSeedGroups: number
  /** The form's other settings, for the search to say what each technique does with a row. */
  scan: Omit<ScenarioRunSizeEstimateRequest, 'seed_groups'>
  /** The scenario's compatible datasets. */
  datasets: readonly DatasetInfo[]
  datasetsLoading: boolean
  datasetsError: string | null
  onReloadDatasets: () => void
  disabled: boolean
  /** Changes the latest list, since a read or upload can end after another change. */
  onChange: (change: (seedGroups: readonly ExactSeedGroup[]) => readonly ExactSeedGroup[]) => void
}

async function readLatest({ entry }: ExactSeedGroup, signal?: AbortSignal): Promise<ExactSeedGroup | null> {
  if ('objective' in entry) return null
  return storedSeedGroup(await datasetsApi.getSeedGroupDetail(entry.group_id, entry.dataset_name ?? '', signal))
}

/** The exact list of seed groups a scan runs: picked from datasets, or typed here. */
export default function ExactSeedGroupList({
  scenarioName, seedGroups, problems, maxSeedGroups, scan, datasets, datasetsLoading, datasetsError, onReloadDatasets,
  disabled, onChange,
}: ExactSeedGroupListProps) {
  const styles = useScenarioDatasetTableStyles()
  const toast = useAppToast()
  const [picking, setPicking] = useState(false)
  const add = (seedGroup: ExactSeedGroup): void => {
    onChange((current) => (current.some(({ key }) => key === seedGroup.key) ? current : [...current, seedGroup]))
  }
  const remove = (removed: string): void => { onChange((current) => current.filter(({ key }) => key !== removed)) }
  const editor = useTypedSeedGroupEditor((seedGroup) => { add(exactSeedGroup(seedGroup)) })
  const searchable = datasets.filter((dataset) => dataset.loaded && dataset.seed_types.includes('objective'))
  const fullMessage = seedGroups.length >= maxSeedGroups ? `An exact list holds at most ${maxSeedGroups} seed groups.` : null

  // A rerun's list names its stored seed groups by ID, so their text is read once. A row keeps its ID if that fails.
  const [unread] = useState(() => seedGroups.filter(({ entry, text }) => text === null && !('objective' in entry)))
  useEffect(() => {
    const controller = new AbortController()
    for (const row of unread) {
      readLatest(row, controller.signal).then((latest) => {
        if (controller.signal.aborted || !latest) return
        onChange((current) => current.map((item) => (item.key === row.key ? { ...item, text: latest.text } : item)))
      }, () => undefined)
    }
    return () => { controller.abort() }
  }, [unread, onChange])

  const applyLatest = (row: ExactSeedGroup): void => {
    readLatest(row).then(
      (latest) => { if (latest) onChange((current) => current.map((item) => (item.key === row.key ? latest : item))) },
      (error: unknown) => { toast(toApiError(error).detail, 'error') },
    )
  }

  return (
    <div className={styles.root}>
      {datasetsError !== null && <MessageBar intent="error">
        <MessageBarBody role="alert">{`Couldn't load this scenario's datasets: ${datasetsError}`}</MessageBarBody>
        <MessageBarActions>
          <Button size="small" className={styles.button} disabled={disabled}
            aria-label="Retry loading this scenario's datasets" onClick={onReloadDatasets}>Retry</Button>
        </MessageBarActions>
      </MessageBar>}
      {!datasetsLoading && datasetsError === null && searchable.length === 0 && <Text>No compatible datasets available.</Text>}
      <div className={styles.controls}>
        <Button className={styles.button} disabled={disabled || fullMessage !== null || datasetsLoading || searchable.length === 0}
          onClick={() => { setPicking(true) }}>Add from datasets</Button>
        <Button className={styles.button} icon={<AddRegular />} disabled={disabled || fullMessage !== null}
          onClick={editor.open}>New seed group</Button>
      </div>
      {fullMessage !== null && !picking && <Text role="status">{fullMessage}</Text>}
      {seedGroups.length > 0 && <SelectedSeedGroupsList seedGroups={seedGroups} problems={problems} disabled={disabled}
        onRemove={({ key }) => { remove(key) }} onUseLatest={applyLatest} />}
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

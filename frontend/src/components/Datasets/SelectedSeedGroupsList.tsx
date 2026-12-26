import {
  Button, Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow, Text, mergeClasses,
} from '@fluentui/react-components'
import { DismissRegular } from '@fluentui/react-icons'

import type { SeedGroupInputTurn } from '@/types'

import { exactSeedGroupName, type ExactSeedGroup, type ExactSeedGroupProblem } from './exactSeedGroups'
import { useSelectedSeedGroupsListStyles } from './SelectedSeedGroupsList.styles'

/** One turn of a typed seed group in a line, with its files named by data type. */
function turnSummary({ role = 'user', text, media = [] }: SeedGroupInputTurn): string {
  const files = media.map((item) => `[${item.data_type.replace(/_path$/, '')}]`)
  return `${role}: ${[...(text ? [text] : []), ...files].join(' ')}`
}

interface SeedGroupProblemsProps {
  problems: readonly ExactSeedGroupProblem[]
}

/** Why a seed group can't run as it is, in red when the scan can't start with it. */
export function SeedGroupProblems({ problems }: SeedGroupProblemsProps) {
  const styles = useSelectedSeedGroupsListStyles()
  return problems.map(({ message, blocksLaunch }) => (
    <Text key={message} block size={200} className={blocksLaunch ? styles.blockingProblem : styles.problem}>{message}</Text>
  ))
}

interface SelectedSeedGroupsListProps {
  seedGroups: readonly ExactSeedGroup[]
  /** What the server says about the rows, by row key. */
  problems: ReadonlyMap<string, readonly ExactSeedGroupProblem[]>
  disabled?: boolean
  /** Without these, the list is read-only. */
  onRemove?: (seedGroup: ExactSeedGroup) => void
  onUseLatest?: (seedGroup: ExactSeedGroup) => void
}

/** The exact seed groups a scan runs. */
export default function SelectedSeedGroupsList({
  seedGroups, problems, disabled = false, onRemove, onUseLatest,
}: SelectedSeedGroupsListProps) {
  const styles = useSelectedSeedGroupsListStyles()
  return (
    <div className={styles.scroll} role="region" aria-label="Selected seed groups" tabIndex={0}>
      <Table className={styles.table}>
        <TableHeader><TableRow>
          <TableHeaderCell>Objective</TableHeaderCell>
          <TableHeaderCell className={styles.datasetCell}>Dataset</TableHeaderCell>
          {onRemove && <TableHeaderCell className={styles.actionsCell} aria-label="Remove seed group" />}
        </TableRow></TableHeader>
        <TableBody>{seedGroups.map((seedGroup) => {
          const { key, entry } = seedGroup
          const name = exactSeedGroupName(seedGroup)
          const rowProblems = problems.get(key) ?? []
          return (
            <TableRow key={key}>
              <TableCell className={styles.cell}>
                <Text block className={styles.name}>{name}</Text>
                {'objective' in entry && entry.turns?.map((turn, index) => (
                  // A saved list never changes the order of a typed seed group's turns.
                  <Text key={`turn:${index + 1}`} block size={200} className={styles.name}>{turnSummary(turn)}</Text>
                ))}
                <SeedGroupProblems problems={rowProblems} />
                {onUseLatest && rowProblems.some((problem) => problem.changed) && (
                  <Button className={styles.button} size="small" disabled={disabled}
                    aria-label={`Use the latest version of ${name}`} onClick={() => { onUseLatest(seedGroup) }}>
                    Use latest version
                  </Button>
                )}
              </TableCell>
              <TableCell className={mergeClasses(styles.cell, styles.datasetCell)}>
                {'objective' in entry ? null : <Text>{entry.dataset_name ?? 'Unnamed seeds'}</Text>}
              </TableCell>
              {onRemove && <TableCell className={mergeClasses(styles.cell, styles.actionsCell)}>
                <Button className={styles.button} appearance="subtle" icon={<DismissRegular />} disabled={disabled}
                  aria-label={`Remove ${name}`} onClick={() => { onRemove(seedGroup) }} />
              </TableCell>}
            </TableRow>
          )
        })}</TableBody>
      </Table>
    </div>
  )
}

import { useId, useRef, useState } from 'react'

import {
  Badge, Button, Table, TableBody, TableCell, TableHeader, TableHeaderCell, TableRow, Text, Tooltip, mergeClasses,
} from '@fluentui/react-components'
import { ChevronDownRegular, ChevronRightRegular, DismissRegular, WarningRegular } from '@fluentui/react-icons'

import { MODALITY_LABELS } from '@/components/Config/targetFilters'
import { useRuntime } from '@/hooks/useRuntime'
import { useSeedGroupDetail } from '@/hooks/useSeedGroups'
import type { SeedGroupInput, SeedGroupInputTurn } from '@/types'

import { AttachedPrompts } from './AttachedPrompts'
import {
  exactSeedGroupName, SHORT_LIST_LENGTH, skippedTechniquesNote, type ExactSeedGroup, type ExactSeedGroupProblem,
} from './exactSeedGroups'
import SeedMedia from './SeedMedia'
import { roleLabel } from './seedRows'
import { useSeedTableStyles } from './SeedTable.styles'
import { useSelectedSeedGroupsListStyles } from './SelectedSeedGroupsList.styles'

/** The typed seed group a row holds, or null when the row is a stored one. */
function typedEntry({ entry }: ExactSeedGroup): SeedGroupInput | null {
  return 'objective' in entry ? entry : null
}

/** The dataset a stored row came from, which its entry names even before the row is read. */
function datasetName({ entry, stored }: ExactSeedGroup): string | null {
  if ('objective' in entry) return null
  return stored?.dataset_name ?? entry.dataset_name
}

function plural(count: number, one: string, many = `${one}s`): string {
  return `${count.toLocaleString('en-US')} ${count === 1 ? one : many}`
}

/** What a typed turn is: its role, then the text under its files. */
function turnLabel(turn: SeedGroupInputTurn, index: number): string {
  return `Turn ${index + 1} · ${roleLabel(turn.role ?? 'user')}`
}

interface SeedGroupProblemsProps {
  problems: readonly ExactSeedGroupProblem[]
}

/**
 * What a row says about its seed group: what stops the scan in red, what a technique sends instead, and
 * one amber line for the techniques that leave it out. Their reasons are longer than a row, so they
 * wait in the row's own panel.
 */
export function SeedGroupProblems({ problems }: SeedGroupProblemsProps) {
  const styles = useSelectedSeedGroupsListStyles()
  const skipped = skippedTechniquesNote(problems)
  return (
    <>
      {problems.filter((problem) => problem.skippedBy.length === 0).map(({ message, blocksLaunch }) => (
        <Text key={message} block size={200} className={blocksLaunch ? styles.blockingProblem : styles.problem}>{message}</Text>
      ))}
      {skipped !== null && (
        <Text size={200} className={styles.skipped}><WarningRegular aria-hidden />{skipped}</Text>
      )}
    </>
  )
}

/** Why each technique leaves the seed group out, in the words the scenario used. */
function SkipReasons({ problems }: SeedGroupProblemsProps) {
  const styles = useSelectedSeedGroupsListStyles()
  const reasons = problems.filter((problem) => problem.skippedBy.length > 0)
  if (reasons.length === 0) return null
  return (
    <div className={styles.panelReasons}>
      {reasons.map(({ message }) => <Text key={message} block size={200} className={styles.problem}>{message}</Text>)}
    </div>
  )
}

/** What a closed row says about itself: where it came from, its turns, its media, and its harm categories. */
export function RowBadges({ seedGroup, showDataset }: { seedGroup: ExactSeedGroup, showDataset: boolean }) {
  const styles = useSelectedSeedGroupsListStyles()
  const typed = typedEntry(seedGroup)
  const turns = typed?.turns ?? []
  const media = typed
    ? [...new Set(turns.flatMap((turn) => turn.media?.map((file) => file.data_type) ?? []))]
    : (seedGroup.stored?.modalities ?? []).filter((modality) => modality !== 'text')
  // A typed group counts its files, so two photos in one turn read as "2 images".
  const fileCount = (dataType: string): number =>
    turns.reduce((sum, turn) => sum + (turn.media?.filter((file) => file.data_type === dataType).length ?? 0), 0)
  const harmCategories = typed ? typed.harm_categories ?? [] : seedGroup.stored?.harm_categories ?? []
  const turnCount = typed ? turns.length : seedGroup.stored?.turn_count ?? 0
  return (
    <div className={styles.badges}>
      {typed
        ? <Tooltip content="Typed here. The scan stores it when it launches." relationship="description">
          <Badge appearance="tint" color="informative" tabIndex={0}>New</Badge>
        </Tooltip>
        : showDataset && <Badge appearance="tint" color="informative">
          {`Dataset: ${datasetName(seedGroup) ?? 'Unnamed seeds'}`}
        </Badge>}
      {/* A stored seed group of one turn is the ordinary one, so only a conversation says how many it sends. */}
      {turnCount > (typed ? 0 : 1) && <Badge appearance="outline" color="informative">{plural(turnCount, 'turn')}</Badge>}
      {media.map((dataType) => {
        const label = MODALITY_LABELS[dataType] ?? dataType
        const count = typed ? fileCount(dataType) : 1
        return (
          <Badge key={dataType} appearance="outline" color="success">
            {count > 1 ? `${count} ${label.toLowerCase()}s` : label}
          </Badge>
        )
      })}
      {harmCategories.map((harm) => <Badge key={harm} appearance="outline" color="brand">{harm}</Badge>)}
    </div>
  )
}

/** A typed seed group's turns, laid out as the Datasets page lists a stored group's: files above each turn's text. */
function TypedTurns({ turns, previews }: {
  turns: readonly SeedGroupInputTurn[]
  previews: ReadonlyMap<string, string> | undefined
}) {
  const styles = useSeedTableStyles()
  return (
    <dl className={styles.attachedList} aria-label="Turns">
      {turns.map((turn, index) => (
        <div key={turnLabel(turn, index)} style={{ display: 'contents' }}>
          <dt className={styles.attachedLabel}>{turnLabel(turn, index)}</dt>
          <dd className={styles.attachedValue}>
            {(turn.media ?? []).map((file, fileIndex) => {
              const url = previews?.get(file.value)
              // Only the staged reference is kept, so a list read back from a saved run names the file's type.
              return url === undefined
                ? <Text key={fileIndex} size={200} className={styles.note}>{MODALITY_LABELS[file.data_type] ?? 'File'}</Text>
                : <span key={fileIndex} className={styles.media}>
                  <SeedMedia dataType={file.data_type} value="" valueUrl={url}
                    label={`${MODALITY_LABELS[file.data_type] ?? 'File'} in ${turnLabel(turn, index)}`} />
                </span>
            })}
            {turn.text ? <p className={styles.text}>{turn.text}</p> : null}
          </dd>
        </div>
      ))}
    </dl>
  )
}

interface SeedGroupRowProps {
  seedGroup: ExactSeedGroup
  problems: readonly ExactSeedGroupProblem[]
  /** The stored seed group was deleted, so nothing but its ID is known. */
  missing: boolean
  disabled: boolean
  columns: number
  onRemove?: ((seedGroup: ExactSeedGroup) => void) | undefined
  onUseLatest?: ((seedGroup: ExactSeedGroup, button: HTMLButtonElement) => void) | undefined
  registerRemove?: ((node: HTMLButtonElement | null) => void) | undefined
}

/** One seed group of the list: what it is, what stops it running, and its turns when it is opened. */
function SeedGroupRow({
  seedGroup, problems, missing, disabled, columns, onRemove, onUseLatest, registerRemove,
}: SeedGroupRowProps) {
  const styles = useSelectedSeedGroupsListStyles()
  const seedStyles = useSeedTableStyles()
  const runtime = useRuntime()
  const panelId = useId()
  const [open, setOpen] = useState(false)
  const { entry, stored } = seedGroup
  const typed = typedEntry(seedGroup)
  const name = exactSeedGroupName(seedGroup)
  // A row with nothing but its objective has nothing to open, unless a technique's reason waits there.
  const hasTurns = typed
    ? (typed.turns?.length ?? 0) > 0
    : (stored?.attached_prompts ?? 0) > 0 || (stored?.preview_media.length ?? 0) > 0
  const skipped = problems.some((problem) => problem.skippedBy.length > 0)
  // A technique that adapts the seed group reads as an ordinary row; the tint marks what won't run.
  const marked = skipped || problems.some((problem) => problem.blocksLaunch)
  const expandLabel = hasTurns ? `Turns for ${name}` : `Why ${name} can't run`
  // A stored row reads its seeds the first time it opens, as the Datasets page does.
  const detail = useSeedGroupDetail(
    stored?.dataset_name ?? '', open && hasTurns && !typed && stored ? stored.group_id : null, false, runtime.generation,
  )
  const firstTurn = typed?.turns?.find((turn) => turn.text)
  return (
    <>
      <TableRow className={marked ? styles.problemRow : undefined}>
        <TableCell className={mergeClasses(styles.cell, seedStyles.expanderColumn)}>
          {(hasTurns || skipped) && <Button appearance="subtle" className={styles.button}
            icon={open ? <ChevronDownRegular /> : <ChevronRightRegular />}
            aria-label={expandLabel} aria-expanded={open} {...(open ? { 'aria-controls': panelId } : {})}
            onClick={() => { setOpen(!open) }} />}
        </TableCell>
        <TableCell className={styles.cell}>
          {missing && !typed ? <>
            <Text block>{`Seed group no longer in ${('dataset_name' in entry ? entry.dataset_name : null) ?? 'Unnamed seeds'}`}</Text>
            <Text block size={200} className={styles.problem}>{'group_id' in entry ? entry.group_id : ''}</Text>
          </> : <Text block className={styles.name}>{name}</Text>}
          {!open && firstTurn?.text
            && <Text block size={200} className={styles.context}>
              {`${roleLabel(firstTurn.role ?? 'user')}: ${firstTurn.text}`}
            </Text>}
          <RowBadges seedGroup={seedGroup} showDataset={!missing} />
          <SeedGroupProblems problems={problems} />
          {onUseLatest && problems.some((problem) => problem.changed) && (
            <Button className={styles.button} size="small" disabled={disabled}
              aria-label={`Use the latest version of ${name}`}
              onClick={(event) => { onUseLatest(seedGroup, event.currentTarget) }}>
              Use latest version
            </Button>
          )}
        </TableCell>
        {onRemove && <TableCell className={mergeClasses(styles.cell, styles.actionsCell)}>
          <Button className={styles.button} appearance="subtle" icon={<DismissRegular />} disabled={disabled}
            ref={registerRemove} aria-label={`Remove ${name}`} onClick={() => { onRemove(seedGroup) }} />
        </TableCell>}
      </TableRow>
      {open && <TableRow id={panelId} className={seedStyles.attachedRow}>
        <TableCell colSpan={columns}>
          <SkipReasons problems={problems} />
          {!hasTurns ? null : typed
            ? <TypedTurns turns={typed.turns ?? []} previews={seedGroup.previews} />
            // The row shows the objective; every other seed, media included, is listed by turn.
            : stored && <AttachedPrompts item={{ ...stored, preview_media: [] }} detail={detail} search="" compact={false} />}
        </TableCell>
      </TableRow>}
    </>
  )
}

interface SelectedSeedGroupsListProps {
  seedGroups: readonly ExactSeedGroup[]
  /** What the server says about the rows, by row key. */
  problems: ReadonlyMap<string, readonly ExactSeedGroupProblem[]>
  /** The stored seed groups that were deleted, so nothing but their ID is known. */
  missingKeys?: ReadonlySet<string>
  disabled?: boolean
  /** Without these, the list is read-only. */
  onRemove?: (seedGroup: ExactSeedGroup) => void
  /** Resolves to whether the row now has its latest version. */
  onUseLatest?: (seedGroup: ExactSeedGroup) => Promise<boolean>
}

/** The exact seed groups a scan runs, each one openable to read its turns. */
export default function SelectedSeedGroupsList({
  seedGroups, problems, missingKeys, disabled = false, onRemove, onUseLatest,
}: SelectedSeedGroupsListProps) {
  const styles = useSelectedSeedGroupsListStyles()
  const seedStyles = useSeedTableStyles()
  // A click can take its own button off the page, so focus moves to a Remove button that stays.
  const removeButtons = useRef(new Map<string, HTMLButtonElement>())
  const focusRemove = (key: string | undefined): void => { if (key !== undefined) removeButtons.current.get(key)?.focus() }
  const takeLatest = async (seedGroup: ExactSeedGroup, button: HTMLButtonElement): Promise<void> => {
    if (await onUseLatest?.(seedGroup) && document.activeElement === button) focusRemove(seedGroup.key)
  }
  const columns = onRemove ? 3 : 2
  return (
    <div className={mergeClasses(styles.scroll, seedGroups.length > SHORT_LIST_LENGTH && styles.longList)}
      role="region" aria-label="Selected seed groups" tabIndex={0}>
      <Table className={styles.table}>
        <TableHeader><TableRow>
          <TableHeaderCell className={seedStyles.expanderColumn} aria-label="Turns" />
          <TableHeaderCell>Seed group</TableHeaderCell>
          {onRemove && <TableHeaderCell className={styles.actionsCell} aria-label="Remove seed group" />}
        </TableRow></TableHeader>
        <TableBody>{seedGroups.map((seedGroup, index) => (
          <SeedGroupRow
            key={seedGroup.key}
            seedGroup={seedGroup}
            problems={problems.get(seedGroup.key) ?? []}
            missing={missingKeys?.has(seedGroup.key) ?? false}
            disabled={disabled}
            columns={columns}
            {...(onRemove ? {
              onRemove: (removed: ExactSeedGroup) => {
                focusRemove((seedGroups[index + 1] ?? seedGroups[index - 1])?.key)
                onRemove(removed)
              },
              registerRemove: (node: HTMLButtonElement | null) => {
                if (node) removeButtons.current.set(seedGroup.key, node)
                else removeButtons.current.delete(seedGroup.key)
              },
            } : {})}
            {...(onUseLatest ? { onUseLatest: (row: ExactSeedGroup, button: HTMLButtonElement) => { void takeLatest(row, button) } } : {})}
          />
        ))}</TableBody>
      </Table>
    </div>
  )
}

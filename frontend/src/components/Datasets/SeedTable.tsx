import { useId, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'

import {
  Badge,
  Button,
  InfoLabel,
  Link,
  Menu,
  MenuDivider,
  MenuItem,
  MenuList,
  MenuPopover,
  MenuTrigger,
  mergeClasses,
  Spinner,
  Table,
  TableBody,
  TableCell,
  TableHeader,
  TableHeaderCell,
  TableRow,
} from '@fluentui/react-components'
import {
  ChevronDownRegular,
  ChevronRightRegular,
  CopyRegular,
  DeleteRegular,
  EditRegular,
  MoreHorizontalRegular,
  TextBulletListSquareRegular,
} from '@fluentui/react-icons'

import { useAppToast } from '@/hooks/useAppToast'
import { useOverflowing } from '@/hooks/useOverflowing'
import { useSeedGroupDetail } from '@/hooks/useSeedGroups'
import type { ImportDestinationType, SeedGroupSummary, SeedPreviewMedia, SeedRecord } from '@/types'
import { buildSeedImport } from '@/utils/seedImport'

import { SEED_TYPE_DESCRIPTIONS, SEED_TYPE_LABELS } from './seedGroupQuery'
import { attachedGroups, rowMainMember } from './seedRows'
import { highlightParts } from './searchHighlight'
import SeedMedia from './SeedMedia'
import { useSeedTableStyles } from './SeedTable.styles'
import { SeedUseItems } from './SeedUseMenu'

/** Below this table width, harm categories move under the text so the row menu stays in view. */
export const COMPACT_TABLE_WIDTH = 760

/** Media sent with the row's own prompt is part of the row, so it is named by kind; other media are attached. */
const MEDIA_LABELS: Partial<Record<string, string>> = {
  image_path: 'Image',
  audio_path: 'Audio',
  video_path: 'Video',
}

export interface SeedTableProps {
  /** The dataset's name; empty for the seeds stored without one. */
  readonly datasetName: string
  readonly generation: string
  readonly items: readonly SeedGroupSummary[]
  /** The applied search; matches are marked in the text. */
  readonly search: string
  readonly selectedGroupId: string | null
  /** Dims the rows while the next page loads in their place. */
  readonly busy: boolean
  readonly hasActiveAttack: boolean
  readonly hasActiveConversation: boolean
  readonly onUse: (members: readonly SeedRecord[], destination: ImportDestinationType) => void
  /** Open the row's stored details below the table. */
  readonly onDetails: (groupId: string) => void
  readonly onRefreshPreviewMedia: (groupId: string, mediaId: string) => Promise<string | undefined>
  /** Keeps each row's "…" button so focus can return to it. */
  readonly registerMenuButton?: (groupId: string, node: HTMLButtonElement | null) => void
  /** Offers Edit on each row, named for the row; left out where the dataset can't be changed. */
  readonly onEdit?: (groupId: string, label: string) => void
  /** Offers Delete in each row's menu, named for the row. */
  readonly onDelete?: (groupId: string, label: string) => void
  /** Turns off Edit and Delete on every row. */
  readonly editingDisabled?: boolean
  /** A row just added, marked until the page changes. */
  readonly highlightedGroupId?: string | null
  /** A count per saved row, so its loaded details are read again. */
  readonly rowRevisions?: Readonly<Record<string, number>>
}

function rowKeys(items: readonly SeedGroupSummary[]): string[] {
  const seen = new Map<string, number>()
  return items.map((item) => {
    const count = seen.get(item.group_id) ?? 0
    seen.set(item.group_id, count + 1)
    return count === 0 ? item.group_id : `${item.group_id}#${count}`
  })
}

/**
 * What a row's controls are named for: the row's name, or its text when other rows on the page share that name
 * (HarmBench names every row alike).
 */
function rowLabels(items: readonly SeedGroupSummary[]): string[] {
  const counts = new Map<string, number>()
  for (const item of items) if (item.name) counts.set(item.name, (counts.get(item.name) ?? 0) + 1)
  return items.map((item) => {
    const uniqueName = item.name && counts.get(item.name) === 1 ? item.name : null
    const label = uniqueName || item.preview || item.name || item.group_id
    return label.length > 60 ? `${label.slice(0, 59)}…` : label
  })
}

const GROUP_HELP = 'Each row is one seed group, showing its objective, or else its first prompt.'

/** A row's details 404 when the dataset was deleted or its rows replaced since the page loaded. */
const ROW_GONE = 'This row is no longer in the dataset.'

function attachedLabel(count: number): string {
  return count === 1 ? '1 attached prompt' : `${count.toLocaleString('en-US')} attached prompts`
}

function Highlighted({ text, search }: { text: string; search: string }) {
  const styles = useSeedTableStyles()
  return (
    <>
      {highlightParts(text, search).map((part) => (
        part.match
          ? <mark key={part.start} className={styles.mark}>{part.text}</mark>
          : <span key={part.start}>{part.text}</span>
      ))}
    </>
  )
}

function HarmChips({ categories }: { categories: readonly string[] }) {
  const styles = useSeedTableStyles()
  if (categories.length === 0) {
    // A span's aria-label isn't read, so screen readers get hidden text instead of the dash.
    return (
      <span className={styles.none}>
        <span aria-hidden>—</span>
        <span className={styles.visuallyHidden}>No harm categories</span>
      </span>
    )
  }
  return (
    <span className={styles.badges}>
      {/* A row's categories are distinct, so each names its badge. */}
      {categories.map((category) => (
        <Badge key={category} className={styles.valueBadge} appearance="outline">{category}</Badge>
      ))}
    </span>
  )
}

interface RowMenuProps {
  readonly item: SeedGroupSummary
  readonly label: string
  readonly detail: ReturnType<typeof useSeedGroupDetail>
  readonly hasActiveAttack: boolean
  readonly hasActiveConversation: boolean
  readonly onOpen: () => void
  readonly onUse: SeedTableProps['onUse']
  readonly onDetails: SeedTableProps['onDetails']
  readonly registerMenuButton?: SeedTableProps['registerMenuButton']
  readonly onDelete?: SeedTableProps['onDelete']
  readonly editingDisabled: boolean
}

function RowMenu({
  item, label, detail, hasActiveAttack, hasActiveConversation, onOpen, onUse, onDetails, registerMenuButton, onDelete,
  editingDisabled,
}: RowMenuProps) {
  const styles = useSeedTableStyles()
  const toast = useAppToast()
  const members = detail.detail?.members ?? null
  const outcome = useMemo(() => (members ? buildSeedImport(members) : null), [members])
  const main = members ? rowMainMember(members, item.preview_seed_id) : null
  // A failed background refresh keeps the loaded members, so they stay usable.
  let reason: string | null = null
  if (detail.notFound) reason = ROW_GONE
  else if (members == null) reason = detail.error && !detail.loading ? "Couldn't load this row." : 'Loading this row…'
  else if (outcome?.type === 'unsupported') reason = outcome.reason

  const use = (destination: ImportDestinationType): void => {
    if (members) onUse(members, destination)
  }
  // A row led by an image, audio, or video stores a path or URL, not text to copy.
  const copyable = main?.data_type === 'text' ? main : null
  const copy = (): void => {
    if (!copyable) return
    const clipboard = navigator.clipboard
    // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- navigator.clipboard is unavailable in insecure contexts and older browsers despite the lib type
    if (!clipboard?.writeText) {
      toast("Couldn't copy the text.", 'error')
      return
    }
    clipboard.writeText(copyable.value).then(
      () => { toast('Copied') },
      () => { toast("Couldn't copy the text.", 'error') },
    )
  }

  return (
    <Menu positioning="below-end" onOpenChange={(_event, data) => { if (data.open) onOpen() }}>
      <MenuTrigger disableButtonEnhancement>
        <Button
          ref={(node: HTMLButtonElement | null) => { registerMenuButton?.(item.group_id, node) }}
          className={styles.touchTarget}
          appearance="subtle"
          icon={<MoreHorizontalRegular />}
          aria-label={`More actions for ${label}`}
        />
      </MenuTrigger>
      <MenuPopover>
        <MenuList>
          <SeedUseItems
            reason={reason}
            hasActiveAttack={hasActiveAttack}
            hasActiveConversation={hasActiveConversation}
            onUse={use}
          />
          {detail.error ? <MenuItem onClick={detail.retry}>Try loading the row again</MenuItem> : null}
          <MenuDivider />
          <MenuItem icon={<CopyRegular />} disabled={copyable == null} onClick={copy}>Copy text</MenuItem>
          <MenuItem icon={<TextBulletListSquareRegular />} onClick={() => { onDetails(item.group_id) }}>Details</MenuItem>
          {onDelete ? (
            <MenuItem icon={<DeleteRegular />} disabled={editingDisabled} onClick={() => { onDelete(item.group_id, label) }}>
              Delete…
            </MenuItem>
          ) : null}
        </MenuList>
      </MenuPopover>
    </Menu>
  )
}

function AttachedPrompts({ item, detail, search, compact }: {
  item: SeedGroupSummary
  detail: ReturnType<typeof useSeedGroupDetail>
  search: string
  compact: boolean
}) {
  const styles = useSeedTableStyles()
  // A failed background refresh keeps the loaded prompts on screen.
  if (detail.error && !detail.detail) {
    return (
      <div role="alert">
        <p className={styles.note}>{"Couldn't load the attached prompts."} {detail.error.detail}</p>
        <Button className={styles.touchTarget} size="small" onClick={detail.retry}>Try again</Button>
      </div>
    )
  }
  if (detail.notFound) return <p className={styles.note} role="status">{ROW_GONE}</p>
  if (!detail.detail) return <Spinner size="tiny" label="Loading attached prompts…" />
  const shownIds = new Set([...item.preview_media.map((media) => media.id), ...(item.preview_seed_id ? [item.preview_seed_id] : [])])
  const groups = attachedGroups(detail.detail.members, shownIds)
  return (
    <>
      {detail.error ? <p className={styles.note}>{"Couldn't refresh this row; showing what was loaded."}</p> : null}
      <dl className={mergeClasses(styles.attachedList, compact && styles.attachedListStacked)} aria-label="Attached prompts">
        {groups.flatMap((group) => group.members.map((member, index) => (
          <AttachedMember
            key={`${group.key}:${member.id}`}
            label={index === 0 ? group.label : ''}
            member={member}
            search={search}
            onRefreshUrl={() => detail.refreshDisplayUrls(member.id)}
          />
        )))}
      </dl>
    </>
  )
}

function AttachedMember({ label, member, search, onRefreshUrl }: {
  label: string
  member: SeedRecord
  search: string
  onRefreshUrl: () => Promise<string | null>
}) {
  const styles = useSeedTableStyles()
  let content: ReactNode
  if (member.seed_type === 'simulated_conversation') {
    content = <span className={styles.note}>{SEED_TYPE_DESCRIPTIONS.simulated_conversation}</span>
  } else if (MEDIA_LABELS[member.data_type] != null || member.data_type === 'binary_path') {
    content = (
      <span className={styles.media}>
        <SeedMedia
          dataType={member.data_type}
          value={member.value}
          valueUrl={member.value_url}
          label={`Attached ${(MEDIA_LABELS[member.data_type] ?? 'file').toLowerCase()}`}
          onRefreshUrl={onRefreshUrl}
        />
      </span>
    )
  } else {
    content = <p className={styles.text}><Highlighted text={member.value} search={search} /></p>
  }
  return (
    <>
      <dt className={styles.attachedLabel}>{label}</dt>
      <dd className={styles.attachedValue}>{content}</dd>
    </>
  )
}

interface SeedRowProps extends Omit<SeedTableProps, 'items' | 'selectedGroupId' | 'busy' | 'highlightedGroupId' | 'rowRevisions'> {
  readonly item: SeedGroupSummary
  readonly rowLabel: string
  readonly selected: boolean
  readonly highlighted: boolean
  readonly revision: number
  readonly compact: boolean
  readonly showExpander: boolean
  readonly columns: number
}

function SeedRow({
  item,
  rowLabel,
  selected,
  highlighted,
  revision,
  compact,
  showExpander,
  columns,
  datasetName,
  generation,
  search,
  hasActiveAttack,
  hasActiveConversation,
  onUse,
  onDetails,
  onRefreshPreviewMedia,
  registerMenuButton,
  onEdit,
  onDelete,
  editingDisabled = false,
}: SeedRowProps) {
  const styles = useSeedTableStyles()
  const panelId = useId()
  const textId = useId()
  const [expanded, setExpanded] = useState(false)
  const [attachedOpen, setAttachedOpen] = useState(false)
  const [wantDetail, setWantDetail] = useState(false)
  // A saved row reads its details again.
  const detailGeneration = revision > 0 ? `${generation}#${revision}` : generation
  const detail = useSeedGroupDetail(datasetName, wantDetail ? item.group_id : null, false, detailGeneration)
  const textRef = useRef<HTMLParagraphElement>(null)
  const clampRefs = useMemo(() => [textRef], [])
  // A clamped preview that hides no lines gets no expand button.
  const overflowing = useOverflowing(clampRefs, !expanded, item.preview)

  const main = detail.detail ? rowMainMember(detail.detail.members, item.preview_seed_id) : null
  const fullText = expanded && item.preview_truncated && main?.data_type === 'text'
  const text = fullText ? main.value : item.preview
  const loadingFullText = expanded && item.preview_truncated && !detail.detail && detail.error == null && !detail.notFound
  const mediaIds = new Set(item.preview_media.map((media) => media.id))
  const showText = item.preview_seed_id == null || !mediaIds.has(item.preview_seed_id)
  const canExpand = item.preview_truncated || overflowing || expanded

  const toggleExpanded = (): void => {
    if (!expanded && item.preview_truncated) setWantDetail(true)
    setExpanded(!expanded)
  }
  const toggleAttached = (): void => {
    if (!attachedOpen) setWantDetail(true)
    setAttachedOpen(!attachedOpen)
  }

  return (
    <>
      <TableRow
        aria-selected={selected}
        className={mergeClasses(selected && styles.selectedRow, highlighted && styles.addedRow)}
        data-added={highlighted ? 'true' : undefined}
      >
        {showExpander ? (
          <TableCell className={styles.cell}>
            {item.attached_prompts > 0 ? (
              <Button
                className={styles.touchTarget}
                appearance="subtle"
                icon={attachedOpen ? <ChevronDownRegular /> : <ChevronRightRegular />}
                aria-label={`${attachedLabel(item.attached_prompts)} for ${rowLabel}`}
                aria-expanded={attachedOpen}
                aria-controls={attachedOpen ? panelId : undefined}
                onClick={toggleAttached}
              />
            ) : null}
          </TableCell>
        ) : null}
        <TableCell className={styles.cell}>
          <div className={styles.textCell}>
            {item.preview_media.length > 0 ? (
              <div className={styles.media}>
                {item.preview_media.map((media: SeedPreviewMedia) => (
                  <SeedMedia
                    key={media.id}
                    dataType={media.data_type}
                    value=""
                    valueUrl={media.value_url}
                    label={MEDIA_LABELS[media.data_type] ?? 'Media'}
                    onRefreshUrl={() => onRefreshPreviewMedia(item.group_id, media.id)}
                  />
                ))}
              </div>
            ) : null}
            <div className={mergeClasses(styles.mainText, compact && styles.mainTextStacked)}>
              {item.preview_seed_type ? (
                <Badge className={styles.typeTag} appearance="tint" size="small">{SEED_TYPE_LABELS[item.preview_seed_type]}</Badge>
              ) : null}
              <div className={styles.textContent}>
                {showText ? (
                  <p
                    id={textId}
                    ref={textRef}
                    className={mergeClasses(styles.text, !expanded && styles.clamp3)}
                    data-testid="seed-row-text"
                  >
                    <Highlighted text={text} search={search} />
                  </p>
                ) : null}
                {loadingFullText ? <Spinner size="extra-tiny" label="Loading the full text…" /> : null}
                {expanded && item.preview_truncated && detail.notFound ? (
                  <p className={styles.note} role="status">{ROW_GONE}</p>
                ) : null}
                {expanded && item.preview_truncated && detail.error && !detail.detail ? (
                  <p className={styles.note} role="alert">
                    {"Couldn't load the full text."}{' '}
                    <Button className={styles.touchTarget} size="small" appearance="transparent" onClick={detail.retry}>
                      Try again
                    </Button>
                  </p>
                ) : null}
                {canExpand ? (
                  <Link
                    as="button"
                    className={styles.toggle}
                    aria-label={`${expanded ? 'Show less' : 'Show more'} of ${rowLabel}`}
                    aria-expanded={expanded}
                    aria-controls={textId}
                    onClick={toggleExpanded}
                  >
                    {expanded ? 'Show less' : 'Show more'}
                  </Link>
                ) : null}
              </div>
            </div>
            {compact ? (
              <div className={styles.rowFooter}>
                <HarmChips categories={item.harm_categories} />
              </div>
            ) : null}
          </div>
        </TableCell>
        {compact ? null : (
          <TableCell className={styles.cell}>
            <HarmChips categories={item.harm_categories} />
          </TableCell>
        )}
        <TableCell className={styles.cell}>
          <div className={styles.actions}>
            {onEdit ? (
              <Button
                className={styles.touchTarget}
                appearance="subtle"
                icon={<EditRegular />}
                aria-label={`Edit ${rowLabel}`}
                disabledFocusable={editingDisabled}
                onClick={() => { onEdit(item.group_id, rowLabel) }}
              />
            ) : null}
            <RowMenu
              item={item}
              label={rowLabel}
              detail={detail}
              hasActiveAttack={hasActiveAttack}
              hasActiveConversation={hasActiveConversation}
              onOpen={() => { setWantDetail(true) }}
              onUse={onUse}
              onDetails={onDetails}
              editingDisabled={editingDisabled}
              {...(onDelete ? { onDelete } : {})}
              {...(registerMenuButton ? { registerMenuButton } : {})}
            />
          </div>
        </TableCell>
      </TableRow>
      {attachedOpen ? (
        <TableRow id={panelId} className={styles.attachedRow}>
          <TableCell className={styles.cell} colSpan={columns}>
            <AttachedPrompts item={item} detail={detail} search={search} compact={compact} />
          </TableCell>
        </TableRow>
      ) : null}
    </>
  )
}

/**
 * A dataset's seed groups, one per row: its objective, or else its first prompt, tagged with
 * its seed type, with its harm categories and a menu to use, copy, or inspect it, and Edit and
 * Delete where the dataset can change. Full text and attached prompts load on request through
 * the row's stored details.
 */
export default function SeedTable(props: SeedTableProps) {
  const { items, selectedGroupId, busy, highlightedGroupId = null, rowRevisions, ...rowProps } = props
  const styles = useSeedTableStyles()
  const rootRef = useRef<HTMLDivElement>(null)
  const [compact, setCompact] = useState(false)
  const keys = rowKeys(items)
  const labels = rowLabels(items)
  const showExpander = items.some((item) => item.attached_prompts > 0)
  const columns = (showExpander ? 1 : 0) + (compact ? 0 : 1) + 2

  useLayoutEffect(() => {
    const root = rootRef.current
    if (!root) return
    // An unmeasured width (0) keeps the full layout.
    const measure = (): void => {
      const width = root.clientWidth
      setCompact(width > 0 && width < COMPACT_TABLE_WIDTH)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(root)
    return () => { observer.disconnect() }
  }, [])

  return (
    <div ref={rootRef} className={styles.root} data-compact={compact ? 'true' : 'false'}>
      <Table
        className={mergeClasses(styles.table, busy && styles.dimmed)}
        aria-label="Seed groups"
        aria-busy={busy}
      >
        <TableHeader>
          <TableRow>
            {showExpander ? <TableHeaderCell className={styles.expanderColumn} aria-label="Attached prompts" /> : null}
            <TableHeaderCell>
              <InfoLabel
                className={styles.headerLabel}
                weight="semibold"
                info={showExpander ? `${GROUP_HELP} A row's > arrow opens the rest of the group.` : GROUP_HELP}
              >
                Seed group
              </InfoLabel>
            </TableHeaderCell>
            {compact ? null : (
              <TableHeaderCell className={mergeClasses(styles.harmColumn, styles.headerLabel)}>Harm categories</TableHeaderCell>
            )}
            <TableHeaderCell className={props.onEdit ? styles.editableActionsColumn : styles.actionsColumn} aria-label="Actions" />
          </TableRow>
        </TableHeader>
        <TableBody>
          {items.map((item, index) => (
            <SeedRow
              key={keys[index] ?? item.group_id}
              {...rowProps}
              item={item}
              rowLabel={labels[index] ?? item.group_id}
              selected={item.group_id === selectedGroupId}
              highlighted={item.group_id === highlightedGroupId}
              revision={rowRevisions?.[item.group_id] ?? 0}
              compact={compact}
              showExpander={showExpander}
              columns={columns}
            />
          ))}
        </TableBody>
      </Table>
    </div>
  )
}

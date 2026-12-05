import { useId, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'

import {
  Badge,
  Button,
  InfoLabel,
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
  AttachRegular,
  ChatAddRegular,
  ChatRegular,
  ChevronDownRegular,
  ChevronRightRegular,
  ChevronUpRegular,
  CopyRegular,
  MoreHorizontalRegular,
  TextBulletListSquareRegular,
} from '@fluentui/react-icons'

import { useAppToast } from '@/hooks/useAppToast'
import { useOverflowing } from '@/hooks/useOverflowing'
import { useSeedExampleDetail } from '@/hooks/useSeedExamples'
import type { ImportDestinationType, SeedExampleSummary, SeedPreviewMedia, SeedRecord } from '@/types'
import { buildSeedImport } from '@/utils/seedImport'

import { SEED_TYPE_DESCRIPTIONS } from './seedExampleQuery'
import { attachedGroups, rowMainMember } from './seedRows'
import { highlightParts } from './searchHighlight'
import SeedMedia from './SeedMedia'
import { useSeedTableStyles } from './SeedTable.styles'

/** Below this table width, harm categories move under the text so the row menu stays in view. */
export const COMPACT_TABLE_WIDTH = 760

const MEDIA_NOUNS: Partial<Record<string, string>> = {
  image_path: 'image',
  audio_path: 'audio',
  video_path: 'video',
}

/** Media sent with the row's own prompt is part of the row, so it is named by kind, not as attached. */
const INLINE_MEDIA_LABELS: Partial<Record<string, string>> = {
  image_path: 'Image',
  audio_path: 'Audio',
  video_path: 'Video',
}

export interface SeedTableProps {
  readonly selectionKey: string
  readonly generation: string
  readonly items: readonly SeedExampleSummary[]
  /** The applied search; matches are marked in the text. */
  readonly search: string
  /** Whether the dataset has objectives. Without them the column reads "Prompt" and no row is tagged. */
  readonly hasObjectives: boolean
  readonly selectedExampleId: string | null
  /** Dims the rows while the next page loads in their place. */
  readonly busy: boolean
  readonly hasActiveAttack: boolean
  readonly hasActiveConversation: boolean
  readonly onUse: (members: readonly SeedRecord[], destination: ImportDestinationType) => void
  /** Open the row's stored details below the table. */
  readonly onDetails: (exampleId: string) => void
  readonly onRefreshPreviewMedia: (exampleId: string, mediaId: string) => Promise<string | undefined>
  /** Keeps each row's "…" button so focus can return to it. */
  readonly registerMenuButton?: (exampleId: string, node: HTMLButtonElement | null) => void
}

function rowKeys(items: readonly SeedExampleSummary[]): string[] {
  const seen = new Map<string, number>()
  return items.map((item) => {
    const count = seen.get(item.example_id) ?? 0
    seen.set(item.example_id, count + 1)
    return count === 0 ? item.example_id : `${item.example_id}#${count}`
  })
}

/**
 * What a row's controls are named for: the row's name, or its text when other rows on the page share that name
 * (HarmBench names every row alike).
 */
function rowLabels(items: readonly SeedExampleSummary[]): string[] {
  const counts = new Map<string, number>()
  for (const item of items) if (item.name) counts.set(item.name, (counts.get(item.name) ?? 0) + 1)
  return items.map((item) => {
    const uniqueName = item.name && counts.get(item.name) === 1 ? item.name : null
    const label = uniqueName || item.preview || item.name || item.example_id
    return label.length > 60 ? `${label.slice(0, 59)}…` : label
  })
}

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
  readonly item: SeedExampleSummary
  readonly label: string
  readonly detail: ReturnType<typeof useSeedExampleDetail>
  readonly hasActiveAttack: boolean
  readonly hasActiveConversation: boolean
  readonly onOpen: () => void
  readonly onUse: SeedTableProps['onUse']
  readonly onDetails: SeedTableProps['onDetails']
  readonly registerMenuButton?: SeedTableProps['registerMenuButton']
}

function RowMenu({ item, label, detail, hasActiveAttack, hasActiveConversation, onOpen, onUse, onDetails, registerMenuButton }: RowMenuProps) {
  const styles = useSeedTableStyles()
  const toast = useAppToast()
  const members = detail.detail?.members ?? null
  const outcome = useMemo(() => (members ? buildSeedImport(members) : null), [members])
  const main = members ? rowMainMember(members, item.preview_seed_id) : null
  let reason: string | null = null
  if (detail.notFound) reason = ROW_GONE
  else if (detail.loading || (members == null && detail.error == null)) reason = 'Loading this row…'
  else if (detail.error) reason = "Couldn't load this row."
  else if (outcome?.type === 'unsupported') reason = outcome.reason
  const canUse = members != null && reason == null

  const use = (destination: ImportDestinationType): void => {
    if (members) onUse(members, destination)
  }
  const copy = (): void => {
    if (!main) return
    const clipboard = navigator.clipboard
    if (!clipboard?.writeText) {
      toast("Couldn't copy the text.", 'error')
      return
    }
    clipboard.writeText(main.value).then(
      () => { toast('Copied') },
      () => { toast("Couldn't copy the text.", 'error') },
    )
  }

  return (
    <Menu positioning="below-end" onOpenChange={(_event, data) => { if (data.open) onOpen() }}>
      <MenuTrigger disableButtonEnhancement>
        <Button
          ref={(node: HTMLButtonElement | null) => { registerMenuButton?.(item.example_id, node) }}
          className={styles.touchTarget}
          appearance="subtle"
          icon={<MoreHorizontalRegular />}
          aria-label={`More actions for ${label}`}
        />
      </MenuTrigger>
      <MenuPopover>
        <MenuList>
          <MenuItem
            data-testid="import-new-attack-item"
            icon={<ChatAddRegular />}
            disabled={!canUse}
            onClick={() => { use('new_attack') }}
          >
            <span className={styles.menuItemText}>
              Use in a new attack
              {reason ? <span className={styles.menuReason}>{reason}</span> : null}
            </span>
          </MenuItem>
          {hasActiveConversation ? (
            <MenuItem
              data-testid="import-current-conversation-item"
              icon={<ChatRegular />}
              disabled={!canUse}
              onClick={() => { use('current_conversation') }}
            >
              Use in the current conversation
            </MenuItem>
          ) : null}
          {hasActiveAttack ? (
            <MenuItem
              data-testid="import-new-conversation-item"
              icon={<ChatAddRegular />}
              disabled={!canUse}
              onClick={() => { use('new_conversation') }}
            >
              Use in a new conversation
            </MenuItem>
          ) : null}
          {detail.error ? <MenuItem onClick={detail.retry}>Try loading the row again</MenuItem> : null}
          <MenuDivider />
          <MenuItem icon={<CopyRegular />} disabled={main == null} onClick={copy}>Copy text</MenuItem>
          <MenuItem icon={<TextBulletListSquareRegular />} onClick={() => { onDetails(item.example_id) }}>Details</MenuItem>
        </MenuList>
      </MenuPopover>
    </Menu>
  )
}

function AttachedPrompts({ item, detail, search }: {
  item: SeedExampleSummary
  detail: ReturnType<typeof useSeedExampleDetail>
  search: string
}) {
  const styles = useSeedTableStyles()
  if (detail.error) {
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
    <dl className={styles.attachedList} aria-label="Attached prompts">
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
  } else if (MEDIA_NOUNS[member.data_type] != null || member.data_type === 'binary_path') {
    content = (
      <span className={styles.media}>
        <SeedMedia
          dataType={member.data_type}
          value={member.value}
          valueUrl={member.value_url}
          label={`Attached ${MEDIA_NOUNS[member.data_type] ?? 'file'}`}
          onRefreshUrl={onRefreshUrl}
        />
      </span>
    )
  } else {
    content = (
      <>
        <p className={styles.text}><Highlighted text={member.request ?? member.value} search={search} /></p>
        {member.context ? (
          <div className={styles.context}>
            <span className={styles.contextLabel}>Context</span>
            <span className={styles.text}><Highlighted text={member.context} search={search} /></span>
          </div>
        ) : null}
      </>
    )
  }
  return (
    <>
      <dt className={styles.attachedLabel}>{label}</dt>
      <dd className={styles.attachedValue}>{content}</dd>
    </>
  )
}

interface SeedRowProps extends Omit<SeedTableProps, 'items' | 'selectedExampleId' | 'busy'> {
  readonly item: SeedExampleSummary
  readonly rowLabel: string
  readonly selected: boolean
  readonly compact: boolean
  readonly showExpander: boolean
  readonly columns: number
}

function SeedRow({
  item,
  rowLabel,
  selected,
  compact,
  showExpander,
  columns,
  selectionKey,
  generation,
  search,
  hasObjectives,
  hasActiveAttack,
  hasActiveConversation,
  onUse,
  onDetails,
  onRefreshPreviewMedia,
  registerMenuButton,
}: SeedRowProps) {
  const styles = useSeedTableStyles()
  const panelId = useId()
  const textId = useId()
  const [expanded, setExpanded] = useState(false)
  const [attachedOpen, setAttachedOpen] = useState(false)
  const [wantDetail, setWantDetail] = useState(false)
  const detail = useSeedExampleDetail(selectionKey, wantDetail ? item.example_id : null, false, generation)
  const textRef = useRef<HTMLParagraphElement>(null)
  const contextRef = useRef<HTMLSpanElement>(null)
  const clampRefs = useMemo(() => [textRef, contextRef], [])
  // A clamped preview that hides no lines gets no expand button.
  const overflowing = useOverflowing(clampRefs, !expanded, `${item.preview}\n${item.context_preview ?? ''}`)

  const main = detail.detail ? rowMainMember(detail.detail.members, item.preview_seed_id) : null
  const fullText = expanded && item.preview_truncated && main?.data_type === 'text'
  const text = fullText && main ? (main.request ?? main.value) : item.preview
  const context = fullText && main ? (main.context ?? null) : item.context_preview
  const loadingFullText = expanded && item.preview_truncated && !detail.detail && detail.error == null && !detail.notFound
  const promptTag = hasObjectives && item.objective_count === 0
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
      <TableRow aria-selected={selected} className={selected ? styles.selectedRow : undefined}>
        {showExpander ? (
          <TableCell className={styles.cell}>
            {item.attached_prompts > 0 ? (
              // A pointer shortcut for the row's "N attached prompts" button, which keyboards and screen readers use.
              <Button
                className={styles.touchTarget}
                appearance="subtle"
                icon={attachedOpen ? <ChevronDownRegular /> : <ChevronRightRegular />}
                tabIndex={-1}
                aria-hidden
                data-testid="attached-prompts-arrow"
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
                    label={INLINE_MEDIA_LABELS[media.data_type] ?? 'Media'}
                    onRefreshUrl={() => onRefreshPreviewMedia(item.example_id, media.id)}
                  />
                ))}
              </div>
            ) : null}
            <div className={styles.mainText}>
              {promptTag ? <Badge className={styles.promptTag} appearance="tint" size="small">Prompt</Badge> : null}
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
            </div>
            {context ? (
              <div className={styles.context}>
                <span className={styles.contextLabel}>Context</span>
                <span ref={contextRef} className={mergeClasses(styles.text, !expanded && styles.clamp2)}>
                  <Highlighted text={context} search={search} />
                </span>
              </div>
            ) : null}
            {loadingFullText ? <Spinner size="extra-tiny" label="Loading the full text…" /> : null}
            {expanded && item.preview_truncated && detail.notFound ? (
              <p className={styles.note} role="status">{ROW_GONE}</p>
            ) : null}
            {expanded && item.preview_truncated && detail.error ? (
              <p className={styles.note} role="alert">
                {"Couldn't load the full text."}{' '}
                <Button className={styles.touchTarget} size="small" appearance="transparent" onClick={detail.retry}>
                  Try again
                </Button>
              </p>
            ) : null}
            {canExpand ? (
              <div className={styles.expandRow}>
                <Button
                  className={styles.touchTarget}
                  size="small"
                  appearance="subtle"
                  icon={expanded ? <ChevronUpRegular /> : <ChevronDownRegular />}
                  aria-label={expanded ? `Show less of ${rowLabel}` : `Show full text of ${rowLabel}`}
                  aria-expanded={expanded}
                  aria-controls={textId}
                  onClick={toggleExpanded}
                />
              </div>
            ) : null}
            {item.attached_prompts > 0 || compact ? (
              <div className={styles.rowFooter}>
                {item.attached_prompts > 0 ? (
                  <Button
                    className={styles.attachedLink}
                    size="small"
                    appearance="transparent"
                    icon={<AttachRegular />}
                    aria-expanded={attachedOpen}
                    aria-controls={attachedOpen ? panelId : undefined}
                    onClick={toggleAttached}
                  >
                    {attachedLabel(item.attached_prompts)}
                  </Button>
                ) : null}
                {compact ? <HarmChips categories={item.harm_categories} /> : null}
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
          <RowMenu
            item={item}
            label={rowLabel}
            detail={detail}
            hasActiveAttack={hasActiveAttack}
            hasActiveConversation={hasActiveConversation}
            onOpen={() => { setWantDetail(true) }}
            onUse={onUse}
            onDetails={onDetails}
            {...(registerMenuButton ? { registerMenuButton } : {})}
          />
        </TableCell>
      </TableRow>
      {attachedOpen ? (
        <TableRow id={panelId} className={styles.attachedRow}>
          <TableCell className={styles.cell} colSpan={columns}>
            <AttachedPrompts item={item} detail={detail} search={search} />
          </TableCell>
        </TableRow>
      ) : null}
    </>
  )
}

/**
 * A dataset's rows: each objective, or a prompt tagged "Prompt", with its harm
 * categories and a menu to use, copy, or inspect it. Full text and attached
 * prompts load on request through the row's stored details.
 */
export default function SeedTable(props: SeedTableProps) {
  const { items, selectedExampleId, busy, ...rowProps } = props
  const { hasObjectives } = rowProps
  const styles = useSeedTableStyles()
  const rootRef = useRef<HTMLDivElement>(null)
  const [compact, setCompact] = useState(false)
  const keys = rowKeys(items)
  const labels = rowLabels(items)
  const showExpander = items.some((item) => item.attached_prompts > 0)
  const columns = (showExpander ? 1 : 0) + (compact ? 0 : 1) + 2
  const noun = hasObjectives ? 'Objective' : 'Prompt'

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
        aria-label={hasObjectives ? 'Objectives' : 'Prompts'}
        aria-busy={busy}
      >
        <TableHeader>
          <TableRow>
            {showExpander ? <TableHeaderCell className={styles.expanderColumn} aria-label="Attached prompts" /> : null}
            <TableHeaderCell>
              <InfoLabel
                className={styles.headerLabel}
                weight="semibold"
                info={hasObjectives
                  ? `${SEED_TYPE_DESCRIPTIONS.objective} Each row is one objective with any prompts attached to it. Rows without an objective show their first prompt, tagged "Prompt".`
                  : `${SEED_TYPE_DESCRIPTIONS.prompt} Each row shows its first prompt; its other turns are attached prompts.`}
              >
                {noun}
              </InfoLabel>
            </TableHeaderCell>
            {compact ? null : (
              <TableHeaderCell className={mergeClasses(styles.harmColumn, styles.headerLabel)}>Harm categories</TableHeaderCell>
            )}
            <TableHeaderCell className={styles.actionsColumn} aria-label="Actions" />
          </TableRow>
        </TableHeader>
        <TableBody>
          {items.map((item, index) => (
            <SeedRow
              key={keys[index] ?? item.example_id}
              {...rowProps}
              item={item}
              rowLabel={labels[index] ?? item.example_id}
              selected={item.example_id === selectedExampleId}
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

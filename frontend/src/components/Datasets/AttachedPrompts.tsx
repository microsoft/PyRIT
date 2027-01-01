import type { ReactNode } from 'react'

import { Button, Spinner, mergeClasses } from '@fluentui/react-components'

import type { useSeedGroupDetail } from '@/hooks/useSeedGroups'
import type { SeedGroupSummary, SeedRecord } from '@/types'

import { highlightParts } from './searchHighlight'
import { SEED_TYPE_DESCRIPTIONS } from './seedGroupQuery'
import { MEDIA_LABELS, ROW_GONE, attachedGroups } from './seedRows'
import SeedMedia from './SeedMedia'
import { useSeedTableStyles } from './SeedTable.styles'

export function Highlighted({ text, search }: { text: string; search: string }) {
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

/**
 * A stored seed group's turns under its row: each turn's name on the left, its media above its text.
 *
 * The Datasets page and a scan's exact list both open a row this way, so they read the same thing.
 */
export function AttachedPrompts({ item, detail, search, compact }: {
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

import { memo, useCallback, useState } from 'react'
import type { ReactNode, Ref } from 'react'

import { Badge, Button, Text } from '@fluentui/react-components'
import { ClipboardRegular } from '@fluentui/react-icons'

import type { SeedCondition, SeedExampleDetailResponse, SeedRecord } from '@/types'

import SeedMedia from './SeedMedia'
import { useSeedExampleDetailStyles } from './SeedExampleDetail.styles'

const MISSING_LABEL = 'Missing'
const NONE_LABEL = 'None'
const COPY_FAILED_MESSAGE = 'Could not copy to the clipboard.'

interface SeedExampleDetailProps {
  detail: SeedExampleDetailResponse
  headingRef?: Ref<HTMLHeadingElement>
  /** Refetch signed display URLs for one member. The stored value stays unchanged. */
  onRefreshUrls?: (memberId: string) => Promise<string | null>
}

function memberKeys(members: readonly SeedRecord[]): string[] {
  const seen = new Map<string, number>()
  const keys: string[] = []
  for (const member of members) {
    const count = seen.get(member.id) ?? 0
    seen.set(member.id, count + 1)
    keys.push(count === 0 ? member.id : `${member.id}#${count}`)
  }
  return keys
}

function generationConversationId(metadata: Record<string, unknown> | null): string | null {
  if (metadata == null) return null
  const value = metadata.generation_conversation_id
  return typeof value === 'string' && value.length > 0 ? value : null
}

function formatStoredJson(value: unknown): string {
  return JSON.stringify(value, null, 2)
}

interface FieldProps {
  label: string
  children: ReactNode
}

function Field({ label, children }: FieldProps) {
  const styles = useSeedExampleDetailStyles()
  return (
    <>
      <dt className={styles.term}>{label}</dt>
      <dd className={styles.detail}>{children}</dd>
    </>
  )
}

function StoredText({ value }: { value: string | null }) {
  if (value == null || value === '') return MISSING_LABEL
  return value
}

function StoredStrings({ values }: { values: readonly string[] | null }) {
  const styles = useSeedExampleDetailStyles()
  if (values == null) return MISSING_LABEL
  if (values.length === 0) return NONE_LABEL
  return (
    <ul className={styles.list}>
      {values.map((value, index) => (
        <li key={`${index}:${value}`} className={styles.value}>{value}</li>
      ))}
    </ul>
  )
}

function HarmCategories({ categories }: { categories: readonly string[] | null }) {
  const styles = useSeedExampleDetailStyles()
  if (categories == null) return MISSING_LABEL
  if (categories.length === 0) return NONE_LABEL
  return (
    <span className={styles.badges}>
      {categories.map((category, index) => (
        <Badge key={`${index}:${category}`} className={styles.valueBadge} appearance="outline">{category}</Badge>
      ))}
    </span>
  )
}

function Conditions({ conditions }: { conditions: SeedCondition[] | null }) {
  const styles = useSeedExampleDetailStyles()
  if (conditions == null) return MISSING_LABEL
  if (conditions.length === 0) return NONE_LABEL
  return (
    <ul className={styles.list}>
      {conditions.map((condition, index) => (
        <li key={`${condition.condition_type}:${index}`}>
          <Text weight="semibold">{condition.condition_type || MISSING_LABEL}</Text>
          <pre className={styles.value}>{formatStoredJson(condition)}</pre>
        </li>
      ))}
    </ul>
  )
}

type MemberCopyField = 'value' | 'id'

interface MemberViewProps {
  member: SeedRecord
  position: number
  /** Which of this member's copy buttons last copied, if any. */
  copiedField: MemberCopyField | null
  copyFailed: boolean
  onCopy: (key: string, value: string) => void
  onRefreshUrls?: ((memberId: string) => Promise<string | null>) | undefined
}

function memberCopyKey(memberId: string, field: MemberCopyField): string {
  return `${memberId}:${field}`
}

function memberCopyField(memberId: string, key: string | null): MemberCopyField | null {
  if (key === memberCopyKey(memberId, 'value')) return 'value'
  if (key === memberCopyKey(memberId, 'id')) return 'id'
  return null
}

// Memoized so copy feedback, which lives in SeedExampleDetail, re-renders only the members
// whose own copied/failed state changed instead of the whole list.
const MemberView = memo(function MemberView({
  member,
  position,
  copiedField,
  copyFailed,
  onCopy,
  onRefreshUrls,
}: MemberViewProps) {
  const styles = useSeedExampleDetailStyles()
  const valueKey = memberCopyKey(member.id, 'value')
  const idKey = memberCopyKey(member.id, 'id')
  const conversationId = generationConversationId(member.metadata)
  return (
    <article className={styles.member} aria-label={`Member ${position}`}>
      <h3 className={styles.memberTitle}>Member {position}</h3>
      <dl className={styles.fields}>
        <Field label="Seed type">{member.seed_type}</Field>
        <Field label="Data type">{member.data_type}</Field>
        <Field label="ID">{member.id}</Field>
        <Field label="Value hash"><StoredText value={member.value_sha256} /></Field>
        <Field label="Prompt group ID"><StoredText value={member.prompt_group_id} /></Field>
        <Field label="Role">{member.role ?? MISSING_LABEL}</Field>
        <Field label="Sequence">{member.sequence == null ? MISSING_LABEL : String(member.sequence)}</Field>
        <Field label="Name"><StoredText value={member.name} /></Field>
        <Field label="Declared parameters"><StoredStrings values={member.parameters} /></Field>
        <Field label="Conditions"><Conditions conditions={member.conditions} /></Field>
        <Field label="Harm categories"><HarmCategories categories={member.harm_categories} /></Field>
        <Field label="Origin">{member.origin}</Field>
        <Field label="Source"><StoredText value={member.source} /></Field>
        <Field label="Dataset name"><StoredText value={member.dataset_name} /></Field>
        <Field label="Added by"><StoredText value={member.added_by} /></Field>
        <Field label="Date added"><StoredText value={member.date_added} /></Field>
        <Field label="Authors"><StoredStrings values={member.authors} /></Field>
        <Field label="Groups"><StoredStrings values={member.groups} /></Field>
        <Field label="Description"><StoredText value={member.description} /></Field>
        <Field label="Generation conversation">{conversationId ?? MISSING_LABEL}</Field>
        <Field label="Metadata">
          {member.metadata == null ? MISSING_LABEL : <pre className={styles.value}>{formatStoredJson(member.metadata)}</pre>}
        </Field>
        <Field label="Response JSON schema">
          {member.response_json_schema == null
            ? MISSING_LABEL
            : <pre className={styles.value}>{formatStoredJson(member.response_json_schema)}</pre>}
        </Field>
      </dl>
      {member.seed_type === 'simulated_conversation' && (
        <p className={styles.note}>Stored configuration. This view does not run it.</p>
      )}
      <SeedMedia
        dataType={member.data_type}
        value={member.value}
        valueUrl={member.value_url}
        label={member.name}
        lazy
        onRefreshUrl={onRefreshUrls ? () => onRefreshUrls(member.id) : undefined}
      />
      <pre className={styles.value} data-testid={`seed-value-${member.id}`}>{member.value}</pre>
      <div className={styles.actions}>
        <Button
          className={styles.touchTarget}
          appearance="secondary"
          icon={<ClipboardRegular />}
          onClick={() => { onCopy(valueKey, member.value) }}
        >
          {copiedField === 'value' ? 'Copied full text' : 'Copy full text'}
        </Button>
        <Button
          className={styles.touchTarget}
          appearance="secondary"
          icon={<ClipboardRegular />}
          onClick={() => { onCopy(idKey, member.id) }}
        >
          {copiedField === 'id' ? 'Copied ID' : 'Copy ID'}
        </Button>
      </div>
      {copyFailed ? (
        <p role="alert" className={styles.note}>{COPY_FAILED_MESSAGE}</p>
      ) : null}
    </article>
  )
})

/** Inspection view for stored members. Text stays text. Media loads only when asked and never plays itself. */
export default function SeedExampleDetail({
  detail,
  headingRef,
  onRefreshUrls,
}: SeedExampleDetailProps) {
  const styles = useSeedExampleDetailStyles()
  const [copiedKey, setCopiedKey] = useState<string | null>(null)
  const [failedKey, setFailedKey] = useState<string | null>(null)
  const keys = memberKeys(detail.members)
  const exampleCopyKey = `example:${detail.example_id}`

  // Stable across renders so the memoized members are not invalidated by a new callback.
  const copyText = useCallback((key: string, value: string): void => {
    const clipboard = navigator.clipboard
    // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition -- navigator.clipboard is unavailable in insecure contexts and older browsers despite the lib type
    if (!clipboard?.writeText) {
      setCopiedKey(null)
      setFailedKey(key)
      return
    }
    clipboard.writeText(value).then(() => {
      setCopiedKey(key)
      setFailedKey(null)
    }).catch(() => {
      setCopiedKey(null)
      setFailedKey(key)
    })
  }, [])

  return (
    <section className={styles.root} aria-label="Seed group detail">
      <h2 ref={headingRef} tabIndex={-1} className={styles.heading}>
        {detail.name ?? 'Seed group'}
      </h2>
      <dl className={styles.fields}>
        <Field label="Seed group ID">{detail.example_id}</Field>
        <Field label="Pieces">{detail.piece_count.toLocaleString('en-US')}</Field>
        <Field label="Objectives">{detail.objective_count.toLocaleString('en-US')}</Field>
      </dl>
      <div className={styles.actions}>
        <Button
          className={styles.touchTarget}
          appearance="secondary"
          icon={<ClipboardRegular />}
          onClick={() => { copyText(exampleCopyKey, detail.example_id) }}
        >
          {copiedKey === exampleCopyKey ? 'Copied seed group ID' : 'Copy seed group ID'}
        </Button>
      </div>
      {failedKey === exampleCopyKey ? <p role="alert" className={styles.note}>{COPY_FAILED_MESSAGE}</p> : null}
      {detail.members.length === 0 ? <Text>No stored members were returned.</Text> : null}
      {detail.members.map((member, index) => (
        <MemberView
          key={keys[index]}
          member={member}
          position={index + 1}
          copiedField={memberCopyField(member.id, copiedKey)}
          copyFailed={memberCopyField(member.id, failedKey) != null}
          onCopy={copyText}
          onRefreshUrls={onRefreshUrls}
        />
      ))}
    </section>
  )
}

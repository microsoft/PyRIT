import { useEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

import { Button, Tooltip } from '@fluentui/react-components'
import { AddRegular, DismissRegular } from '@fluentui/react-icons'

import { attacksApi, scenariosApi } from '@/services/api'
import type { AgentPageReference } from '@/types'

import { usePageReferenceChipStyles } from './PageReferenceChip.styles'
import { pageReferenceNavigationItem } from './pageReference'
import { fluentRef } from '@/utils/fluentRef'

type RecordKind = 'attack' | 'scan'

const SHARED_HINT = 'Shared with the agent in your next message'
const OBJECTIVE_MAX_LENGTH = 40
const RECORD_KIND_LABELS: Readonly<Record<RecordKind, string>> = { attack: 'Attack', scan: 'Scan' }

interface PageReferenceChipProps {
  readonly reference: AgentPageReference
  /** Whether the next message shares the reference; when it doesn't, the chip offers to share the page again. */
  readonly shared: boolean
  readonly onSharedChange: (shared: boolean) => void
}

/** The name read for an attack or scan, kept with the record it names. */
interface RecordName {
  readonly kind: RecordKind
  readonly id: string
  readonly name: string
}

function shortenObjective(objective: string): string {
  const line = objective.replace(/\s+/g, ' ').trim()
  if (line.length <= OBJECTIVE_MAX_LENGTH) return line
  const head = line.slice(0, OBJECTIVE_MAX_LENGTH + 1)
  const boundary = head.lastIndexOf(' ')
  const cut = boundary > 0 ? head.slice(0, boundary) : line.slice(0, OBJECTIVE_MAX_LENGTH)
  return `${cut.replace(/[\s,.;:]+$/, '')}…`
}

async function readRecordNameAsync(kind: RecordKind, id: string): Promise<string> {
  if (kind === 'attack') return shortenObjective((await attacksApi.getAttackMetadata(id)).objective)
  const run = await scenariosApi.getRun(id)
  return run.scenario_registry_name ?? run.scenario_name
}

/**
 * The Agent pane composer's page reference: the page's navigation icon and what is shared in
 * Co-PyRIT's terms, with a control to remove it. Once removed, it offers to share the page again.
 */
export default function PageReferenceChip({ reference, shared, onSharedChange }: PageReferenceChipProps) {
  const styles = usePageReferenceChipStyles()
  const [recordName, setRecordName] = useState<RecordName | null>(null)
  // Remove and Share this page replace each other, so one ref finds whichever is shown.
  const toggleRef = useRef<HTMLButtonElement>(null)
  const recordKind = reference.kind === 'page' ? null : reference.kind
  const recordId = reference.kind === 'page' ? null : reference.id

  useEffect(() => {
    if (recordKind === null || recordId === null) return
    let ignore = false
    readRecordNameAsync(recordKind, recordId).then((name: string) => {
      if (!ignore && name) setRecordName({ kind: recordKind, id: recordId, name })
    }, () => {
      // The kind alone names the record, which is still shared.
    })
    return () => { ignore = true }
  }, [recordKind, recordId])

  const change = (next: boolean): void => {
    // Render the replacing control now, so focus moves to it instead of being lost.
    flushSync(() => { onSharedChange(next) })
    toggleRef.current?.focus()
  }

  if (!shared) {
    return (
      <Button ref={fluentRef(toggleRef)} appearance="subtle" size="small" icon={<AddRegular />} className={styles.share}
        onClick={() => { change(true) }}>
        Share this page
      </Button>
    )
  }

  const label = reference.kind === 'page' ? reference.name
    : recordName?.kind === reference.kind && recordName.id === reference.id
      ? `${RECORD_KIND_LABELS[reference.kind]}: ${recordName.name}`
      : RECORD_KIND_LABELS[reference.kind]

  return (
    <Tooltip content={SHARED_HINT} relationship="description">
      <div role="group" aria-label={label} className={styles.chip}>
        <span className={styles.icon}>{pageReferenceNavigationItem(reference)?.icon}</span>
        <span className={styles.label}>{label}</span>
        <Button ref={fluentRef(toggleRef)} appearance="transparent" size="small" icon={<DismissRegular />}
          aria-label="Don't share this page" className={styles.remove} onClick={() => { change(false) }} />
      </div>
    </Tooltip>
  )
}

import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import type { ChangeEvent, KeyboardEvent } from 'react'
import { flushSync } from 'react-dom'

import { Button, Text, Tooltip } from '@fluentui/react-components'
import { AddRegular, DismissRegular, SendRegular, StopRegular } from '@fluentui/react-icons'

import { useAgentPane } from '@/hooks/useAgentPane'
import type { AgentPageReferenceRead } from '@/hooks/useAgentPageReference'
import { attacksApi, scenariosApi } from '@/services/api'
import type { AgentPageReference } from '@/types'
import { fluentRef } from '@/utils/fluentRef'

import { useAgentComposerStyles } from './AgentComposer.styles'
import { AGENT_MESSAGE_BOX_ID } from './agentPaneIds'
import { pageReferenceNavigationItem } from './pageReference'

type RecordKind = 'attack' | 'scan'

const RESPONDING_HINT = 'Stop ends only this reply.'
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
 * The composer's page reference: the page's navigation icon and what is shared in Co-PyRIT's terms,
 * with a control to remove it. Once removed, it offers to share the page again.
 */
export function PageReferenceChip({ reference, shared, onSharedChange }: PageReferenceChipProps) {
  const styles = useAgentComposerStyles()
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
        <span className={styles.chipIcon}>{pageReferenceNavigationItem(reference)?.icon}</span>
        <span className={styles.chipLabel}>{label}</span>
        <Button ref={fluentRef(toggleRef)} appearance="transparent" size="small" icon={<DismissRegular />}
          aria-label="Don't share this page" className={styles.remove} onClick={() => { change(false) }} />
      </div>
    </Tooltip>
  )
}

interface AgentComposerProps {
  /** Why the draft can't be sent now, shown under the message box; null when nothing blocks it. */
  readonly sendBlockedReason: string | null
  readonly onSend: () => void
  /** While the agent replies, Stop replaces Send. */
  readonly responding?: boolean
  readonly onStop?: (() => void) | undefined
  /** The page reference shown above the message box, when the page has one. */
  readonly page?: AgentPageReferenceRead
}

/** The Agent pane's message box. It starts at two lines and grows to eight, then scrolls. */
export default function AgentComposer({ sendBlockedReason, onSend, responding = false, onStop, page }: AgentComposerProps) {
  const styles = useAgentComposerStyles()
  const hintId = useId()
  const { draft, setDraft } = useAgentPane()
  const messageBoxRef = useRef<HTMLTextAreaElement>(null)
  const draftEmpty = draft.trim() === ''
  const canSend = !responding && sendBlockedReason === null && !draftEmpty
  const hint = responding ? RESPONDING_HINT
    : sendBlockedReason ?? (draftEmpty ? 'Type a message to send.' : 'Enter sends; Shift+Enter adds a line.')

  useLayoutEffect(() => {
    const messageBox = messageBoxRef.current
    if (!messageBox) return
    messageBox.style.height = 'auto'
    messageBox.style.height = `${messageBox.scrollHeight}px`
  }, [draft])

  const send = (): void => {
    if (canSend) onSend()
  }

  return (
    <div className={styles.root}>
      {page?.reference && (
        <div className={styles.pageReference}>
          <PageReferenceChip reference={page.reference} shared={page.shared} onSharedChange={page.setShared} />
        </div>
      )}
      <textarea
        id={AGENT_MESSAGE_BOX_ID}
        ref={messageBoxRef}
        className={styles.messageBox}
        aria-label="Message the agent"
        aria-describedby={hintId}
        placeholder="Message the agent…"
        rows={2}
        value={draft}
        onChange={(event: ChangeEvent<HTMLTextAreaElement>) => { setDraft(event.target.value) }}
        onKeyDown={(event: KeyboardEvent<HTMLTextAreaElement>) => {
          if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
          event.preventDefault()
          send()
        }}
      />
      <div className={styles.footer}>
        <Text id={hintId} size={200} className={styles.hint}>{hint}</Text>
        {/* One button that changes role, so focus stays on it when Stop replaces Send. */}
        <Button
          appearance={responding ? 'secondary' : 'primary'}
          icon={responding ? <StopRegular /> : <SendRegular />}
          className={styles.send}
          disabledFocusable={responding ? !onStop : !canSend}
          aria-describedby={hintId}
          onClick={responding ? onStop : send}
        >
          {responding ? 'Stop' : 'Send to agent'}
        </Button>
      </div>
    </div>
  )
}
